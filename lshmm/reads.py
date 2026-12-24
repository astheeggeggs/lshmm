"""
Read fragments for phase_impute_reads from an alignment file (BAM or CRAM).

This needs pysam, which is not installed with lshmm.
"""

import bisect

import numpy as np

from lshmm.realign import FLANK, MAX_REPEAT, RealignedSite

# Flags of alignments which are left out: unmapped, secondary, failing quality
# checks, duplicate, and supplementary.
EXCLUDED_FLAGS = 0x4 | 0x100 | 0x200 | 0x400 | 0x800

# CIGAR operations: M, = and X; I and S; D and N.
_MATCH = (0, 7, 8)
_QUERY_ONLY = (1, 4)
_REFERENCE_ONLY = (2, 3)


def base_likelihoods(base, quality, alleles):
    """
    Return the probability of reading the base given each of the two alleles at
    a site, or None if the base is neither of them. A wrong base is equally likely to
    be any of the three others.
    """
    if base not in alleles:
        return None
    error = min(10 ** (-quality / 10), 0.75)
    return [1 - error if base == allele else error / 3 for allele in alleles]


def _group_variants(positions, alleles):
    """
    Group the variants by position. Return the position of each group, counting from 0, and
    the indexes of its variants.
    """
    starts, groups = [], []
    for j, position in enumerate(positions):
        if not starts or starts[-1] != int(position) - 1:
            starts.append(int(position) - 1)
            groups.append([])
        if alleles[j] in [alleles[k] for k in groups[-1]]:
            raise ValueError(f"Position {position} has the same alleles twice.")
        groups[-1].append(j)
    return starts, groups


def _realign(starts, groups, alleles, contig, reference):
    """Return a RealignedSite for each group that has an allele longer than a base."""
    import pysam

    longer = [
        i
        for i, x in enumerate(groups)
        if any(len(a) > 1 for j in x for a in alleles[j])
    ]
    if len(longer) == 0:
        return {}
    if reference is None:
        raise ValueError("Alleles longer than a base need the reference sequence.")
    opened = not hasattr(reference, "fetch")
    file = pysam.FastaFile(reference) if opened else reference
    try:
        result = {}
        for i in longer:
            variants = [alleles[j] for j in groups[i]]
            offset = max(0, starts[i] - MAX_REPEAT - FLANK)
            end = starts[i] + max(len(a) for a, _ in variants) + MAX_REPEAT + FLANK
            sequence = file.fetch(contig, offset, end).upper()
            result[i] = RealignedSite(starts[i], variants, sequence, offset)
        return result
    finally:
        if opened:
            file.close()


def _get_original_qualities(read):
    """
    Return the base qualities before any base alignment quality was applied to them, which
    samtools keeps in the tag ZQ. It lowers those near indels, which realigning needs.
    """
    if read.query_qualities is None:
        return np.full(len(read.query_sequence), 30)
    qualities = np.array(read.query_qualities, dtype=int)
    if read.has_tag("ZQ"):
        qualities += np.frombuffer(read.get_tag("ZQ").encode(), dtype=np.uint8) - 64
    return qualities


def _add_observation(observed, group, allele, quality, value):
    """
    Add what a read says about the variants at a position to those of its fragment. This is
    the allele it has, with its quality, and any value that goes with them.
    """
    old = observed.setdefault(group, (allele, quality, value))
    # None if the other read of the pair covers this site too, and has another allele.
    if old is not None:
        if old[0] != allele:
            observed[group] = None
        elif quality > old[1]:
            observed[group] = (allele, quality, value)


def fragments_from_alignments(
    alignments,
    contig,
    positions,
    alleles,
    *,
    reference=None,
    min_mapping_quality=20,
    min_base_quality=13,
    return_names=False,
):
    """
    Return the fragments which cover the given sites, as taken by phase_impute_reads.

    A fragment is all the alignments with one read name, so the two reads of a pair
    make one fragment. Where the two reads overlap they are not independent, as both
    are read from one molecule: if they show the same base it is used once, with
    the higher of the two qualities, and if they differ the site is left out of the
    fragment. Alignments which are unmapped, secondary, supplementary, duplicates,
    or fail quality checks are left out, as are bases which are none of the alleles of
    the site.

    Sites with more than two alleles are given as several with the same position, one for
    each alternative allele, as in a VCF file whose multiallelic records have been split.
    At each of them, a read with any of the other alleles is taken to have allele 0.

    Indels, and any other alleles longer than a base, are written as in VCF, and allele 0
    must be the reference sequence. Reads are realigned to each of the alleles, so it does
    not matter how the aligner placed the gap. Only reads that extend at least 5 bases
    beyond the variant, and any repeat it is in, on both sides are used. The likelihoods
    are relative to that of the best allele, and the lowest is about 0.001. Bases that were
    clipped are not used, so there can be fewer reads with a long insertion than without.

    Base qualities are used as given for single bases. Near indels they overstate the
    evidence, which gives false heterozygotes, so it is best to adjust them first, for
    example with `samtools calmd -Ar` (base alignment quality). For longer alleles, the
    adjustment is undone.

    :param alignments: The path of a sorted and indexed BAM or CRAM file, or an open
        pysam.AlignmentFile.
    :param str contig: The name of the contig.
    :param positions: The positions of the sites on the contig, counting from 1 as in
        VCF, in increasing order. Sites can have the same position.
    :param alleles: For each site, its two alleles: allele 0 and allele 1 of the
        reference panel.
    :param reference: The path of an indexed FASTA file with the reference sequence, or an
        open pysam.FastaFile. This is only needed if any allele is longer than a base.
    :param int min_mapping_quality: Alignments below this mapping quality are left out.
    :param int min_base_quality: Bases below this quality are left out. This is not used
        for alleles longer than a base.
    :param bool return_names: If True, also return the read name of each fragment.
    :return: A list with a pair (sites, likelihoods) for each fragment, in order of
        their first site. The sites are indexes into `positions`.
    """
    import pysam

    positions = np.asarray(positions)
    if positions.size == 0 and len(alleles) == 0:
        return ([], []) if return_names else []
    if positions.ndim != 1 or not np.issubdtype(positions.dtype, np.integer):
        raise ValueError("Positions must be a list of integers.")
    if np.any(positions < 1) or np.any(np.diff(positions) < 0):
        raise ValueError("Positions must be at least 1 and in increasing order.")
    alleles = [tuple(str(a).upper() for a in pair) for pair in alleles]
    if len(alleles) != len(positions):
        raise ValueError("There must be a pair of alleles for each position.")
    for pair in alleles:
        if (
            len(pair) != 2
            or pair[0] == pair[1]
            or any(len(a) == 0 or set(a) - set("ACGT") for a in pair)
        ):
            raise ValueError("The alleles of a site must be two different sequences.")
    starts, groups = _group_variants(positions, alleles)
    realigned = _realign(starts, groups, alleles, contig, reference)
    # Longer alleles in order of where the part that a read must cover starts.
    by_start = sorted(realigned.items(), key=lambda item: item[1].start)
    first_base = [x.start for _, x in by_start]
    bases = [{a for j in x for a in alleles[j]} for x in groups]

    opened = isinstance(alignments, (str, bytes)) or hasattr(alignments, "__fspath__")
    file = pysam.AlignmentFile(alignments) if opened else alignments
    num_groups = len(starts)
    by_name = {}
    try:
        for read in file.fetch(contig, starts[0], starts[-1] + 1):
            if read.flag & EXCLUDED_FLAGS or read.mapping_quality < min_mapping_quality:
                continue
            ref = read.reference_start
            group = bisect.bisect_left(starts, ref)
            if group == num_groups or starts[group] >= read.reference_end:
                continue
            sequence = read.query_sequence
            if sequence is None:
                continue
            sequence = sequence.upper()
            observed = by_name.setdefault(read.query_name, {})
            original = None
            for k in range(bisect.bisect_left(first_base, ref), len(by_start)):
                i, site = by_start[k]
                if site.start >= read.reference_end:
                    break
                if original is None:
                    original = _get_original_qualities(read)
                lik = site.get_likelihoods(read, sequence, original)
                if lik is not None:
                    second, best = np.argsort(lik, kind="stable")[-2:]
                    _add_observation(observed, i, best, lik[best] / lik[second], lik)
            qualities = read.query_qualities
            query = 0
            # Walk along the alignment and the groups together.
            for operation, length in read.cigartuples:
                if operation in _MATCH:
                    while group < num_groups and starts[group] < ref + length:
                        offset = query + starts[group] - ref
                        quality = 30 if qualities is None else qualities[offset]
                        base = sequence[offset]
                        if (
                            group not in realigned
                            and quality >= min_base_quality
                            and base in bases[group]
                        ):
                            _add_observation(observed, group, base, quality, None)
                        group += 1
                    ref += length
                    query += length
                elif operation in _QUERY_ONLY:
                    query += length
                elif operation in _REFERENCE_ONLY:
                    ref += length
                    # Sites in a deletion or a skipped region are not covered.
                    group = bisect.bisect_left(starts, ref, group)
    finally:
        if opened:
            file.close()

    fragments = []
    for name, observed in by_name.items():
        sites, lik = [], []
        for i in sorted(i for i in observed if observed[i] is not None):
            base, quality, value = observed[i]
            for k, j in enumerate(groups[i]):
                if i in realigned:
                    pair = [np.max(np.delete(value, k + 1)), value[k + 1]]
                elif base in alleles[j]:
                    pair = base_likelihoods(base, quality, alleles[j])
                else:
                    # Another alternative allele, so not this one.
                    pair = base_likelihoods(base, quality, (base, alleles[j][1]))
                sites.append(j)
                lik.append(pair)
        if len(sites) > 0:
            fragments.append((sites[0], name, np.array(sites), np.array(lik)))
    fragments.sort(key=lambda fragment: fragment[:2])
    result = [(sites, lik) for _, _, sites, lik in fragments]
    if return_names:
        return result, [name for _, name, _, _ in fragments]
    return result
