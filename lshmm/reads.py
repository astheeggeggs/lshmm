"""
Read fragments for phase_impute_reads from an alignment file (BAM or CRAM).

This needs pysam, which is not installed with lshmm.
"""

import numpy as np

# Flags of alignments which are left out: unmapped, secondary, failing quality
# checks, duplicate, and supplementary.
EXCLUDED_FLAGS = 0x4 | 0x100 | 0x200 | 0x400 | 0x800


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


def fragments_from_alignments(
    alignments,
    contig,
    positions,
    alleles,
    *,
    min_mapping_quality=20,
    min_base_quality=13,
    return_names=False,
):
    """
    Return the fragments which cover the given sites, as taken by phase_impute_reads.

    A fragment is all the alignments with one read name, so the two reads of a pair
    make one fragment. Where they overlap, both bases are used. Alignments which are
    unmapped, secondary, supplementary, duplicates, or fail quality checks are
    left out, as are bases which are neither allele of the site.

    Only single nucleotide variants with two alleles are supported.

    :param alignments: The path of a sorted and indexed BAM or CRAM file, or an open
        pysam.AlignmentFile.
    :param str contig: The name of the contig.
    :param positions: The positions of the sites on the contig, counting from 1 as in
        VCF, in increasing order.
    :param alleles: For each site, its two alleles as single bases: allele 0 and
        allele 1 of the reference panel.
    :param int min_mapping_quality: Alignments below this mapping quality are left out.
    :param int min_base_quality: Bases below this quality are left out.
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
    if np.any(positions < 1) or np.any(np.diff(positions) <= 0):
        raise ValueError("Positions must be at least 1 and strictly increasing.")
    alleles = [tuple(str(a).upper() for a in pair) for pair in alleles]
    if len(alleles) != len(positions):
        raise ValueError("There must be a pair of alleles for each position.")
    for pair in alleles:
        if (
            len(pair) != 2
            or pair[0] == pair[1]
            or any(a not in ("A", "C", "G", "T") for a in pair)
        ):
            raise ValueError("The alleles of a site must be two different bases.")

    opened = isinstance(alignments, (str, bytes)) or hasattr(alignments, "__fspath__")
    file = pysam.AlignmentFile(alignments) if opened else alignments
    starts = positions - 1  # From 0, as in pysam.
    by_name = {}
    try:
        for read in file.fetch(contig, int(starts[0]), int(starts[-1]) + 1):
            if read.flag & EXCLUDED_FLAGS or read.mapping_quality < min_mapping_quality:
                continue
            first, last = np.searchsorted(
                starts, [read.reference_start, read.reference_end]
            )
            if first == last:
                continue
            sequence = read.query_sequence
            qualities = read.query_qualities
            if sequence is None:
                continue
            pairs = np.array(read.get_aligned_pairs(matches_only=True))
            for site in range(first, last):
                i = np.searchsorted(pairs[:, 1], starts[site])
                if i == len(pairs) or pairs[i, 1] != starts[site]:
                    continue  # The site is in a deletion or a skipped region.
                offset = pairs[i, 0]
                quality = 30 if qualities is None else qualities[offset]
                if quality < min_base_quality:
                    continue
                lik = base_likelihoods(sequence[offset].upper(), quality, alleles[site])
                if lik is None:
                    continue
                observed = by_name.setdefault(read.query_name, {})
                if site in observed:
                    lik = [a * b for a, b in zip(observed[site], lik)]
                observed[site] = lik
    finally:
        if opened:
            file.close()

    fragments = []
    for name, observed in by_name.items():
        sites = np.array(sorted(observed))
        lik = np.array([observed[site] for site in sites])
        fragments.append((sites[0], name, sites, lik))
    fragments.sort(key=lambda fragment: fragment[:2])
    result = [(sites, lik) for _, _, sites, lik in fragments]
    if return_names:
        return result, [name for _, name, _, _ in fragments]
    return result
