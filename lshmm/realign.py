"""
Which allele of an indel, or other variant longer than a base, is on a sequencing read.

The aligner places each read on its own, so near an indel the same allele can be aligned in
different ways. Here the part of the read around the variant is instead aligned to the
sequence of each allele, with a hidden Markov model whose likelihood sums over all
alignments. Gaps are more likely in repeats, where sequencing makes most of its indel errors.
"""

import numpy as np

from lshmm import jit

# Bases of the reference on each side of the variant, and any repeat it is in, that are
# aligned to a read. A read that covers fewer than MIN_FLANK on either side is left out.
FLANK = 10
MIN_FLANK = 5
# How far to look for the end of a repeat.
MAX_REPEAT = 200
# The probability of a gap at a place that is not in a repeat, and how much log10 of it goes
# up with each further copy of a repeat, up to MAX_COPIES.
GAP_OPEN = 10**-4.5
LOG10_GAP_PER_COPY = 0.3
MAX_COPIES = 12
MAX_REPEAT_UNIT = 4
GAP_EXTEND = 0.1
# The probability that the read is not what it seems, for example as it has an allele which
# is not one of those given. No allele is less likely than this relative to the best.
PROB_MISLEADING = 1e-3
MIN_BASE_ERROR = 1e-4


def find_span(position, ref, alt, sequence):
    """
    Return the start and end of the part of the sequence where the variant can be placed. An
    indel in a repeat can be anywhere in the repeat, and only reads that cover all of it say
    which allele they have.

    :param int position: Where the variant starts in the sequence, counting from 0.
    :param str ref: The allele that is in the sequence.
    :param str alt: The other allele.
    """
    start, end = position, position + len(ref)
    while ref and alt and ref[0] == alt[0]:
        ref, alt, position = ref[1:], alt[1:], position + 1
    while ref and alt and ref[-1] == alt[-1]:
        ref, alt = ref[:-1], alt[:-1]
    if ref and alt:
        return start, end
    first, last = position, position + len(ref)
    # With the inserted or deleted bases, before what is after them and after what is before.
    unit = ref + alt
    right = unit + sequence[last : last + MAX_REPEAT]
    left = sequence[max(0, first - MAX_REPEAT) : first] + unit
    k = 0
    while (
        last + k < len(sequence) and k < MAX_REPEAT and sequence[last + k] == right[k]
    ):
        k += 1
    j = 0
    while j < min(first, MAX_REPEAT) and sequence[first - 1 - j] == left[-1 - j]:
        j += 1
    return min(start, first - j), max(end, last + k)


def _gap_probability(sequence, max_unit, gap_open, log10_per_copy, max_copies):
    """
    Return the probability of a gap just after each base of the sequence, from the number of
    copies of the longest repeat of a short unit that the base or the next one is in.
    """
    num = len(sequence)
    copies = np.ones(num + 1)
    for unit in range(1, max_unit + 1):
        start = 0
        for k in range(unit, num + 1):
            if k == num or sequence[k] != sequence[k - unit]:
                count = (k - start) // unit
                if count > 1:
                    for j in range(start, k):
                        copies[j] = max(copies[j], count)
                start = k - unit + 1
    result = np.zeros(num)
    for k in range(num):
        c = min(max(copies[k], copies[k + 1]), max_copies)
        result[k] = gap_open * 10 ** (log10_per_copy * (c - 1))
    return result


_gap_probability = jit.numba_njit(_gap_probability)


def _align(read, error, sequence, gap, extend):
    """
    Return the likelihood of the read given that it is a copy of all of the sequence, which
    starts and ends at the same places. gap has the probability of a gap after each base.
    """
    num = len(sequence)
    match, insertion, deletion = np.zeros(num + 1), np.zeros(num + 1), np.zeros(num + 1)
    match[0] = 1
    for i in range(len(read)):
        # The values before this base of the read, at the previous base of the sequence.
        old_match, old_gap = match[0], insertion[0] + deletion[0]
        match[0] = insertion[0] = deletion[0] = 0
        for j in range(1, num + 1):
            open_here = gap[j - 1]
            old_open = gap[j - 2] if j > 1 else 0.0
            emission = 1 - error[i] if read[i] == sequence[j - 1] else error[i] / 3
            new = emission * (old_match * (1 - 2 * old_open) + old_gap * (1 - extend))
            old_match, old_gap = match[j], insertion[j] + deletion[j]
            insertion[j] = 0.25 * (match[j] * open_here + insertion[j] * extend)
            match[j] = new
            deletion[j] = match[j - 1] * old_open + deletion[j - 1] * extend
    return match[num]


_align = jit.numba_njit(_align)


def _encode(sequence):
    return np.frombuffer(sequence.encode(), dtype=np.uint8)


class RealignedSite:
    """The variants at one position, and how likely a read is given each of their alleles."""

    def __init__(self, position, variants, reference, offset):
        """
        :param int position: The position on the contig, counting from 0.
        :param list variants: The alleles 0 and 1 of each variant.
        :param str reference: The sequence of the contig from `offset`, which goes on for
            MAX_REPEAT + FLANK bases on each side of the variants, or to the end of it.
        """
        self.position = position - offset
        self.reference = reference
        self.offset = offset
        for ref, _ in variants:
            if reference[self.position : self.position + len(ref)] != ref:
                raise ValueError(
                    f"Allele 0 at position {position + 1} is {ref}, which is not the "
                    "reference sequence. It must be, unless all alleles are single bases."
                )
        # The reference is the first, and the alternative of variant i is i + 1.
        self.alleles = [("", "")] + list(variants)
        spans = [find_span(self.position, *v, reference) for v in variants]
        self.start = offset + min(start for start, _ in spans)
        self.end = offset + max(end for _, end in spans)
        self._cache = {}

    def _get_sequences(self, start, end):
        """The sequence of each allele from start to end, and its probability of gaps."""
        if (start, end) not in self._cache:
            result = []
            for ref, alt in self.alleles:
                before = self.reference[start - self.offset : self.position]
                after = self.reference[self.position + len(ref) : end - self.offset]
                sequence = _encode(before + alt + after)
                gap = _gap_probability(
                    sequence, MAX_REPEAT_UNIT, GAP_OPEN, LOG10_GAP_PER_COPY, MAX_COPIES
                )
                result.append((sequence, gap))
            self._cache[start, end] = result
        return self._cache[start, end]

    def get_likelihoods(self, read, sequence, qualities):
        """
        Return the likelihood of the read given each allele, relative to the best of them, or
        None if the read does not cover the variants with enough on each side.

        :param pysam.AlignedSegment read: The alignment.
        :param str sequence: The bases of the read.
        :param numpy.ndarray qualities: Their qualities.
        """
        start = max(self.start - FLANK, read.reference_start)
        end = min(self.end + FLANK, read.reference_end)
        end = min(end, self.offset + len(self.reference))
        if start > self.start - MIN_FLANK or end < self.end + MIN_FLANK:
            return None
        first = _find_query(read, start)
        last = _find_query(read, end - 1)
        if first is None or last is None:
            return None
        bases = _encode(sequence[first : last + 1])
        error = 10 ** (-qualities[first : last + 1] / 10)
        error = np.clip(error, MIN_BASE_ERROR, 0.75)
        result = np.array(
            [
                _align(bases, error, x, gap, GAP_EXTEND)
                for x, gap in self._get_sequences(start, end)
            ]
        )
        best = np.max(result)
        if best == 0:
            return None
        return (1 - PROB_MISLEADING) * result / best + PROB_MISLEADING


def _find_query(read, position):
    """Return the index of the base of the read aligned to the position, or None."""
    ref, query = read.reference_start, 0
    for operation, length in read.cigartuples:
        if operation in (0, 7, 8):
            if ref <= position < ref + length:
                return query + position - ref
            ref += length
            query += length
        elif operation in (1, 4):
            query += length
        elif operation in (2, 3):
            ref += length
        if ref > position:
            return None
    return None
