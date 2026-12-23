"""Positional Burrows-Wheeler transform (PBWT) of a reference panel."""

import numpy as np

from . import core, jit


class PBWT:
    """
    An index of a reference panel, for finding groups of matching haplotypes.

    This follows Lunter (2019), https://doi.org/10.1093/bioinformatics/bty735,
    so it is built from the last site to the first. Row `order[i]` lists the haplotypes
    sorted by their alleles from site i onwards, so that the haplotypes sharing any given
    alleles at sites i, ..., j are contiguous in it, for all j. `order[num_sites]` is the
    order in which the haplotypes are given.

    `ranks[i, a, k]` is the number of times that allele a occurs at site i in the first k
    haplotypes of `order[i + 1]`. Alleles are identified by their position in `alleles`.
    The last allele is left out of `ranks`, as its rank follows from those of the others.

    The index is uncompressed. It takes time and memory proportional to the size of
    the reference panel, but only needs to be built once for any number of queries.

    :param numpy.ndarray reference_panel: Reference haplotypes, of size (m, n).
    """

    def __init__(self, reference_panel):
        if reference_panel.ndim != 2 or 0 in reference_panel.shape:
            raise ValueError("Reference panel array has incorrect dimensions.")
        if np.any(reference_panel == core.MISSING):
            raise ValueError("Reference panel cannot have any MISSING values.")
        if np.any(reference_panel == core.NONCOPY):
            err_msg = "Reference panel with NONCOPY values is not supported by PBWT."
            raise ValueError(err_msg)

        self.num_sites, self.num_haps = reference_panel.shape
        self.alleles = np.unique(reference_panel)
        if np.all(np.isin(self.alleles, [0, 1])):
            # Make sure that alleles and their indices are the same thing.
            self.alleles = np.array([0, 1])
        self.ranks, self.order = build_pbwt(reference_panel, self.alleles)

    def get_distinct_alleles(self):
        """
        Return an array of size (m, number of alleles) having the alleles found at each
        site. Rows with fewer alleles than columns have some of them repeated.
        """
        counts = self.ranks[:, :, -1]
        last_count = self.num_haps - np.sum(counts, axis=1, keepdims=True)
        is_present = np.hstack([counts, last_count]) > 0
        any_present = self.alleles[np.argmax(is_present, axis=1)]
        return np.where(is_present, self.alleles, any_present[:, np.newaxis])


@jit.numba_njit
def build_pbwt(H, alleles):
    """Compute the arrays described in `PBWT` (Algorithm 1)."""
    m, n = H.shape
    num_alleles = len(alleles)
    ranks = np.zeros((m, num_alleles - 1, n + 1), dtype=np.int32)
    order = np.zeros((m + 1, n), dtype=np.int32)
    order[m] = np.arange(n)
    allele_index = np.zeros(n, dtype=np.int64)

    for i in range(m - 1, -1, -1):
        counts = np.zeros(num_alleles, dtype=np.int64)
        for k in range(n):
            allele_index[k] = np.searchsorted(alleles, H[i, order[i + 1, k]])
            counts[allele_index[k]] += 1
            for a in range(num_alleles - 1):
                ranks[i, a, k + 1] = counts[a]
        offsets = np.cumsum(counts) - counts
        for k in range(n):
            a = allele_index[k]
            order[i, offsets[a]] = order[i + 1, k]
            offsets[a] += 1

    return ranks, order


@jit.numba_njit
def extend(ranks, i, a, k):
    """
    Map a boundary k in `order[i + 1]` to the matching boundary in `order[i]`, for
    haplotypes with the a-th allele at site i. This is LF(k, a, i) in Lunter (2019).

    If [s, e) are the haplotypes with given alleles from site i + 1, then
    [extend(s), extend(e)) are those which also have the a-th allele at site i.
    """
    n = ranks.shape[2] - 1
    num_smaller = 0  # Haplotypes having alleles sorted before a.
    if a < ranks.shape[1]:
        for c in range(a):
            num_smaller += ranks[i, c, n]
        return num_smaller + ranks[i, a, k]
    rank = k
    for c in range(a):
        num_smaller += ranks[i, c, n]
        rank -= ranks[i, c, k]
    return num_smaller + rank
