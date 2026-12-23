"""Positional Burrows-Wheeler transform (PBWT) of a reference panel."""

from collections import namedtuple

import numpy as np

from . import core, jit

# The arrays of the index, in a form that can be passed to compiled functions.
# The runs of all sites are concatenated, from the last site to the first, so that those
# of site i are first_run[i + 1], ..., first_run[i] - 1.
Runs = namedtuple(
    "Runs",
    [
        "first_run",  # Of size m + 1. See above.
        "start",  # Position in the column at which each run starts.
        "allele",  # Index of the allele of each run.
        "extended",  # Of size (number of runs, number of alleles). See `extend`.
        "order",  # Row j is the order for site j * order_step.
        "order_step",
    ],
)


class PBWT:
    """
    An index of a reference panel, for finding groups of matching haplotypes.

    This follows Lunter (2019), https://doi.org/10.1093/bioinformatics/bty735,
    so it is built from the last site to the first. Let `order[i]` be the haplotypes
    sorted by their alleles from site i onwards, so that the haplotypes sharing any given
    alleles at sites i, ..., j are contiguous in it, for all j. `order[num_sites]` is the
    order in which the haplotypes are given. Column i of the PBWT is the alleles at site i
    of the haplotypes in `order[i + 1]`.

    Haplotypes that match from site i + 1 onwards tend to have the same allele at site i,
    so a column usually has few runs of the same allele. Only the runs are stored, and not
    the columns or the orders, except for the orders at every `order_step`-th site:
        * `find_run` and `extend` map positions in `order[i + 1]` to those in `order[i]`;
        * `get_haplotype` returns the haplotype at a position in `order[i]`; and
        * `PBWT.get_runs` returns the runs of a column.
    Alleles are identified by their position in `alleles`.

    Building the index takes time proportional to the size of the reference panel, but it
    only needs to be done once for any number of queries.

    :param numpy.ndarray reference_panel: Reference haplotypes, of size (m, n).
    :param int order_step: Number of sites between the orders that are stored. Fewer
        orders use less memory, but make it slower to look up haplotypes.
    """

    def __init__(self, reference_panel, *, order_step=256):
        if reference_panel.ndim != 2 or 0 in reference_panel.shape:
            raise ValueError("Reference panel array has incorrect dimensions.")
        if np.any(reference_panel == core.MISSING):
            raise ValueError("Reference panel cannot have any MISSING values.")
        if np.any(reference_panel == core.NONCOPY):
            err_msg = "Reference panel with NONCOPY values is not supported by PBWT."
            raise ValueError(err_msg)
        if order_step < 1:
            raise ValueError("Number of sites between stored orders must be positive.")

        self.num_sites, self.num_haps = reference_panel.shape
        self.alleles = np.unique(reference_panel)
        if np.all(np.isin(self.alleles, [0, 1])):
            # Make sure that alleles and their indices are the same thing.
            self.alleles = np.array([0, 1])
        self.runs = Runs(
            *build_pbwt(reference_panel, self.alleles, order_step), order_step
        )

    def get_runs(self, i):
        """Return the allele indices and the lengths of the runs of column i, in order."""
        runs = slice(self.runs.first_run[i + 1], self.runs.first_run[i])
        lengths = np.diff(self.runs.start[runs], append=self.num_haps)
        return self.runs.allele[runs], lengths

    def get_distinct_alleles(self):
        """
        Return an array of size (m, number of alleles) having the alleles found at each
        site. Rows with fewer alleles than columns have some of them repeated.
        """
        num_runs = -np.diff(self.runs.first_run)
        site = np.repeat(np.arange(self.num_sites)[::-1], num_runs[::-1])
        is_present = np.zeros((self.num_sites, len(self.alleles)), dtype=np.bool_)
        is_present[site, self.runs.allele] = True
        any_present = self.alleles[np.argmax(is_present, axis=1)]
        return np.where(is_present, self.alleles, any_present[:, np.newaxis])


@jit.numba_njit
def build_pbwt(H, alleles, order_step):
    """Compute the arrays described in `Runs`, using Algorithm 1."""
    m, n = H.shape
    num_alleles = len(alleles)
    first_run = np.zeros(m + 1, dtype=np.int64)
    # These are made larger when needed.
    max_size = n + 16 * m
    start = np.zeros(max_size, dtype=np.int32)
    allele = np.zeros(max_size, dtype=np.int32)
    extended = np.zeros((max_size, num_alleles), dtype=np.int32)
    stored_order = np.zeros(((m - 1) // order_step + 1, n), dtype=np.int32)

    order = np.arange(n).astype(np.int32)
    new_order = np.zeros(n, dtype=np.int32)
    size = 0
    for i in range(m - 1, -1, -1):
        if size + n > max_size:
            start = np.append(start, np.zeros(max_size, dtype=np.int32))
            allele = np.append(allele, np.zeros(max_size, dtype=np.int32))
            extended = np.concatenate((extended, np.zeros_like(extended)))
            max_size *= 2

        # Find the runs, and count each allele before each of them.
        first = size
        counts = np.zeros(num_alleles, dtype=np.int64)
        value = H[i, order[0]]
        for k in range(n):
            if k > 0 and H[i, order[k]] == value:
                continue
            value = H[i, order[k]]
            if k > 0:
                counts[allele[size - 1]] += k - start[size - 1]
            start[size] = k
            allele[size] = np.searchsorted(alleles, value)
            extended[size] = counts
            size += 1
        counts[allele[size - 1]] += n - start[size - 1]
        first_run[i] = size

        # Haplotypes are sorted by allele, and otherwise stay in the same order.
        num_smaller = np.cumsum(counts) - counts
        for r in range(first, size):
            extended[r] += num_smaller.astype(np.int32)
            s = start[r]
            e = start[r + 1] if r + 1 < size else n
            new_s = extended[r, allele[r]]
            new_order[new_s : new_s + e - s] = order[s:e]
        order, new_order = new_order, order
        if i % order_step == 0:
            stored_order[i // order_step] = order

    return (
        first_run,
        start[:size].copy(),
        allele[:size].copy(),
        extended[:size].copy(),
        stored_order,
    )


@jit.numba_njit
def find_run(runs, i, k):
    """Return the run of column i having position k, or the last one if k is the end."""
    low = runs.first_run[i + 1]
    high = runs.first_run[i]
    while high - low > 1:
        mid = (low + high) // 2
        if runs.start[mid] <= k:
            low = mid
        else:
            high = mid
    return low


@jit.numba_njit
def extend(runs, r, a, k):
    """
    Map a boundary k in `order[i + 1]` to the matching boundary in `order[i]`, for
    haplotypes with the a-th allele at site i, where r is `find_run(runs, i, k)`.
    This is LF(k, a, i) in Lunter (2019).

    If [s, e) are the haplotypes with given alleles from site i + 1, then
    [extend(s), extend(e)) are those which also have the a-th allele at site i.

    `runs.extended[r, a]` is the value for the start of the run. After that, the boundary
    moves only if the run has the a-th allele.
    """
    if runs.allele[r] == a:
        return runs.extended[r, a] + k - runs.start[r]
    return np.int64(runs.extended[r, a])


@jit.numba_njit
def get_haplotype(runs, i, k):
    """
    Return the haplotype at position k in `order[i]`, by following it to the nearest site
    before i for which the order is stored.
    """
    while i % runs.order_step != 0:
        i -= 1
        r = find_run(runs, i, k)
        k = extend(runs, r, runs.allele[r], k)
    return runs.order[i // runs.order_step, k]
