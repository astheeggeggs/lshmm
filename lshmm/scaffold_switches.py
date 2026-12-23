"""
The chance that the phase of a scaffold switches between two heterozygotes of an individual.

Phasing programs get some of the common variants of a cohort wrong. From such a switch on,
the two haplotypes of an individual are swapped. This matters when asking if two variants
further apart are on the same haplotype, because every switch between them changes the
answer. This is mostly due to gaps with few heterozygotes, where nearby haplotypes say little.

For each heterozygote, compare the scaffold to one that is swapped from it on. Under a Li &
Stephens HMM, with F_x and B_x the forwards and backwards variables of haplotype x, the
likelihoods of the data at all sites are
    (F_0 . B_0)(F_1 . B_1) as given, and (F_0 . B_1)(F_1 . B_0) if swapped.
Reads that cover heterozygotes on both sides add to the log of the ratio of the two.

Haplotypes only copy from those of others with the longest matches to either of the two around
the heterozygote, and the scaffold was itself chosen to have a high likelihood. The
ratio is therefore not used as it is, but turned into a probability by a curve with a few
parameters, fitted to data where the true phase is known from parents (see CURVE).
"""

import dataclasses

import numba
import numpy as np

from lshmm import core, jit
from lshmm.phase_carriers import _find_neighbours, _pack, _sort_haplotypes

# For log odds x from the haplotypes and y from reads, and u = x + weight * y, the expected
# number of switches is exp(level - slope * log(1 + exp(-scale * (u - centre)))).
# These are (level, slope, scale, centre, weight). They were fitted to 1,736 switches in the
# phase from SHAPEIT5 of 576 children in a cohort of 1,980 from the 1000 Genomes Project, at
# 10-12 Mb of chromosome 20.
CURVE = (0.248, 0.44, 1.115, 2.414, 1.081)
# The range of the log odds used, from the haplotypes and from reads.
RANGE_COPYING = (-25.0, 10.0)
RANGE_READS = (-12.0, 7.0)
# The number of blocks between points of the grid that are used at once, and on either side.
NUM_BLOCKS = 8
NUM_BLOCKS_SIDE = 4


@dataclasses.dataclass
class ScaffoldSwitchesResult:
    """
    The result of scaffold_switches.

    `individual`, `site`, and `probability` have an entry for each heterozygote in the
    scaffold, in order of individual and then site. The last is the probability that the
    phase switches between this heterozygote and the one before it, and is 0 at the first.
    """

    individual: np.ndarray
    site: np.ndarray
    probability: np.ndarray
    genetic_position: np.ndarray

    def switch_probability(self, individual, site_1, site_2):
        """
        Return the probability that the phase of the scaffold at one site is wrong relative to
        that at another, because of an odd number of switches between them. The sites can be
        any of those given, and the arguments can be arrays, for many pairs.

        If a site is between two heterozygotes, the switches between these are taken to be
        before it in proportion to its genetic position.
        """
        individual, site_1, site_2 = np.broadcast_arrays(individual, site_1, site_2)
        if len(self.site) == 0:
            return np.zeros(individual.shape)
        num = self._count(individual, np.maximum(site_1, site_2))
        num -= self._count(individual, np.minimum(site_1, site_2))
        return (1 - np.exp(-2 * np.maximum(num, 0))) / 2

    def _count(self, individual, site):
        """Return the expected number of switches before a site, up to a constant."""
        m = len(self.genetic_position)
        key = self.individual * m + self.site
        total = np.append(0, np.cumsum(self.probability))
        # The first heterozygote at or after the site.
        k = np.searchsorted(key, individual * m + site)
        num = total[k]
        j = np.minimum(k, len(key) - 1)
        is_between = (k < len(key)) & (k > 0)
        is_between &= (self.individual[j] == individual) & (
            self.individual[j - 1] == individual
        )
        start = self.genetic_position[self.site[j - 1]]
        length = self.genetic_position[self.site[j]] - start
        x = self.genetic_position[site] - start
        share = np.where(length > 0, x / np.where(length > 0, length, 1), 0.5)
        share = np.where(self.site[j] == site, 1, share)
        return num + np.where(is_between, share * self.probability[j], 0)


def _run_forwards_backwards(S, states, h, stay, mu, F, B):
    """
    Fill in the forwards variable before the emission at each site, and the backwards
    variable after it, for a haplotype with alleles h. Both are only known up to a factor.
    """
    m, n = len(h), len(states)
    f = np.full(n, 1.0 / n)
    for j in range(m):
        if j > 0:
            move = (1 - stay[j]) / n
            for k in range(n):
                f[k] = f[k] * stay[j] + move
        F[j] = f
        total = 0.0
        for k in range(n):
            f[k] *= 1 - mu if S[j, states[k]] == h[j] else mu
            total += f[k]
        f /= total
    b = np.ones(n)
    for j in range(m - 1, -1, -1):
        B[j] = b
        total = 0.0
        for k in range(n):
            b[k] *= 1 - mu if S[j, states[k]] == h[j] else mu
            total += b[k]
        total /= n
        for k in range(n):
            b[k] = b[k] / total * stay[j] + 1 - stay[j]


_run_forwards_backwards = jit.numba_njit(_run_forwards_backwards)


def _compare_switches(S, states, hets, stay, mu, H, log_odds):
    """
    Fill in the log odds of a switch just before each of the heterozygotes, over none, from
    copying the haplotypes given by states. H is of size (sites, 2).
    """
    m, n = len(S), len(states)
    F = np.zeros((2, m, n))
    B = np.zeros((2, m, n))
    for x in range(2):
        _run_forwards_backwards(S, states, H[:, x], stay, mu, F[x], B[x])
    for i in range(len(hets)):
        j = hets[i]
        total = np.zeros((2, 2))
        for x in range(2):
            for y in range(2):
                for k in range(n):
                    e = 1 - mu if S[j, states[k]] == H[j, y] else mu
                    total[x, y] += F[x, j, k] * B[y, j, k] * e
        log_odds[i] = np.log(total[0, 1] * total[1, 0] / (total[0, 0] * total[1, 1]))


_compare_switches = jit.numba_njit(_compare_switches)


def _compare_switches_reads(start, het, log_ratio, sign, prob_misleading, log_odds):
    """
    Add the log odds of a switch just before each heterozygote from the fragments, which
    are as in HetFragments but with the index of the heterozygote. sign is 1 at those with
    allele 1 on the first haplotype, or -1.
    """
    for i in range(len(start) - 1):
        total = 0.0
        scale = 1.0
        for k in range(start[i], start[i + 1]):
            total += sign[het[k]] * log_ratio[k] / 2
            scale *= np.cosh(log_ratio[k] / 2)

        before = 0.0
        given = (1 - prob_misleading) * np.cosh(total) / scale + prob_misleading
        for k in range(start[i] + 1, start[i + 1]):
            before += sign[het[k - 1]] * log_ratio[k - 1] / 2
            swapped = np.cosh(total - 2 * before) / scale
            swapped = (1 - prob_misleading) * swapped + prob_misleading
            for j in range(het[k - 1] + 1, het[k] + 1):
                log_odds[j] += np.log(swapped / given)


_compare_switches_reads = jit.numba_njit(_compare_switches_reads)


def _compare_all(
    S, packed, grid, order, rank, num_neighbours, stay, mu, hets, first_het, log_odds
):
    """
    Run _compare_switches for all individuals. The heterozygotes of individual i are in
    hets[first_het[i] : first_het[i + 1]].
    """
    words, first_site, _ = packed
    m = len(S)
    num_grid = len(grid)
    for i in numba.prange(len(first_het) - 1):
        own = hets[first_het[i] : first_het[i + 1]]
        if len(own) < 2:
            continue
        out = log_odds[first_het[i] : first_het[i + 1]]
        H = np.empty((m, 2), dtype=np.int8)
        near = np.empty((num_grid, 2, num_neighbours), dtype=np.int64)
        for x in range(2):
            H[:, x] = S[:, 2 * i + x]
            near[:, x] = _find_neighbours(
                words, first_site, grid, order, rank, 2 * i + x, num_neighbours
            )[:, :, 0]
        for first in range(0, num_grid, NUM_BLOCKS):
            last = first + NUM_BLOCKS
            a = max(0, first - NUM_BLOCKS_SIDE)
            b = min(num_grid, last + NUM_BLOCKS_SIDE)
            states = np.unique(near[a:b].copy().ravel())
            states = states[states >= 0]
            # The sites to run over, and those to fill in.
            start = 0 if a == 0 else grid[a]
            end = m if b == num_grid else grid[b]
            p, q = np.searchsorted(own, start), np.searchsorted(own, end)
            r = 0 if first == 0 else np.searchsorted(own, grid[first])
            s = len(own) if last >= num_grid else np.searchsorted(own, grid[last])
            if r == s or len(states) == 0:
                continue
            x = np.zeros(q - p)
            _compare_switches(
                S[start:end],
                states,
                own[p:q] - start,
                stay[start:end],
                mu,
                H[start:end],
                x,
            )
            out[r:s] = x[r - p : s - p]


_compare_all = jit.numba_njit(_compare_all, parallel=True)


def _get_switch_probability(copying, reads, curve):
    level, slope, scale, centre, weight = curve
    x = np.clip(copying, *RANGE_COPYING) + weight * np.clip(reads, *RANGE_READS)
    num = level - slope * np.logaddexp(0, -scale * (x - centre))
    return -np.expm1(-np.exp(np.minimum(num, 1)))


def scaffold_switches(
    scaffold,
    genetic_position,
    *,
    fragments=None,
    recombination_rate=100,
    prob_mutation=3e-4,
    num_neighbours=12,
    grid_spacing=0.05,
    prob_misleading=0.01,
    curve=CURVE,
):
    """
    Estimate where the phase of a scaffold could be wrong, for use with
    PhaseCarriersResult.trans_probability.

    The scaffold is not changed. The probabilities come from how well each individual's
    haplotypes match those of the others if they are swapped from a heterozygote on, and
    from reads, by a curve that was fitted to trios. It could be off for a scaffold from
    another program, or a cohort of another size, and can be fitted again.

    It runs in parallel, see numba.set_num_threads.

    :param numpy.ndarray scaffold: Phased haplotypes of size (m, 2n), as in phase_carriers.
    :param numpy.ndarray genetic_position: Position of each site on the genetic map, in
        centimorgans, in increasing order.
    :param list fragments: The sequencing reads of each individual, as in phase_carriers.
        Only what they say about heterozygotes in the scaffold is used.
    :param float recombination_rate: The rate at which a haplotype stops copying from
        another, per Morgan.
    :param float prob_mutation: Probability that a haplotype differs from the one that it
        copies at a site in the scaffold.
    :param int num_neighbours: The number of haplotypes with the longest matches to each of
        the two of an individual to copy from, around each point of a grid.
    :param float grid_spacing: Distance between the points of the grid, in centimorgans.
    :param float prob_misleading: Probability that a fragment says nothing about phase.
    :param tuple curve: The parameters that turn log odds into probabilities, see CURVE.
    :rtype: ScaffoldSwitchesResult
    """
    H = np.asarray(scaffold)
    if H.ndim != 2 or H.shape[0] == 0 or H.shape[1] < 4 or H.shape[1] % 2 == 1:
        raise ValueError(
            "Scaffold must be of size (m, 2n) with at least 2 individuals."
        )
    m, num_individuals = H.shape[0], H.shape[1] // 2
    is_integer = np.issubdtype(H.dtype, np.integer)
    if not is_integer or np.min(H) < core.MISSING or np.max(H) > 1:
        raise ValueError("Scaffold can only have alleles 0 and 1, and MISSING.")
    index = np.flatnonzero(np.min(H, axis=1) != core.MISSING)
    if np.sum(np.max(H, axis=1) != core.MISSING) != len(index):
        raise ValueError("Each site must be either phased or MISSING in everyone.")
    if len(index) == 0:
        raise ValueError("Scaffold must have at least one site.")
    genetic_position = np.asarray(genetic_position, dtype=float)
    if genetic_position.shape != (m,) or not np.all(np.isfinite(genetic_position)):
        raise ValueError("Genetic position must be an array of size m.")
    if np.any(np.diff(genetic_position) < 0):
        raise ValueError("Genetic position must be in increasing order.")
    for value, name in (
        (prob_mutation, "Mutation probability"),
        (prob_misleading, "Probability of a misleading fragment"),
    ):
        if not 0 < value < 1:
            raise ValueError(f"{name} must be between 0 and 1.")
    if num_neighbours < 1 or grid_spacing <= 0 or recombination_rate <= 0:
        raise ValueError(
            "Number of neighbours, grid spacing, and recombination rate must be positive."
        )
    if fragments is not None and len(fragments) != num_individuals:
        raise ValueError("There must be fragments, or None, for each individual.")

    S = np.ascontiguousarray(H[index]).astype(np.int8)
    position = genetic_position[index]
    grid = np.arange(position[0] + grid_spacing / 2, position[-1], grid_spacing)
    grid = np.unique(np.searchsorted(position, grid))
    grid = grid[grid > 0]
    if len(grid) == 0:
        grid = np.array([(len(position) + 1) // 2])
    stay = np.exp(-np.diff(position, prepend=position[0]) / 100 * recombination_rate)
    individual, het = np.nonzero((S[:, ::2] != S[:, 1::2]).T)
    first_het = np.searchsorted(individual, np.arange(num_individuals + 1))
    copying = np.zeros(len(het))
    order, rank = _sort_haplotypes(S, grid)
    _compare_all(
        S,
        _pack(S, grid),
        grid,
        order,
        rank,
        num_neighbours,
        stay,
        prob_mutation,
        het,
        first_het,
        copying,
    )

    reads = np.zeros(len(het))
    for i, x in enumerate(fragments or []):
        if x is None or len(x.site) == 0:
            continue
        if np.min(x.site) < 0 or np.max(x.site) >= m:
            raise ValueError("The sites of the fragments must be rows of the scaffold.")
        own = slice(first_het[i], first_het[i + 1])
        sites = index[het[own]]
        keep = np.isin(x.site, sites)
        start = np.append(0, np.cumsum(keep))[x.start]
        _compare_switches_reads(
            start,
            np.searchsorted(sites, x.site[keep]),
            x.log_ratio[keep].astype(float),
            2 * S[het[own], 2 * i].astype(float) - 1,
            prob_misleading,
            reads[own],
        )
    probability = _get_switch_probability(copying, reads, curve)
    probability[first_het[:-1][np.diff(first_het) > 0]] = 0
    return ScaffoldSwitchesResult(
        individual=individual,
        site=index[het],
        probability=probability,
        genetic_position=genetic_position,
    )
