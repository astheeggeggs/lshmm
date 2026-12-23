"""
Implementations of the Li & Stephens Viterbi algorithm using the PBWT, based on
Lunter (2019), https://doi.org/10.1093/bioinformatics/bty735, and generalised to allow
the recombination probability to vary by site.

Instead of the best score of each reference haplotype (or pair), these keep a small set of
states. A state is a group of haplotypes (or a pair of groups) that are identical since the
last recombination, with their shared score. A group is an interval in the PBWT ordering.
The number of states does not depend directly on the number of reference haplotypes.

Paths are scored by adding up penalties, and the lowest score is the best:
    * rho[i] for each recombination between sites i - 1 and i, in either one of the
      haplotypes (rho[0] is ignored); and
    * mu[i] for a mismatch at site i. In the diploid case, this is per unit of difference
      between the allele dosages of the reference and query.

Sites are processed from last to first, so that paths are traced from first to last.

Why this is exact when rho varies
---------------------------------
Let V(h) be the best score of sites i, ..., m - 1, starting with haplotype h at site i.
The states at site i represent V: V(h) is the lowest score of the states having h.
Let B be the lowest value of V. Going to site i - 1, the best score for h is
    min(V(h), B + rho[i]) + (penalty for a mismatch of h at site i - 1).
So, it is exact to (1) add a state having all haplotypes with a score of B + rho[i], and
then (2) split each state by allele at site i - 1, adding the penalty for a mismatch.
For the same reason, once the states at site i are complete, those with a score of at least
B + rho[i] can be excluded, because the state added in (1) is at least as good.

In the diploid case, let V(g, h) be the best score for a pair, and let B(h) be the lowest
value of V for any pair with h. Then, the best score at the next site is
    min(V(g, h), B(g) + rho[i], B(h) + rho[i], B + 2 * rho[i]) + (mismatch penalty).
So, the states to add are each group paired with all haplotypes, for a recombination in one
path, and all haplotypes paired with themselves, for a recombination in both. Again, states
with a score of at least any of the last three terms can be excluded beforehand.

The penalty in the rule for excluding states is that of the boundary crossed next, not
that of the one crossed last. If rho is constant, then a state added by recombining is
excluded immediately if a best state could be extended without a mismatch. This is the rule
in Theorems 1 and 2 of Lunter (2019), which are proved by postponing recombinations, and
so need a constant rho. If rho[i - 1] > rho[i], then the added states can be worth keeping.

Other differences from the pseudocode in Lunter (2019)
------------------------------------------------------
    * The lowest score so far is not updated after a recombination in Algorithm 4, line 16,
      or a double recombination in Algorithm 6, line 34. The score returned is then too high
      if recombining is cheaper than the mismatches avoided. That is corrected here.
    * e_x is set from s_(3-j), rather than e_(3-j), in Algorithm 6, line 20.
    * Each state points to its last recombination. Algorithms 5 and 7 look for the
      recombinations by testing if scores are equal, which is unsafe in floating point.
    * Redundant states are removed at every site.
"""

import numpy as np

from . import core, jit, pbwt

NOT_IN_PANEL = -3


@jit.numba_njit
def is_excluded(score, best, penalty):
    """Test if a state is no better than recombining from the state with the best score."""
    return score > best and score >= best + penalty


@jit.numba_njit
def get_unnested_states(start, end, score):
    """
    Return the indices of the states left after removing those contained in another state
    having the same or a lower score. The intervals must be either nested or disjoint.
    """
    # Sort by start, then the longest first, then the lowest score first.
    idx = np.argsort(score, kind="mergesort")
    idx = idx[np.argsort(-end[idx], kind="mergesort")]
    idx = idx[np.argsort(start[idx], kind="mergesort")]
    kept = np.zeros(len(idx), dtype=np.int64)
    num_kept = 0
    # Kept intervals containing the current one, from the outermost to the innermost.
    # Each has a lower score than the ones that contain it.
    stack = np.zeros(len(idx), dtype=np.int64)
    depth = 0
    for k in idx:
        while depth > 0 and end[stack[depth - 1]] <= start[k]:
            depth -= 1
        if depth > 0 and score[stack[depth - 1]] <= score[k]:
            continue
        stack[depth] = k
        depth += 1
        kept[num_kept] = k
        num_kept += 1
    return kept[:num_kept]


@jit.numba_njit
def viterbi_hap(runs, query, mu, rho):
    """
    Find a path with the lowest score for a haploid query.

    :param pbwt.Runs runs: Index of the reference panel.
    :param numpy.ndarray query: Index of the query allele at each site in `PBWT.alleles`,
        or MISSING, or NOT_IN_PANEL.
    :param numpy.ndarray mu: Mismatch penalty at each site.
    :param numpy.ndarray rho: Recombination penalty between each site and the one before.
    :return: Path, score, and the highest number of states at any site.
    :rtype: tuple
    """
    m = len(runs.first_run) - 1
    n = runs.order.shape[1]
    num_alleles = runs.extended.shape[1]

    start = np.zeros(1, dtype=np.int64)
    end = np.full(1, n, dtype=np.int64)
    score = np.zeros(1, dtype=np.float64)
    last_recomb = np.full(1, -1, dtype=np.int64)
    max_num_states = 1

    # Each recombination has its site (it occurs between this and the next site),
    # the position in the PBWT ordering of the haplotype copied from the next site, and
    # the recombination after it. Haplotypes are looked up only if they are in the path.
    recombs = [(0, 0, 0) for _ in range(0)]

    for i in range(m - 1, -1, -1):
        num_states = len(start)
        best = np.argmin(score)
        if i < m - 1:
            # Recombine from the best state to all haplotypes.
            start = np.append(start, 0)
            end = np.append(end, n)
            score = np.append(score, score[best] + rho[i + 1])

        # Extend each state by each allele.
        max_size = len(start) * num_alleles
        new_start = np.zeros(max_size, dtype=np.int64)
        new_end = np.zeros(max_size, dtype=np.int64)
        new_score = np.zeros(max_size, dtype=np.float64)
        parent = np.zeros(max_size, dtype=np.int64)
        size = 0
        for k in range(len(start)):
            start_run = pbwt.find_run(runs, i, start[k])
            end_run = pbwt.find_run(runs, i, end[k])
            for a in range(num_alleles):
                s = pbwt.extend(runs, start_run, a, start[k])
                e = pbwt.extend(runs, end_run, a, end[k])
                if s == e:
                    continue
                is_match = a == query[i] or query[i] == core.MISSING
                new_start[size] = s
                new_end[size] = e
                new_score[size] = score[k] if is_match else score[k] + mu[i]
                parent[size] = k
                size += 1

        # Exclude states no better than recombining at the next boundary.
        # At the first site, only the best states are needed.
        penalty = rho[i] if i > 0 else 0.0
        new_best_score = np.min(new_score[:size])
        idx = np.array(
            [
                k
                for k in range(size)
                if not is_excluded(new_score[k], new_best_score, penalty)
            ]
        )
        idx = idx[get_unnested_states(new_start[idx], new_end[idx], new_score[idx])]

        # Record the recombination if it is in any of the remaining states.
        new_last_recomb = np.zeros(len(idx), dtype=np.int64)
        recomb = -1
        for l, k in enumerate(idx):
            if parent[k] < num_states:
                new_last_recomb[l] = last_recomb[parent[k]]
                continue
            if recomb == -1:
                recombs.append((i, start[best], last_recomb[best]))
                recomb = len(recombs) - 1
            new_last_recomb[l] = recomb

        start = new_start[idx]
        end = new_end[idx]
        score = new_score[idx]
        last_recomb = new_last_recomb
        max_num_states = max(max_num_states, len(idx))

    best = np.argmin(score)
    path = np.zeros(m, dtype=np.int64)
    path[:] = pbwt.get_haplotype(runs, 0, start[best])
    k = last_recomb[best]
    while k >= 0:
        site, pos, k = recombs[k]
        path[site + 1 :] = pbwt.get_haplotype(runs, site + 1, pos)

    return path, score[best], max_num_states


@jit.numba_njit
def get_best_scores(group_1, group_2, score, num_groups):
    """Return the lowest score of any state containing each group, and that state."""
    best_score = np.full(num_groups, np.inf)
    best_state = np.full(num_groups, -1, dtype=np.int64)
    for k in range(len(score)):
        for g in (group_1[k], group_2[k]):
            if best_state[g] == -1 or score[k] < best_score[g]:
                best_score[g] = score[k]
                best_state[g] = k
    return best_score, best_state


@jit.numba_njit
def get_unnested_pair_states(start, end, group_1, group_2, score):
    """
    Return the indices of the states left after removing those contained in another state
    having the same or a lower score, where the pairs of groups are unordered.
    """
    num_groups = len(start)
    # The groups containing each group.
    containers = [
        np.flatnonzero((start <= start[g]) & (end[g] <= end)) for g in range(num_groups)
    ]
    kept = np.zeros(len(score), dtype=np.int64)
    num_kept = 0
    is_pair_kept = np.zeros((num_groups, num_groups), dtype=np.bool_)
    for k in np.argsort(score, kind="mergesort"):
        is_nested = False
        for g in containers[group_1[k]]:
            for h in containers[group_2[k]]:
                is_nested |= is_pair_kept[g, h]
            if is_nested:
                break
        if not is_nested:
            is_pair_kept[group_1[k], group_2[k]] = True
            is_pair_kept[group_2[k], group_1[k]] = True
            kept[num_kept] = k
            num_kept += 1
    return kept[:num_kept]


@jit.numba_njit
def viterbi_dip(runs, query, mu, rho):
    """
    Find a pair of paths with the lowest score for a diploid query.

    :param pbwt.Runs runs: Index of the reference panel. The alleles must be 0 and 1.
    :param numpy.ndarray query: Allele dosage at each site, or MISSING.
    :param numpy.ndarray mu: Mismatch penalty at each site.
    :param numpy.ndarray rho: Recombination penalty between each site and the one before.
    :return: Pair of paths, score, and the highest number of states at any site.
    :rtype: tuple
    """
    m = len(runs.first_run) - 1
    n = runs.order.shape[1]

    # Distinct groups of haplotypes.
    start = np.zeros(1, dtype=np.int64)
    end = np.full(1, n, dtype=np.int64)
    # States, which refer to groups by index.
    group_1 = np.zeros(1, dtype=np.int64)
    group_2 = np.zeros(1, dtype=np.int64)
    score = np.zeros(1, dtype=np.float64)
    last_recomb = np.full(1, -1, dtype=np.int64)
    max_num_states = 1

    # Each recombination has its site (it occurs between this and the next site),
    # the positions in the PBWT ordering of the haplotypes copied from the next site by
    # the first and second path (or -1 if that path does not recombine), and the
    # recombination after it. Haplotypes are looked up only if they are in the paths.
    recombs = [(0, 0, 0, 0) for _ in range(0)]

    for i in range(m - 1, -1, -1):
        num_states = len(score)
        num_groups = len(start)

        # The state that each state comes from. If a path recombines, then it is in the
        # group of all haplotypes, which is put after the other groups.
        source = np.arange(num_states)
        if i < m - 1:
            best = np.argmin(score)
            group_score, group_state = get_best_scores(
                group_1, group_2, score, num_groups
            )
            # Recombine in one path, from the best state for the group kept by the other.
            is_first_kept = group_1[group_state] == np.arange(num_groups)
            recomb_1 = np.where(is_first_kept, np.arange(num_groups), num_groups)
            recomb_2 = np.where(is_first_kept, num_groups, np.arange(num_groups))
            # Recombine in both paths, from the best state.
            both = np.full(1, num_groups, dtype=np.int64)
            group_1 = np.concatenate((group_1, recomb_1, both))
            group_2 = np.concatenate((group_2, recomb_2, both))
            source = np.append(np.append(source, group_state), best)
            score = np.concatenate(
                (
                    score,
                    group_score + rho[i + 1],
                    np.full(1, score[best] + 2 * rho[i + 1]),
                )
            )
            start = np.append(start, 0)
            end = np.append(end, n)

        # Extensions of each group by each allele. Groups are identified by
        # start * (n + 1) + end, or -1 if there are no haplotypes.
        ext = np.full((len(start), 2), -1, dtype=np.int64)
        for g in range(len(start)):
            start_run = pbwt.find_run(runs, i, start[g])
            end_run = pbwt.find_run(runs, i, end[g])
            for a in range(2):
                s = pbwt.extend(runs, start_run, a, start[g])
                e = pbwt.extend(runs, end_run, a, end[g])
                if s < e:
                    ext[g, a] = s * (n + 1) + e

        cost = np.zeros(3, dtype=np.float64)  # By reference allele dosage.
        if query[i] != core.MISSING:
            for dosage in range(3):
                if dosage != query[i]:
                    cost[dosage] = np.abs(dosage - query[i]) * mu[i]

        # Extend each state by each pair of alleles.
        max_size = 4 * len(score)
        new_group_1 = np.zeros(max_size, dtype=np.int64)
        new_group_2 = np.zeros(max_size, dtype=np.int64)
        new_score = np.zeros(max_size, dtype=np.float64)
        parent = np.zeros(max_size, dtype=np.int64)
        size = 0
        for k in range(len(score)):
            for a1 in range(2):
                for a2 in range(2):
                    if group_1[k] == group_2[k] and a1 > a2:
                        continue
                    g1, g2 = ext[group_1[k], a1], ext[group_2[k], a2]
                    if g1 == -1 or g2 == -1:
                        continue
                    new_group_1[size] = g1
                    new_group_2[size] = g2
                    new_score[size] = score[k] + cost[a1 + a2]
                    parent[size] = k
                    size += 1

        # Exclude states no better than recombining at the next boundary.
        # At the first site, only the best states are needed.
        penalty = rho[i] if i > 0 else 0.0
        groups = np.unique(np.append(new_group_1[:size], new_group_2[:size]))
        new_group_1 = np.searchsorted(groups, new_group_1[:size])
        new_group_2 = np.searchsorted(groups, new_group_2[:size])
        new_score = new_score[:size]
        new_best_score = np.min(new_score)
        new_group_score, _ = get_best_scores(
            new_group_1, new_group_2, new_score, len(groups)
        )
        is_kept = np.zeros(size, dtype=np.bool_)
        for k in range(size):
            is_kept[k] = not (
                is_excluded(new_score[k], new_group_score[new_group_1[k]], penalty)
                or is_excluded(new_score[k], new_group_score[new_group_2[k]], penalty)
                or is_excluded(new_score[k], new_best_score, 2 * penalty)
            )
        idx = np.flatnonzero(is_kept)
        idx = idx[
            get_unnested_pair_states(
                groups // (n + 1),
                groups % (n + 1),
                new_group_1[idx],
                new_group_2[idx],
                new_score[idx],
            )
        ]

        # Record the recombinations in the remaining states.
        new_last_recomb = np.zeros(len(idx), dtype=np.int64)
        for l, k in enumerate(idx):
            p = parent[k]
            q = source[p]
            new_last_recomb[l] = last_recomb[q]
            if p >= num_states:
                pos_1, pos_2 = -1, -1
                if group_1[p] == num_groups:
                    pos_1 = start[group_1[q]]
                if group_2[p] == num_groups:
                    pos_2 = start[group_2[q]]
                recombs.append((i, pos_1, pos_2, last_recomb[q]))
                new_last_recomb[l] = len(recombs) - 1

        # Drop the groups that are no longer in any state.
        used = np.unique(np.append(new_group_1[idx], new_group_2[idx]))
        group_1 = np.searchsorted(used, new_group_1[idx])
        group_2 = np.searchsorted(used, new_group_2[idx])
        start = groups[used] // (n + 1)
        end = groups[used] % (n + 1)
        score = new_score[idx]
        last_recomb = new_last_recomb
        max_num_states = max(max_num_states, len(idx))

    best = np.argmin(score)
    path = np.zeros((2, m), dtype=np.int64)
    path[0, :] = pbwt.get_haplotype(runs, 0, start[group_1[best]])
    path[1, :] = pbwt.get_haplotype(runs, 0, start[group_2[best]])
    k = last_recomb[best]
    while k >= 0:
        site, pos_1, pos_2, k = recombs[k]
        if pos_1 >= 0:
            path[0, site + 1 :] = pbwt.get_haplotype(runs, site + 1, pos_1)
        if pos_2 >= 0:
            path[1, site + 1 :] = pbwt.get_haplotype(runs, site + 1, pos_2)

    return path, score[best], max_num_states
