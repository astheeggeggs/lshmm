"""
Implementations of the Li & Stephens Viterbi algorithm using the PBWT, following
Lunter (2019), https://doi.org/10.1093/bioinformatics/bty735.

Instead of the best score of each reference haplotype (or pair), these keep a small set of
states. A state is a group of haplotypes (or a pair of groups) that are identical since the
last recombination, with their shared score. A group is an interval in the PBWT ordering.
The number of states does not depend directly on the number of reference haplotypes.

Paths are scored by adding up penalties, and the lowest score is the best:
    * rho for each recombination, in either one of the haplotypes; and
    * mu[i] for a mismatch at site i. In the diploid case, this is per unit of difference
      between the allele dosages of the reference and query.
The states that can be ignored are found by postponing recombinations at no cost, so rho
must be the same at all sites. mu can vary by site.

Sites are processed from last to first, so that paths are traced from first to last.

These differ from the pseudocode in Lunter (2019) in the following ways:
    * The lowest score so far is updated after adding a recombination (Algorithm 4,
      line 16) or double recombination (Algorithm 6, line 34). Otherwise, the score
      returned is too high if recombining is cheaper than the mismatches avoided.
    * e_x is set from e_(3-j) rather than s_(3-j) (Algorithm 6, line 20).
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
def viterbi_hap(ranks, order, query, mu, rho):
    """
    Find a path with the lowest score for a haploid query (Algorithms 4 and 5).

    :param numpy.ndarray ranks: See `pbwt.PBWT`.
    :param numpy.ndarray order: See `pbwt.PBWT`.
    :param numpy.ndarray query: Index of the query allele at each site in `PBWT.alleles`,
        or MISSING, or NOT_IN_PANEL.
    :param numpy.ndarray mu: Mismatch penalty at each site.
    :param float rho: Recombination penalty.
    :return: Path, score, and the highest number of states at any site.
    :rtype: tuple
    """
    m = ranks.shape[0]
    n = ranks.shape[2] - 1
    num_alleles = ranks.shape[1] + 1

    start = np.zeros(1, dtype=np.int64)
    end = np.full(1, n, dtype=np.int64)
    score = np.zeros(1, dtype=np.float64)
    last_recomb = np.full(1, -1, dtype=np.int64)
    max_num_states = 1

    # Each recombination has its site (it occurs between this and the next site),
    # the haplotype copied from the next site, and the recombination after it.
    recombs = [(0, 0, 0) for _ in range(0)]

    for i in range(m - 1, -1, -1):
        best = np.argmin(score)
        max_size = len(start) * num_alleles + 1
        new_start = np.zeros(max_size, dtype=np.int64)
        new_end = np.zeros(max_size, dtype=np.int64)
        new_score = np.zeros(max_size, dtype=np.float64)
        new_last_recomb = np.zeros(max_size, dtype=np.int64)
        size = 0
        is_best_extended = False

        for k in range(len(start)):
            for a in range(num_alleles):
                s = pbwt.extend(ranks, i, a, start[k])
                e = pbwt.extend(ranks, i, a, end[k])
                if s == e:
                    continue
                is_match = a == query[i] or query[i] == core.MISSING
                if is_match and score[k] == score[best]:
                    is_best_extended = True
                new_start[size] = s
                new_end[size] = e
                new_score[size] = score[k] if is_match else score[k] + mu[i]
                new_last_recomb[size] = last_recomb[k]
                size += 1

        # Recombine only if no state with the best score can be extended with a match.
        if not is_best_extended and query[i] >= 0:
            s = pbwt.extend(ranks, i, query[i], 0)
            e = pbwt.extend(ranks, i, query[i], n)
            if s < e:
                recombs.append((i, int(order[i + 1, start[best]]), last_recomb[best]))
                new_start[size] = s
                new_end[size] = e
                new_score[size] = score[best] + rho
                new_last_recomb[size] = len(recombs) - 1
                size += 1

        new_best_score = np.min(new_score[:size])
        idx = np.array(
            [
                k
                for k in range(size)
                if not is_excluded(new_score[k], new_best_score, rho)
            ]
        )
        idx = idx[get_unnested_states(new_start[idx], new_end[idx], new_score[idx])]
        start = new_start[idx]
        end = new_end[idx]
        score = new_score[idx]
        last_recomb = new_last_recomb[idx]
        max_num_states = max(max_num_states, len(idx))

    best = np.argmin(score)
    path = np.zeros(m, dtype=np.int64)
    path[:] = order[0, start[best]]
    k = last_recomb[best]
    while k >= 0:
        site, hap, k = recombs[k]
        path[site + 1 :] = hap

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
    kept = np.zeros(len(score), dtype=np.int64)
    num_kept = 0
    for k in np.argsort(score, kind="mergesort"):
        s1, e1 = start[group_1[k]], end[group_1[k]]
        s2, e2 = start[group_2[k]], end[group_2[k]]
        is_nested = False
        for l in kept[:num_kept]:
            t1, f1 = start[group_1[l]], end[group_1[l]]
            t2, f2 = start[group_2[l]], end[group_2[l]]
            if (t1 <= s1 and e1 <= f1 and t2 <= s2 and e2 <= f2) or (
                t1 <= s2 and e2 <= f1 and t2 <= s1 and e1 <= f2
            ):
                is_nested = True
                break
        if not is_nested:
            kept[num_kept] = k
            num_kept += 1
    return kept[:num_kept]


@jit.numba_njit
def viterbi_dip(ranks, order, query, mu, rho):
    """
    Find a pair of paths with the lowest score for a diploid query (Algorithms 6 and 7).

    The conditions referred to in the comments are those of Theorem 2.

    :param numpy.ndarray ranks: See `pbwt.PBWT`. The alleles must be 0 and 1.
    :param numpy.ndarray order: See `pbwt.PBWT`.
    :param numpy.ndarray query: Allele dosage at each site, or MISSING.
    :param numpy.ndarray mu: Mismatch penalty at each site.
    :param float rho: Recombination penalty.
    :return: Pair of paths, score, and the highest number of states at any site.
    :rtype: tuple
    """
    m = ranks.shape[0]
    n = ranks.shape[2] - 1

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
    # the haplotypes copied from the next site by the first and second path
    # (or -1 if that path does not recombine), and the recombination after it.
    recombs = [(0, 0, 0, 0) for _ in range(0)]

    for i in range(m - 1, -1, -1):
        num_states = len(score)
        num_groups = len(start)
        best_score = np.min(score)
        group_score, group_state = get_best_scores(group_1, group_2, score, num_groups)

        cost = np.zeros(3, dtype=np.float64)  # By reference allele dosage.
        if query[i] != core.MISSING:
            for dosage in range(3):
                if dosage != query[i]:
                    cost[dosage] = np.abs(dosage - query[i]) * mu[i]

        # Extensions of each group, and of all haplotypes, by each allele.
        ext_start = np.zeros((num_groups, 2), dtype=np.int64)
        ext_end = np.zeros((num_groups, 2), dtype=np.int64)
        all_start = np.zeros(2, dtype=np.int64)
        all_end = np.zeros(2, dtype=np.int64)
        for a in range(2):
            all_start[a] = pbwt.extend(ranks, i, a, 0)
            all_end[a] = pbwt.extend(ranks, i, a, n)
            for g in range(num_groups):
                ext_start[g, a] = pbwt.extend(ranks, i, a, start[g])
                ext_end[g, a] = pbwt.extend(ranks, i, a, end[g])

        # New states. Groups are identified by start * (n + 1) + end.
        max_size = 4 * num_states + 2 * num_groups + 1
        new_group_1 = np.zeros(max_size, dtype=np.int64)
        new_group_2 = np.zeros(max_size, dtype=np.int64)
        new_score = np.zeros(max_size, dtype=np.float64)
        parent = np.zeros(max_size, dtype=np.int64)
        recombines_1 = np.zeros(max_size, dtype=np.bool_)
        recombines_2 = np.zeros(max_size, dtype=np.bool_)
        size = 0

        # Extend both paths without recombining (condition a).
        for k in range(num_states):
            g1, g2 = group_1[k], group_2[k]
            for a1 in range(2):
                for a2 in range(2):
                    if g1 == g2 and a1 > a2:
                        continue
                    s1, e1 = ext_start[g1, a1], ext_end[g1, a1]
                    s2, e2 = ext_start[g2, a2], ext_end[g2, a2]
                    if s1 == e1 or s2 == e2:
                        continue
                    new_group_1[size] = s1 * (n + 1) + e1
                    new_group_2[size] = s2 * (n + 1) + e2
                    new_score[size] = score[k] + cost[a1 + a2]
                    parent[size] = k
                    size += 1

        # A recombination can be postponed at no cost if there is nothing to mismatch.
        if query[i] != core.MISSING and mu[i] > 0:
            # If one path is extended by allele a, then the only allele worth
            # recombining to in the other path is recomb_allele[a].
            if query[i] == 1:
                recomb_allele = np.array([1, 0])
            else:
                recomb_allele = np.array([query[i] // 2, query[i] // 2])

            # Find if each group extended by allele a is in a state with the best score for
            # that group in which the other path can be extended by recomb_allele[a].
            is_extended = np.zeros((num_groups, 2), dtype=np.bool_)
            for k in range(num_states):
                for g, h in ((group_1[k], group_2[k]), (group_2[k], group_1[k])):
                    if score[k] == group_score[g]:
                        for a in range(2):
                            b = recomb_allele[a]
                            if ext_start[h, b] < ext_end[h, b]:
                                is_extended[g, a] = True

            # Recombine in one path if not (conditions b and c).
            for g in range(num_groups):
                k = group_state[g]
                for a in range(2):
                    b = recomb_allele[a]
                    s, e = ext_start[g, a], ext_end[g, a]
                    if is_extended[g, a] or s == e or all_start[b] == all_end[b]:
                        continue
                    kept_group = s * (n + 1) + e
                    recomb_group = all_start[b] * (n + 1) + all_end[b]
                    is_first_kept = group_1[k] == g
                    new_group_1[size] = kept_group if is_first_kept else recomb_group
                    new_group_2[size] = recomb_group if is_first_kept else kept_group
                    new_score[size] = score[k] + rho + cost[a + b]
                    parent[size] = k
                    recombines_1[size] = not is_first_kept
                    recombines_2[size] = is_first_kept
                    size += 1

            # Recombine in both paths, if neither path of any state with the best score
            # can be extended by a homozygous query's allele (condition d).
            if query[i] != 1:
                b = query[i] // 2
                can_extend = False
                for g in range(num_groups):
                    if group_score[g] == best_score:
                        if ext_start[g, b] < ext_end[g, b]:
                            can_extend = True
                if not can_extend and all_start[b] < all_end[b]:
                    new_group_1[size] = all_start[b] * (n + 1) + all_end[b]
                    new_group_2[size] = new_group_1[size]
                    new_score[size] = best_score + 2 * rho
                    parent[size] = np.argmin(score)
                    recombines_1[size] = True
                    recombines_2[size] = True
                    size += 1

        # Exclude new states that are no better than recombining from another new state.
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
                is_excluded(new_score[k], new_group_score[new_group_1[k]], rho)
                or is_excluded(new_score[k], new_group_score[new_group_2[k]], rho)
                or is_excluded(new_score[k], new_best_score, 2 * rho)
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
            new_last_recomb[l] = last_recomb[p]
            if recombines_1[k] or recombines_2[k]:
                hap_1 = int(order[i + 1, start[group_1[p]]]) if recombines_1[k] else -1
                hap_2 = int(order[i + 1, start[group_2[p]]]) if recombines_2[k] else -1
                recombs.append((i, hap_1, hap_2, last_recomb[p]))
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
    path[0, :] = order[0, start[group_1[best]]]
    path[1, :] = order[0, start[group_2[best]]]
    k = last_recomb[best]
    while k >= 0:
        site, hap_1, hap_2, k = recombs[k]
        if hap_1 >= 0:
            path[0, site + 1 :] = hap_1
        if hap_2 >= 0:
            path[1, site + 1 :] = hap_2

    return path, score[best], max_num_states
