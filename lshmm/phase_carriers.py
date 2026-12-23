"""
Phasing of the rare variants of a cohort onto a phased scaffold of its common variants.

Individuals who share a rare allele mostly inherited it from a recent common ancestor, so
the haplotypes with the allele tend to copy from each other. At each rare variant, all
the carriers are phased together, from the probabilities that their haplotypes copy
from each other. This takes three steps.

1. Copying. Each haplotype copies from those of the other individuals along the scaffold,
   under a Li & Stephens HMM whose state is the haplotype copied and the time T to the
   common ancestor with it, in classes. Copying stops at rate 2T per unit of genetic
   distance, so long matches mean recent ancestors. The distribution of T is estimated
   from the data by expectation maximisation. For speed, each haplotype only copies from
   those with the longest matches to it, and from the other carriers of its rare variants,
   and only in the blocks of the scaffold where they match. The longest matches are found
   by comparing it to those next to it in the order of a PBWT, from both sides.

   Always including the other carriers follows SHAPEIT5 (Hofmeister et al. 2023,
   https://doi.org/10.1038/s41588-023-01415-w), which phases each carrier separately. This
   is an independent implementation.

2. Phasing. An assignment has the allele on one haplotype h of each heterozygous carrier,
   and not on their other haplotype o. Its weight is the product over the carriers of
       2 * prob_error * a(h) + c(h) * (1 - c(o)),
   where c is the probability of copying a haplotype that has the allele under the
   assignment, and a(h) is the expected T of h as a fraction of the sum of those of h and o.
   The probability of each phase is found by summing over all assignments. With many
   carriers, this is done in groups of those most likely to copy from each other. The
   first term is for a carrier that does not share the allele with the others, such as
   one with an error in the genotype. It has the allele on a haplotype with probability
   proportional to the length of its branch, because that is where a mutation could be.
   This is also what phases a variant with only one carrier.

3. Rounds. Variants with more carriers are phased first, and then added to the scaffold.

Sequencing reads can also be used, see read_links. For each carrier, they give the odds of
the two phases, which multiply the weight of an assignment. This way, the reads of one
carrier inform the phase of the others. In turn, the result of step 2 informs what the reads
say about other variants of the same individual. The two are repeated in turn, each time
without what came from the other (loopy belief propagation).
"""

import dataclasses

import numba
import numpy as np

from lshmm import core, jit
from lshmm.read_links import ReadLinks

# The classes of T, from 5 to about 4,900 generations.
TIMES = 5 * 1.5 ** np.arange(18)
# How far to look for long matches on either side in the order of the PBWT.
SEARCH_DEPTH = 8
# A haplotype copies from at most this many of those of the other carriers of a variant.
MAX_LINKED = 40
# With up to this many heterozygous carriers, all assignments are added up. Otherwise, only
# those of groups of this size are, one for each carrier.
MAX_EXACT = 12
GROUP_SIZE = 8
NUM_ITERATIONS_GROUPS = 5
# The largest and smallest distance that a transition can be over, in Morgans.
STEP = 2e-5
MIN_STEP = 1e-8
# Probabilities are normalised when they get smaller than this.
SMALL = 1e-50
# The distribution of T is estimated from this many haplotypes, chosen at random.
NUM_HAPLOTYPES_EM = 200
NUM_ITERATIONS_EM = 3
# The number of times that the reads and the carriers inform each other in each round.
NUM_ITERATIONS_READS = 3
# The log odds from reads are at most this.
MAX_LOG_ODDS = 20.0

WORD_SIZE = 64
# Multiplying a power of two by this number puts its exponent, permuted, in the top 6 bits.
DE_BRUIJN = np.uint64(0x03F79D71B4CB0A89)
EXPONENT = np.zeros(WORD_SIZE, dtype=np.int32)
for _i in range(WORD_SIZE):
    EXPONENT[((int(DE_BRUIJN) << _i) % 2**64) >> 58] = _i


@dataclasses.dataclass
class PhaseCarriersResult:
    """
    The result of phase_carriers for n individuals at m sites.

    * `haplotypes` is of size (m, 2n), and holds the most probable phase of all sites. Those
      in the scaffold are as given. Missing genotypes are MISSING in both haplotypes.
    * `rare_allele` is of size m, and holds the allele with fewer copies at each site.
    * `site`, `individual`, and `probability` have an entry for each heterozygote that was
      phased, in order of site and then individual. The last is the probability that the
      rare allele is on the first haplotype of the individual.
    * `pair` is of size (3, number of pairs), and has the individual and the two sites, in
      order, of each pair of these that reads connect. `pair_probability` is the
      probability that their rare alleles are on the same haplotype.
    """

    haplotypes: np.ndarray
    rare_allele: np.ndarray
    site: np.ndarray
    individual: np.ndarray
    probability: np.ndarray
    pair: np.ndarray
    pair_probability: np.ndarray

    def first_haplotype_probability(self, individual, site):
        """
        Return the probability that the rare allele is on the first haplotype. This is 0 or 1
        at the sites in the scaffold, whose phase is taken as known.
        """
        individual, site = np.broadcast_arrays(individual, site)
        first = self.haplotypes[site, 2 * individual]
        second = self.haplotypes[site, 2 * individual + 1]
        if np.any((first == second) | (first == core.MISSING)):
            raise ValueError("The individual must be heterozygous at the site.")
        p = (first == self.rare_allele[site]).astype(float)
        if len(self.site) > 0:
            num_individuals = self.haplotypes.shape[1] // 2
            keys = self.site * num_individuals + self.individual
            key = site * num_individuals + individual
            k = np.minimum(np.searchsorted(keys, key), len(keys) - 1)
            p = np.where(keys[k] == key, self.probability[k], p)
        return p

    def trans_probability(self, individual, site_1, site_2, switches=None):
        """
        Return the probability that an individual has the rare alleles at two heterozygous
        sites on different haplotypes. The arguments can be arrays, for many pairs.

        This takes the phases at the two sites to be independent given the scaffold, unless
        reads connect them. The scaffold is taken as known, which makes the probabilities
        too certain for sites that are far apart. To allow for errors in it, give the result
        of scaffold_switches.
        """
        p = self.first_haplotype_probability(individual, site_1)
        q = self.first_haplotype_probability(individual, site_2)
        result = p * (1 - q) + q * (1 - p)
        if switches is not None:
            s = switches.switch_probability(individual, site_1, site_2)
            result = result * (1 - s) + (1 - result) * s
        if len(self.pair_probability) > 0:
            m, num_individuals = len(self.haplotypes), self.haplotypes.shape[1] // 2
            shape = (num_individuals, m, m)
            keys = np.ravel_multi_index(self.pair, shape)
            site_1, site_2 = np.minimum(site_1, site_2), np.maximum(site_1, site_2)
            key = np.ravel_multi_index(
                np.broadcast_arrays(individual, site_1, site_2), shape
            )
            k = np.minimum(np.searchsorted(keys, key), len(keys) - 1)
            result = np.where(keys[k] == key, 1 - self.pair_probability[k], result)
        return result


def _get_exponent(x):
    return EXPONENT[(x * DE_BRUIJN) >> np.uint64(58)]


_get_exponent = jit.numba_njit(_get_exponent)


def _find_lowest(x):
    """Return the position of the lowest bit set in x, which can't be 0."""
    return _get_exponent(x & (~x + np.uint64(1)))


_find_lowest = jit.numba_njit(_find_lowest)


def _find_highest(x):
    """Return the position of the highest bit set in x, which can't be 0."""
    for s in (1, 2, 4, 8, 16, 32):
        x = x | (x >> np.uint64(s))
    return _get_exponent(x ^ (x >> np.uint64(1)))


_find_highest = jit.numba_njit(_find_highest)


def _pack(S, grid):
    """
    Pack the alleles into words of 64 sites, starting a new word at every site in the grid.
    This splits the sites into blocks. Block i ends at the i-th site in the grid, and the last
    one at the end.

    Return the words, of size (haplotypes, words), the first site of each word and the
    number of sites, and the first word of each block and the number of words.
    """
    m, n = S.shape
    ends = np.append(grid, m)
    first_word = np.zeros(len(ends) + 1, dtype=np.int64)
    first_site = []
    start = 0
    for i, end in enumerate(ends):
        while start < end:
            first_site.append(start)
            start = min(start + WORD_SIZE, end)
        first_word[i + 1] = len(first_site)
    first_site.append(m)
    num_words = len(first_site) - 1
    words = np.zeros((n, num_words), dtype=np.uint64)
    for w in range(num_words):
        for j in range(first_site[w], first_site[w + 1]):
            bit = np.uint64(j - first_site[w])
            for k in range(n):
                words[k, w] |= np.uint64(S[j, k]) << bit
    return words, np.array(first_site), first_word


_pack = jit.numba_njit(_pack)


def _sort_haplotypes(S, grid):
    """
    Return the haplotypes in the order of a PBWT at each site in the grid, and the rank of
    each in that order, both of size (2, grid sites, haplotypes). The first is sorted by the
    alleles before the site, and the second by those from the site on. The closest site
    counts the most, so haplotypes with long matches are next to each other.
    """
    m, n = S.shape
    order = np.zeros((2, len(grid), n), dtype=np.int32)
    rank = np.zeros((2, len(grid), n), dtype=np.int32)
    for d in numba.prange(2):
        a = np.arange(n).astype(np.int32)
        b = np.zeros(n, dtype=np.int32)
        for i in range(len(grid)):
            if d == 0:
                q = i
                sites = np.arange(grid[i - 1] if i > 0 else 0, grid[i])
            else:
                q = len(grid) - 1 - i
                sites = np.arange(grid[q + 1] if i > 0 else m, grid[q], -1) - 1
            for j in sites:
                num = np.zeros(2, dtype=np.int64)
                num[1] = n - np.sum(S[j])
                for k in a:
                    b[num[S[j, k]]] = k
                    num[S[j, k]] += 1
                a, b = b, a
            order[d, q] = a
            for r in range(n):
                rank[d, q, a[r]] = r
    return order, rank


_sort_haplotypes = jit.numba_njit(_sort_haplotypes, parallel=True)


def _find_word(first_site, site):
    """Return the word that has a site, and which bit it is."""
    w = np.searchsorted(first_site, site, side="right") - 1
    return w, np.uint64(site - first_site[w])


_find_word = jit.numba_njit(_find_word)


def _find_match(words, first_site, h, k, w, bit):
    """
    Return where the match between haplotypes h and k around a site ends on each side, with one
    mismatch allowed on each: the second site to differ before the site given, or -1, and
    the second from that site on, or the number of sites. The site is given by its word
    and its bit in it, as in _find_word.
    """
    num_words = words.shape[1]
    x = y = np.uint64(0)
    if w < num_words:
        z = words[h, w] ^ words[k, w]
        y = (z >> bit) << bit
        x = z ^ y
    left, right = -1, first_site[num_words]
    num = 0
    v = w
    while True:
        if x == 0:
            v -= 1
            if v < 0:
                break
            x = words[h, v] ^ words[k, v]
        else:
            j = _find_highest(x)
            num += 1
            if num == 2:
                left = first_site[v] + j
                break
            x ^= np.uint64(1) << np.uint64(j)
    num = 0
    while True:
        if y == 0:
            w += 1
            if w >= num_words:
                break
            y = words[h, w] ^ words[k, w]
        else:
            j = _find_lowest(y)
            num += 1
            if num == 2:
                right = first_site[w] + j
                break
            y ^= np.uint64(1) << np.uint64(j)
    return left, right


_find_match = jit.numba_njit(_find_match)


def _keep_longest(matches, num, k, left, right):
    """
    Add a match to the rows of matches if it is one of the longest. These have the
    haplotype, and where the match ends on each side, with the longest first. num is the
    number of rows used so far, and the new number is returned.
    """
    length = right - left
    if num == len(matches):
        if length <= matches[num - 1, 2] - matches[num - 1, 1]:
            return num
        j = num - 1
    else:
        j = num
        num += 1
    while j > 0 and matches[j - 1, 2] - matches[j - 1, 1] < length:
        matches[j] = matches[j - 1]
        j -= 1
    matches[j, 0] = k
    matches[j, 1] = left
    matches[j, 2] = right
    return num


_keep_longest = jit.numba_njit(_keep_longest)


def _find_neighbours(words, first_site, grid, order, rank, h, num_neighbours):
    """
    Return the haplotypes with the longest matches to h around each site in the grid, of those
    from other individuals, as in _find_match. The result is of size (grid sites,
    num_neighbours, 3), as in _keep_longest, with a haplotype of -1 in the rows not used.

    The candidates are the closest in the order of the PBWT at this site in the grid and those
    next to it, and those chosen at the one before.
    """
    n = len(words)
    result = np.full((len(grid), num_neighbours, 3), -1, dtype=np.int64)
    last_seen = np.full(n, -1, dtype=np.int32)
    for i in range(len(grid)):
        w, bit = _find_word(first_site, grid[i])
        num = 0
        for q in range(max(0, i - 1), min(len(grid), i + 2)):
            for d in range(2):
                r = rank[d, q, h]
                for s in range(max(0, r - SEARCH_DEPTH), min(n, r + SEARCH_DEPTH + 1)):
                    k = order[d, q, s]
                    if k // 2 != h // 2 and last_seen[k] != i:
                        last_seen[k] = i
                        left, right = _find_match(words, first_site, h, k, w, bit)
                        num = _keep_longest(result[i], num, k, left, right)
        if i > 0:
            for k in result[i - 1, :, 0]:
                if k >= 0 and last_seen[k] != i:
                    last_seen[k] = i
                    left, right = _find_match(words, first_site, h, k, w, bit)
                    num = _keep_longest(result[i], num, k, left, right)
    return result


_find_neighbours = jit.numba_njit(_find_neighbours)


def _link_carriers(rank, block, first_carrier, individual, offset, width, linked):
    """
    Choose which haplotypes of the other carriers each haplotype of a carrier can copy from.

    Haplotype x of carrier c of a site has width[c] places in linked, which start from
    offset[c] + x * width[c]. These are filled with 2d + y for haplotype y of the d-th
    carrier of the site, or -1 if there are no more. If there are too many for all to
    fit, choose the closest in the orders of the PBWT, among the carriers.
    """
    num_grid = rank.shape[1]
    for s in numba.prange(len(first_carrier) - 1):
        start, end = first_carrier[s], first_carrier[s + 1]
        num = end - start
        if num < 2:
            continue
        size = width[start]
        rows = linked[offset[start] : offset[start] + 2 * num * size]
        rows = rows.reshape((2 * num, size))
        if size == 2 * (num - 1):
            for z in range(2 * num):
                for i in range(size):
                    rows[z, i] = i if i < 2 * (z // 2) else i + 2
            continue
        rows[:] = -1
        used = np.zeros(2 * num, dtype=np.int64)
        ranks = np.zeros(2 * num, dtype=np.int32)
        for d in range(2):
            # The orders by the alleles on each side that include all of the block.
            q = min(block[s], num_grid - 1) if d == 0 else max(block[s] - 1, 0)
            for z in range(2 * num):
                ranks[z] = rank[d, q, 2 * individual[start + z // 2] + z % 2]
            order = np.argsort(ranks)
            for i in range(2 * num):
                z = order[i]
                for step in (-1, 1):
                    j = i + step
                    left = size // 4
                    while left > 0 and 0 <= j < 2 * num:
                        y = order[j]
                        j += step
                        if y // 2 == z // 2:
                            continue
                        left -= 1
                        if not np.any(rows[z, : used[z]] == y):
                            rows[z, used[z]] = y
                            used[z] += 1


_link_carriers = jit.numba_njit(_link_carriers, parallel=True)


def _list_states(matches, first_site, first_word):
    """
    List the haplotypes to copy from in each block, in order, given matches as in
    _keep_longest. These are used in every block that they overlap with.

    Return the lists one after the other, and where each starts.
    """
    num_blocks = len(first_word) - 1
    start = first_site[first_word]
    first = np.searchsorted(start[1:], np.maximum(matches[:, 1], 0), side="right")
    last = np.searchsorted(start[1:], matches[:, 2], side="right")
    last = np.minimum(last, num_blocks - 1)
    order = np.argsort(matches[:, 0] * num_blocks + first)
    first_state = np.zeros(num_blocks + 1, dtype=np.int64)
    states = np.zeros(0, dtype=np.int64)
    for is_counting in (True, False):
        num = np.zeros(num_blocks, dtype=np.int64)
        k = -1
        for i in order:
            if matches[i, 0] != k:
                k = matches[i, 0]
                done = -1
            for b in range(max(first[i], done + 1), last[i] + 1):
                if not is_counting:
                    states[first_state[b] + num[b]] = k
                num[b] += 1
            done = max(done, last[i])
        if is_counting:
            first_state[1:] = np.cumsum(num)
            states = np.zeros(first_state[-1], dtype=np.int64)
    return states, first_state


_list_states = jit.numba_njit(_list_states)


def _apply(f, a, b, out):
    """Set out[t] to a[t] * f[t] + b[t], where out can be f."""
    for t in range(len(f)):
        x, y = np.float32(a[t]), np.float32(b[t])
        for k in range(f.shape[1]):
            out[t, k] = f[t, k] * x + y


_apply = jit.numba_njit(_apply)


def _get_steps(position, arrive, num_states, start, end):
    """
    Return the number of transitions to use between scaffold sites start - 1 and end - 1.
    For each class of T, return the probability of no recombination in each of these, and
    of being in one of the states after a recombination, given that there was one.

    The second has a correction for more recombinations in the rest of the transition,
    which is on average half of it.

    All transitions are the same, and at most STEP long. This is far fewer than one for
    each site where these are dense. There is always at least one, of a minimum length, so
    that no haplotype is ever ruled out, even if the genetic map is flat.
    """
    distance = max(MIN_STEP, position[end - 1] - position[max(start - 1, 0)])
    num_steps = int(np.ceil(distance / STEP))
    half = np.exp(-distance / num_steps * TIMES)
    again = num_states * np.sum(arrive * (1 - half))
    return num_steps, half**2, arrive * half / (1 - again)


_get_steps = jit.numba_njit(_get_steps)


def _normalise(a, b, total):
    """Scale an update as in _apply, and the total of each row after it, to add up to 1."""
    scale = 1 / np.sum(total)
    a *= scale
    b *= scale
    total *= scale


_normalise = jit.numba_njit(_normalise)


def _move_forwards(position, arrive, a, b, total, num_states, start, end):
    """
    Add the transitions into sites from start to end to an update as in _apply, and update
    the total of each row. These are normalised, because every recombination loses the
    share of those to haplotypes that are not in the block.
    """
    if start == end:
        return
    num_steps, stay, arrive = _get_steps(position, arrive, num_states, start, end)
    for _ in range(num_steps):
        moved = 0.0
        for t in range(len(stay)):
            moved += total[t] * (1 - stay[t])
        for t in range(len(stay)):
            y = moved * arrive[t]
            a[t] *= stay[t]
            b[t] = b[t] * stay[t] + y
            total[t] = total[t] * stay[t] + num_states * y
        if moved < SMALL:
            _normalise(a, b, total)
    _normalise(a, b, total)


_move_forwards = jit.numba_njit(_move_forwards, fastmath=True)


def _move_backwards(position, arrive, a, b, total, num_states, start, end):
    """As in _move_forwards, for the backwards variable and in the opposite order."""
    if start == end:
        return
    num_steps, stay, arrive = _get_steps(position, arrive, num_states, start, end)
    for _ in range(num_steps):
        moved = 0.0
        for t in range(len(stay)):
            moved += total[t] * arrive[t]
        for t in range(len(stay)):
            y = moved * (1 - stay[t])
            a[t] *= stay[t]
            b[t] = b[t] * stay[t] + y
            total[t] = total[t] * stay[t] + num_states * y
        if moved < SMALL:
            _normalise(a, b, total)
    _normalise(a, b, total)


_move_backwards = jit.numba_njit(_move_backwards, fastmath=True)


def _find_informative(words, first_site, first_word, h, states, first_state):
    """
    Return the sites at which some of the haplotypes to copy from in the block differ from
    haplotype h, in order, and where those in each block start.
    """
    result = []
    first = np.zeros(len(first_word), dtype=np.int64)
    for block in range(len(first_word) - 1):
        own = states[first_state[block] : first_state[block + 1]]
        for w in range(first_word[block], first_word[block + 1]):
            differs = np.uint64(0)
            for k in own:
                differs |= words[k, w] ^ words[h, w]
            while differs != 0:
                bit = _find_lowest(differs)
                differs ^= np.uint64(1) << np.uint64(bit)
                result.append(first_site[w] + bit)
        first[block + 1] = len(result)
    return np.array(result, dtype=np.int64), first


_find_informative = jit.numba_njit(_find_informative)


def _get_emission(words, first_site, site, h, states, mu, e):
    """Fill in the emission probability at a site for each haplotype to copy from."""
    w, bit = _find_word(first_site, site)
    for k in range(len(states)):
        differs = ((words[states[k], w] ^ words[h, w]) >> bit) & np.uint64(1)
        e[k] = mu if differs else 1 - mu


_get_emission = jit.numba_njit(_get_emission)


def _emit(f, a, b, e, total):
    """
    Apply an update as in _apply, multiply by the emission probabilities, and fill in the
    total of each row. Set the next update to be what normalises them.
    """
    for t in range(len(f)):
        x, y = np.float32(a[t]), np.float32(b[t])
        s = np.float32(0)
        for k in range(f.shape[1]):
            v = (f[t, k] * x + y) * e[k]
            f[t, k] = v
            s += v
        total[t] = s
    scale = 1 / np.sum(total)
    total *= scale
    a[:] = scale
    b[:] = 0


# Changing the order of the sums makes this several times faster.
_emit = jit.numba_njit(_emit, fastmath=True)


def _change_states(f, states, new_states, arrive, is_forwards):
    """
    Return the forwards or backwards variable for the states in the next block. Those that
    copy from a haplotype that is not in the next block have to recombine.
    """
    num_times = len(f)
    index = np.full(len(new_states), -1, dtype=np.int64)
    is_kept = np.zeros(len(states), dtype=np.bool_)
    i = 0
    for j in range(len(new_states)):
        while i < len(states) and states[i] < new_states[j]:
            i += 1
        if i < len(states) and states[i] == new_states[j]:
            index[j] = i
            is_kept[i] = True
    # This is worked out in double precision, as it can be much smaller than the rest.
    moved = 0.0
    for t in range(num_times):
        for i in range(len(states)):
            if is_forwards:
                if not is_kept[i]:
                    moved += np.float64(f[t, i])
            else:
                moved += arrive[t] * np.float64(f[t, i])
    result = np.zeros((num_times, len(new_states)), dtype=np.float32)
    total = np.zeros(num_times)
    for t in range(num_times):
        for j in range(len(new_states)):
            v = np.float64(f[t, index[j]]) if index[j] >= 0 else 0.0
            if is_forwards:
                v += moved * arrive[t]
            elif index[j] < 0:
                v = moved
            result[t, j] = v
            total[t] += v
    return result, total


_change_states = jit.numba_njit(_change_states)


def _combine(F, f, a, b, i, first_posterior, posterior, times):
    """
    Fill in the posterior probabilities at place i from the forwards variables, and the
    backwards variable with an update still to apply, as in _apply.
    """
    num_times, num_states = f.shape
    start = first_posterior[i]
    out = posterior[start : start + num_states]
    total = 0.0
    for t in range(num_times):
        row = F[num_times * start + t * num_states :][:num_states]
        x, y = np.float32(a[t]), np.float32(b[t])
        total_time = np.float32(0)
        for k in range(num_states):
            v = row[k] * (f[t, k] * x + y)
            total_time += v
            out[k] += v
        times[i, t] = total_time
        total += total_time
    for k in range(num_states):
        out[k] /= total
    for t in range(num_times):
        times[i, t] /= total


_combine = jit.numba_njit(_combine, fastmath=True)


def _copy(
    words,
    first_site,
    first_word,
    position,
    h,
    states,
    first_state,
    prior,
    mu,
    before,
    block_of_place,
    posterior,
    first_posterior,
    times,
):
    """
    Run the forwards and backwards algorithms for haplotype h. In each block it copies from
    a list of haplotypes, as in _list_states.

    For each of a list of places along the scaffold, fill in the posterior probabilities of
    the haplotypes copied and of the classes of T. Place i is just before the scaffold
    site before[i], and uses the haplotypes of block_of_place[i]. These must be in increasing
    order. The probabilities of the haplotypes start from first_posterior[i] in posterior.

    At most sites none of the haplotypes differs from h, because most variants are rare. The
    emission is then the same for all states, and the update is of the form x -> a * x + b,
    where a and b depend only on the class of T. These are combined, and only
    applied to all states at the next site where some differ, the next place, or the end
    of the block.
    """
    n = len(words)
    m = first_site[-1]
    num_blocks = len(first_word) - 1
    num_times = len(TIMES)
    num_places = len(before)
    # A new state after a recombination, of which there are more with older ancestors.
    arrive = prior * TIMES
    arrive = arrive / np.sum(arrive) / (n - 2)
    informative, first_informative = _find_informative(
        words, first_site, first_word, h, states, first_state
    )
    e = np.zeros(np.max(np.diff(first_state)), dtype=np.float32)
    F = np.zeros(num_times * first_posterior[-1], dtype=np.float32)
    a = np.ones(num_times)
    b = np.zeros(num_times)

    f = np.zeros((num_times, first_state[1]), dtype=np.float32)
    for t in range(num_times):
        f[t] = prior[t] / first_state[1]
    # The sum over the haplotypes for each class of T.
    total = prior.copy()
    # All sites before this one are included, some of them in the update still to apply.
    j = 0
    i = 0
    for block in range(num_blocks):
        own = states[first_state[block] : first_state[block + 1]]
        num_states = len(own)
        end = first_site[first_word[block + 1]]
        if block > 0:
            old = states[first_state[block - 1] : first_state[block]]
            f, total = _change_states(f, old, own, arrive, True)
        for q in range(first_informative[block], first_informative[block + 1] + 1):
            is_last = q == first_informative[block + 1]
            site = end if is_last else informative[q]
            while i < num_places and block_of_place[i] == block and before[i] <= site:
                _move_forwards(position, arrive, a, b, total, num_states, j, before[i])
                j = before[i]
                out = F[num_times * first_posterior[i] :][: num_times * num_states]
                _apply(f, a, b, out.reshape((num_times, num_states)))
                i += 1
            if not is_last:
                _move_forwards(position, arrive, a, b, total, num_states, j, site + 1)
                j = site + 1
                _get_emission(words, first_site, site, h, own, mu, e)
                _emit(f, a, b, e, total)
        _move_forwards(position, arrive, a, b, total, num_states, j, end)
        j = end
        _apply(f, a, b, f)
        a[:] = 1
        b[:] = 0

    # From here, f is the backwards variable, and all sites from j on are included.
    f[:] = 1
    total[:] = num_states
    i = num_places - 1
    for block in range(num_blocks - 1, -1, -1):
        own = states[first_state[block] : first_state[block + 1]]
        num_states = len(own)
        start = first_site[first_word[block]]
        if block < num_blocks - 1:
            old = states[first_state[block + 1] : first_state[block + 2]]
            f, total = _change_states(f, old, own, arrive, False)
        for q in range(
            first_informative[block + 1] - 1, first_informative[block] - 2, -1
        ):
            is_last = q < first_informative[block]
            site = start - 1 if is_last else informative[q]
            while i >= 0 and block_of_place[i] == block and before[i] > site:
                _move_backwards(position, arrive, a, b, total, num_states, before[i], j)
                j = before[i]
                _combine(F, f, a, b, i, first_posterior, posterior, times)
                i -= 1
            if not is_last:
                _move_backwards(position, arrive, a, b, total, num_states, site + 1, j)
                j = site + 1
                _get_emission(words, first_site, site, h, own, mu, e)
                _emit(f, a, b, e, total)
        _move_backwards(position, arrive, a, b, total, num_states, start, j)
        j = start
        _apply(f, a, b, f)
        a[:] = 1
        b[:] = 0


_copy = jit.numba_njit(_copy)


def _copy_all(
    packed,
    grid,
    order,
    rank,
    position,
    num_neighbours,
    prior,
    mu,
    haplotypes,
    hets,
    first_het,
    before,
    block,
    site,
    individual,
    first_carrier,
    offset,
    width,
    linked,
    copied,
    age,
    times,
):
    """
    Run _copy for all the haplotypes given. The carriers of a site s are numbered from
    first_carrier[s] to first_carrier[s + 1], in order. Those that are heterozygous are listed
    by individual in hets, starting from first_het.

    For haplotype x (0 or 1) of carrier c, fill in
    * copied, with the probability of copying each of the haplotypes in linked; and
    * age[c, x], the expected value of T.

    For each of the haplotypes given, fill in times with the sum of the distributions of T.
    """
    words, first_site, first_word = packed
    for i in numba.prange(len(haplotypes)):
        h = haplotypes[i]
        own = hets[first_het[h // 2] : first_het[h // 2 + 1]]
        if len(own) == 0:
            continue
        neighbours = _find_neighbours(
            words, first_site, grid, order, rank, h, num_neighbours
        )
        num = neighbours.shape[0] * neighbours.shape[1]
        num_linked = 0
        for c in own:
            num_linked += width[c]
        matches = np.zeros((num + num_linked, 3), dtype=np.int64)
        matches[:num] = neighbours.reshape((num, 3))
        for c in own:
            start = first_carrier[site[c]]
            w, bit = _find_word(first_site, before[c])
            for z in linked[offset[c] + (h % 2) * width[c] :][: width[c]]:
                if z >= 0:
                    k = 2 * individual[start + z // 2] + z % 2
                    left, right = _find_match(words, first_site, h, k, w, bit)
                    matches[num, 0] = k
                    matches[num, 1] = left
                    matches[num, 2] = right
                    num += 1
        matches = matches[:num]
        matches = matches[matches[:, 0] >= 0]
        states, first_state = _list_states(matches, first_site, first_word)
        # Many variants can be in the same place.
        place = np.zeros(len(own), dtype=np.int64)
        for q in range(1, len(own)):
            place[q] = place[q - 1] + (before[own[q]] != before[own[q - 1]])
        num_places = place[-1] + 1
        places = np.zeros(num_places, dtype=np.int64)
        block_of_place = np.zeros(num_places, dtype=np.int64)
        first_posterior = np.zeros(num_places + 1, dtype=np.int64)
        for q in range(len(own)):
            places[place[q]] = before[own[q]]
            B = block[own[q]]
            block_of_place[place[q]] = B
            first_posterior[place[q] + 1] = first_state[B + 1] - first_state[B]
        first_posterior = np.cumsum(first_posterior)
        posterior = np.zeros(first_posterior[-1], dtype=np.float32)
        own_times = np.zeros((num_places, len(TIMES)))
        _copy(
            words,
            first_site,
            first_word,
            position,
            h,
            states,
            first_state,
            prior,
            mu,
            places,
            block_of_place,
            posterior,
            first_posterior,
            own_times,
        )
        for q in range(len(own)):
            c = own[q]
            times[i] += own_times[place[q]]
            age[c, h % 2] = np.sum(own_times[place[q]] * TIMES)
            B = block[c]
            own_states = states[first_state[B] : first_state[B + 1]]
            start = first_carrier[site[c]]
            for e in range(width[c]):
                e += offset[c] + (h % 2) * width[c]
                z = linked[e]
                if z >= 0:
                    k = 2 * individual[start + z // 2] + z % 2
                    j = np.searchsorted(own_states, k)
                    copied[e] = posterior[first_posterior[place[q]] + j]


_copy_all = jit.numba_njit(_copy_all, parallel=True)


def _add_assignments(
    members, linked, copied, age, prob_error, log_odds, expected, index
):
    """
    Return the probability that each of the members has the allele on their first haplotype,
    by summing over their assignments. expected[d, y] is the probability that haplotype y
    of carrier d has the allele, and is used for those who are not members. log_odds is the
    evidence from reads that each carrier has it on the first haplotype. index is
    temporary space, and must be -1 for all.
    """
    c = len(members)
    for i in range(c):
        index[members[i]] = i
    # All start with the allele on the first haplotype. Go through the assignments in the
    # order of a Gray code, so that each differs from the one before in a single carrier.
    share = np.zeros((c, 2))
    unshared = np.zeros((c, 2))
    from_reads = np.zeros((c, 2))
    # The change in the share of i, x when the allele moves from haplotype 0 to 1 of k.
    change = np.zeros((c, c, 2))
    for i in range(c):
        d = members[i]
        from_reads[i, 0] = 1 / (1 + np.exp(-log_odds[d]))
        from_reads[i, 1] = 1 / (1 + np.exp(log_odds[d]))
        for x in range(2):
            unshared[i, x] = 2 * prob_error * age[d, x] / (age[d, 0] + age[d, 1])
            for e in range(linked.shape[2]):
                z = linked[d, x, e]
                if z < 0:
                    continue
                v = np.float64(copied[d, x, e])
                k = index[z // 2]
                if k < 0:
                    share[i, x] += v * expected[z // 2, z % 2]
                elif z % 2 == 0:
                    share[i, x] += v
                    change[k, i, x] -= v
                else:
                    change[k, i, x] += v
    for i in range(c):
        index[members[i]] = -1
    side = np.zeros(c, dtype=np.int64)
    first = np.zeros(c)
    total = 0.0
    for step in range(1, 2**c + 1):
        weight = 1.0
        for i in range(c):
            x = side[i]
            weight *= from_reads[i, x] * (
                unshared[i, x] + share[i, x] * max(0.0, 1 - share[i, 1 - x])
            )
        total += weight
        for i in range(c):
            if side[i] == 0:
                first[i] += weight
        if step == 2**c:
            break
        k = 0
        while (step >> k) & 1 == 0:
            k += 1
        sign = 1 - 2 * side[k]
        side[k] = 1 - side[k]
        for i in range(c):
            for x in range(2):
                share[i, x] += sign * change[k, i, x]
    return first / total


_add_assignments = jit.numba_njit(_add_assignments)


def _find_groups(linked, copied, is_het, size):
    """
    For each heterozygous carrier, return a list of itself, and the others that it is most
    likely to copy from, or to be copied by. Lists end in -1 if there are fewer than size.
    """
    num = len(is_het)
    # List the links in both directions, by carrier.
    count = np.zeros(num + 1, dtype=np.int64)
    for is_counting in (True, False):
        if not is_counting:
            first = np.cumsum(count)
            other = np.zeros(first[-1], dtype=np.int64)
            value = np.zeros(first[-1])
            count[:] = 0
        for d in range(num):
            for x in range(2):
                for e in range(linked.shape[2]):
                    k = linked[d, x, e] // 2
                    if k < 0 or not is_het[d] or not is_het[k]:
                        continue
                    if is_counting:
                        count[d + 1] += 1
                        count[k + 1] += 1
                    else:
                        other[first[d] + count[d]] = k
                        value[first[d] + count[d]] = copied[d, x, e]
                        count[d] += 1
                        other[first[k] + count[k]] = d
                        value[first[k] + count[k]] = copied[d, x, e]
                        count[k] += 1
    groups = np.full((num, size), -1, dtype=np.int64)
    strength = np.zeros(num)
    for d in range(num):
        if not is_het[d]:
            continue
        groups[d, 0] = d
        for e in range(first[d], first[d + 1]):
            strength[other[e]] += value[e]
        for i in range(1, size):
            best = -1
            for e in range(first[d], first[d + 1]):
                k = other[e]
                if strength[k] > 0 and (best < 0 or strength[k] > strength[best]):
                    best = k
            if best < 0:
                break
            groups[d, i] = best
            strength[best] = 0
        for e in range(first[d], first[d + 1]):
            strength[other[e]] = 0
    return groups


_find_groups = jit.numba_njit(_find_groups)


def _phase_site(linked, copied, age, is_het, prob_error, log_odds):
    """
    Return the probability that the rare allele is on the first haplotype of each carrier.

    copied[c, x, e] is the probability that haplotype x of carrier c copies the haplotype
    linked[c, x, e] of the others, as in _link_carriers. age is the expected T, of size
    (num, 2). A homozygous carrier has the allele on both, and only matters to the others.
    log_odds is the evidence from reads, or 0.

    If there are too many carriers, start from a half for all, and update these several
    times. Each is updated by summing over the assignments of the carrier and the others
    it is linked to the most. The rest contribute their expected value.
    """
    num = len(is_het)
    hets = np.flatnonzero(is_het)
    result = np.full(num, 0.5)
    expected = np.ones((num, 2))
    expected[hets] = 0.5
    index = np.full(num, -1, dtype=np.int64)
    if len(hets) == 0:
        return result
    if len(hets) <= MAX_EXACT:
        result[hets] = _add_assignments(
            hets, linked, copied, age, prob_error, log_odds, expected, index
        )
        return result
    groups = _find_groups(linked, copied, is_het, GROUP_SIZE)
    for _ in range(NUM_ITERATIONS_GROUPS):
        for d in hets:
            members = groups[d][groups[d] >= 0]
            result[d] = _add_assignments(
                members, linked, copied, age, prob_error, log_odds, expected, index
            )[0]
        for d in hets:
            expected[d, 0] = result[d]
            expected[d, 1] = 1 - result[d]
    return result


_phase_site = jit.numba_njit(_phase_site)


def _phase_all(
    linked,
    copied,
    offset,
    width,
    age,
    is_het,
    first_carrier,
    prob_error,
    log_odds,
    probability,
):
    for s in numba.prange(len(first_carrier) - 1):
        start, end = first_carrier[s], first_carrier[s + 1]
        num = end - start
        if num == 0:
            continue
        shape = (num, 2, width[start])
        size = 2 * num * width[start]
        probability[start:end] = _phase_site(
            linked[offset[start] : offset[start] + size].reshape(shape),
            copied[offset[start] : offset[start] + size].reshape(shape),
            age[start:end],
            is_het[start:end],
            prob_error,
            log_odds[start:end],
        )


_phase_all = jit.numba_njit(_phase_all, parallel=True)


def _get_log_odds(p):
    # Never exactly 0 or 1, so that the log odds are finite.
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return np.log(p / (1 - p))


def _get_block_evidence(links, block_error):
    """Return the evidence of links, given that a block can be the wrong way around."""
    p = 1 / (1 + np.exp(-links.get_evidence()))
    return _get_log_odds((1 - block_error) * p + block_error * (1 - p))


class _Reads:
    """
    The evidence from reads on some of the sites, as log odds that the rare allele is on the
    first haplotype. In links, all log odds are for allele 1.
    """

    def __init__(self, links, sites, rare_allele, block_error):
        self.links = links
        self.block_error = block_error
        self.sites = sites
        self.sign = np.where(rare_allele[sites] == 1, 1, -1)

    def get_evidence(self, k, individual):
        i = self.links.find(self.sites[k], individual)
        # The last is for those not in a block.
        evidence = np.append(_get_block_evidence(self.links, self.block_error), 0)[i]
        return np.clip(self.sign[k] * evidence, -MAX_LOG_ODDS, MAX_LOG_ODDS)

    def set_message(self, k, individual, log_odds):
        i = self.links.find(self.sites[k], individual)
        self.links.log_odds[i[i >= 0]] = (self.sign[k] * log_odds)[i >= 0]


def _phase_round(S, position, rare, rare_position, settings, reads=None):
    """
    Phase some of the variants onto a scaffold.

    :param numpy.ndarray S: The haplotypes of the scaffold.
    :param numpy.ndarray position: Genetic position of each scaffold site, in Morgans.
    :param numpy.ndarray rare: The number of rare alleles of each individual at each of the
        variants to phase.
    :param numpy.ndarray rare_position: For each variant, the number of scaffold sites
        before it.
    :param _Reads reads: The evidence from reads, which is updated, or None.
    :return: The variant, individual, and probability of each heterozygote.
    """
    mu, prob_error, num_neighbours, grid_spacing = settings
    num_variants, num_individuals = rare.shape
    S = np.ascontiguousarray(S)
    grid = np.arange(position[0] + grid_spacing / 2, position[-1], grid_spacing)
    grid = np.unique(np.searchsorted(position, grid))
    grid = grid[grid > 0]
    if len(grid) == 0:
        grid = np.array([(len(position) + 1) // 2])
    packed = _pack(S, grid)
    order, rank = _sort_haplotypes(S, grid)

    # Everything that follows has the carriers in order of variant, and then individual.
    site, individual = np.nonzero(rare)
    is_het = rare[site, individual] == 1
    num_carriers = np.bincount(site, minlength=num_variants)
    first_carrier = np.append(0, np.cumsum(num_carriers))
    width = np.minimum(2 * (num_carriers[site] - 1), MAX_LINKED)
    offset = np.append(0, np.cumsum(2 * width))
    hets = np.flatnonzero(is_het)
    hets = hets[np.argsort(individual[hets], kind="stable")]
    first_het = np.searchsorted(individual[hets], np.arange(num_individuals + 1))
    block = np.searchsorted(grid, rare_position, side="right")
    linked = np.zeros(offset[-1], dtype=np.int32)
    copied = np.zeros(offset[-1], dtype=np.float32)
    age = np.zeros((len(site), 2))
    _link_carriers(rank, block, first_carrier, individual, offset, width, linked)

    def run(prior, haplotypes):
        times = np.zeros((len(haplotypes), len(TIMES)))
        _copy_all(
            packed,
            grid,
            order,
            rank,
            position,
            num_neighbours,
            prior,
            mu,
            haplotypes,
            hets,
            first_het,
            rare_position[site],
            block[site],
            site,
            individual,
            first_carrier,
            offset,
            width,
            linked,
            copied,
            age,
            times,
        )
        return np.sum(times, axis=0)

    prior = np.full(len(TIMES), 1 / len(TIMES))
    has_het = np.repeat(np.diff(first_het) > 0, 2)
    haplotypes = np.random.default_rng(1).permutation(np.flatnonzero(has_het))
    for _ in range(NUM_ITERATIONS_EM):
        prior = run(prior, haplotypes[:NUM_HAPLOTYPES_EM])
        prior /= np.sum(prior)
    run(prior, np.sort(haplotypes))

    probability = np.zeros(len(site))
    log_odds = np.zeros(len(site))
    for _ in range(1 if reads is None else NUM_ITERATIONS_READS):
        if reads is not None:
            log_odds[is_het] = reads.get_evidence(site[is_het], individual[is_het])
        _phase_all(
            linked,
            copied,
            offset,
            width,
            age,
            is_het,
            first_carrier,
            prob_error,
            log_odds,
            probability,
        )
        if reads is not None:
            x = _get_log_odds(probability[is_het]) - log_odds[is_het]
            reads.set_message(site[is_het], individual[is_het], x)
    return site[is_het], individual[is_het], probability[is_het]


def _fill_homozygotes(genotypes, haplotypes, sites):
    """
    Copy the homozygous and the missing genotypes at the sites given to the haplotypes. At
    the heterozygotes, these are set to 0.

    Return the number of copies of allele 1, of haplotypes that are not missing, and of
    heterozygotes at each site.
    """
    result = np.zeros((3, len(sites)), dtype=np.int64)
    for i in numba.prange(len(sites)):
        j = sites[i]
        for k in range(genotypes.shape[1]):
            g = genotypes[j, k]
            a = core.MISSING if g == core.MISSING else g // 2
            haplotypes[j, 2 * k] = a
            haplotypes[j, 2 * k + 1] = a
            if g != core.MISSING:
                result[0, i] += g
                result[1, i] += 2
                result[2, i] += g == 1
    return result


_fill_homozygotes = jit.numba_njit(_fill_homozygotes, parallel=True)


def _link_reads(fragments, genotypes, H, is_scaffold, scaffold_error, prob_misleading):
    """Check the fragments, and return their ReadLinks with the phase of the scaffold."""
    m, num_individuals = genotypes.shape
    if len(fragments) != num_individuals:
        raise ValueError("There must be fragments, or None, for each individual.")
    for i, x in enumerate(fragments):
        if x is None or len(x.site) == 0:
            continue
        if np.min(x.site) < 0 or np.max(x.site) >= m:
            raise ValueError(
                "The sites of the fragments must be rows of the genotypes."
            )
        is_het = np.where(
            is_scaffold[x.site],
            H[x.site, 2 * i] != H[x.site, 2 * i + 1],
            genotypes[x.site, i] == 1,
        )
        if not np.all(is_het):
            raise ValueError("Fragments can only have heterozygotes of the individual.")
    links = ReadLinks(fragments, ~is_scaffold, prob_misleading)
    individual, site = np.divmod(links.key, m)
    log_odds = _get_log_odds(1 - scaffold_error)
    log_odds = np.where(H[site, 2 * individual] == 1, log_odds, -log_odds)
    links.log_odds[:] = np.where(is_scaffold[site], log_odds, 0)
    return links


def _get_read_pairs(links, is_scaffold, rare_allele):
    """Return pair and pair_probability of the PhaseCarriersResult."""
    individual, site = np.divmod(links.key, links.num_sites)
    first, second, same = links.get_pairs(~is_scaffold[site])
    pair = np.stack([individual[first], site[first], site[second]])
    is_swapped = rare_allele[pair[1]] != rare_allele[pair[2]]
    return pair, np.where(is_swapped, 1 - same, same)


def _is_in_range(array, lowest, highest):
    is_integer = np.issubdtype(array.dtype, np.integer)
    return is_integer and np.min(array) >= lowest and np.max(array) <= highest


def _check_probability(value, name):
    if not 0 < value < 1:
        raise ValueError(f"{name} must be between 0 and 1.")


def phase_carriers(
    genotypes,
    scaffold,
    genetic_position,
    *,
    prob_mutation=3e-4,
    prob_error=1e-5,
    min_copies=(6, 3, 1),
    num_neighbours=20,
    grid_spacing=0.05,
    fragments=None,
    prob_misleading=0.01,
    scaffold_error=0.005,
    block_error=0.005,
):
    """
    Phase the rare variants of a cohort of unrelated individuals, given its common variants
    already phased, for example by SHAPEIT5 or Beagle.

    All carriers of a variant are phased together, using which of their haplotypes copy
    from each other along the scaffold. If there is only one, its phase comes from the ages of
    the closest ancestors of its two haplotypes. This is often close to a coin toss, and the
    probabilities say so. See the comments at the top of this module for the model.

    The time taken is roughly proportional to the size of the genotypes. It runs in
    parallel, see numba.set_num_threads.

    :param numpy.ndarray genotypes: Unphased genotypes of size (m, n), as 0, 1, 2, or
        MISSING. They are only used at the sites that are not in the scaffold.
    :param numpy.ndarray scaffold: Phased haplotypes of size (m, 2n), with alleles 0 and 1.
        Haplotypes 2i and 2i + 1 are from individual i. At the sites to phase, all of them
        must be MISSING.
    :param numpy.ndarray genetic_position: Position of each site on the genetic map, in
        centimorgans, in increasing order.
    :param float prob_mutation: Probability that a haplotype differs from the one that it
        copies at a site in the scaffold.
    :param float prob_error: Weight of a carrier who does not share the allele with any
        of the others. With a larger value, probabilities are closer to a half where the
        carriers don't seem to be related.
    :param tuple min_copies: The sites are phased in rounds, and join the scaffold for the
        rounds after. These are the lowest numbers of copies of the rare allele in each
        round. They must be decreasing, and end in 1.
    :param int num_neighbours: Each haplotype copies from this many with the longest matches
        to it around each point of a grid. The other carriers are always included.
    :param float grid_spacing: Distance between the points of the grid, in centimorgans.
    :param list fragments: The sequencing reads of each individual that cover two or more of
        its heterozygotes, from het_fragments_from_alignments. Those without reads can have
        None. The sites are indexes into the rows of the genotypes.
    :param float prob_misleading: Probability that a fragment says nothing about phase, for
        example because it is in the wrong place, in addition to errors in the bases.
    :param float scaffold_error: Probability that a heterozygote in the scaffold has the
        wrong phase relative to those around it. This only affects the use of reads.
    :param float block_error: Probability that this is so for all the heterozygotes in the
        scaffold that reads connect to each other, at once.
    :return: The phased haplotypes, and the probability of each phase.
    :rtype: PhaseCarriersResult
    """
    g = np.asarray(genotypes)
    H = np.asarray(scaffold)
    if g.ndim != 2 or g.shape[0] == 0 or g.shape[1] < 2:
        raise ValueError(
            "Genotypes must be of size (m, n) with at least 2 individuals."
        )
    m, num_individuals = g.shape
    if H.shape != (m, 2 * num_individuals):
        raise ValueError("Scaffold must be of size (m, 2n).")
    # These are written to need little memory, because the arrays can be large.
    if not _is_in_range(H, core.MISSING, 1):
        raise ValueError("Scaffold can only have alleles 0 and 1, and MISSING.")
    if not _is_in_range(g, core.MISSING, 2):
        raise ValueError("Genotypes can only be 0, 1, 2, or MISSING.")
    H = H.astype(np.int8)
    g = g.astype(np.int8, copy=False)
    is_scaffold = np.min(H, axis=1) != core.MISSING
    if np.any(np.max(H, axis=1)[~is_scaffold] != core.MISSING):
        raise ValueError("Each site must be either phased or MISSING in everyone.")
    if not np.any(is_scaffold):
        raise ValueError("Scaffold must have at least one site.")
    position = np.asarray(genetic_position, dtype=float) / 100
    if position.shape != (m,) or not np.all(np.isfinite(position)):
        raise ValueError("Genetic position must be an array of size m.")
    if np.any(np.diff(position) < 0):
        raise ValueError("Genetic position must be in increasing order.")
    _check_probability(prob_mutation, "Mutation probability")
    _check_probability(prob_error, "Error probability")
    min_copies = np.array(min_copies)
    if min_copies.ndim != 1 or len(min_copies) == 0 or min_copies[-1] != 1:
        raise ValueError("Minimum numbers of copies must end in 1.")
    if np.any(np.diff(min_copies) >= 0):
        raise ValueError("Minimum numbers of copies must be decreasing.")
    if num_neighbours < 1 or grid_spacing <= 0:
        raise ValueError("Number of neighbours and grid spacing must be positive.")
    settings = (prob_mutation, prob_error, num_neighbours, grid_spacing / 100)
    links = None
    if fragments is not None:
        _check_probability(prob_misleading, "Probability of a misleading fragment")
        _check_probability(scaffold_error, "Scaffold error")
        _check_probability(block_error, "Block error")
        links = _link_reads(
            fragments, g, H, is_scaffold, scaffold_error, prob_misleading
        )

    to_phase = np.flatnonzero(~is_scaffold)
    copies = np.sum(H, axis=1, dtype=np.int64)
    copies_both = np.full(m, 2 * num_individuals)
    num_hets = np.zeros(m, dtype=np.int64)
    # The heterozygotes to phase are filled in below.
    copies[to_phase], copies_both[to_phase], num_hets[to_phase] = _fill_homozygotes(
        g, H, to_phase
    )
    rare_allele = np.where(2 * copies > copies_both, 0, 1).astype(np.int8)
    copies = np.minimum(copies, copies_both - copies)

    result = []
    is_scaffold_given = is_scaffold.copy()
    is_done = is_scaffold | (num_hets == 0)
    for least in min_copies:
        sites = np.flatnonzero(~is_done & (copies >= least))
        if len(sites) == 0:
            continue
        rare = g[sites]
        flip = rare_allele[sites] == 0
        rare[flip] = np.where(rare[flip] == core.MISSING, 0, 2 - rare[flip])
        np.maximum(rare, 0, out=rare)
        index = np.flatnonzero(is_scaffold)
        S = H[index]
        # Sites phased in the rounds before can have missing genotypes. Take these to be of
        # the common allele.
        for j in np.flatnonzero(copies_both[index] < 2 * num_individuals):
            S[j, S[j] == core.MISSING] = 1 - rare_allele[index[j]]
        reads = (
            None if links is None else _Reads(links, sites, rare_allele, block_error)
        )
        k, i, p = _phase_round(
            S, position[index], rare, np.searchsorted(index, sites), settings, reads
        )
        j = sites[k]
        first = np.where(p > 0.5, rare_allele[j], 1 - rare_allele[j])
        H[j, 2 * i] = first
        H[j, 2 * i + 1] = 1 - first
        result.append((j, i, p))
        is_done[sites] = True
        is_scaffold[sites] = True

    site = np.concatenate([x[0] for x in result] or [np.zeros(0, dtype=np.int64)])
    individual = np.concatenate([x[1] for x in result] or [np.zeros(0, dtype=np.int64)])
    probability = np.concatenate([x[2] for x in result] or [np.zeros(0)])
    order = np.lexsort((individual, site))
    site, individual, probability = site[order], individual[order], probability[order]
    pair, pair_probability = np.zeros((3, 0), dtype=np.int64), np.zeros(0)
    if links is not None:
        # Update those of the first rounds with what the later ones say about the others in
        # their blocks.
        k = links.find(site, individual)
        log_odds = links.log_odds + _get_block_evidence(links, block_error)
        log_odds = log_odds[k[k >= 0]]
        log_odds = np.where(rare_allele[site[k >= 0]] == 1, log_odds, -log_odds)
        probability[k >= 0] = 1 / (1 + np.exp(-log_odds))
        first = np.where(probability > 0.5, rare_allele[site], 1 - rare_allele[site])
        H[site, 2 * individual] = first
        H[site, 2 * individual + 1] = 1 - first
        pair, pair_probability = _get_read_pairs(links, is_scaffold_given, rare_allele)
    return PhaseCarriersResult(
        haplotypes=H,
        rare_allele=rare_allele,
        site=site,
        individual=individual,
        probability=probability,
        pair=pair,
        pair_probability=pair_probability,
    )
