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
   those with the longest matches to it, and from the other carriers of its rare variants.

   Always including the other carriers follows SHAPEIT5 (Hofmeister et al. 2023,
   https://doi.org/10.1038/s41588-023-01415-w), which phases each carrier separately. This
   is an independent implementation.

2. Phasing. An assignment has the allele on one haplotype h of each heterozygous carrier,
   and not on their other haplotype o. Its weight is the product over the carriers of
       2 * prob_error * a(h) + c(h) * (1 - c(o)),
   where c is the probability of copying a haplotype that has the allele under the
   assignment, and a(h) is the expected T of h as a fraction of the sum of those of h and o.
   The probability of each phase is found by summing over all assignments. The first term
   is for a carrier that does not share the allele with the others, such as one with an error
   in the genotype. It has the allele on a haplotype with probability proportional to the
   length of its branch, because that is where a mutation could be. This is also what
   phases a variant with only one carrier.

3. Rounds. Variants with more carriers are phased first, and then added to the scaffold.
"""

import dataclasses

import numba
import numpy as np

from lshmm import core, jit

# The classes of T, from 5 to about 4,900 generations.
TIMES = 5 * 1.5 ** np.arange(18)
# The number of assignments to add up is two to the power of the number of carriers.
MAX_CARRIERS = 20
# The distribution of T is estimated from this many haplotypes, chosen at random.
NUM_HAPLOTYPES_EM = 200
NUM_ITERATIONS_EM = 3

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
    """

    haplotypes: np.ndarray
    rare_allele: np.ndarray
    site: np.ndarray
    individual: np.ndarray
    probability: np.ndarray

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

    def trans_probability(self, individual, site_1, site_2):
        """
        Return the probability that an individual has the rare alleles at two heterozygous
        sites on different haplotypes. The arguments can be arrays, for many pairs.

        This takes the phases at the two sites to be independent given the scaffold.
        """
        p = self.first_haplotype_probability(individual, site_1)
        q = self.first_haplotype_probability(individual, site_2)
        return p * (1 - q) + q * (1 - p)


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
    Return the words, the first site of each, and the first word of each grid interval.
    Interval i ends at the i-th site in the grid, and the last one at the end.
    """
    m, n = S.shape
    ends = np.append(grid, m)
    num_words = 0
    first_word = np.zeros(len(ends) + 1, dtype=np.int64)
    start = 0
    for i, end in enumerate(ends):
        num_words += (end - start + WORD_SIZE - 1) // WORD_SIZE
        first_word[i + 1] = num_words
        start = end
    words = np.zeros((num_words, n), dtype=np.uint64)
    first_site = np.zeros(num_words, dtype=np.int32)
    w = 0
    start = 0
    for end in ends:
        while start < end:
            stop = min(start + WORD_SIZE, end)
            first_site[w] = start
            for j in range(start, stop):
                bit = np.uint64(1) << np.uint64(j - start)
                for k in range(n):
                    if S[j, k] == 1:
                        words[w, k] |= bit
            start = stop
            w += 1
    return words, first_site, first_word


_pack = jit.numba_njit(_pack)


def _find_neighbours(words, first_site, first_word, m, h, num_neighbours, is_chosen):
    """
    Mark the haplotypes with the longest matches to haplotype h around each site in the
    grid, in number of sites. A match can have one mismatch on each side of the grid site.
    """
    n = words.shape[1]
    num_grid = len(first_word) - 2
    own = h // 2
    # The last and the second last mismatch on the left, and then the same on the right.
    m1 = np.full(n, -1, dtype=np.int32)
    m2 = np.full(n, -1, dtype=np.int32)
    left = np.zeros((num_grid, n), dtype=np.int32)
    for i in range(num_grid):
        for w in range(first_word[i], first_word[i + 1]):
            a = words[w, h]
            start = first_site[w]
            for k in range(n):
                x = words[w, k] ^ a
                if x != 0:
                    j = _find_highest(x)
                    y = x ^ (np.uint64(1) << np.uint64(j))
                    m2[k] = start + _find_highest(y) if y != 0 else m1[k]
                    m1[k] = start + j
        left[i] = m2
    m1[:] = m
    m2[:] = m
    longest = np.zeros(num_neighbours, dtype=np.int64)
    neighbours = np.zeros(num_neighbours, dtype=np.int64)
    for i in range(num_grid - 1, -1, -1):
        for w in range(first_word[i + 2] - 1, first_word[i + 1] - 1, -1):
            a = words[w, h]
            start = first_site[w]
            for k in range(n):
                x = words[w, k] ^ a
                if x != 0:
                    j = _find_lowest(x)
                    y = x ^ (np.uint64(1) << np.uint64(j))
                    m2[k] = start + _find_lowest(y) if y != 0 else m1[k]
                    m1[k] = start + j
        num = 0
        for k in range(n):
            length = m2[k] - left[i, k]
            if k // 2 == own or (
                num == num_neighbours and length <= longest[num_neighbours - 1]
            ):
                continue
            j = num if num < num_neighbours else num - 1
            while j > 0 and longest[j - 1] < length:
                longest[j] = longest[j - 1]
                neighbours[j] = neighbours[j - 1]
                j -= 1
            longest[j] = length
            neighbours[j] = k
            num = min(num + 1, num_neighbours)
        for j in range(num):
            is_chosen[neighbours[j]] = True


_find_neighbours = jit.numba_njit(_find_neighbours)


def _is_informative(S, h, states):
    """Return whether any of the states differs from haplotype h at each site."""
    result = np.zeros(len(S), dtype=np.bool_)
    for j in range(len(S)):
        a = S[j, h]
        for k in states:
            if S[j, k] != a:
                result[j] = True
                break
    return result


_is_informative = jit.numba_njit(_is_informative)


def _apply(f, a, b, out):
    """Set out[t] to a[t] * f[t] + b[t], where out can be f."""
    for t in range(len(f)):
        x, y = np.float32(a[t]), np.float32(b[t])
        for k in range(f.shape[1]):
            out[t, k] = f[t, k] * x + y


_apply = jit.numba_njit(_apply)


def _emit(f, e, total):
    """Multiply by the emission probabilities and normalise, and update the totals."""
    for t in range(len(f)):
        s = np.float32(0)
        for k in range(f.shape[1]):
            f[t, k] *= e[k]
            s += f[t, k]
        total[t] = s
    scale = 1 / np.sum(total)
    total *= scale
    for t in range(len(f)):
        for k in range(f.shape[1]):
            f[t, k] *= np.float32(scale)


# Changing the order of the sums makes this several times faster.
_emit = jit.numba_njit(_emit, fastmath=True)


def _copy(S, stay, h, states, prior, mu, before, posterior, times):
    """
    Run the forwards and backwards algorithms for haplotype h, copying from those in states.

    stay[j, t] is the probability of no recombination in the interval before site j, with T
    in class t.

    For each of a list of places along the scaffold, fill in the posterior probabilities of
    the haplotypes copied and of the classes of T. Place i is just before the scaffold
    site before[i]. These must be in increasing order.

    At most sites none of the states differs from h, because most variants are rare. The
    emission is then the same for all states, and the update is of the form x -> a * x + b,
    where a and b depend only on the class of T. These are combined, and only
    applied to all states at the next site where some differ, or the next place.
    """
    m, n = S.shape
    num_states, num_times = len(states), len(TIMES)
    num_places = len(before)
    # A new state after a recombination, of which there are more with older ancestors.
    arrive = prior * TIMES
    arrive = arrive / np.sum(arrive) / (n - 2)
    is_informative = _is_informative(S, h, states)
    match = np.float32(1 - mu)
    mismatch = np.float32(mu)
    e = np.zeros(num_states, dtype=np.float32)
    a = np.ones(num_times)
    b = np.zeros(num_times)
    # The sum over the haplotypes for each class of T.
    total = prior.copy()

    f = np.zeros((num_times, num_states), dtype=np.float32)
    for t in range(num_times):
        f[t] = prior[t] / num_states
    F = np.zeros((num_places, num_times, num_states), dtype=np.float32)
    i = 0
    for j in range(m + 1):
        while i < num_places and before[i] == j:
            _apply(f, a, b, F[i])
            i += 1
        if j == m or i == num_places:
            break
        moved = 0.0
        for t in range(num_times):
            moved += total[t] * (1 - stay[j, t])
        for t in range(num_times):
            y = moved * arrive[t]
            a[t] *= stay[j, t]
            b[t] = b[t] * stay[j, t] + y
            total[t] = total[t] * stay[j, t] + num_states * y
        if is_informative[j]:
            for k in range(num_states):
                e[k] = match if S[j, states[k]] == S[j, h] else mismatch
            _apply(f, a, b, f)
            _emit(f, e, total)
            a[:] = 1
            b[:] = 0

    # From here, f is the backwards variable.
    f[:] = 1
    a[:] = 1
    b[:] = 0
    total[:] = num_states
    x = np.zeros((num_times, num_states), dtype=np.float32)
    i = num_places - 1
    for j in range(m, -1, -1):
        while i >= 0 and before[i] == j:
            _apply(f, a, b, x)
            total_all = 0.0
            for t in range(num_times):
                total_time = 0.0
                for k in range(num_states):
                    v = np.float64(F[i, t, k]) * x[t, k]
                    total_time += v
                    posterior[i, k] += v
                times[i, t] = total_time
                total_all += total_time
            posterior[i] /= total_all
            times[i] /= total_all
            i -= 1
        if j == 0 or i < 0:
            break
        if is_informative[j - 1]:
            for k in range(num_states):
                e[k] = match if S[j - 1, states[k]] == S[j - 1, h] else mismatch
            _apply(f, a, b, f)
            _emit(f, e, total)
            a[:] = 1
            b[:] = 0
        moved = 0.0
        for t in range(num_times):
            moved += total[t] * arrive[t]
        for t in range(num_times):
            y = moved * (1 - stay[j - 1, t])
            a[t] *= stay[j - 1, t]
            b[t] = b[t] * stay[j - 1, t] + y
            total[t] = total[t] * stay[j - 1, t] + num_states * y


_copy = jit.numba_njit(_copy, fastmath=True)


def _copy_all(
    S,
    stay,
    packed,
    num_neighbours,
    prior,
    mu,
    haplotypes,
    hets,
    first_het,
    before,
    site,
    individual,
    first_carrier,
    offset,
    copied,
    times,
):
    """
    Run _copy for all the haplotypes given. The carriers of a site s are numbered from
    first_carrier[s] to first_carrier[s + 1], in order. Those that are heterozygous are listed
    by individual in hets, starting from first_het.

    For haplotype x (0 or 1) of carrier c of a site with num carriers, fill in
    * copied[offset[c] + 2 * num * x + y], the probability of copying haplotype y of
      all those of the carriers; and
    * times[c, x], the distribution of T.
    """
    words, first_site, first_word = packed
    m, n = S.shape
    for i in numba.prange(len(haplotypes)):
        h = haplotypes[i]
        own = hets[first_het[h // 2] : first_het[h // 2 + 1]]
        if len(own) == 0:
            continue
        is_chosen = np.zeros(n, dtype=np.bool_)
        _find_neighbours(words, first_site, first_word, m, h, num_neighbours, is_chosen)
        for c in own:
            for d in range(first_carrier[site[c]], first_carrier[site[c] + 1]):
                is_chosen[2 * individual[d]] = True
                is_chosen[2 * individual[d] + 1] = True
        is_chosen[2 * (h // 2)] = False
        is_chosen[2 * (h // 2) + 1] = False
        states = np.flatnonzero(is_chosen)
        where = np.zeros(n, dtype=np.int64)
        where[states] = np.arange(len(states))
        posterior = np.zeros((len(own), len(states)))
        own_times = np.zeros((len(own), len(TIMES)))
        _copy(S, stay, h, states, prior, mu, before[own], posterior, own_times)
        for q in range(len(own)):
            c = own[q]
            start, end = first_carrier[site[c]], first_carrier[site[c] + 1]
            times[c, h % 2] = own_times[q]
            for d in range(start, end):
                if d == c:
                    continue
                for y in range(2):
                    z = offset[c] + 2 * (end - start) * (h % 2) + 2 * (d - start) + y
                    copied[z] = posterior[q, where[2 * individual[d] + y]]


_copy_all = jit.numba_njit(_copy_all, parallel=True)


def _phase_site(copied, age, is_het, prob_error):
    """
    Return the probability that the rare allele is on the first haplotype of each carrier.

    copied is of size (num, 2, num, 2), and holds the probability that each haplotype of a
    carrier copies each haplotype of the others. age is the expected T, of size (num, 2).
    A homozygous carrier has the allele on both, and only matters to the others.
    """
    num = len(is_het)
    hets = np.flatnonzero(is_het)
    c = len(hets)
    result = np.full(num, 0.5)
    if c == 0:
        return result
    # All start with the allele on the first haplotype. Go through the assignments in the
    # order of a Gray code, so that each differs from the one before in a single carrier.
    share = np.zeros((c, 2))
    unshared = np.zeros((c, 2))
    for i in range(c):
        for x in range(2):
            unshared[i, x] = 2 * prob_error * age[hets[i], x] / np.sum(age[hets[i]])
            for d in range(num):
                share[i, x] += copied[hets[i], x, d, 0]
                if not is_het[d]:
                    share[i, x] += copied[hets[i], x, d, 1]
    side = np.zeros(c, dtype=np.int64)
    first = np.zeros(c)
    total = 0.0
    for step in range(1, 2**c + 1):
        weight = 1.0
        for i in range(c):
            x = side[i]
            weight *= unshared[i, x] + share[i, x] * max(0.0, 1 - share[i, 1 - x])
        total += weight
        for i in range(c):
            if side[i] == 0:
                first[i] += weight
        if step == 2**c:
            break
        k = 0
        while (step >> k) & 1 == 0:
            k += 1
        old = side[k]
        side[k] = 1 - old
        for i in range(c):
            for x in range(2):
                p = copied[hets[i], x, hets[k]]
                share[i, x] += np.float64(p[1 - old]) - np.float64(p[old])
    result[hets] = first / total
    return result


_phase_site = jit.numba_njit(_phase_site)


def _phase_all(copied, offset, age, is_het, first_carrier, prob_error, probability):
    for s in numba.prange(len(first_carrier) - 1):
        start, end = first_carrier[s], first_carrier[s + 1]
        num = end - start
        if num == 0:
            continue
        block = copied[offset[start] : offset[start] + 4 * num**2]
        probability[start:end] = _phase_site(
            block.reshape((num, 2, num, 2)),
            age[start:end],
            is_het[start:end],
            prob_error,
        )


_phase_all = jit.numba_njit(_phase_all, parallel=True)


def _phase_round(S, position, rare, rare_position, settings):
    """
    Phase some of the variants onto a scaffold.

    :param numpy.ndarray S: The haplotypes of the scaffold.
    :param numpy.ndarray position: Genetic position of each scaffold site, in Morgans.
    :param numpy.ndarray rare: The number of rare alleles of each individual at each of the
        variants to phase.
    :param numpy.ndarray rare_position: For each variant, the number of scaffold sites
        before it.
    :return: The variant, individual, and probability of each heterozygote.
    """
    mu, prob_error, num_neighbours, grid_spacing = settings
    num_variants, num_individuals = rare.shape
    S = np.ascontiguousarray(S)
    distance = np.diff(position, prepend=position[0])
    stay = np.exp(-2 * distance[:, np.newaxis] * TIMES)
    grid = np.arange(position[0] + grid_spacing / 2, position[-1], grid_spacing)
    grid = np.unique(np.searchsorted(position, grid))
    if len(grid) == 0:
        grid = np.array([len(position) // 2])
    packed = _pack(S, grid)

    # Everything that follows has the carriers in order of variant, and then individual.
    site, individual = np.nonzero(rare)
    is_het = rare[site, individual] == 1
    num_carriers = np.bincount(site, minlength=num_variants)
    first_carrier = np.append(0, np.cumsum(num_carriers))
    offset = np.append(0, np.cumsum(4 * num_carriers[site]))
    hets = np.flatnonzero(is_het)
    hets = hets[np.argsort(individual[hets], kind="stable")]
    first_het = np.searchsorted(individual[hets], np.arange(num_individuals + 1))
    copied = np.zeros(offset[-1], dtype=np.float32)
    times = np.zeros((len(site), 2, len(TIMES)), dtype=np.float32)

    def run(prior, haplotypes):
        _copy_all(
            S,
            stay,
            packed,
            num_neighbours,
            prior,
            mu,
            haplotypes,
            hets,
            first_het,
            rare_position[site],
            site,
            individual,
            first_carrier,
            offset,
            copied,
            times,
        )

    prior = np.full(len(TIMES), 1 / len(TIMES))
    has_het = np.repeat(np.diff(first_het) > 0, 2)
    haplotypes = np.random.default_rng(1).permutation(np.flatnonzero(has_het))
    for _ in range(NUM_ITERATIONS_EM):
        times[:] = 0
        run(prior, haplotypes[:NUM_HAPLOTYPES_EM])
        prior = np.sum(times, axis=(0, 1), dtype=float)
        prior /= np.sum(prior)
    run(prior, np.sort(haplotypes))

    probability = np.zeros(len(site))
    age = times.astype(float) @ TIMES
    _phase_all(copied, offset, age, is_het, first_carrier, prob_error, probability)
    return site[is_het], individual[is_het], probability[is_het]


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
    num_neighbours=10,
    grid_spacing=0.05,
):
    """
    Phase the rare variants of a cohort of unrelated individuals, given its common variants
    already phased, for example by SHAPEIT5 or Beagle.

    All carriers of a variant are phased together, using which of their haplotypes copy
    from each other along the scaffold. If there is only one, its phase comes from the ages of
    the closest ancestors of its two haplotypes. This is often close to a coin toss, and the
    probabilities say so. See the comments at the top of this module for the model.

    The time taken grows with the square of the number of individuals. It runs in parallel,
    see numba.set_num_threads.

    :param numpy.ndarray genotypes: Unphased genotypes of size (m, n), as 0, 1, 2, or
        MISSING. They are only used at the sites that are not in the scaffold.
    :param numpy.ndarray scaffold: Phased haplotypes of size (m, 2n), with alleles 0 and 1.
        Haplotypes 2i and 2i + 1 are from individual i. At the sites to phase, all of them
        must be MISSING. These can have at most 20 heterozygotes each.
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
    is_scaffold = np.all(H != core.MISSING, axis=1)
    if np.any(H[~is_scaffold] != core.MISSING):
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

    copies = np.sum(H == 1, axis=1)
    copies_both = np.sum(H != core.MISSING, axis=1)
    to_phase = np.flatnonzero(~is_scaffold)
    unphased = g[to_phase]
    copies[to_phase] = np.sum(np.maximum(unphased, 0), axis=1)
    copies_both[to_phase] = 2 * np.sum(unphased != core.MISSING, axis=1)
    rare_allele = np.where(2 * copies > copies_both, 0, 1).astype(np.int8)
    copies = np.minimum(copies, copies_both - copies)
    if np.any(np.sum(unphased == 1, axis=1) > MAX_CARRIERS):
        raise ValueError(
            f"Sites with over {MAX_CARRIERS} heterozygotes must be in the scaffold."
        )
    # Homozygotes and missing genotypes have nothing to phase.
    H[to_phase, ::2] = np.where(unphased == core.MISSING, core.MISSING, unphased // 2)
    H[to_phase, 1::2] = H[to_phase, ::2]

    result = []
    is_done = is_scaffold.copy()
    # Only these have anything to phase.
    has_het = np.zeros(m, dtype=bool)
    has_het[to_phase] = np.any(unphased == 1, axis=1)
    is_done |= ~has_het
    for least in min_copies:
        sites = np.flatnonzero(~is_done & (copies >= least))
        if len(sites) == 0:
            continue
        index = np.flatnonzero(is_scaffold)
        flip = rare_allele[sites, np.newaxis] == 0
        rare = np.where(flip, 2 - g[sites], g[sites])
        rare[g[sites] == core.MISSING] = 0
        # Sites phased in the rounds before can have missing genotypes. Take these to be of
        # the common allele.
        S = H[index]
        S = np.where(S == core.MISSING, 1 - rare_allele[index, np.newaxis], S)
        k, i, p = _phase_round(
            S, position[index], rare, np.searchsorted(index, sites), settings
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
    return PhaseCarriersResult(
        haplotypes=H,
        rare_allele=rare_allele,
        site=site[order],
        individual=individual[order],
        probability=probability[order],
    )
