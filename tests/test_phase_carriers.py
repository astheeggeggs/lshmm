"""Test the phasing of rare variants against a direct implementation of the same model."""

import importlib
import itertools

import msprime
import numpy as np
import pytest

import lshmm
import lshmm.core as core

# The function has the same name as the module.
module = importlib.import_module("lshmm.phase_carriers")

MISSING = core.MISSING
TIMES = module.TIMES


def simulate(seed, num_individuals=30, length=3e5):
    ts = msprime.sim_ancestry(
        num_individuals,
        population_size=1e4,
        sequence_length=length,
        recombination_rate=1e-8,
        random_seed=seed,
    )
    ts = msprime.sim_mutations(
        ts, rate=2e-8, model=msprime.BinaryMutationModel(), random_seed=seed
    )
    H = ts.genotype_matrix().astype(np.int8)
    is_variable = np.min(H, axis=1) != np.max(H, axis=1)
    return H[is_variable], ts.tables.sites.position[is_variable] * 1e-6


def get_copies(H):
    copies = np.sum(H == 1, axis=1)
    return np.minimum(copies, H.shape[1] - copies)


def hide_rare(H, min_copies):
    """Return the genotypes, and the haplotypes with the rare variants MISSING."""
    scaffold = H.copy()
    scaffold[get_copies(H) < min_copies] = MISSING
    return H[:, ::2] + H[:, 1::2], scaffold


def copying_posterior(S, position, h, before, prior, mu, blocks=None):
    """
    Return the posterior of T and the haplotype copied by h, just before a scaffold site,
    using full transition matrices, with all haplotypes of other individuals as states.
    Recombinations can be at any point between the sites.

    If given, blocks maps the first site of each block to the haplotypes to copy from in it.
    At the start of a block, those that copy from any other haplotype have to recombine.
    """
    others = np.array([k for k in range(S.shape[1]) if k // 2 != h // 2])
    states = list(itertools.product(range(len(TIMES)), others))
    t = np.array([x[0] for x in states])
    k = np.array([x[1] for x in states])
    arrive = (prior * TIMES / np.sum(prior * TIMES))[t] / len(others)

    def emission(j):
        return np.where(S[j, k] == S[j, h], 1 - mu, mu)

    blocks = {0: others} if blocks is None else blocks
    starts = np.array(sorted(blocks))

    def is_state(j):
        return np.isin(k, blocks[starts[np.searchsorted(starts, j, side="right") - 1]])

    def transition(j):
        d = position[j] - position[j - 1] if j > 0 else 0
        rate = 2 * TIMES[t]
        rates = np.outer(rate, arrive * is_state(j)) - np.diag(rate)
        # The matrix exponential.
        num = 2**20
        return np.linalg.matrix_power(np.eye(len(t)) + rates * d / num, num)

    def change(j):
        keep = is_state(j)
        return np.diag(keep.astype(float)) + np.outer(~keep, arrive * keep)

    f = prior[t] * is_state(0)
    for j in range(before + 1):
        if j in blocks and j > 0:
            f = f @ change(j)
        if j < before:
            f = (f @ transition(j)) * emission(j)
            f /= np.sum(f)
    b = is_state(len(S) - 1).astype(float)
    for j in range(len(S) - 1, before - 1, -1):
        b = transition(j) @ (b * emission(j))
        b /= np.sum(b)
        if j in blocks and j > before:
            b = change(j) @ b
    p = f * b / np.sum(f * b)
    copied = np.zeros(S.shape[1])
    np.add.at(copied, k, p)
    return copied, np.bincount(t, p, minlength=len(TIMES))


def sum_over_assignments(copied, age, is_het, prob_error, log_odds=None):
    """Return the probability that each heterozygote has the allele on haplotype 0."""
    num = len(is_het)
    hets = np.flatnonzero(is_het)
    total = 0
    first = np.zeros(num)
    for sides in itertools.product([0, 1], repeat=len(hets)):
        has_allele = np.repeat(~is_het[:, np.newaxis], 2, axis=1)
        has_allele[hets, sides] = True
        weight = 1
        for i, x in zip(hets, sides):
            c = [np.sum(copied[i, y] * has_allele) for y in range(2)]
            weight *= 2 * prob_error * age[i, x] / np.sum(age[i]) + c[x] * (
                1 - c[1 - x]
            )
            if log_odds is not None:
                weight *= np.exp(log_odds[i] * (x == 0))
        total += weight
        first[hets] += weight * (np.array(sides) == 0)
    return np.where(is_het, first / total, 0.5)


def list_links(copied):
    """Return all the links between carriers, and the probability of each."""
    num = len(copied)
    linked = np.zeros((num, 2, 2 * num - 2), dtype=np.int32)
    values = np.zeros(linked.shape, dtype=np.float32)
    for i in range(num):
        linked[i] = np.delete(np.arange(2 * num), [2 * i, 2 * i + 1])
        values[i] = np.delete(copied[i].reshape((2, -1)), [2 * i, 2 * i + 1], axis=1)
    return linked, values


def simulate_copying(rng, num, concentration=0.2):
    copied = rng.dirichlet(np.full(2 * num + 1, concentration), size=(num, 2))
    copied = copied[:, :, :-1].reshape((num, 2, num, 2))
    for i in range(num):
        copied[i, :, i] = 0
    return copied


class TestPhaseSite:
    @pytest.mark.parametrize("num", [1, 2, 3, 6])
    @pytest.mark.parametrize("num_homs", [0, 1])
    @pytest.mark.parametrize("prob_error", [1e-5, 0.1])
    def test_against_sum(self, num, num_homs, prob_error):
        rng = np.random.default_rng(num)
        num += num_homs
        for _ in range(5):
            copied = simulate_copying(rng, num)
            age = rng.uniform(5, 1000, size=(num, 2))
            is_het = np.arange(num) >= num_homs
            for log_odds in (np.zeros(num), rng.normal(0, 3, size=num)):
                p = module._phase_site(
                    *list_links(copied), age, is_het, prob_error, log_odds
                )
                expected = sum_over_assignments(
                    copied, age, is_het, prob_error, log_odds
                )
                np.testing.assert_allclose(p, expected, atol=1e-5)

    def test_unlinked_groups(self):
        # With no links between groups, each can be phased on its own.
        size, num_groups = 5, 4
        assert size <= module.GROUP_SIZE
        num = size * num_groups
        assert num > module.MAX_EXACT
        rng = np.random.default_rng(1)
        copied = np.zeros((num, 2, num, 2))
        age = rng.uniform(5, 1000, size=(num, 2))
        order = rng.permutation(num)
        expected = np.zeros(num)
        log_odds = rng.normal(0, 2, size=num)
        is_het = np.arange(num) != order[0]
        for i in range(num_groups):
            group = order[i * size : (i + 1) * size]
            x = simulate_copying(rng, size)
            copied[np.ix_(group, [0, 1], group, [0, 1])] = x
            expected[group] = sum_over_assignments(
                x, age[group], is_het[group], 1e-3, log_odds[group]
            )
        p = module._phase_site(*list_links(copied), age, is_het, 1e-3, log_odds)
        np.testing.assert_allclose(p, expected, atol=1e-5)

    def test_linked_groups(self):
        # Each carrier has a haplotype that mostly copies from those of the others with the
        # allele, but the groups are too small to have all of them.
        num = module.MAX_EXACT + 1
        rng = np.random.default_rng(2)
        side = rng.integers(0, 2, size=num)
        copied = simulate_copying(rng, num, 0.05)
        for i in range(num):
            others = np.delete(np.arange(num), i)
            copied[i] *= 0.2
            weights = rng.dirichlet(np.full(num - 1, 0.3))
            copied[i, side[i], others, side[others]] += 0.7 * weights
        age = np.ones((num, 2))
        is_het = np.ones(num, dtype=bool)
        p = module._phase_site(*list_links(copied), age, is_het, 1e-3, np.zeros(num))
        expected = sum_over_assignments(copied, age, is_het, 1e-3)
        np.testing.assert_array_equal(p > 0.5, side == 0)
        np.testing.assert_allclose(p, expected, atol=0.02)

    @pytest.mark.parametrize("num", [module.MAX_EXACT, module.MAX_EXACT + 1, 200])
    def test_ring(self, num):
        # Copying is only between the first haplotypes, in a ring.
        linked = np.full((num, 2, 2), -1, dtype=np.int32)
        copied = np.zeros((num, 2, 2), dtype=np.float32)
        linked[:, 0, 0] = 2 * ((np.arange(num) + 1) % num)
        copied[:, 0, 0] = 0.5
        p = module._phase_site(
            linked, copied, np.ones((num, 2)), np.ones(num, bool), 1e-5, np.zeros(num)
        )
        assert np.all(p > 0.99)

    def test_single_carrier(self):
        copied = np.zeros((1, 2, 1, 2))
        age = np.array([[30.0, 10.0]])
        for log_odds, expected in ((0, 0.75), (np.log(5), 15 / 16)):
            p = module._phase_site(
                *list_links(copied), age, np.array([True]), 1e-5, np.array([log_odds])
            )
            np.testing.assert_allclose(p, expected)


class TestBits:
    def test_positions(self):
        rng = np.random.default_rng(1)
        for i in range(64):
            for j in range(i, 64):
                x = (1 << i) | (1 << j)
                between = int(rng.integers(0, 2**63)) & ((1 << j) - (1 << i))
                x = np.uint64(x | between)
                assert module._find_lowest(x) == i
                assert module._find_highest(x) == j


def find_match(S, h, k, site):
    """The second mismatch on each side of a site, or the ends."""
    diffs = np.flatnonzero(S[:, k] != S[:, h])
    left = np.append([-1, -1], diffs[diffs < site])[-2]
    right = np.append(diffs[diffs >= site], [len(S), len(S)])[1]
    return left, right


class TestFindNeighbours:
    def simulate(self, n):
        rng = np.random.default_rng(2)
        return (rng.random((300, n)) < 0.05).astype(np.int8)

    @pytest.mark.parametrize("grid", [[100], [63, 64, 200], [30, 31, 150, 299], [300]])
    def test_order(self, grid):
        S = self.simulate(20)
        order, rank = module._sort_haplotypes(S, np.array(grid))
        for i, j in enumerate(grid):
            np.testing.assert_array_equal(order[0, i], np.lexsort(S[:j]))
            after = np.lexsort(S[j:][::-1]) if j < len(S) else np.arange(20)
            np.testing.assert_array_equal(order[1, i], after)
            for d in range(2):
                np.testing.assert_array_equal(rank[d, i, order[d, i]], np.arange(20))

    def test_find_match(self):
        S = self.simulate(6)
        words, first_site, _ = module._pack(S, np.array([70, 100]))
        for h, k in itertools.permutations(range(6), 2):
            for site in [0, 1, 63, 64, 69, 70, 71, 99, 100, 250, 299, 300]:
                w, bit = module._find_word(first_site, site)
                match = module._find_match(words, first_site, h, k, w, bit)
                assert match == find_match(S, h, k, site)

    @pytest.mark.parametrize("grid", [[100], [63, 64, 200], [30, 31, 150, 299], [300]])
    @pytest.mark.parametrize("num", [1, 4, 100])
    def test_against_direct(self, grid, num):
        # With this few haplotypes, all of them are candidates.
        n = 8
        assert n <= module.SEARCH_DEPTH + 1
        S = self.simulate(n)
        grid = np.array(grid)
        words, first_site, _ = module._pack(S, grid)
        order = module._sort_haplotypes(S, grid)
        for h in range(4):
            result = module._find_neighbours(words, first_site, grid, *order, h, num)
            for i, j in enumerate(grid):
                matches = {
                    k: find_match(S, h, k, j) for k in range(n) if k // 2 != h // 2
                }
                lengths = sorted([y - x for x, y in matches.values()], reverse=True)
                num_found = min(num, n - 2)
                k = result[i, :num_found, 0]
                assert len(np.unique(k)) == num_found
                for q in range(num_found):
                    assert tuple(result[i, q, 1:]) == matches[k[q]]
                    assert result[i, q, 2] - result[i, q, 1] == lengths[q]
                assert np.all(result[i, num_found:, 0] == -1)

    def test_long_matches_found(self):
        S, _ = simulate(1, num_individuals=200, length=1e6)
        S = S[get_copies(S) >= 4]
        grid = np.arange(50, len(S), 100)
        words, first_site, _ = module._pack(S, grid)
        order = module._sort_haplotypes(S, grid)
        found, longest = 0, 0
        for h in range(0, 400, 40):
            result = module._find_neighbours(words, first_site, grid, *order, h, 5)
            found += np.sum(result[:, :, 2] - result[:, :, 1])
            for j in grid:
                matches = [
                    find_match(S, h, k, j) for k in range(400) if k // 2 != h // 2
                ]
                longest += np.sum(np.sort([y - x for x, y in matches])[-5:])
        assert 0.97 * longest < found <= longest


class TestLinkCarriers:
    def link(self, S, carriers, place):
        grid = np.array([100, 200])
        num = len(carriers)
        width = np.full(num, min(2 * (num - 1), module.MAX_LINKED))
        offset = np.append(0, np.cumsum(2 * width))
        linked = np.zeros(offset[-1], dtype=np.int32)
        _, rank = module._sort_haplotypes(S, grid)
        block = np.searchsorted(grid, [place], side="right")
        module._link_carriers(
            rank, block, np.array([0, num]), carriers, offset, width, linked
        )
        return linked.reshape((2 * num, -1))

    def test_few_carriers(self):
        S = (np.random.default_rng(1).random((300, 100)) < 0.05).astype(np.int8)
        linked = self.link(S, np.array([3, 5, 20]), 120)
        for z in range(6):
            expected = np.delete(np.arange(6), [z // 2 * 2, z // 2 * 2 + 1])
            np.testing.assert_array_equal(linked[z], expected)

    @pytest.mark.parametrize("place", [0, 100, 150, 299, 300])
    def test_many_carriers(self, place):
        rng = np.random.default_rng(1)
        S = (rng.random((300, 200)) < 0.05).astype(np.int8)
        carriers = np.sort(rng.choice(100, 60, replace=False))
        # A haplotype of the first carrier is the same as one of another.
        S[:, 2 * carriers[0]] = S[:, 2 * carriers[7] + 1]
        linked = self.link(S, carriers, place)
        assert linked.shape[1] == module.MAX_LINKED
        for z in range(120):
            found = linked[z][linked[z] >= 0]
            assert len(np.unique(found)) == len(found) >= module.MAX_LINKED // 4
            assert np.all((found // 2 != z // 2) & (found < 120))
        assert 15 in linked[0]
        assert 0 in linked[15]


class TestListStates:
    def test_against_direct(self):
        rng = np.random.default_rng(1)
        S = np.zeros((300, 10), dtype=np.int8)
        starts = [0, 10, 100, 101, 250]
        _, first_site, first_word = module._pack(S, np.array(starts[1:]))
        ends = np.append(starts[1:], 300)
        for num in [1, 5, 50]:
            matches = np.zeros((num, 3), dtype=np.int64)
            matches[:, 0] = rng.integers(0, 10, num)
            matches[:, 1:] = np.sort(rng.integers(-1, 301, (num, 2)), axis=1)
            states, first_state = module._list_states(matches, first_site, first_word)
            assert len(first_state) == 6
            for b in range(5):
                overlaps = (matches[:, 1] < ends[b]) & (matches[:, 2] >= starts[b])
                # Those that end after the last site are in the last block.
                overlaps |= (b == 4) & (matches[:, 1] == 300)
                np.testing.assert_array_equal(
                    states[first_state[b] : first_state[b + 1]],
                    np.unique(matches[overlaps, 0]),
                )


class TestCopy:
    def copy(self, H, position, h, blocks, prior, before):
        starts = np.array(sorted(blocks))
        words, first_site, first_word = module._pack(H, starts[1:])
        states = np.concatenate([blocks[j] for j in starts])
        first_state = np.append(0, np.cumsum([len(blocks[j]) for j in starts]))
        block = np.searchsorted(starts, before, side="right") - 1
        own = [blocks[starts[i]] for i in block]
        first_posterior = np.append(0, np.cumsum([len(x) for x in own]))
        posterior = np.zeros(first_posterior[-1], dtype=np.float32)
        times = np.zeros((len(before), len(TIMES)))
        module._copy(
            words,
            first_site,
            first_word,
            position,
            h,
            states,
            first_state,
            prior,
            1e-2,
            before,
            block,
            posterior,
            first_posterior,
            times,
        )
        for i, j in enumerate(before):
            c, t = copying_posterior(H, position, h, j, prior, 1e-2, blocks)
            found = posterior[first_posterior[i] : first_posterior[i + 1]]
            np.testing.assert_allclose(found, c[own[i]], atol=1e-4)
            np.testing.assert_allclose(times[i], t, atol=1e-4)

    def simulate(self):
        H, position = simulate(1, num_individuals=4)
        H, position = H[:25], position[:25] / 100
        H[[2, 3, 10, 11, 12, 22, 23, 24]] = 0  # Nothing differs at these.
        prior = np.random.default_rng(1).dirichlet(np.ones(len(TIMES)))
        return H, position, prior

    @pytest.mark.parametrize("h", [0, 3])
    @pytest.mark.parametrize("starts", [[0], [0, 4, 5, 11, 20]])
    def test_all_haplotypes(self, h, starts):
        H, position, prior = self.simulate()
        states = np.array([k for k in range(8) if k // 2 != h // 2])
        blocks = {j: states for j in starts}
        before = np.array([0, 4, 20, 25])
        self.copy(H, position, h, blocks, prior, before)

    def test_changing_haplotypes(self):
        H, position, prior = self.simulate()
        blocks = {0: [2, 3, 6], 4: [3, 4, 5, 6], 5: [2, 3], 11: [5, 7], 20: [2, 5]}
        blocks = {j: np.array(x) for j, x in blocks.items()}
        before = np.array([0, 3, 4, 5, 8, 11, 15, 20, 24, 25])
        self.copy(H, position, 0, blocks, prior, before)


class TestPhaseCarriers:
    def test_against_direct(self, monkeypatch):
        # No estimation, a single round, and all haplotypes as states everywhere.
        monkeypatch.setattr(module, "NUM_ITERATIONS_EM", 0)
        H, cm = simulate(2, num_individuals=4, length=2e5)
        g, scaffold = hide_rare(H, 3)
        result = lshmm.phase_carriers(
            g,
            scaffold,
            cm,
            prob_mutation=1e-2,
            prob_error=1e-3,
            min_copies=(1,),
            num_neighbours=8,
            grid_spacing=100,
        )
        index = np.flatnonzero(scaffold[:, 0] != MISSING)
        S = H[index]
        prior = np.full(len(TIMES), 1 / len(TIMES))
        num_tested = 0
        for j in np.flatnonzero(scaffold[:, 0] == MISSING):
            rare = g[j] if np.sum(g[j]) <= 4 else 2 - g[j]
            carriers = np.flatnonzero(rare)
            is_het = rare[carriers] == 1
            num = len(carriers)
            copied = np.zeros((num, 2, num, 2))
            age = np.zeros((num, 2))
            for a, i in enumerate(carriers):
                for x in range(2):
                    c, t = copying_posterior(
                        S,
                        cm[index] / 100,
                        2 * i + x,
                        np.searchsorted(index, j),
                        prior,
                        1e-2,
                    )
                    copied[a, x] = c.reshape((-1, 2))[carriers]
                    age[a, x] = t @ TIMES
            expected = sum_over_assignments(copied, age, is_het, 1e-3)
            keep = result.site == j
            np.testing.assert_array_equal(result.individual[keep], carriers[is_het])
            np.testing.assert_allclose(
                result.probability[keep], expected[is_het], atol=5e-4
            )
            num_tested += num > 1
        assert num_tested >= 5

    def test_output(self):
        H, cm = simulate(3)
        g, scaffold = hide_rare(H, 6)
        before = scaffold.copy()
        result = lshmm.phase_carriers(g, scaffold, cm)
        np.testing.assert_array_equal(scaffold, before)
        X = result.haplotypes
        np.testing.assert_array_equal(X[:, ::2] + X[:, 1::2], g)
        is_scaffold = scaffold[:, 0] != MISSING
        np.testing.assert_array_equal(X[is_scaffold], H[is_scaffold])
        site, individual = np.nonzero((g == 1) & ~is_scaffold[:, np.newaxis])
        np.testing.assert_array_equal(result.site, site)
        np.testing.assert_array_equal(result.individual, individual)
        assert np.all((result.probability >= 0) & (result.probability <= 1))
        is_first = X[site, 2 * individual] == result.rare_allele[site]
        np.testing.assert_array_equal(is_first, result.probability > 0.5)

    def test_accuracy(self):
        H, cm = simulate(4, num_individuals=100, length=1e6)
        g, scaffold = hide_rare(H, 6)
        result = lshmm.phase_carriers(g, scaffold, cm)
        is_right = (
            result.haplotypes[result.site, 2 * result.individual]
            == H[result.site, 2 * result.individual]
        )
        copies = get_copies(H)[result.site]
        assert np.sum(copies >= 2) > 300
        assert np.mean(is_right[copies >= 2]) > 0.95
        assert np.mean(is_right[copies == 1]) > 0.55

    def test_many_carriers(self):
        H, cm = simulate(4, num_individuals=100, length=1e6)
        g, scaffold = hide_rare(H, 61)
        result = lshmm.phase_carriers(g, scaffold, cm)
        first = result.haplotypes[result.site, 2 * result.individual]
        is_right = first == H[result.site, 2 * result.individual]
        copies = get_copies(H)[result.site]
        assert np.sum(copies > 20) > 1000
        assert np.mean(is_right[copies > 20]) > 0.95

    def test_swapped_alleles(self):
        # With few haplotypes, all are states. The order of a PBWT depends on the alleles.
        H, cm = simulate(5, num_individuals=4)
        g, scaffold = hide_rare(H, 3)
        # Ties for the rare allele can't be phased the same, but those are in the scaffold.
        flip = np.random.default_rng(1).random(len(g)) < 0.5
        g2 = np.where(flip[:, np.newaxis], 2 - g, g)
        scaffold2 = np.where(
            flip[:, np.newaxis] & (scaffold != MISSING), 1 - scaffold, scaffold
        )
        result = lshmm.phase_carriers(g, scaffold, cm, num_neighbours=8)
        result2 = lshmm.phase_carriers(g2, scaffold2, cm, num_neighbours=8)
        np.testing.assert_allclose(result.probability, result2.probability)
        np.testing.assert_array_equal(
            result.haplotypes, np.where(flip[:, np.newaxis], 1, 0) ^ result2.haplotypes
        )

    def test_swapped_haplotypes(self):
        H, cm = simulate(6, num_individuals=4)
        g, scaffold = hide_rare(H, 3)
        # With few haplotypes, all are states and T is estimated from all of them, so the
        # order doesn't matter.
        order = np.arange(8)
        order[2:4] = [3, 2]
        result = lshmm.phase_carriers(g, scaffold, cm, num_neighbours=8)
        result2 = lshmm.phase_carriers(g, scaffold[:, order], cm, num_neighbours=8)
        p = np.where(result.individual == 1, 1 - result.probability, result.probability)
        np.testing.assert_allclose(result2.probability, p, atol=1e-3)

    def test_homozygotes_and_missing(self):
        H, cm = simulate(7)
        g, scaffold = hide_rare(H, 6)
        j = np.flatnonzero(get_copies(H) == 2)[:3]
        g[j[0]] = 0
        g[j[0], [3, 8]] = [2, 1]
        g[j[1]] = 0
        g[j[1], 4] = 2
        g[j[2], np.flatnonzero(g[j[2]] != 1)[:5]] = MISSING
        result = lshmm.phase_carriers(g, scaffold, cm)
        X = result.haplotypes
        np.testing.assert_array_equal(X[j[0], 6:8], [1, 1])
        assert np.sum(X[j[0], 16:18]) == 1
        np.testing.assert_array_equal(result.individual[result.site == j[0]], [8])
        assert j[1] not in result.site
        np.testing.assert_array_equal(X[j[1]], np.repeat(g[j[1]] // 2, 2))
        is_missing = np.repeat(g[j[2]] == MISSING, 2)
        np.testing.assert_array_equal(X[j[2]] == MISSING, is_missing)

    def test_large_gap(self):
        # Nothing differs over a long distance, so many recombinations add up.
        H, cm = simulate(14)
        g, scaffold = hide_rare(H, 6)
        num_sites = 500
        gap = np.zeros((num_sites, H.shape[1]), dtype=np.int8)
        j = len(H) // 2
        g = np.vstack([g[:j], gap[:, ::2], g[j:]])
        scaffold = np.vstack([scaffold[:j], gap, scaffold[j:]])
        positions = cm[j - 1] + np.linspace(0, 100, num_sites)
        cm = np.concatenate([cm[:j], positions, 100 + cm[j:]])
        # Some to phase in the middle of it.
        g[j + num_sites // 2, 3:6] = 1
        scaffold[j + num_sites // 2] = MISSING
        result = lshmm.phase_carriers(g, scaffold, cm)
        assert np.sum(result.site == j + num_sites // 2) == 3
        assert np.all((result.probability >= 0) & (result.probability <= 1))

    def test_no_recombination(self):
        # The genetic map can be flat, where every haplotype has many mismatches.
        H, cm = simulate(15, length=1e6)
        g, scaffold = hide_rare(H, 6)
        scaffold[scaffold[:, 0] != MISSING] = np.random.default_rng(1).permuted(
            scaffold[scaffold[:, 0] != MISSING], axis=1
        )
        result = lshmm.phase_carriers(g, scaffold, np.zeros(len(cm)))
        assert np.all((result.probability >= 0) & (result.probability <= 1))

    def test_nothing_to_phase(self):
        H, cm = simulate(8)
        g = H[:, ::2] + H[:, 1::2]
        result = lshmm.phase_carriers(g, H, cm)
        np.testing.assert_array_equal(result.haplotypes, H)
        assert len(result.site) == len(result.probability) == 0
        individual = 0
        sites = np.flatnonzero(g[:, individual] == 1)[:2]
        assert result.trans_probability(individual, *sites) in [0, 1]

    @pytest.mark.parametrize("num_individuals", [2, 3])
    def test_small(self, num_individuals):
        H, cm = simulate(9, num_individuals=num_individuals)
        g, scaffold = hide_rare(H, 2)
        result = lshmm.phase_carriers(g, scaffold, cm)
        X = result.haplotypes
        np.testing.assert_array_equal(X[:, ::2] + X[:, 1::2], g)

    def test_single_scaffold_site(self):
        H, cm = simulate(10)
        g, scaffold = hide_rare(H, 6)
        keep = np.flatnonzero(scaffold[:, 0] != MISSING)[3]
        rare = get_copies(H) < 6
        rare[keep] = True
        result = lshmm.phase_carriers(g[rare], scaffold[rare], cm[rare])
        X = result.haplotypes
        np.testing.assert_array_equal(X[:, ::2] + X[:, 1::2], g[rare])
        assert np.all(np.isfinite(result.probability))


class TestTransProbability:
    def test_against_definition(self):
        H, cm = simulate(11)
        g, scaffold = hide_rare(H, 6)
        result = lshmm.phase_carriers(g, scaffold, cm)
        p = np.full(g.shape, np.nan)
        for j, i in np.argwhere(g == 1):
            p[j, i] = H[j, 2 * i] == result.rare_allele[j]
        p[result.site, result.individual] = result.probability
        i = 7
        sites = np.flatnonzero(g[:, i] == 1)
        a, b = np.array(list(itertools.combinations(sites, 2))).T
        trans = result.trans_probability(i, a, b)
        x, y = p[a, i], p[b, i]
        np.testing.assert_allclose(trans, x * (1 - y) + y * (1 - x))
        assert result.trans_probability(i, a[0], b[0]) == trans[0]

    def test_homozygous(self):
        H, cm = simulate(12)
        g, scaffold = hide_rare(H, 6)
        result = lshmm.phase_carriers(g, scaffold, cm)
        het = np.flatnonzero(g[:, 0] == 1)[0]
        hom = np.flatnonzero(g[:, 0] != 1)[0]
        with pytest.raises(ValueError, match="heterozygous"):
            result.trans_probability(0, het, hom)


class TestErrors:
    def get_inputs(self):
        H, cm = simulate(13)
        g, scaffold = hide_rare(H, 6)
        return g, scaffold, cm

    def test_partly_phased_site(self):
        g, scaffold, cm = self.get_inputs()
        j = np.flatnonzero(scaffold[:, 0] == MISSING)[0]
        scaffold[j, 0] = 1
        with pytest.raises(ValueError, match="either phased or MISSING"):
            lshmm.phase_carriers(g, scaffold, cm)

    def test_no_scaffold(self):
        g, scaffold, cm = self.get_inputs()
        with pytest.raises(ValueError, match="at least one site"):
            lshmm.phase_carriers(g, np.full_like(scaffold, MISSING), cm)

    def test_shapes(self):
        g, scaffold, cm = self.get_inputs()
        with pytest.raises(ValueError, match="Genotypes"):
            lshmm.phase_carriers(g[0], scaffold, cm)
        with pytest.raises(ValueError, match="Scaffold"):
            lshmm.phase_carriers(g, scaffold[:, 1:], cm)
        with pytest.raises(ValueError, match="Genetic position"):
            lshmm.phase_carriers(g, scaffold, cm[1:])

    def test_values(self):
        g, scaffold, cm = self.get_inputs()
        j = np.flatnonzero(scaffold[:, 0] == MISSING)[0]
        g[j, 0] = 3
        with pytest.raises(ValueError, match="Genotypes"):
            lshmm.phase_carriers(g, scaffold, cm)
        g[j, 0] = 0
        scaffold[scaffold == 1] = 2
        with pytest.raises(ValueError, match="Scaffold"):
            lshmm.phase_carriers(g, scaffold, cm)

    def test_order(self):
        g, scaffold, cm = self.get_inputs()
        with pytest.raises(ValueError, match="increasing"):
            lshmm.phase_carriers(g, scaffold, cm[::-1])

    @pytest.mark.parametrize("min_copies", [(), (6, 3), (3, 6, 1), (3, 3, 1)])
    def test_min_copies(self, min_copies):
        with pytest.raises(ValueError, match="copies"):
            lshmm.phase_carriers(*self.get_inputs(), min_copies=min_copies)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"prob_mutation": 0},
            {"prob_error": 1},
            {"num_neighbours": 0},
            {"grid_spacing": 0},
        ],
    )
    def test_parameters(self, kwargs):
        with pytest.raises(ValueError, match="must be"):
            lshmm.phase_carriers(*self.get_inputs(), **kwargs)
