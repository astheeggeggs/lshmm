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


def copying_posterior(S, position, h, before, prior, mu):
    """
    Return the posterior of T and the haplotype copied by h, just before a scaffold site,
    using full transition matrices, with all haplotypes of other individuals as states.
    """
    others = np.array([k for k in range(S.shape[1]) if k // 2 != h // 2])
    states = list(itertools.product(range(len(TIMES)), others))
    t = np.array([x[0] for x in states])
    k = np.array([x[1] for x in states])
    arrive = (prior * TIMES / np.sum(prior * TIMES))[t] / len(others)

    def emission(j):
        return np.where(S[j, k] == S[j, h], 1 - mu, mu)

    def transition(j):
        d = position[j] - position[j - 1] if j > 0 else 0
        stay = np.exp(-2 * TIMES[t] * d)
        return np.diag(stay) + np.outer(1 - stay, arrive)

    f = prior[t] / len(others)
    for j in range(before):
        f = (f @ transition(j)) * emission(j)
        f /= np.sum(f)
    b = np.ones(len(states))
    for j in range(len(S) - 1, before - 1, -1):
        b = transition(j) @ (b * emission(j))
        b /= np.sum(b)
    p = f * b / np.sum(f * b)
    copied = np.zeros(S.shape[1])
    np.add.at(copied, k, p)
    return copied, np.bincount(t, p, minlength=len(TIMES))


def sum_over_assignments(copied, age, is_het, prob_error):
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
        total += weight
        first[hets] += weight * (np.array(sides) == 0)
    return np.where(is_het, first / total, 0.5)


class TestPhaseSite:
    @pytest.mark.parametrize("num", [1, 2, 3, 6])
    @pytest.mark.parametrize("num_homs", [0, 1])
    @pytest.mark.parametrize("prob_error", [1e-5, 0.1])
    def test_against_sum(self, num, num_homs, prob_error):
        rng = np.random.default_rng(num)
        num += num_homs
        for _ in range(5):
            copied = rng.dirichlet(np.full(2 * num + 1, 0.2), size=(num, 2))
            copied = copied[:, :, :-1].reshape((num, 2, num, 2))
            for i in range(num):
                copied[i, :, i] = 0
            age = rng.uniform(5, 1000, size=(num, 2))
            is_het = np.arange(num) >= num_homs
            p = module._phase_site(copied.astype(np.float32), age, is_het, prob_error)
            expected = sum_over_assignments(copied, age, is_het, prob_error)
            np.testing.assert_allclose(p, expected, atol=1e-5)

    def test_max_carriers(self):
        # Copying is only between the first haplotypes, in a ring.
        num = module.MAX_CARRIERS
        copied = np.zeros((num, 2, num, 2), dtype=np.float32)
        for i in range(num):
            copied[i, 0, (i + 1) % num, 0] = 0.5
        p = module._phase_site(copied, np.ones((num, 2)), np.ones(num, bool), 1e-5)
        assert np.all(p > 0.99)

    def test_single_carrier(self):
        copied = np.zeros((1, 2, 1, 2), dtype=np.float32)
        age = np.array([[30.0, 10.0]])
        p = module._phase_site(copied, age, np.array([True]), 1e-5)
        np.testing.assert_allclose(p, 0.75)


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


class TestNeighbours:
    def get_longest(self, S, grid, h, num):
        expected = np.zeros(S.shape[1], dtype=bool)
        m, n = S.shape
        for j in grid:
            lengths = []
            for k in range(n):
                diffs = np.flatnonzero(S[:, k] != S[:, h])
                left = np.append([-1, -1], diffs[diffs < j])[-2]
                right = np.append(diffs[diffs >= j], [m, m])[1]
                lengths.append(right - left if k // 2 != h // 2 else -1)
            order = np.argsort(-np.array(lengths), kind="stable")
            expected[order[: min(num, n - 2)]] = True
        return expected

    @pytest.mark.parametrize("grid", [[100], [0, 63, 64, 200], [30, 31, 150, 299]])
    @pytest.mark.parametrize("num", [1, 4, 100])
    def test_against_direct(self, grid, num):
        rng = np.random.default_rng(2)
        S = (rng.random((300, 20)) < 0.05).astype(np.int8)
        grid = np.array(grid)
        packed = module._pack(S, grid)
        for h in range(4):
            is_chosen = np.zeros(20, dtype=bool)
            module._find_neighbours(*packed, 300, h, num, is_chosen)
            expected = self.get_longest(S, grid, h, num)
            np.testing.assert_array_equal(is_chosen, expected)


class TestCopy:
    @pytest.mark.parametrize("h", [0, 3])
    def test_against_transition_matrices(self, h):
        H, position = simulate(1, num_individuals=4)
        H, position = H[:25], position[:25] / 100
        H[[2, 3, 10, 11, 12, 22, 23, 24]] = 0  # Nothing differs at these.
        prior = np.random.default_rng(1).dirichlet(np.ones(len(TIMES)))
        states = np.array([k for k in range(8) if k // 2 != h // 2])
        before = np.array([0, 4, 4, 20, 25])
        posterior = np.zeros((len(before), len(states)))
        times = np.zeros((len(before), len(TIMES)))
        distance = np.diff(position, prepend=position[0])
        stay = np.exp(-2 * distance[:, np.newaxis] * TIMES)
        module._copy(H, stay, h, states, prior, 1e-2, before, posterior, times)
        for i, j in enumerate(before):
            c, t = copying_posterior(H, position, h, j, prior, 1e-2)
            np.testing.assert_allclose(posterior[i], c[states], atol=1e-5)
            np.testing.assert_allclose(times[i], t, atol=1e-5)


class TestPhaseCarriers:
    def test_against_direct(self, monkeypatch):
        # No estimation, a single round, and all haplotypes as states.
        monkeypatch.setattr(module, "NUM_ITERATIONS_EM", 0)
        H, cm = simulate(2, num_individuals=6, length=1e5)
        g, scaffold = hide_rare(H, 3)
        result = lshmm.phase_carriers(
            g,
            scaffold,
            cm,
            prob_mutation=1e-2,
            prob_error=1e-3,
            min_copies=(1,),
            num_neighbours=12,
        )
        index = np.flatnonzero(scaffold[:, 0] != MISSING)
        S = H[index]
        prior = np.full(len(TIMES), 1 / len(TIMES))
        num_tested = 0
        for j in np.flatnonzero(scaffold[:, 0] == MISSING):
            rare = g[j] if np.sum(g[j]) <= 6 else 2 - g[j]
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
                result.probability[keep], expected[is_het], atol=1e-4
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

    def test_swapped_alleles(self):
        H, cm = simulate(5)
        g, scaffold = hide_rare(H, 6)
        # Ties for the rare allele can't be phased the same, but those are in the scaffold.
        flip = np.random.default_rng(1).random(len(g)) < 0.5
        g2 = np.where(flip[:, np.newaxis], 2 - g, g)
        scaffold2 = np.where(
            flip[:, np.newaxis] & (scaffold != MISSING), 1 - scaffold, scaffold
        )
        result = lshmm.phase_carriers(g, scaffold, cm)
        result2 = lshmm.phase_carriers(g2, scaffold2, cm)
        np.testing.assert_allclose(result.probability, result2.probability)
        np.testing.assert_array_equal(
            result.haplotypes, np.where(flip[:, np.newaxis], 1, 0) ^ result2.haplotypes
        )

    def test_swapped_haplotypes(self):
        H, cm = simulate(6)
        g, scaffold = hide_rare(H, 6)
        # With few haplotypes, all are states and T is estimated from all of them, so the
        # order doesn't matter.
        order = np.arange(60)
        order[10:12] = [11, 10]
        result = lshmm.phase_carriers(g, scaffold, cm, num_neighbours=60)
        result2 = lshmm.phase_carriers(g, scaffold[:, order], cm, num_neighbours=60)
        p = np.where(result.individual == 5, 1 - result.probability, result.probability)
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

    def test_too_many_carriers(self):
        g, scaffold, cm = self.get_inputs()
        j = np.flatnonzero(scaffold[:, 0] == MISSING)[0]
        g[j] = 0
        g[j, :21] = 1
        with pytest.raises(ValueError, match="over 20"):
            lshmm.phase_carriers(g, scaffold, cm)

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
