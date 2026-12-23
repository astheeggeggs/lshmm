"""Test scaffold_switches."""

import importlib

import numpy as np
import pytest

import lshmm

from .test_phase_carriers import hide_rare, simulate

# The function has the same name as the module.
module = importlib.import_module("lshmm.scaffold_switches")


def get_likelihood(S, states, h, stay, mu):
    """The likelihood of a haplotype under the haploid Li & Stephens model."""
    n = len(states)
    f = np.full(n, 1 / n)
    for j in range(len(h)):
        if j > 0:
            f = f * stay[j] + np.sum(f) * (1 - stay[j]) / n
        f = f * np.where(S[j, states] == h[j], 1 - mu, mu)
    return np.sum(f)


def swap(H, individual, start, end=None):
    """Swap the haplotypes of an individual from one site up to another."""
    H = H.copy()
    pair = [2 * individual, 2 * individual + 1]
    H[start:end, pair] = H[start:end, pair[::-1]]
    return H


@pytest.fixture(scope="module")
def cohort():
    H, cm = simulate(1, num_individuals=100, length=1e6)
    genotypes, scaffold = hide_rare(H, 5)
    return genotypes, scaffold, cm


class TestCompareSwitches:
    @pytest.mark.parametrize("seed", range(3))
    def test_copying(self, seed):
        rng = np.random.default_rng(seed)
        m, n = 12, 8
        S = rng.integers(0, 2, (m, n)).astype(np.int8)
        H = S[:, :2].copy()
        states = np.arange(2, n)
        stay = rng.uniform(0.5, 1, m)
        hets = np.flatnonzero(H[:, 0] != H[:, 1])
        result = np.zeros(len(hets))
        module._compare_switches(S, states, hets, stay, 0.01, H, result)

        def get_both(H):
            h = [get_likelihood(S, states, H[:, x], stay, 0.01) for x in range(2)]
            return np.log(h[0] * h[1])

        expected = [get_both(swap(H, 0, j)) - get_both(H) for j in hets]
        np.testing.assert_allclose(result, expected, atol=1e-10)

    @pytest.mark.parametrize("seed", range(3))
    def test_reads(self, seed):
        rng = np.random.default_rng(seed)
        num_hets, e = 8, 0.02
        het, log_ratio, start = [], [], [0]
        for _ in range(10):
            k = np.sort(rng.choice(num_hets, rng.integers(2, 5), replace=False))
            het.extend(k)
            log_ratio.extend(rng.normal(0, 4, len(k)))
            start.append(len(het))
        het, log_ratio, start = np.array(het), np.array(log_ratio), np.array(start)
        sign = rng.choice([-1.0, 1.0], num_hets)

        def get_total(sign):
            total = 0
            for a, b in zip(start[:-1], start[1:]):
                x = log_ratio[a:b] / 2
                p = np.cosh(np.sum(sign[het[a:b]] * x)) / np.prod(np.cosh(x))
                total += np.log((1 - e) * p + e)
            return total

        result = np.zeros(num_hets)
        module._compare_switches_reads(start, het, log_ratio, sign, e, result)
        for j in range(num_hets):
            swapped = np.where(np.arange(num_hets) >= j, -sign, sign)
            expected = get_total(swapped) - get_total(sign)
            np.testing.assert_allclose(result[j], expected, atol=1e-10)


class TestScaffoldSwitches:
    def test_shape(self, cohort):
        _, scaffold, cm = cohort
        r = lshmm.scaffold_switches(scaffold, cm)
        is_het = (scaffold[:, ::2] != scaffold[:, 1::2]).T
        individual, site = np.nonzero(is_het)
        np.testing.assert_array_equal(r.individual, individual)
        np.testing.assert_array_equal(r.site, site)
        assert np.all((r.probability >= 0) & (r.probability <= 1))
        is_first = np.diff(individual, prepend=-1) != 0
        np.testing.assert_array_equal(r.probability[is_first], 0)

    def test_finds_switches(self, cohort):
        # Swap each of some individuals from the middle on.
        _, scaffold, cm = cohort
        before = lshmm.scaffold_switches(scaffold, cm)
        H = scaffold
        middle = len(H) // 2
        for i in range(0, 100, 5):
            H = swap(H, i, middle)
        after = lshmm.scaffold_switches(H, cm)
        i = np.arange(0, 100, 5)
        k = np.searchsorted(
            before.individual * len(H) + before.site, i * len(H) + middle
        )
        assert np.mean(after.probability[k]) > 0.4
        assert np.mean(before.probability[k]) < 0.1

    def test_which_haplotype_is_first(self, cohort):
        _, scaffold, cm = cohort
        expected = lshmm.scaffold_switches(scaffold, cm)
        result = lshmm.scaffold_switches(swap(scaffold, 3, 0), cm)
        k = expected.individual == 3
        np.testing.assert_allclose(result.probability[k], expected.probability[k])

    @pytest.mark.parametrize("is_same", [True, False])
    def test_reads(self, cohort, is_same):
        # Reads that agree with the phase of the scaffold between two heterozygotes, or not.
        _, scaffold, cm = cohort
        H = scaffold[:, :2]
        sites = np.flatnonzero(H[:, 0] != H[:, 1])[10:12]
        a = H[sites, 0]
        if not is_same:
            a = np.array([a[0], 1 - a[1]])
        x = np.where(a[:, np.newaxis] == np.arange(2), 0.999, 0.001)
        fragments = [None] * (scaffold.shape[1] // 2)
        g = H[:, 0] + H[:, 1]
        fragments[0] = lshmm.het_fragments([(sites, x)] * 10, g)
        before = lshmm.scaffold_switches(scaffold, cm)
        after = lshmm.scaffold_switches(scaffold, cm, fragments=fragments)
        changed = np.flatnonzero(before.probability != after.probability)
        np.testing.assert_array_equal(changed, [11])
        assert (after.probability[11] < before.probability[11]) == is_same

    def test_fragments_outside_scaffold(self, cohort):
        g, scaffold, cm = cohort
        rare = np.flatnonzero((scaffold[:, 0] == lshmm.core.MISSING) & (g[:, 0] == 1))
        assert len(rare) >= 2
        x = np.array([[0.1, 0.9], [0.9, 0.1]])
        fragments = [None] * g.shape[1]
        fragments[0] = lshmm.het_fragments([(rare[:2], x)], g[:, 0])
        result = lshmm.scaffold_switches(scaffold, cm, fragments=fragments)
        expected = lshmm.scaffold_switches(scaffold, cm)
        np.testing.assert_array_equal(result.probability, expected.probability)

    def test_few_sites(self):
        H = np.array([[0, 1, 0, 1], [0, 1, 1, 0]])
        r = lshmm.scaffold_switches(H, [0, 0])
        np.testing.assert_array_equal(r.site, [0, 1, 0, 1])
        assert np.all(np.isfinite(r.probability))

    def test_no_heterozygotes(self):
        r = lshmm.scaffold_switches(np.zeros((3, 4), dtype=int), [0, 1, 2])
        assert len(r.probability) == 0
        assert r.switch_probability(0, 0, 2) == 0

    def test_errors(self, cohort):
        _, H, cm = cohort
        with pytest.raises(ValueError, match="size"):
            lshmm.scaffold_switches(H[:, :3], cm)
        with pytest.raises(ValueError, match="alleles"):
            lshmm.scaffold_switches(H + 1, cm)
        with pytest.raises(ValueError, match="everyone"):
            bad = H.copy()
            bad[np.flatnonzero(H[:, 0] >= 0)[0], 0] = lshmm.core.MISSING
            lshmm.scaffold_switches(bad, cm)
        with pytest.raises(ValueError, match="at least one site"):
            lshmm.scaffold_switches(np.full((2, 4), lshmm.core.MISSING), [0, 1])
        with pytest.raises(ValueError, match="size m"):
            lshmm.scaffold_switches(H, cm[1:])
        with pytest.raises(ValueError, match="increasing"):
            lshmm.scaffold_switches(H, cm[::-1])
        with pytest.raises(ValueError, match="between 0 and 1"):
            lshmm.scaffold_switches(H, cm, prob_mutation=0)
        with pytest.raises(ValueError, match="positive"):
            lshmm.scaffold_switches(H, cm, num_neighbours=0)
        with pytest.raises(ValueError, match="each individual"):
            lshmm.scaffold_switches(H, cm, fragments=[None])
        with pytest.raises(ValueError, match="rows"):
            x = lshmm.HetFragments(np.array([0, 2]), np.array([0, len(H)]), np.ones(2))
            fragments = [x] + [None] * (H.shape[1] // 2 - 1)
            lshmm.scaffold_switches(H, cm, fragments=fragments)


class TestSwitchProbability:
    def get_example(self):
        return lshmm.ScaffoldSwitchesResult(
            individual=np.array([0, 0, 0, 1, 1]),
            site=np.array([1, 3, 6, 0, 6]),
            probability=np.array([0, 0.1, 0.2, 0, 0.3]),
            genetic_position=np.array([0, 1, 2, 5, 5, 5, 5, 6.0]),
        )

    @pytest.mark.parametrize(
        "individual, site_1, site_2, num",
        [
            (0, 1, 3, 0.1),
            (0, 1, 6, 0.3),
            (0, 0, 7, 0.3),
            (0, 0, 1, 0),
            (0, 1, 2, 0.1 / 4),
            (0, 2, 3, 0.1 * 3 / 4),
            (0, 4, 6, 0.1),  # The map is flat here.
            (0, 2, 2, 0),
            (1, 0, 6, 0.3),
            (1, 1, 7, 0.3 * 4 / 5),
        ],
    )
    def test_against_sum(self, individual, site_1, site_2, num):
        r = self.get_example()
        for sites in ((site_1, site_2), (site_2, site_1)):
            result = r.switch_probability(individual, *sites)
            np.testing.assert_allclose(result, (1 - np.exp(-2 * num)) / 2)

    def test_arrays(self):
        r = self.get_example()
        result = r.switch_probability(np.array([0, 1]), 1, np.array([3, 7]))
        expected = [r.switch_probability(0, 1, 3), r.switch_probability(1, 1, 7)]
        np.testing.assert_array_equal(result, expected)

    def test_trans_probability(self, cohort):
        g, scaffold, cm = cohort
        result = lshmm.phase_carriers(g, scaffold, cm)
        switches = lshmm.scaffold_switches(scaffold, cm)
        k = np.flatnonzero(np.bincount(result.individual) >= 2)[0]
        site = result.site[result.individual == k]
        p = result.trans_probability(k, site[0], site[-1])
        s = switches.switch_probability(k, site[0], site[-1])
        assert s > 0
        q = result.trans_probability(k, site[0], site[-1], switches=switches)
        np.testing.assert_allclose(q, p * (1 - s) + (1 - p) * s)
