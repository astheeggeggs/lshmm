"""Test phase_carriers with the evidence from reads."""

import numpy as np
import pytest

import lshmm

from .test_phase_carriers import get_copies, hide_rare, simulate
from .test_read_links import sum_over_phases

BASE_ERROR = 0.002


def simulate_reads(H, position, seed, depth=30):
    """Read pairs of 2 x 150 bases for all individuals, as HetFragments."""
    rng = np.random.default_rng(seed)
    length = position[-1] + 1
    result = []
    for i in range(H.shape[1] // 2):
        g = H[:, 2 * i] + H[:, 2 * i + 1]
        hets = np.flatnonzero(g == 1)
        fragments = []
        for x in rng.uniform(0, length, int(length * depth / 300)):
            size = max(rng.normal(450, 100), 150)
            j = hets[(position[hets] >= x) & (position[hets] < x + size)]
            j = j[(position[j] < x + 150) | (position[j] >= x + size - 150)]
            if len(j) < 2:
                continue
            a = H[j, 2 * i + rng.integers(2)] ^ (rng.random(len(j)) < BASE_ERROR)
            is_same = a[:, np.newaxis] == np.arange(2)
            fragments.append((j, np.where(is_same, 1 - BASE_ERROR, BASE_ERROR / 3)))
        result.append(lshmm.het_fragments(fragments, g))
    return result


def get_correct(H, result):
    """Return the probability given to the true phase of each heterozygote."""
    is_first = H[result.site, 2 * result.individual] == result.rare_allele[result.site]
    return np.where(is_first, result.probability, 1 - result.probability)


@pytest.fixture(scope="module")
def cohort():
    H, cm = simulate(1, num_individuals=60, length=4e5)
    genotypes, scaffold = hide_rare(H, 5)
    return H, genotypes, scaffold, cm, simulate_reads(H, cm * 1e6, 1)


def get_log_odds(p):
    return np.log(p / (1 - p))


class TestPhaseCarriersReads:
    @pytest.mark.parametrize("use_none", [True, False])
    def test_without_reads(self, cohort, use_none):
        _, g, scaffold, cm, _ = cohort
        x = None if use_none else lshmm.het_fragments([], g[:, 0])
        expected = lshmm.phase_carriers(g, scaffold, cm)
        result = lshmm.phase_carriers(g, scaffold, cm, fragments=[x] * g.shape[1])
        np.testing.assert_array_equal(result.haplotypes, expected.haplotypes)
        np.testing.assert_allclose(result.probability, expected.probability)
        assert len(result.pair_probability) == 0

    def test_single_carriers_against_sum(self, cohort):
        # With all variants phased in one round, the odds from the copying and from the
        # reads multiply if there is only one carrier, and only it is to be phased in its
        # block.
        _, g, scaffold, cm, fragments = cohort
        kwargs = {
            "min_copies": (1,),
            "prob_misleading": 0.02,
            "scaffold_error": 0.03,
            "block_error": 0.04,
        }
        prior = lshmm.phase_carriers(g, scaffold, cm, min_copies=(1,))
        result = lshmm.phase_carriers(g, scaffold, cm, fragments=fragments, **kwargs)
        copies = np.sum(g, axis=1)
        is_scaffold = scaffold[:, 0] != -1
        num_checked = 0
        for k in np.flatnonzero(copies[result.site] == 1):
            i, j = result.individual[k], result.site[k]
            x = fragments[i]
            # The block of the site.
            sites = {j}
            for _ in range(len(x.site)):
                size = len(sites)
                for a, b in zip(x.start[:-1], x.start[1:]):
                    if sites & set(x.site[a:b]):
                        sites |= set(x.site[a:b])
                if len(sites) == size:
                    break
            sites = np.array(sorted(sites))
            if len(sites) == 1 or len(sites) > 10 or np.sum(~is_scaffold[sites]) > 1:
                continue
            keep = np.isin(x.site[x.start[:-1]], sites)
            block = lshmm.HetFragments(
                np.append(0, np.cumsum(np.diff(x.start)[keep])),
                x.site[np.repeat(keep, np.diff(x.start))],
                x.log_ratio[np.repeat(keep, np.diff(x.start))],
            )
            known = np.where(scaffold[sites, 2 * i] == 1, 1, -1) * np.log(0.97 / 0.03)
            known[sites == j] = 0
            evidence, _ = sum_over_phases(sites, block, known, 0.02)
            p = 1 / (1 + np.exp(-evidence[sites == j]))
            evidence = get_log_odds(0.96 * p + 0.04 * (1 - p))
            expected = get_log_odds(prior.probability[k]) + evidence
            np.testing.assert_allclose(
                get_log_odds(result.probability[k]), expected, atol=1e-3
            )
            num_checked += 1
        assert num_checked > 10

    def test_accuracy(self, cohort):
        H, g, scaffold, cm, fragments = cohort
        without = lshmm.phase_carriers(g, scaffold, cm)
        result = lshmm.phase_carriers(g, scaffold, cm, fragments=fragments)
        is_single = get_copies(H)[result.site] == 1
        p, q = get_correct(H, result), get_correct(H, without)
        assert np.mean(p[is_single] > 0.5) > np.mean(q[is_single] > 0.5) + 0.05
        assert np.mean((1 - p) ** 2) < 0.8 * np.mean((1 - q) ** 2)
        assert np.mean(p[np.maximum(p, 1 - p) > 0.95] > 0.5) > 0.97

    def test_pairs(self, cohort):
        H, g, scaffold, cm, fragments = cohort
        result = lshmm.phase_carriers(g, scaffold, cm, fragments=fragments)
        i, a, b = result.pair
        assert len(i) > 5
        assert np.all(a < b)
        x = H[a, 2 * i] == result.rare_allele[a]
        y = H[b, 2 * i] == result.rare_allele[b]
        p = result.pair_probability
        assert np.mean(np.where(x == y, p, 1 - p) > 0.5) > 0.95
        np.testing.assert_array_equal(result.trans_probability(i, a, b), 1 - p)
        np.testing.assert_array_equal(result.trans_probability(i, b, a), 1 - p)
        # Others are independent.
        k = np.flatnonzero(result.individual == i[0])
        j = result.site[k]
        first = result.trans_probability(i[0], j[0], j[-1])
        u, v = result.probability[k[[0, -1]]]
        np.testing.assert_allclose(first, u * (1 - v) + v * (1 - u))

    def test_swapped_alleles(self, cohort):
        _, g, scaffold, cm, fragments = cohort
        rng = np.random.default_rng(1)
        # The haplotypes to copy from depend on the alleles in the scaffold, so keep these.
        swap = (rng.random(len(g)) < 0.5) & (scaffold[:, 0] == -1)
        g2 = np.where(swap[:, np.newaxis], 2 - g, g)
        fragments2 = [
            lshmm.HetFragments(
                x.start, x.site, np.where(swap[x.site], -x.log_ratio, x.log_ratio)
            )
            for x in fragments
        ]
        kwargs = {"min_copies": (1,)}
        a = lshmm.phase_carriers(g, scaffold, cm, fragments=fragments, **kwargs)
        b = lshmm.phase_carriers(g2, scaffold, cm, fragments=fragments2, **kwargs)
        np.testing.assert_allclose(a.probability, b.probability, atol=1e-6)
        np.testing.assert_array_equal(a.pair, b.pair)
        np.testing.assert_allclose(a.pair_probability, b.pair_probability, atol=1e-6)

    def test_errors(self, cohort):
        _, g, scaffold, cm, fragments = cohort
        with pytest.raises(ValueError, match="for each individual"):
            lshmm.phase_carriers(g, scaffold, cm, fragments=fragments[1:])
        hom = np.flatnonzero(g[:, 0] == 0)[:2]
        wrong = [None] * g.shape[1]
        wrong[0] = lshmm.HetFragments(np.array([0, 2]), hom, np.ones(2))
        with pytest.raises(ValueError, match="only have heterozygotes"):
            lshmm.phase_carriers(g, scaffold, cm, fragments=wrong)
        wrong[0] = lshmm.HetFragments(np.array([0, 2]), hom + len(g), np.ones(2))
        with pytest.raises(ValueError, match="must be rows"):
            lshmm.phase_carriers(g, scaffold, cm, fragments=wrong)
        for kwargs in (
            {"prob_misleading": 0},
            {"scaffold_error": 1},
            {"block_error": 0},
        ):
            with pytest.raises(ValueError, match="must be between"):
                lshmm.phase_carriers(g, scaffold, cm, fragments=fragments, **kwargs)
