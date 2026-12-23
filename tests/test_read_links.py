"""Test the phasing of heterozygotes from reads against summing over all of their phases."""

import itertools

import numpy as np
import pytest

import lshmm
from lshmm.read_links import HetFragments, ReadLinks


def simulate_fragments(rng, num_hets, num_fragments, num_sites=50, max_span=5):
    """Fragments over random sites, each covering some of a few consecutive ones."""
    sites = np.sort(rng.choice(num_sites, num_hets, replace=False))
    start, site, log_ratio = [0], [], []
    for _ in range(num_fragments):
        a = rng.integers(num_hets - 1)
        near = np.arange(a, min(a + max_span, num_hets))
        k = np.sort(rng.choice(near, rng.integers(2, len(near) + 1), replace=False))
        site.append(sites[k])
        log_ratio.append(rng.normal(0, 3, len(k)))
        start.append(start[-1] + len(k))
    return HetFragments(
        np.array(start), np.concatenate(site), np.concatenate(log_ratio)
    )


def sum_over_phases(sites, fragments, log_odds, prob_misleading):
    """
    Return the log odds that s = 1 at each site, and the matrix of the probabilities that s
    is the same at two sites.
    """
    num = len(sites)
    first = np.zeros(num)
    same = np.zeros((num, num))
    total = 0
    for s in itertools.product((-1, 1), repeat=num):
        s = np.array(s)
        weight = np.exp(np.sum(s * log_odds) / 2)
        for a, b in itertools.pairwise(fragments.start):
            x = fragments.log_ratio[a:b] / 2
            y = s[np.searchsorted(sites, fragments.site[a:b])]
            # The bases if from either haplotype, up to a factor.
            v = (np.prod(np.exp(y * x)) + np.prod(np.exp(-y * x))) / 2
            random = np.prod((np.exp(x) + np.exp(-x)) / 2)
            weight *= (1 - prob_misleading) * v / random + prob_misleading
        total += weight
        first += weight * (s == 1)
        same += weight * (s[:, np.newaxis] == s)
    return np.log(first / (total - first)), same / total


class TestReadLinks:
    @pytest.mark.parametrize("seed", range(10))
    def test_against_sum(self, seed):
        rng = np.random.default_rng(seed)
        fragments = [
            simulate_fragments(rng, rng.integers(2, 9), rng.integers(1, 7))
            for _ in range(3)
        ]
        links = ReadLinks(fragments, np.ones(50, dtype=bool), 0.02)
        links.log_odds[:] = rng.normal(0, 2, len(links.log_odds))
        evidence = links.get_evidence()
        num_pairs = 0
        to_pair = rng.random(len(links.key)) < 0.7
        first, second, same = links.get_pairs(to_pair)
        for i in range(3):
            k = links.key // 50 == i
            sites = links.key[k] % 50
            np.testing.assert_array_equal(sites, np.unique(fragments[i].site))
            x, y = sum_over_phases(sites, fragments[i], links.log_odds[k], 0.02)
            np.testing.assert_allclose(evidence[k], x - links.log_odds[k], atol=1e-9)
            offset = np.flatnonzero(k)[0]
            p = k[first]
            pairs = first[p] - offset, second[p] - offset
            np.testing.assert_allclose(same[p], y[pairs], atol=1e-9)
            num_pairs += np.sum(p)
        assert num_pairs == len(first)
        # All pairs in the same block are there, once.
        block = np.searchsorted(links.block, np.arange(len(links.key)), side="right")
        expected = [
            (a, b)
            for a, b in itertools.combinations(np.flatnonzero(to_pair), 2)
            if block[a] == block[b]
        ]
        assert list(zip(first, second)) == expected

    def test_blocks_without_sites_to_phase_left_out(self):
        fragments = HetFragments(
            np.array([0, 2, 4]), np.array([1, 2, 5, 7]), np.array([3.0, 3, 3, -3])
        )
        is_to_phase = np.arange(10) == 7
        links = ReadLinks([None, fragments], is_to_phase, 0.01)
        np.testing.assert_array_equal(links.key, [15, 17])
        np.testing.assert_array_equal(links.find([5, 2, 7], [1, 1, 1]), [0, -1, 1])
        links.log_odds[0] = 8
        evidence = links.get_evidence()
        assert evidence[1] < -2  # On the other haplotype.
        assert abs(evidence[0]) < 1e-9  # Site 7 is not known apart from the reads.

    def test_no_fragments(self):
        links = ReadLinks([None], np.ones(5, dtype=bool), 0.01)
        assert len(links.get_evidence()) == 0
        np.testing.assert_array_equal(links.find([0, 3], [0, 0]), [-1, -1])
        assert [len(x) for x in links.get_pairs(np.zeros(0, dtype=bool))] == [0, 0, 0]

    def test_long_blocks(self):
        # More heterozygotes than fit in the state, which are far apart in the fragment.
        n = 30
        s = np.random.default_rng(1).choice([-1, 1], n)
        start = np.arange(0, 2 * n - 1, 2)
        site = np.stack([np.arange(n - 1), np.arange(1, n)], axis=1).ravel()
        site = np.append(site, np.arange(n))  # One fragment that covers all.
        start = np.append(start, len(site))
        x = HetFragments(start, site, 8.0 * s[site])
        links = ReadLinks([x], np.arange(n) > 0, 1e-3)
        links.log_odds[0] = 10 * s[0]
        evidence = links.get_evidence()
        np.testing.assert_array_equal(np.sign(evidence[1:]), s[1:])


class TestHetFragments:
    def test_heterozygotes_kept(self):
        g = np.array([1, 0, 1, 2, 1])
        x = np.array([0.9, 0.1])
        fragments = [
            (np.array([0, 1, 2]), np.array([x, x, x[::-1]])),
            (np.array([2, 3]), np.array([x, x])),
            (np.array([2, 4]), np.array([[1, 0], x])),
        ]
        result = lshmm.het_fragments(fragments, g)
        np.testing.assert_array_equal(result.start, [0, 2, 4])
        np.testing.assert_array_equal(result.site, [0, 2, 2, 4])
        y = np.log(9)
        np.testing.assert_allclose(result.log_ratio, [-y, y, -10, -y], rtol=1e-6)

    def test_none(self):
        result = lshmm.het_fragments([], np.array([1, 1]))
        assert len(result.site) == 0
        np.testing.assert_array_equal(result.start, [0])
