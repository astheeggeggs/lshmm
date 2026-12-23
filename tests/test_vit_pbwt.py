"""
Test the Viterbi algorithms that use the PBWT.

There can be many best paths, so these tests compare log-likelihoods, and check that
the log-likelihood of each path returned is the one reported for it.
"""

import numpy as np
import pytest

import lshmm as ls
import lshmm.core as core
import lshmm.pbwt as pbwt
import lshmm.vit_pbwt as vp

from . import lsbase


def get_emissions_dip(H, query, mu):
    """
    Return the probability of each genotype in the query, given each pair of haplotypes,
    by summing over the phasings of the genotype.
    """
    m, n = H.shape
    emissions = np.ones((m, n, n))
    for i in range(m):
        if query[i] == core.MISSING:
            continue
        query_alleles = {0: {0}, 1: {0, 1}, 2: {1}}[query[i]]
        if len(set(H[i]) | query_alleles) == 1:
            continue  # There are no mutations at invariant sites.
        emissions[i] = 0
        for x, y in [(0, 0), (0, 1), (1, 0), (1, 1)]:
            if x + y == query[i]:
                emissions[i] += np.outer(
                    np.where(H[i] == x, 1 - mu[i], mu[i]),
                    np.where(H[i] == y, 1 - mu[i], mu[i]),
                )
    return emissions


def get_best_log_lik_dip(H, query, r, mu):
    """
    Return the log-likelihood of the best pair of paths, independently of the package,
    where each path recombines to any given haplotype with probability r / n, and r is
    an array with a value for each site.
    """
    m, n = H.shape
    log_e = np.log10(get_emissions_dip(H, query, mu))
    V = log_e[0] - 2 * np.log10(n)
    for i in range(1, m):
        with np.errstate(divide="ignore"):
            log_t = np.log10((1 - r[i]) * np.eye(n) + r[i] / n)
        V = np.max(log_t[:, :, None] + V[:, None, :], axis=0)  # First path.
        V = np.max(log_t[:, None, :] + V.T[:, :, None], axis=0).T  # Second path.
        V += log_e[i]
    return np.max(V)


def get_path_log_lik_dip(H, query, paths, r, mu):
    m, n = H.shape
    emissions = get_emissions_dip(H, query, mu)
    log_lik = -2 * np.log10(n)
    for i in range(m):
        log_lik += np.log10(emissions[i, paths[0][i], paths[1][i]])
        if i > 0:
            for path in paths:
                log_lik += np.log10((path[i] == path[i - 1]) * (1 - r[i]) + r[i] / n)
    return log_lik


def get_varying_rates(rng, m, kind):
    """Return an array of recombination probabilities that vary a lot between sites."""
    if kind == "uniform":
        r = rng.random(m)
    elif kind == "log_uniform":
        r = 10 ** (-7 * rng.random(m))
    elif kind == "hotspots":
        r = np.where(rng.random(m) < 0.15, 0.5, 1e-4)
    else:
        assert kind == "extreme"
        r = rng.choice([0, 1e-6, 0.01, 0.5, 0.999, 1], size=m)
    r[0] = 0
    return r


VARYING_RATES = ["uniform", "log_uniform", "hotspots", "extreme"]


class TestPBWT:
    @pytest.mark.parametrize("num_alleles", [1, 2, 4])
    def test_groups(self, num_alleles):
        rng = np.random.default_rng(42)
        H = rng.integers(0, num_alleles, size=(6, 20))
        index = ls.PBWT(H, order_step=2)
        # Look up the haplotypes matching each haplotype from any site to any later site.
        for j in range(H.shape[1]):
            for last in range(H.shape[0]):
                start, end = 0, H.shape[1]
                for i in range(last, -1, -1):
                    a = np.searchsorted(index.alleles, H[i, j])
                    start_run = pbwt.find_run(index.runs, i, start)
                    end_run = pbwt.find_run(index.runs, i, end)
                    start = pbwt.extend(index.runs, start_run, a, start)
                    end = pbwt.extend(index.runs, end_run, a, end)
                    is_match = np.all(H[i : last + 1].T == H[i : last + 1, j], axis=1)
                    np.testing.assert_array_equal(
                        np.sort(
                            [
                                pbwt.get_haplotype(index.runs, i, k)
                                for k in range(start, end)
                            ]
                        ),
                        np.flatnonzero(is_match),
                    )

    @pytest.mark.parametrize("alleles", [[0], [1], [0, 1], [0, 2, 3], [0, 1, 2, 3, 4]])
    @pytest.mark.parametrize("n", [1, 2, 50])
    @pytest.mark.parametrize("order_step", [1, 3, 7, 100])
    def test_against_sorting(self, alleles, n, order_step):
        # Compare every lookup with the orders and columns obtained by sorting.
        # With many haplotypes and few sites, the arrays of runs have to be made larger.
        rng = np.random.default_rng(42)
        m = 15
        H = rng.choice(alleles, size=(m, n))
        H[4:8] = H[4]  # Columns having few runs.
        index = ls.PBWT(H, order_step=order_step)
        assert set(alleles) <= set(index.alleles) or n < 50
        for i in range(m):
            order = np.lexsort(H[i:][::-1])
            next_order = np.lexsort(H[i + 1 :][::-1]) if i < m - 1 else np.arange(n)
            np.testing.assert_array_equal(
                [pbwt.get_haplotype(index.runs, i, k) for k in range(n)], order
            )
            column = H[i, next_order]
            run_alleles, lengths = index.get_runs(i)
            assert np.all(run_alleles[1:] != run_alleles[:-1])
            np.testing.assert_array_equal(
                np.repeat(index.alleles[run_alleles], lengths), column
            )
            for a, allele in enumerate(index.alleles):
                num_smaller = np.sum(H[i] < allele)
                for k in range(n + 1):
                    r = pbwt.find_run(index.runs, i, k)
                    expected = num_smaller + np.sum(column[:k] == allele)
                    assert pbwt.extend(index.runs, r, a, k) == expected

    def test_bad_order_step(self):
        with pytest.raises(ValueError, match="must be positive"):
            ls.PBWT(np.array([[0, 1]]), order_step=0)

    @pytest.mark.parametrize("ploidy", [1, 2])
    def test_size_with_repeated_haplotypes(self, ploidy):
        # The size of the runs depends on the distinct haplotypes, not on their number,
        # and the best score is unaffected by recombining within a copy.
        rng = np.random.default_rng(42)
        H = rng.integers(0, 2, size=(300, 4))
        index_1 = ls.PBWT(np.repeat(H, 10, axis=1))
        index_2 = ls.PBWT(np.repeat(H, 1000, axis=1))
        assert len(index_1.runs.start) == len(index_2.runs.start)
        query = rng.integers(0, ploidy + 1, size=300)
        viterbi = vp.viterbi_hap if ploidy == 1 else vp.viterbi_dip
        mu, rho = np.full(300, 3.0), np.full(300, 5.0)
        paths, score, _ = viterbi(index_1.runs, query, mu, rho)
        paths_2, score_2, _ = viterbi(index_2.runs, query, mu, rho)
        assert score == score_2
        np.testing.assert_array_equal(paths // 10, paths_2 // 1000)

    def test_distinct_alleles(self):
        H = np.array([[0, 0, 0], [5, 3, 5], [3, 3, 3], [5, 0, 3]])
        distinct = ls.PBWT(H).get_distinct_alleles()
        for i in range(len(H)):
            assert set(distinct[i]) == set(H[i])

    @pytest.mark.parametrize("value", [core.MISSING, core.NONCOPY])
    def test_special_values(self, value):
        with pytest.raises(ValueError, match="Reference panel"):
            ls.PBWT(np.array([[0, 1], [value, 1]]))


@pytest.mark.filterwarnings("ignore::UserWarning")
class TestViterbiPBWTHaploid(lsbase.ViterbiAlgorithmBase):
    def verify(self, ts, scale_mutation_rate):
        for _, _, H, query, _, r, mu in self.get_examples_pars(
            ts,
            ploidy=1,
            scale_mutation_rate=scale_mutation_rate,
            include_ancestors=False,
            include_extreme_rates=True,
        ):
            pars = {
                "query": query,
                "ploidy": 1,
                "prob_recombination": r,
                "prob_mutation": mu,
                "scale_mutation_rate": scale_mutation_rate,
            }
            _, ll_expected = ls.viterbi(H, **pars)
            path, ll = ls.viterbi_pbwt(H, **pars)
            self.assertAllClose(ll, ll_expected)
            self.assertAllClose(ls.path_loglik(H, path=path, **pars), ll)

    @pytest.mark.parametrize("scale_mutation_rate", [True, False])
    def test_ts_simple_n10_no_recomb(self, scale_mutation_rate):
        self.verify(self.get_ts_simple_n10_no_recomb(), scale_mutation_rate)

    @pytest.mark.parametrize("num_samples", [8, 16])
    @pytest.mark.parametrize("scale_mutation_rate", [True, False])
    def test_ts_simple(self, num_samples, scale_mutation_rate):
        self.verify(self.get_ts_simple(num_samples), scale_mutation_rate)

    @pytest.mark.parametrize("scale_mutation_rate", [True, False])
    def test_ts_larger(self, scale_mutation_rate):
        ts = self.get_ts_custom_pars(
            num_samples=45, seq_length=1e5, mean_r=1e-5, mean_mu=1e-5
        )
        self.verify(ts, scale_mutation_rate)

    @pytest.mark.parametrize("scale_mutation_rate", [True, False])
    def test_ts_multiallelic(self, scale_mutation_rate):
        self.verify(self.get_ts_multiallelic(8), scale_mutation_rate)

    @pytest.mark.parametrize("r", [1e-4, 0.05, 0.5] + VARYING_RATES)
    @pytest.mark.parametrize("num_alleles", [2, 3])
    def test_random_mosaics(self, r, num_alleles):
        rng = np.random.default_rng(42)
        for _ in range(100):
            m, n = rng.integers(2, 30), rng.integers(2, 12)
            H = rng.integers(0, num_alleles, size=(m, n)).astype(np.int8)
            query = H[np.arange(m), np.sort(rng.integers(0, n, size=m))]
            # Alleles that are not in the panel are included.
            is_random = rng.random(m) < 0.2
            query[is_random] = rng.integers(-1, num_alleles + 1, size=np.sum(is_random))
            pars = {
                "query": query.reshape(1, m),
                "ploidy": 1,
                "prob_recombination": (
                    get_varying_rates(rng, m, r)
                    if isinstance(r, str)
                    else np.append([0], np.full(m - 1, r))
                ),
                "prob_mutation": rng.random(m) * 0.2 + 1e-6,
                "scale_mutation_rate": True,
            }
            _, ll_expected = ls.viterbi(H, **pars)
            path, ll = ls.viterbi_pbwt(H, **pars)
            self.assertAllClose(ll, ll_expected)
            self.assertAllClose(ls.path_loglik(H, path=path, **pars), ll)


@pytest.mark.filterwarnings("ignore::UserWarning")
class TestViterbiPBWTDiploid(lsbase.ViterbiAlgorithmBase):
    def assertAllClose(self, A, B):
        # The log-likelihood is zero if there is only one haplotype and no mutation.
        np.testing.assert_allclose(A, B, rtol=1e-9, atol=1e-12)

    def verify(self, H, query, r, mu):
        m = len(query)
        pars = {
            "query": query.reshape(1, m),
            "ploidy": 2,
            "prob_recombination": r,
            "prob_mutation": mu,
            "scale_mutation_rate": False,
        }
        paths, ll = ls.viterbi_pbwt(H, **pars)
        self.assertAllClose(ll, get_best_log_lik_dip(H, query, r, mu))
        self.assertAllClose(ll, get_path_log_lik_dip(H, query, paths, r, mu))
        # `viterbi` does not support diploid queries with only one site.
        if m > 1:
            self.assertAllClose(ll, ls.viterbi(H, **pars)[1])

    def test_ts_examples(self):
        for ts in [self.get_ts_simple(16), self.get_ts_simple_n8_high_recomb()]:
            for _, _, H, query, _, r, mu in self.get_examples_pars(
                ts,
                ploidy=2,
                scale_mutation_rate=False,
                include_ancestors=False,
                include_extreme_rates=True,
            ):
                if mu is not None:
                    self.verify(H, query[0], r, mu)

    # With r = 0.5, recombining twice is often better than a homozygous mismatch.
    @pytest.mark.parametrize("r", [1e-4, 0.05, 0.5, 1.0] + VARYING_RATES)
    @pytest.mark.parametrize("prob_missing", [0.0, 0.2])
    def test_random_mosaics(self, r, prob_missing):
        rng = np.random.default_rng(42)
        for _ in range(100):
            m, n = rng.integers(1, 25), rng.integers(1, 9)
            H = rng.integers(0, 2, size=(m, n))
            query = np.zeros(m, dtype=np.int64)
            for _ in range(2):
                query += H[np.arange(m), np.sort(rng.integers(0, n, size=m))]
            is_random = rng.random(m) < 0.2
            query[is_random] = rng.integers(0, 3, size=np.sum(is_random))
            query[rng.random(m) < prob_missing] = core.MISSING
            if isinstance(r, str):
                rates = get_varying_rates(rng, m, r)
            else:
                rates = np.append([0], np.full(m - 1, r))
            self.verify(H, query, rates, rng.random(m) * 0.4 + 1e-6)


class TestPenalties:
    """Examples in which the pseudocode as published gives a score that is too high."""

    def test_haploid_recombination_cheaper_than_mismatch(self):
        # The best score is that of a state added by recombining.
        index = ls.PBWT(np.array([[0, 1], [1, 0]]))
        path, score, _ = vp.viterbi_hap(
            index.runs, np.array([0, 0]), np.full(2, 3.0), np.full(2, 1.0)
        )
        assert score == 1
        np.testing.assert_array_equal(path, [0, 1])

    def test_diploid_double_recombination(self):
        index = ls.PBWT(np.array([[0, 1], [1, 0]]))
        paths, score, _ = vp.viterbi_dip(
            index.runs, np.array([0, 0]), np.full(2, 3.0), np.full(2, 1.0)
        )
        assert score == 2
        np.testing.assert_array_equal(paths, [[0, 1], [0, 1]])

    @pytest.mark.parametrize("ploidy", [1, 2])
    def test_recombination_not_postponed(self, ploidy):
        # The haplotype matching the last two sites does not match the first. Paths are
        # traced from the last site, so the only cheap recombination is reached while
        # the best state still matches. Waiting for the mismatch costs more.
        index = ls.PBWT(np.array([[0, 1], [0, 0], [0, 1]]))
        query = np.array([1, 0, 0]) * ploidy
        mu = np.full(3, 10.0)
        rho = np.array([0.0, 5.0, 1.0])
        viterbi = vp.viterbi_hap if ploidy == 1 else vp.viterbi_dip
        paths, score, _ = viterbi(index.runs, query, mu, rho)
        assert score == ploidy
        np.testing.assert_array_equal(np.atleast_2d(paths), [[1, 1, 0]] * ploidy)


@pytest.mark.filterwarnings("ignore::UserWarning")
class TestViterbiPBWTInputs:
    H = np.array([[0, 1, 1], [1, 0, 1], [0, 0, 1], [1, 1, 0]])
    query = np.array([[0, 1, 1, 0]])

    @pytest.mark.parametrize("ploidy", [1, 2])
    def test_index_and_scalar_recombination(self, ploidy):
        r = np.array([0, 0.1, 0.1, 0.1])
        path_1, ll_1 = ls.viterbi_pbwt(self.H, self.query, ploidy, r)
        path_2, ll_2 = ls.viterbi_pbwt(ls.PBWT(self.H), self.query, ploidy, 0.1)
        np.testing.assert_array_equal(path_1, path_2)
        assert ll_1 == ll_2

    @pytest.mark.parametrize("r", [-0.1, 1.1])
    def test_bad_recombination(self, r):
        with pytest.raises(ValueError, match="between 0 and 1"):
            ls.viterbi_pbwt(self.H, self.query, 1, np.array([0, 0.1, r, 0.1]))

    def test_high_mutation(self):
        with pytest.raises(ValueError, match="too high"):
            ls.viterbi_pbwt(self.H, self.query, 1, 0.1, prob_mutation=0.6)

    def test_multiallelic_diploid(self):
        with pytest.raises(ValueError, match="biallelic"):
            ls.viterbi_pbwt(self.H * 2, self.query, 2, 0.1)
