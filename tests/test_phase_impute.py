"""Test joint phasing and imputation against a sum over phases with the haploid HMM."""

import itertools

import msprime
import numpy as np
import pytest

import lshmm
import lshmm.core as core

MISSING = core.MISSING


def get_example(seed, num_hets, with_noncopy=False, num_haps=8, num_sites=14):
    """Copy two mosaics of a random panel, keeping the given number of heterozygotes."""
    rng = np.random.default_rng(seed)
    H = rng.integers(0, 2, size=(num_sites, num_haps)).astype(np.int8)
    H[:, :2] = [0, 1]  # Two alleles at every site.
    if with_noncopy:
        H[:5, -1] = core.NONCOPY
        H[9:, -2] = core.NONCOPY
        H[4:8, -3] = core.NONCOPY
    query = rng.choice([0, 2, MISSING, MISSING], size=num_sites)
    query[rng.choice(num_sites, num_hets, replace=False)] = 1
    r = rng.uniform(0.01, 0.4, size=num_sites)
    r[0] = 0
    mu = rng.uniform(0.001, 0.1, size=num_sites)
    return H, query[np.newaxis].astype(np.int8), r, mu


def sum_over_phases(H, query, r, mu, scaffold=None):
    """
    Return the log likelihood, the probabilities of the genotypes, and the probability that
    allele 1 is on the same haplotype as at the relative heterozygote, by running
    the haploid algorithms for every phase of the typed heterozygotes.
    """
    g = query[0]
    m = len(g)
    hets = np.flatnonzero(g == 1)
    refs = hets if scaffold is None else hets[scaffold[hets]]
    total = 0
    pairs = np.zeros((m, 2, 2))
    same = np.zeros(m)
    for bits in itertools.product([0, 1], repeat=len(hets)):
        h = np.array([g // 2, g // 2])
        h[:, g == MISSING] = MISSING
        h[0, hets] = bits
        h[1, hets] = 1 - np.array(bits, dtype=int)
        weight = 1
        p = []
        for x in h.astype(np.int8)[:, np.newaxis]:
            F, c, ll = lshmm.forwards(
                H, x, 1, r, prob_mutation=mu, scale_mutation_rate=True
            )
            B = lshmm.backwards(
                H, x, 1, c, r, prob_mutation=mu, scale_mutation_rate=True
            )
            weight *= 10**ll
            p.append(np.sum(F * B * (H == 1), axis=1) / np.sum(F * B, axis=1))
        total += weight
        for j in range(m):
            ref = 0
            if len(hets) > 0:
                ref = h[0, max([k for k in refs if k < j], default=refs[0])]
            # Put the haplotype with allele 0 at the relative heterozygote first.
            x, y = (p[1][j], p[0][j]) if ref == 1 else (p[0][j], p[1][j])
            pairs[j] += weight * np.outer([1 - x, x], [1 - y, y])
            if g[j] == 1:
                same[j] += weight * (h[0, j] == ref)
    pairs /= total
    het = pairs[:, 0, 1] + pairs[:, 1, 0]
    gp = np.column_stack((pairs[:, 0, 0], het, pairs[:, 1, 1]))
    gp[g != MISSING] = np.eye(3)[g[g != MISSING]]
    same = np.where(g == 1, same / total, pairs[:, 0, 1] / het)
    if len(hets) > 0:
        same[(g != MISSING) & (g != 1)] = np.nan
        same[refs[0]] = np.nan
    else:
        same[:] = np.nan
    return np.log10(total), gp, same


@pytest.mark.filterwarnings("ignore:Rescaling")
class TestAgainstSumOverPhases:
    def verify(self, H, query, r, mu, scaffold=None, **kwargs):
        ll, gp, same = sum_over_phases(H, query, r, mu, scaffold)
        result = lshmm.phase_impute(H, query, r, mu, scaffold=scaffold, **kwargs)
        np.testing.assert_allclose(result.log_likelihood, ll, atol=1e-10)
        np.testing.assert_allclose(result.genotype_probabilities, gp, atol=1e-10)
        np.testing.assert_allclose(result.same_phase, same, atol=1e-9)
        return result

    @pytest.mark.parametrize("with_noncopy", [False, True])
    @pytest.mark.parametrize("num_hets", [0, 1, 2, 3, 6])
    @pytest.mark.parametrize("seed", [1, 2])
    def test_exact(self, seed, num_hets, with_noncopy):
        example = get_example(seed, num_hets, with_noncopy)
        self.verify(*example, max_rank=None)

    @pytest.mark.parametrize("compression", ["svd", "age"])
    @pytest.mark.parametrize("max_rank", [1, 2, 4])
    def test_exact_with_few_hets(self, max_rank, compression):
        # Neither direction has more components than this.
        num_hets = max_rank.bit_length()
        example = get_example(3, num_hets, with_noncopy=True)
        result = self.verify(*example, max_rank=max_rank, compression=compression)
        assert result.max_rank <= max_rank

    @pytest.mark.parametrize("in_scaffold", [[0], [5], [2, 3], [0, 1, 4]])
    @pytest.mark.parametrize("seed", [1, 2, 3])
    def test_scaffold(self, seed, in_scaffold):
        H, query, r, mu = get_example(seed, 6, with_noncopy=True)
        H[:, :2] = np.where(np.arange(len(H))[:, np.newaxis] % 3 == 0, 0, H[:, :2])
        scaffold = np.zeros(len(H), dtype=bool)
        scaffold[np.flatnonzero(query[0] == 1)[in_scaffold]] = True
        self.verify(H, query, r, mu, scaffold, max_rank=None)

    def test_no_missing(self):
        H, query, r, mu = get_example(4, 5)
        query[query == MISSING] = 0
        self.verify(H, query, r, mu, max_rank=None)

    def test_all_missing(self):
        H, query, r, mu = get_example(5, 0)
        query[:] = MISSING
        self.verify(H, query, r, mu)

    def test_one_site(self):
        H = np.array([[0, 1, 1]])
        for g in [0, 1, 2, MISSING]:
            self.verify(H, np.array([[g]]), np.zeros(1), np.full(1, 0.1))

    @pytest.mark.parametrize("with_noncopy", [False, True])
    def test_same_likelihood_as_forwards(self, with_noncopy):
        H, query, r, mu = get_example(6, 7, with_noncopy)
        _, _, ll = lshmm.forwards(H, query, 2, r, prob_mutation=mu)
        result = lshmm.phase_impute(H, query, r, mu, max_rank=None)
        np.testing.assert_allclose(result.log_likelihood, ll)


class TestHaplotypes:
    @pytest.mark.parametrize("num_hets", [0, 1, 2, 6])
    @pytest.mark.parametrize("seed", range(5))
    def test_consistent(self, seed, num_hets):
        H, query, r, mu = get_example(seed, num_hets)
        result = lshmm.phase_impute(H, query, r, mu)
        g = query[0]
        h = result.haplotypes
        typed = g != MISSING
        gp = result.genotype_probabilities
        np.testing.assert_array_equal(np.sum(h, axis=0)[typed], g[typed])
        np.testing.assert_array_equal(np.sum(h, axis=0), np.argmax(gp, axis=1))
        p = result.haplotype_probabilities
        np.testing.assert_allclose(np.sum(p, axis=0), result.dosage)
        np.testing.assert_array_equal(p[:, typed], h[:, typed])
        assert np.all((p >= 0) & (p <= 1 + 1e-12))
        hets = np.flatnonzero(g == 1)
        if num_hets == 0:
            assert np.all(np.isnan(result.same_phase))
            return
        np.testing.assert_array_equal(h[:, hets[0]], [0, 1])
        for j in np.flatnonzero(np.sum(h, axis=0) == 1):
            if j != hets[0]:
                ref = max([k for k in hets if k < j], default=hets[0])
                assert (h[0, j] == h[0, ref]) == (result.same_phase[j] >= 0.5)

    def test_copied_haplotypes_are_recovered(self):
        # Without mutation, an individual made of two members of the panel is
        # phased and imputed exactly.
        ts = msprime.sim_ancestry(
            20,
            sequence_length=1e5,
            recombination_rate=1e-8,
            population_size=1e4,
            random_seed=1,
        )
        ts = msprime.sim_mutations(ts, rate=2e-8, random_seed=1, model="binary")
        H = ts.genotype_matrix().astype(np.int8)
        truth = H[:, [3, 17]].T
        query = np.sum(truth, axis=0)[np.newaxis].astype(np.int8)
        query[0, ::3] = MISSING
        result = lshmm.phase_impute(H, query, 1e-6, 1e-8)
        first = np.flatnonzero(query[0] == 1)[0]
        if truth[0, first] == 1:
            truth = truth[::-1]
        np.testing.assert_array_equal(result.haplotypes, truth)


class TestScaffold:
    def test_first_het_if_empty(self):
        H, query, r, mu = get_example(1, 4)
        scaffold = np.zeros(len(H), dtype=bool)
        a = lshmm.phase_impute(H, query, r, mu, scaffold=scaffold)
        scaffold[np.flatnonzero(query[0] == 1)[0]] = True
        b = lshmm.phase_impute(H, query, r, mu, scaffold=scaffold)
        np.testing.assert_array_equal(a.same_phase, b.same_phase)

    def test_absent_variant(self):
        # A variant that isn't in the panel has no information about phase, and doesn't
        # change that of the others.
        H, query, r, mu = get_example(2, 5)
        j = np.flatnonzero(query[0] == 1)[2]
        H[j] = 0
        scaffold = np.arange(len(H)) != j
        a = lshmm.phase_impute(H, query, r, mu, max_rank=None)
        b = lshmm.phase_impute(H, query, r, mu, scaffold=scaffold, max_rank=None)
        np.testing.assert_array_equal(a.same_phase, b.same_phase)
        np.testing.assert_allclose(a.same_phase[j], 0.5)
        np.testing.assert_allclose(a.haplotype_probabilities[:, j], 0.5)
        keep = scaffold & (query[0] == 1)
        query[0, j] = MISSING
        b = lshmm.phase_impute(H, query, r, mu, max_rank=None)
        np.testing.assert_allclose(a.same_phase[keep], b.same_phase[keep])

    @pytest.mark.parametrize("scaffold", [[True], np.ones(14, dtype=int)])
    def test_bad_scaffold(self, scaffold):
        with pytest.raises(ValueError, match="Scaffold"):
            lshmm.phase_impute(*get_example(1, 4), scaffold=scaffold)


class TestUnphased:
    def run_dense(self, W, g, r, mu, scaffold):
        """
        Run the HMM over pairs of haplotypes and the two phases relative to the scaffold,
        where W has the probability of allele 1. Return the log likelihood, and the
        probability of genotypes and phase, by fixing the alleles at one site.
        """
        m, n = W.shape
        T = [(1 - x) * np.eye(n) + x / n for x in r]

        def emission(j, a):
            return W[j] * (1 - mu[j] if a == 1 else mu[j]) + (1 - W[j]) * (
                1 - mu[j] if a == 0 else mu[j]
            )

        hets = np.flatnonzero((g == 1) & scaffold)

        def total(phases, site=None, alleles=None):
            G = np.full((n, n), 1 / n**2)
            for j in range(m):
                G = T[j].T @ G @ T[j] if j > 0 else G
                if j == site and g[j] == MISSING:
                    # The allele that is copied, without mutation.
                    x, y = [W[j] if a == 1 else 1 - W[j] for a in alleles]
                    G = G * np.outer(x, y)
                elif g[j] == MISSING:
                    continue
                elif g[j] != 1:
                    G = G * np.outer(emission(j, g[j] // 2), emission(j, g[j] // 2))
                elif j in phases or j == site:
                    x, y = phases[j] if j in phases else alleles
                    G = G * np.outer(emission(j, x), emission(j, y))
                else:
                    E = np.outer(emission(j, 0), emission(j, 1))
                    G = G * (E + E.T)
            return np.sum(G)

        options = [
            dict(zip(hets, x))
            for x in itertools.product([(0, 1), (1, 0)], repeat=len(hets))
        ]
        gp = np.eye(3)[np.maximum(g, 0)]
        same = np.full(m, np.nan)
        for j in range(m):
            before = [k for k in hets if k < j]
            ref = before[-1] if before else hets[0]
            if j in hets and j != hets[0]:
                p = [total(x) for x in options]
                k = [x[j] == x[ref] for x in options]
                same[j] = np.sum(np.array(p)[k]) / np.sum(p)
            elif j not in hets and g[j] in [1, MISSING]:
                p = np.zeros((2, 2))
                for x in options:
                    for a in itertools.product([0, 1], repeat=2):
                        if g[j] == MISSING or a[0] != a[1]:
                            # Put the haplotype with allele 0 at the reference first.
                            b = a if x[ref] == (0, 1) else a[::-1]
                            p[b] += total(x, j, a)
                p /= np.sum(p)
                same[j] = p[0, 1] / (p[0, 1] + p[1, 0])
                if g[j] == MISSING:
                    gp[j] = [p[0, 0], p[0, 1] + p[1, 0], p[1, 1]]
        return np.log10(sum(total(x) for x in options)), gp, same

    @pytest.mark.parametrize("fraction", [0, 0.5, 1])
    @pytest.mark.parametrize("seed", [1, 2, 3])
    def test_exact(self, seed, fraction):
        H, query, r, mu = get_example(seed, 5, num_haps=6, num_sites=9)
        rng = np.random.default_rng(seed)
        unphased = rng.random(len(H)) < fraction
        scaffold = np.zeros(len(H), dtype=bool)
        scaffold[np.flatnonzero(query[0] == 1)[[1, 3]]] = True
        W = H.astype(float)
        W[unphased] = np.repeat(np.mean(H.reshape(len(H), -1, 2), axis=2), 2, axis=1)[
            unphased
        ]
        ll, gp, same = self.run_dense(W, query[0], r, mu, scaffold)
        result = lshmm.phase_impute(
            H, query, r, mu, scaffold=scaffold, unphased=unphased, max_rank=None
        )
        np.testing.assert_allclose(result.log_likelihood, ll, atol=1e-10)
        np.testing.assert_allclose(result.genotype_probabilities, gp, atol=1e-10)
        np.testing.assert_allclose(result.same_phase, same, atol=1e-9)

    def test_swapped_alleles(self):
        H, query, r, mu = get_example(4, 5)
        unphased = np.arange(len(H)) % 2 == 0
        a = lshmm.phase_impute(H, query, r, mu, unphased=unphased)
        H[unphased] = H[unphased].reshape(-1, 4, 2)[:, :, ::-1].reshape(-1, 8)
        b = lshmm.phase_impute(H, query, r, mu, unphased=unphased)
        np.testing.assert_allclose(a.same_phase, b.same_phase)

    @pytest.mark.parametrize("unphased", [[True], np.ones(14, dtype=int)])
    def test_bad_unphased(self, unphased):
        with pytest.raises(ValueError, match="Unphased"):
            lshmm.phase_impute(*get_example(1, 4), unphased=unphased)

    def test_odd_number_of_haplotypes(self):
        example = get_example(1, 4, num_haps=7)
        with pytest.raises(ValueError, match="two haplotypes"):
            lshmm.phase_impute(*example, unphased=np.ones(14, dtype=bool))


class TestCompression:
    @pytest.mark.parametrize("compression", ["svd", "age"])
    def test_error_goes_down_with_rank(self, compression):
        H, query, r, mu = get_example(7, 20, num_haps=20, num_sites=40)
        exact = lshmm.phase_impute(H, query, r, mu, max_rank=None)
        errors = []
        for max_rank in [1, 4, 16]:
            result = lshmm.phase_impute(
                H, query, r, mu, max_rank=max_rank, compression=compression
            )
            assert result.max_rank == max_rank
            errors.append(
                np.nanmax(np.abs(result.same_phase - exact.same_phase))
                + abs(result.log_likelihood - exact.log_likelihood)
            )
        assert errors[0] > errors[1] > errors[2]
        assert errors[2] < 0.01


class TestLostLikelihood:
    @pytest.mark.parametrize("seed", range(20))
    def test_exact_instead(self, seed):
        # With only two components, the error can be more than the probability of a
        # heterozygote for a rare allele.
        rng = np.random.default_rng(seed)
        H = rng.integers(0, 2, size=(30, 20)).astype(np.int8)
        H[::3] = 0
        H[np.arange(0, 30, 3), rng.integers(0, 20, size=10)] = 1
        query = np.ones((1, 30), dtype=np.int8)
        result = lshmm.phase_impute(H, query, 1e-3, 1e-5, max_rank=2)
        assert np.isfinite(result.log_likelihood)
        assert np.all(np.isfinite(result.same_phase[1:]))
        if result.max_rank > 2:
            exact = lshmm.phase_impute(H, query, 1e-3, 1e-5, max_rank=None)
            np.testing.assert_array_equal(result.same_phase, exact.same_phase)


class TestBadInputs:
    @pytest.mark.parametrize(
        "changes",
        [
            {"reference_panel": np.array([0, 1])},
            {"reference_panel": np.array([[0, 2], [0, 1]])},
            {"query": np.array([0, 1])},
            {"query": np.array([[0, 3]])},
            {"prob_recombination": [0.1]},
            {"prob_recombination": 1.1},
            {"prob_mutation": -0.1},
            {"max_rank": 0},
            {"compression": "other"},
            {"compression": "age", "max_rank": 3},
            {"compression": "age", "max_rank": None},
        ],
    )
    def test_bad_input(self, changes):
        kwargs = {
            "reference_panel": np.array([[0, 1], [0, 1]]),
            "query": np.array([[0, 1]]),
            "prob_recombination": 0.1,
            "prob_mutation": 0.1,
        }
        with pytest.raises(ValueError):
            lshmm.phase_impute(**{**kwargs, **changes})

    def test_impossible(self):
        H = np.array([[0, 0], [0, 1]])
        with pytest.raises(ValueError, match="zero likelihood"):
            lshmm.phase_impute(H, np.array([[2, 0]]), 0.1, 0)
