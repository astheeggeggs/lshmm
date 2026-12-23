"""
Test the PBWT forwards-backwards against direct calculations.

The references are brute-force enumeration of every copying path (tiny
cases), dense recursions over haplotypes or pairs of haplotypes, and the
matrix-based algorithms of this package. The reference functions take the
panel as X with shape (haplotypes, sites).
"""

import itertools
import math

import numpy as np
import pytest

import lshmm
from lshmm import core
from lshmm import pbwt_fb as pf

# --------------------------------------------------------------------------
# Reference calculations
# --------------------------------------------------------------------------


def hap_emission(X, y, mu):
    """E[j, h] haploid emission weights."""
    H, n = X.shape
    E = np.ones((n, H))
    for j in range(n):
        if y[j] >= 0:
            E[j] = np.where(X[:, j] == y[j], 1 - mu[j], mu[j])
    return E


def hap_brute(X, y, r, mu):
    """Enumerate all H^n copying paths. Returns likelihood and state posteriors."""
    H, n = X.shape
    E = hap_emission(X, y, mu)
    L = 0.0
    post = np.zeros((n, H))
    for path in itertools.product(range(H), repeat=n):
        w = E[0, path[0]] / H
        for j in range(1, n):
            w *= ((1 - r[j]) if path[j] == path[j - 1] else 0.0) + r[j] / H
            w *= E[j, path[j]]
        L += w
        for j in range(n):
            post[j, path[j]] += w
    return L, post / L


def hap_dense(X, y, r, mu):
    """Standard O(H n) forward-backward, unscaled. F includes emission at j."""
    H, n = X.shape
    E = hap_emission(X, y, mu)
    F = np.zeros((n, H))
    B = np.ones((n, H))
    F[0] = E[0] / H
    for j in range(1, n):
        F[j] = E[j] * ((1 - r[j]) * F[j - 1] + r[j] / H * F[j - 1].sum())
    for j in range(n - 1, 0, -1):
        eb = E[j] * B[j]
        B[j - 1] = (1 - r[j]) * eb + r[j] / H * eb.sum()
    return F, B, F[-1].sum()


def dip_emission_parts(X, j, mu):
    a = X[:, j]
    e0 = np.where(a == 0, 1 - mu[j], mu[j])
    e1 = np.where(a == 1, 1 - mu[j], mu[j])
    return e0, e1


def dip_brute(X, g, r, mu):
    """
    Enumerate all ordered pairs of copying paths (H^(2n) of them).

    Returns likelihood, P(same phase) for each pair of consecutive
    heterozygotes, and the posterior of the copied allele count at each site.
    "Same phase" means the homolog that emits allele 0 at the first
    heterozygote also emits allele 0 at the second.
    """
    H, n = X.shape
    hets = [j for j in range(n) if g[j] == 1]
    e = [dip_emission_parts(X, j, mu) for j in range(n)]
    L = 0.0
    same = np.zeros(max(len(hets) - 1, 0))
    geno = np.zeros((n, 3))
    paths = list(itertools.product(range(H), repeat=n))

    def trans(p):
        w = 1.0 / H
        for j in range(1, n):
            w *= ((1 - r[j]) if p[j] == p[j - 1] else 0.0) + r[j] / H
        return w

    tw = [trans(p) for p in paths]
    for p1, w1 in zip(paths, tw):
        for p2, w2 in zip(paths, tw):
            base = w1 * w2
            t0 = {}
            t1 = {}
            for j in range(n):
                u, v = p1[j], p2[j]
                if g[j] == 0:
                    base *= e[j][0][u] * e[j][0][v]
                elif g[j] == 2:
                    base *= e[j][1][u] * e[j][1][v]
                elif g[j] == 1:
                    t0[j] = e[j][0][u] * e[j][1][v]  # homolog 1 emits allele 0
                    t1[j] = e[j][1][u] * e[j][0][v]
            tot = base
            for j in hets:
                tot *= t0[j] + t1[j]
            L += tot
            for j in range(n):
                geno[j, X[p1[j], j] + X[p2[j], j]] += tot
            for i in range(len(hets) - 1):
                ja, jb = hets[i], hets[i + 1]
                w = base
                for j in hets:
                    if j != ja and j != jb:
                        w *= t0[j] + t1[j]
                same[i] += w * (t0[ja] * t0[jb] + t1[ja] * t1[jb])
    return L, same / L, geno / L


def dip_dense(X, g, r, mu):
    """
    Dense O(H^2 n) diploid forward-backward with phase tracking.

    Returns log likelihood, P(same phase) per consecutive heterozygote pair,
    copied allele-count posteriors, and the list of oriented forward matrices
    (scaled) for inspection.
    """
    H, n = X.shape
    hets = [j for j in range(n) if g[j] == 1]

    def T(M, rj):
        # T^T M T for T = (1 - r) I + (r / H) 1 1^T
        rs = M.sum(axis=1, keepdims=True)
        cs = M.sum(axis=0, keepdims=True)
        return (
            (1 - rj) ** 2 * M + (1 - rj) * rj / H * (rs + cs) + (rj / H) ** 2 * M.sum()
        )

    def emit(G, sym, j):
        """Apply the observation at site j to an oriented matrix."""
        e0, e1 = dip_emission_parts(X, j, mu)
        if g[j] < 0:
            return G, sym
        if g[j] == 0:
            return G * np.outer(e0, e0), sym
        if g[j] == 2:
            return G * np.outer(e1, e1), sym
        full = G if sym else G + G.T
        return full * np.outer(e0, e1), False

    # forward: Gf[j] oriented by the most recent het at or before j
    Gf, symf, loglik = [], [], 0.0
    G = np.full((H, H), 1.0 / H**2)
    sym = True
    for j in range(n):
        if j > 0:
            G = T(G, r[j])
        G, sym = emit(G, sym, j)
        mass = G.sum() * (1 if sym else 2)
        loglik += math.log(mass)
        G = G / mass
        Gf.append(G)
        symf.append(sym)
    # backward: Gb[j] covers sites > j, oriented by the next het after j
    Gb, symb = [None] * n, [None] * n
    G = np.ones((H, H))
    sym = True
    Gb[n - 1], symb[n - 1] = G, sym
    for j in range(n - 1, 0, -1):
        G, sym = emit(G, sym, j)
        G = T(G, r[j])
        G = G / G.sum()
        Gb[j - 1], symb[j - 1] = G, sym
    same = []
    for i in range(len(hets) - 1):
        j = hets[i]
        s = (Gf[j] * Gb[j]).sum()
        o = (Gf[j] * Gb[j].T).sum()
        same.append(s / (s + o))
    geno = np.zeros((n, 3))
    for j in range(n):
        Ff = Gf[j] if symf[j] else Gf[j] + Gf[j].T
        Fb = Gb[j] if symb[j] else Gb[j] + Gb[j].T
        P = Ff * Fb
        a = X[:, j]
        for x in (0, 1):
            for z in (0, 1):
                geno[j, x + z] += P[np.ix_(a == x, a == z)].sum()
        geno[j] /= geno[j].sum()
    # orient[j, a, b]: the homolog that emitted allele 0 at the most recent
    # heterozygote at or before j copies allele a at site j, the other copies b.
    orient = np.full((n, 2, 2), np.nan)
    for j in range(n):
        if symf[j]:
            continue
        Fb = Gb[j] if symb[j] else Gb[j] + Gb[j].T
        P = Gf[j] * Fb
        a = X[:, j]
        for x in (0, 1):
            for z in (0, 1):
                orient[j, x, z] = P[np.ix_(a == x, a == z)].sum()
        orient[j] /= orient[j].sum()
    return loglik, np.array(same), geno, orient


def dip_brute_oriented(X, g, r, mu):
    """Brute-force version of the oriented posterior of dip_dense."""
    H, n = X.shape
    hets = [j for j in range(n) if g[j] == 1]
    e = [dip_emission_parts(X, j, mu) for j in range(n)]
    orient = np.zeros((n, 2, 2))
    paths = list(itertools.product(range(H), repeat=n))
    for p1 in paths:
        for p2 in paths:
            base = 1.0 / H**2
            for j in range(1, n):
                base *= ((1 - r[j]) if p1[j] == p1[j - 1] else 0.0) + r[j] / H
                base *= ((1 - r[j]) if p2[j] == p2[j - 1] else 0.0) + r[j] / H
            t0, t1 = {}, {}
            for j in range(n):
                u, v = p1[j], p2[j]
                if g[j] == 0:
                    base *= e[j][0][u] * e[j][0][v]
                elif g[j] == 2:
                    base *= e[j][1][u] * e[j][1][v]
                elif g[j] == 1:
                    t0[j] = e[j][0][u] * e[j][1][v]
                    t1[j] = e[j][1][u] * e[j][0][v]
            for j in range(n):
                last = [i for i in hets if i <= j]
                if not last:
                    continue
                i = last[-1]
                w = base
                for k in hets:
                    if k != i:
                        w *= t0[k] + t1[k]
                orient[j, X[p1[j], j], X[p2[j], j]] += w * t0[i]
                orient[j, X[p2[j], j], X[p1[j], j]] += w * t1[i]
    for j in range(n):
        if orient[j].sum() > 0:
            orient[j] /= orient[j].sum()
        else:
            orient[j] = np.nan
    return orient


# --------------------------------------------------------------------------
# Test data
# --------------------------------------------------------------------------


def one_allele_rule(X, q, mu, diploid):
    """The package's rule: no mutation where panel and query show one allele."""
    mu = mu.copy()
    shown = {0: {0}, 1: {0, 1}, 2: {1}} if diploid else {0: {0}, 1: {1}}
    for j in range(X.shape[1]):
        seen = set(X[:, j].tolist()) | shown.get(int(q[j]), set())
        if len(seen) == 1:
            mu[j] = 0
    return mu


def random_case(seed, H, n, diploid, pmiss=0.2, phet=None):
    rng = np.random.default_rng(seed)
    X = (rng.random((H, n)) < rng.uniform(0.2, 0.8, n)).astype(int)
    r = rng.uniform(0.02, 0.5, n)
    mu = rng.uniform(0.01, 0.2, n)
    q = rng.integers(0, 3 if diploid else 2, n)
    if phet is not None:
        q = np.where(rng.random(n) < phet, 1, rng.choice([0, 2], n))
    q = np.where(rng.random(n) < pmiss, core.MISSING, q)
    return X, q, r, one_allele_rule(X, q, mu, diploid)


def mosaic_case(seed, H=60, n=150, founders=6, pmiss=0.3):
    """A panel with haplotype structure, and a diploid query copied from it."""
    rng = np.random.default_rng(seed)
    F = (rng.random((founders, n)) < 0.4).astype(int)

    def mosaic():
        k = rng.integers(founders)
        h = np.zeros(n, dtype=int)
        for j in range(n):
            if rng.random() < 0.03:
                k = rng.integers(founders)
            h[j] = F[k, j] ^ (rng.random() < 0.01)
        return h

    X = np.array([mosaic() for _ in range(H)])
    g = mosaic() + mosaic()
    g = np.where(rng.random(n) < pmiss, core.MISSING, g)
    return X, g, np.full(n, 0.02), one_allele_rule(X, g, np.full(n, 0.01), True)


def dosage(geno):
    return geno @ np.array([0, 1, 2])


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(5))
def test_column_runs(seed):
    X, _, _, _ = random_case(seed, 12, 9, False)
    cols = pf.column_runs(X.T)
    order = np.arange(12)
    for j, (runs, f0) in enumerate(cols):
        col = X[order, j]
        assert [a for a, _ in runs] == [k for k, _ in itertools.groupby(col)]
        assert [ln for _, ln in runs] == [
            len(list(grp)) for _, grp in itertools.groupby(col)
        ]
        assert f0 == np.sum(col == 0)
        # prefix order after site j: sort by the sequence read backwards from j
        order = np.array(sorted(range(12), key=lambda h: (tuple(X[h, j::-1]), h)))
        if j + 1 < len(cols):
            # ties keep the original order, as in the stable partition
            rev = [tuple(X[h, j::-1]) for h in order]
            assert rev == sorted(rev)


@pytest.mark.parametrize("seed", range(12))
def test_haploid_against_enumeration(seed):
    rng = np.random.default_rng(seed)
    X, y, r, mu = random_case(
        seed, int(rng.integers(2, 6)), int(rng.integers(2, 7)), False
    )
    L, post = hap_brute(X, y, r, mu)
    res = pf.forwards_backwards_haploid(X.T, y, r, mu, seed=seed)
    expected = np.array([post[j, X[:, j] == 1].sum() for j in range(X.shape[1])])
    assert res.log_likelihood == pytest.approx(math.log(L), abs=1e-12)
    np.testing.assert_allclose(res.allele_posterior, expected, atol=1e-12)


@pytest.mark.parametrize("seed", range(3))
def test_haploid_against_matrix_algorithms(seed):
    X, y, r, mu = random_case(seed, 80, 70, False)
    r[0] = 0
    kwargs = dict(reference_panel=X.T, query=y[None, :], ploidy=1, prob_recombination=r)
    F, c, ll = lshmm.forwards(**kwargs, prob_mutation=mu, scale_mutation_rate=False)
    B = lshmm.backwards(
        normalisation_factor_from_forward=c,
        **kwargs,
        prob_mutation=mu,
        scale_mutation_rate=False
    )
    post = F * B
    post /= post.sum(axis=1, keepdims=True)
    expected = np.array([post[j, X[:, j] == 1].sum() for j in range(X.shape[1])])
    res = pf.forwards_backwards_haploid(X.T, y, r, mu)
    assert res.log_likelihood == pytest.approx(ll * math.log(10), abs=1e-9)
    np.testing.assert_allclose(res.allele_posterior, expected, atol=1e-10)


def test_haploid_work_follows_runs_not_panel_size():
    # Work per site is bounded by a multiple of (runs in the PBWT column) x
    # log2(panel size). It is below the panel size only when runs are few.
    X, _, r, mu = mosaic_case(1, H=400, n=200)
    y = X[0].copy()
    res = pf.forwards_backwards_haploid(X[1:].T, y, r, mu)
    runs = np.array([len(c[0]) for c in pf.column_runs(X[1:].T)])
    assert res.work.shape == runs.shape
    assert np.all(res.work <= 8 * (runs + 2) * np.log2(399))
    # a panel of few distinct haplotypes has few runs per column
    rng = np.random.default_rng(5)
    base = rng.integers(0, 2, size=(4, 200))
    panel = base[rng.integers(0, 4, size=399)]
    res = pf.forwards_backwards_haploid(panel.T, y, r, mu)
    assert res.work[5:].mean() < 399 / 2


def run_exact_diploid(X, g, r, mu, seed=1):
    return pf.forwards_backwards_diploid(X.T, g, r, mu, rank=None, cap="age", seed=seed)


@pytest.mark.parametrize("seed", range(12))
def test_diploid_exact_against_enumeration(seed):
    rng = np.random.default_rng(seed)
    if seed < 8:
        X, g, r, mu = random_case(
            seed, int(rng.integers(2, 4)), int(rng.integers(2, 5)), True, pmiss=0.15
        )
    else:  # mostly heterozygous, to exercise several phase histories
        X, g, r, mu = random_case(seed, 2, 5, True, pmiss=0.15, phet=0.7)
    L, same, geno = dip_brute(X, g, r, mu)
    orient = dip_brute_oriented(X, g, r, mu)
    res = run_exact_diploid(X, g, r, mu, seed)
    assert res.log_likelihood == pytest.approx(math.log(L), abs=1e-12)
    np.testing.assert_allclose(res.phase_same, same, atol=1e-12)
    np.testing.assert_allclose(res.genotype_posterior, geno, atol=1e-12)
    np.testing.assert_allclose(res.phased_posterior, orient, atol=1e-12, equal_nan=True)
    assert list(res.het_sites) == [j for j in range(len(g)) if g[j] == 1]


@pytest.mark.parametrize("seed", range(3))
def test_diploid_exact_against_dense(seed):
    X, g, r, mu = random_case(seed, 30, 50, True, phet=0.1)
    hets = np.flatnonzero(g == 1)
    g[hets[7:]] = 0  # at most 7 heterozygotes: 64 phase histories
    ll, same, geno, orient = dip_dense(X, g, r, mu)
    res = run_exact_diploid(X, g, r, mu)
    assert res.max_terms == 2 ** max(len(np.flatnonzero(g == 1)) - 1, 0)
    assert res.log_likelihood == pytest.approx(ll, abs=1e-10)
    np.testing.assert_allclose(res.phase_same, same, atol=1e-10)
    np.testing.assert_allclose(res.genotype_posterior, geno, atol=1e-10)
    np.testing.assert_allclose(res.phased_posterior, orient, atol=1e-10, equal_nan=True)


@pytest.mark.parametrize("missing", [False, True])
def test_diploid_likelihood_against_matrix_algorithm(missing):
    X, g, r, mu = random_case(3, 20, 30, True, pmiss=0.2 if missing else 0.0, phet=0.15)
    hets = np.flatnonzero(g == 1)
    g[hets[6:]] = 2
    mu = one_allele_rule(X, g, mu, True)
    r[0] = 0
    _, _, ll = lshmm.forwards(
        reference_panel=X.T,
        query=g[None, :],
        ploidy=2,
        prob_recombination=r,
        prob_mutation=mu,
        scale_mutation_rate=False,
    )
    res = run_exact_diploid(X, g, r, mu)
    assert res.log_likelihood == pytest.approx(ll * math.log(10), abs=1e-9)


def test_dense_reference_against_enumeration():
    X, g, r, mu = random_case(5, 3, 4, True, phet=0.6)
    L, same, geno = dip_brute(X, g, r, mu)
    ll, same2, geno2, orient2 = dip_dense(X, g, r, mu)
    assert ll == pytest.approx(math.log(L), abs=1e-12)
    np.testing.assert_allclose(same2, same, atol=1e-12)
    np.testing.assert_allclose(geno2, geno, atol=1e-12)
    np.testing.assert_allclose(
        orient2, dip_brute_oriented(X, g, r, mu), atol=1e-12, equal_nan=True
    )


@pytest.mark.parametrize("seed", range(3))
def test_diploid_singular_value_cap(seed):
    X, g, r, mu = mosaic_case(seed)
    assert np.sum(g == 1) > 12
    ll, same, geno, orient = dip_dense(X, g, r, mu)
    errors = []
    for rank in (2, 4, 8, 16):
        res = pf.forwards_backwards_diploid(X.T, g, r, mu, rank=rank, cap="svd", tol=0)
        assert res.max_terms <= rank
        errors.append(abs(res.log_likelihood - ll))
    # measured: rank 8 errors 3e-4 to 6e-3, rank 16 errors 2e-6 to 1.1e-5
    assert errors[2] < 5e-2
    assert errors[3] < 1e-4
    assert errors[3] < errors[2] < errors[0]
    np.testing.assert_allclose(res.phase_same, same, atol=1e-3)
    np.testing.assert_allclose(dosage(res.genotype_posterior), dosage(geno), atol=1e-3)
    np.testing.assert_allclose(res.phased_posterior, orient, atol=1e-3, equal_nan=True)
    by_tol = pf.forwards_backwards_diploid(
        X.T, g, r, mu, rank=None, cap="svd", tol=1e-8
    )
    assert by_tol.log_likelihood == pytest.approx(ll, abs=1e-5)


@pytest.mark.parametrize("seed", range(3))
def test_diploid_age_cap(seed):
    X, g, r, mu = mosaic_case(seed)
    ll, same, geno, _ = dip_dense(X, g, r, mu)
    res = pf.forwards_backwards_diploid(X.T, g, r, mu, rank=4, cap="age")
    assert res.max_terms == 4
    assert res.log_likelihood == pytest.approx(ll, abs=1.0)
    np.testing.assert_allclose(res.genotype_posterior.sum(axis=1), 1)
    # exact when the query has at most log2(rank) + 1 heterozygotes
    hets = np.flatnonzero(g == 1)
    g[hets[3:]] = 0
    mu = one_allele_rule(X, g, mu, True)
    ll, same, geno, _ = dip_dense(X, g, r, mu)
    res = pf.forwards_backwards_diploid(X.T, g, r, mu, rank=4, cap="age")
    assert res.log_likelihood == pytest.approx(ll, abs=1e-10)
    np.testing.assert_allclose(res.phase_same, same, atol=1e-10)
    np.testing.assert_allclose(res.genotype_posterior, geno, atol=1e-10)


def test_result_does_not_depend_on_tree_shape():
    X, g, r, mu = random_case(11, 25, 40, True, phet=0.1)
    a = pf.forwards_backwards_diploid(X.T, g, r, mu, seed=1)
    b = pf.forwards_backwards_diploid(X.T, g, r, mu, seed=2)
    assert a.log_likelihood == pytest.approx(b.log_likelihood, abs=1e-9)
    np.testing.assert_allclose(a.genotype_posterior, b.genotype_posterior, atol=1e-8)


def test_bad_inputs():
    X, g, r, mu = random_case(0, 5, 6, True)
    with pytest.raises(ValueError, match="biallelic"):
        bad = X.T.copy()
        bad[0, 0] = core.NONCOPY
        pf.forwards_backwards_diploid(bad, g, r, mu)
    with pytest.raises(ValueError, match="don't match"):
        pf.forwards_backwards_diploid(X.T, g[:-1], r, mu)
    with pytest.raises(ValueError, match="not allowed"):
        pf.forwards_backwards_haploid(X.T, np.full(6, 2), r, mu)
    with pytest.raises(ValueError, match="power of two"):
        pf.forwards_backwards_diploid(X.T, g, r, mu, rank=3, cap="age")
    with pytest.raises(ValueError, match="rank or a positive tol"):
        pf.forwards_backwards_diploid(X.T, g, r, mu, rank=None, cap="svd", tol=0)
    with pytest.raises(ValueError, match="cap must be"):
        pf.forwards_backwards_diploid(X.T, g, r, mu, cap="oldest")


@pytest.mark.parametrize("seed", range(2))
def test_diploid_against_joint_smoother(seed):
    # lshmm.phase_impute with max_rank=None is an exact dense calculation
    # written independently of this module.
    X, g, r, mu = mosaic_case(seed)
    panel = X.T.astype(np.int8)
    ref = lshmm.phase_impute(panel, g[None, :].astype(np.int8), r, mu, max_rank=None)
    res = pf.forwards_backwards_diploid(panel, g, r, mu, rank=16, cap="svd", tol=0)
    assert res.log_likelihood == pytest.approx(
        ref.log_likelihood * math.log(10), abs=1e-4
    )
    missing = g == core.MISSING
    np.testing.assert_allclose(
        res.genotype_posterior[missing], ref.genotype_probabilities[missing], atol=1e-4
    )
    np.testing.assert_allclose(
        res.phase_same, ref.same_phase[res.het_sites[1:]], atol=1e-4
    )
