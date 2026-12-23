"""Test phasing and imputation from reads against a sum over labels and pairs of haplotypes."""

import itertools
import sys

import numpy as np
import pytest

import lshmm
import lshmm.core as core

EXACT = dict(
    candidate_threshold=0, max_rank=None, beam=None, min_weight=0, max_open=None
)
PAIRS = [(0, 3), (1, 2), (2, 6), (4, 5)]


def get_example(seed, num_haps=5, num_sites=7, num_fragments=6):
    """Random panel, and fragments which cover up to three sites, with gaps."""
    rng = np.random.default_rng(seed)
    H = rng.integers(0, 2, size=(num_sites, num_haps)).astype(np.int8)
    r = rng.uniform(0.02, 0.4, size=num_sites)
    mu = rng.uniform(0.005, 0.05)
    fragments = []
    for _ in range(num_fragments):
        size = rng.integers(1, 4)
        sites = np.sort(rng.choice(num_sites, size, replace=False))
        fragments.append((sites, rng.uniform(0.02, 1, size=(size, 2))))
    return H, fragments, r, mu


def brute_force(H, fragments, r, mu, pairs=(), site_likelihoods=None):
    """
    Return the log likelihood, the probabilities of the genotypes, and the joint
    probabilities of the alleles at the pairs of sites, by summing over every labelling
    of the fragments with the matrix over all pairs of haplotypes.
    """
    m, n = H.shape
    M = np.array([[1 - mu, mu], [mu, 1 - mu]])

    def likelihood(masks):
        total = 0
        for labels in itertools.product([0, 1], repeat=len(fragments)):
            W = np.ones((m, 2, 2))
            if site_likelihoods is not None:
                W = W * site_likelihoods
            for label, (sites, lik) in zip(labels, fragments):
                for j, l in zip(sites, lik):
                    W[j] *= l[:, np.newaxis] if label == 0 else l[np.newaxis, :]
            F = np.full((n, n), 1 / n**2)
            for j in range(m):
                if j > 0:
                    T = (1 - r[j]) * np.eye(n) + r[j] / n
                    F = T @ F @ T
                E = M @ (W[j] * masks.get(j, 1)) @ M.T
                F = F * E[H[j]][:, H[j]]
            total += np.sum(F) * 0.5 ** len(fragments)
        return total

    def mask(a, b):
        out = np.zeros((2, 2))
        out[a, b] = 1
        return out

    L = likelihood({})
    genotype_probs = np.zeros((m, 3))
    haplotype_probs = np.zeros((2, m))
    for j in range(m):
        for a, b in itertools.product(range(2), repeat=2):
            p = likelihood({j: mask(a, b)}) / L
            genotype_probs[j, a + b] += p
            haplotype_probs[:, j] += p * a, p * b
    tables = {}
    for j, k in pairs:
        T = np.zeros((2, 2, 2, 2))
        for a, b, c, d in itertools.product(range(2), repeat=4):
            T[a, b, c, d] = likelihood({j: mask(a, b), k: mask(c, d)}) / L
        tables[(j, k)] = T
    return np.log10(L), genotype_probs, tables, haplotype_probs


@pytest.mark.parametrize("seed", range(8))
def test_exact_matches_brute_force(seed):
    H, fragments, r, mu = get_example(seed)
    ll, genotype_probs, tables, _ = brute_force(H, fragments, r, mu, PAIRS)
    result = lshmm.phase_impute_reads(H, fragments, r, mu, pairs=PAIRS, **EXACT)
    assert np.isclose(result.log_likelihood, ll, rtol=0, atol=1e-10)
    assert np.allclose(
        result.genotype_probabilities, genotype_probs, rtol=0, atol=1e-10
    )
    for pair in PAIRS:
        assert np.allclose(
            result.pair_probabilities[pair], tables[pair], rtol=0, atol=1e-10
        )
    assert result.num_skipped == 0


@pytest.mark.parametrize("seed", range(4))
def test_single_site_fragments_are_genotype_likelihoods(seed):
    H, fragments, r, mu = get_example(seed)
    fragments = [(sites[:1], lik[:1]) for sites, lik in fragments]
    ll, genotype_probs, _, _ = brute_force(H, fragments, r, mu)
    for kwargs in [{}, dict(link_fragments=False)]:
        result = lshmm.phase_impute_reads(H, fragments, r, mu, max_rank=None, **kwargs)
        assert result.num_linking == 0
        assert np.isclose(result.log_likelihood, ll, rtol=0, atol=1e-10)
        assert np.allclose(
            result.genotype_probabilities, genotype_probs, rtol=0, atol=1e-10
        )
    # The same likelihoods can be given by site.
    W = lshmm.genotype_likelihoods(len(H), fragments)
    result = lshmm.phase_impute_reads(H, [], r, mu, site_likelihoods=W, max_rank=None)
    assert np.isclose(result.log_likelihood, ll, rtol=0, atol=1e-10)


@pytest.mark.parametrize("seed", range(4))
def test_genotypes_match_phase_impute(seed):
    rng = np.random.default_rng(seed)
    m, n = 14, 8
    H = rng.integers(0, 2, size=(m, n)).astype(np.int8)
    H[:, :2] = [0, 1]  # Two alleles at every site, so that mutation is not set to zero.
    query = rng.choice([0, 1, 2, core.MISSING, core.MISSING], size=(1, m)).astype(
        np.int8
    )
    r = rng.uniform(0.01, 0.4, size=m)
    W = lshmm.genotype_tables(query)
    mu = rng.uniform(0.001, 0.1, size=m)
    expected = lshmm.phase_impute(H, query, r, mu, max_rank=None)
    result = lshmm.phase_impute_reads(H, [], r, mu, site_likelihoods=W, max_rank=None)
    assert np.isclose(result.log_likelihood, expected.log_likelihood, rtol=0, atol=1e-9)
    # At imputed sites phase_impute gives the alleles which are copied, and
    # phase_impute_reads those of the individual, so compare with almost no mutation.
    mu = 1e-10
    expected = lshmm.phase_impute(H, query, r, mu, max_rank=None)
    result = lshmm.phase_impute_reads(H, [], r, mu, site_likelihoods=W, max_rank=None)
    assert np.isclose(result.log_likelihood, expected.log_likelihood, rtol=0, atol=1e-7)
    assert np.allclose(
        result.genotype_probabilities,
        expected.genotype_probabilities,
        rtol=0,
        atol=1e-9,
    )


@pytest.mark.parametrize("seed", range(6))
def test_scaffold_matches_brute_force(seed):
    H, fragments, r, mu = get_example(seed)
    rng = np.random.default_rng(seed)
    scaffold = np.full((2, len(H)), core.MISSING, dtype=np.int8)
    scaffold[:, [1, 4]] = rng.integers(0, 2, size=(2, 2))
    scaffold[:, 5] = [0, 1]
    W = lshmm.scaffold_tables(scaffold)
    ll, genotype_probs, tables, haplotype_probs = brute_force(
        H, fragments, r, mu, PAIRS, site_likelihoods=W
    )
    result = lshmm.phase_impute_reads(
        H, fragments, r, mu, pairs=PAIRS, scaffold=scaffold, **EXACT
    )
    assert np.isclose(result.log_likelihood, ll, rtol=0, atol=1e-10)
    assert np.allclose(
        result.genotype_probabilities, genotype_probs, rtol=0, atol=1e-10
    )
    assert np.allclose(
        result.haplotype_probabilities, haplotype_probs, rtol=0, atol=1e-10
    )
    assert np.allclose(
        result.haplotype_probabilities[:, [1, 4, 5]], scaffold[:, [1, 4, 5]], atol=1e-12
    )
    for pair in PAIRS:
        assert np.allclose(
            result.pair_probabilities[pair], tables[pair], rtol=0, atol=1e-10
        )


def test_scaffold_phases_rare_variants_in_different_exons():
    # Sites 0 and 3 are on an array and phased. Sites 1 and 4 are variants which
    # the panel lacks, each seen on fragments with the scaffold site beside it.
    H = np.array([[0, 1, 0, 1], [0, 0, 0, 0], [0, 0, 1, 1], [0, 1, 1, 0], [0, 0, 0, 0]])
    scaffold = np.full((2, 5), core.MISSING, dtype=np.int8)
    scaffold[:, 0] = [1, 0]
    scaffold[:, 3] = [0, 1]
    e = 0.01
    ref, alt = [1 - e, e], [e, 1 - e]
    fragments = []
    for _ in range(5):
        # Allele 1 at site 1 is with allele 1 at site 0: the first haplotype.
        fragments += [([0, 1], [alt, alt]), ([0, 1], [ref, ref])]
        # Allele 1 at site 4 is with allele 1 at site 3: the second haplotype.
        fragments += [([3, 4], [alt, alt]), ([3, 4], [ref, ref])]
    result = lshmm.phase_impute_reads(
        H, fragments, 0.05, 1e-3, pairs=[(1, 4), (0, 1), (0, 3)], scaffold=scaffold
    )
    first, second = result.haplotype_probabilities
    assert first[1] > 0.99 and second[1] < 0.01
    assert first[4] < 0.01 and second[4] > 0.99
    on_first = result.alt_on_first_probability()
    assert on_first[1] > 0.99 and on_first[4] < 0.01
    # The two rare variants are on different copies.
    assert result.trans_probability(1, 4) > 0.99
    # Pairs with a scaffold site, where most pairs of alleles are impossible.
    assert result.trans_probability(0, 1) < 0.01
    assert np.isclose(result.pair_probabilities[(0, 3)][1, 0, 0, 1], 1)
    with pytest.raises(ValueError, match="Scaffold"):
        lshmm.phase_impute_reads(H, fragments, 0.05, 1e-3, scaffold=scaffold[:, :3])


def test_reads_phase_a_variant_absent_from_panel():
    # Site 1 is not in the panel. Fragments tie its allele 1 to allele 1 at site 0 or 2.
    H = np.array([[0, 1, 0, 1], [0, 0, 0, 0], [0, 0, 1, 1]], dtype=np.int8)
    e = 0.01
    ref, alt = [1 - e, e], [e, 1 - e]
    for other, expected_trans in [(alt, 0), (ref, 1)]:
        fragments = []
        for _ in range(5):
            fragments.append(([0, 1], [alt, alt]))
            fragments.append(([0, 1], [ref, ref]))
            fragments.append(([1, 2], [alt, other]))
            fragments.append(([1, 2], [ref, ref if other is alt else alt]))
        result = lshmm.phase_impute_reads(
            H, fragments, 0.05, 1e-3, pairs=[(0, 1), (1, 2)]
        )
        assert np.argmax(result.genotype_probabilities, axis=1).tolist() == [1, 1, 1]
        assert result.trans_probability(0, 1) < 0.01
        assert abs(result.trans_probability(1, 2) - expected_trans) < 0.01
        assert result.both_heterozygous_probability(0, 1) > 0.99
        # Without the labels, the phase of the absent variant is unknown.
        unlinked = lshmm.phase_impute_reads(
            H, fragments, 0.05, 1e-3, pairs=[(0, 1)], link_fragments=False
        )
        assert unlinked.num_linking == 0
        assert abs(unlinked.trans_probability(0, 1) - 0.5) < 1e-6


def get_read_example(seed, num_haps=12, num_sites=24, num_fragments=40, error=0.02):
    """Fragments read with errors from two haplotypes, which are mosaics of the panel."""
    rng = np.random.default_rng(seed)
    H = rng.integers(0, 2, size=(num_sites, num_haps)).astype(np.int8)
    sites = np.arange(num_sites)
    haplotypes = [
        H[sites, np.where(sites < cut, a, b)]
        for a, b, cut in zip(rng.choice(num_haps, 2), rng.choice(num_haps, 2), [8, 15])
    ]
    fragments = []
    for _ in range(num_fragments):
        start = rng.integers(0, num_sites - 2)
        covered = np.arange(start, min(start + rng.integers(1, 4), num_sites))
        alleles = haplotypes[rng.integers(2)][covered] ^ (
            rng.random(len(covered)) < error
        )
        lik = np.where(alleles[:, np.newaxis] == [0, 1], 1 - error, error)
        fragments.append((covered, lik))
    return H, fragments, np.full(num_sites, 0.05), 0.01


@pytest.mark.parametrize("seed", range(4))
def test_defaults_are_close_to_exact(seed):
    H, fragments, r, mu = get_read_example(seed)
    pairs = [(3, 9), (10, 11)]
    exact = lshmm.phase_impute_reads(H, fragments, r, mu, pairs=pairs, **EXACT)
    result = lshmm.phase_impute_reads(H, fragments, r, mu, pairs=pairs)
    assert result.num_linking > 0
    assert np.allclose(
        result.genotype_probabilities, exact.genotype_probabilities, rtol=0, atol=2e-3
    )
    for pair in pairs:
        assert np.allclose(
            result.pair_probabilities[pair],
            exact.pair_probabilities[pair],
            rtol=0,
            atol=2e-3,
        )


@pytest.mark.parametrize("seed", range(3))
def test_block_size_does_not_change_the_result(seed, monkeypatch):
    H, fragments, r, mu = get_read_example(seed)
    m = H.shape[0]
    pairs = [(0, 1), (2, 13), (5, m - 1), (m - 2, m - 1)]
    smoother = sys.modules["lshmm.phase_impute_reads"]._Smoother
    results = []
    for size in [3, 1000]:
        monkeypatch.setattr(smoother, "block_size", size)
        results.append(lshmm.phase_impute_reads(H, fragments, r, mu, pairs=pairs))
    a, b = results
    assert np.array_equal(a.allele_probabilities, b.allele_probabilities)
    for pair in pairs:
        assert np.array_equal(a.pair_probabilities[pair], b.pair_probabilities[pair])
    assert a.log_likelihood == b.log_likelihood
    assert (a.max_rank, a.max_labellings, a.num_skipped) == (
        b.max_rank,
        b.max_labellings,
        b.num_skipped,
    )


def get_scaffold_example(seed):
    rng = np.random.default_rng(seed)
    H = rng.integers(0, 2, size=(8, 5)).astype(np.int8)
    scaffold = np.full((2, 8), core.MISSING, dtype=np.int8)
    scaffold[:, [0, 3, 4, 7]] = [[0, 1, 1, 0], [1, 0, 1, 1]]
    fragments = []
    for _ in range(5):
        start = rng.integers(0, 6)
        sites = np.arange(start, start + 3)
        fragments.append((sites, rng.uniform(0.05, 0.95, size=(3, 2))))
    return H, scaffold, fragments


def brute_force_scaffold(H, fragments, r, mu, scaffold, switch, flip, pairs):
    """
    The same as brute_force with a scaffold whose phase has errors: a sum over which
    haplotype of the individual the first scaffold haplotype is at each
    heterozygous site of the scaffold, starting with the first.
    """
    m = H.shape[0]
    typed = np.flatnonzero(scaffold[0] != core.MISSING)
    hets = typed[scaffold[0, typed] != scaffold[1, typed]]
    total, gp, hp = 0, 0, 0
    tables = {pair: 0 for pair in pairs}
    for labels in itertools.product([0, 1], repeat=len(hets) - 1):
        labels = (0,) + labels
        changes = int(np.sum(np.diff(labels) != 0))
        prior = switch**changes * (1 - switch) ** (len(hets) - 1 - changes)
        W = np.ones((m, 2, 2))
        for j in typed:
            W[j] = 0
            W[j, scaffold[0, j], scaffold[1, j]] = W[
                j, scaffold[1, j], scaffold[0, j]
            ] = 1
        for j, label in zip(hets, labels):
            lik = np.where(scaffold[0, j] == np.arange(2), 1 - flip, flip)
            W[j] *= lik[:, np.newaxis] if label == 0 else lik[np.newaxis, :]
        if prior == 0 or not np.any(W.reshape(m, 4).sum(axis=1) > 0):
            continue
        ll, gp_one, tables_one, hp_one = brute_force(
            H, fragments, r, mu, pairs, site_likelihoods=W
        )
        weight = prior * 10**ll
        if not weight > 0:
            continue
        total += weight
        gp = gp + weight * gp_one
        hp = hp + weight * hp_one
        for pair in pairs:
            tables[pair] = tables[pair] + weight * tables_one[pair]
    return (
        np.log10(total),
        gp / total,
        {pair: table / total for pair, table in tables.items()},
        hp / total,
    )


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("switch, flip", [(0.2, 0), (0, 0.15), (0.1, 0.05)])
def test_scaffold_errors_match_brute_force(seed, switch, flip):
    H, scaffold, fragments = get_scaffold_example(seed)
    pairs = [(0, 7), (1, 5), (3, 4)]
    r = np.full(8, 0.1)
    expected_ll, expected_gp, expected_tables, expected_hp = brute_force_scaffold(
        H, fragments, r, 0.02, scaffold, switch, flip, pairs
    )
    result = lshmm.phase_impute_reads(
        H,
        fragments,
        r,
        0.02,
        pairs=pairs,
        scaffold=scaffold,
        scaffold_switch_error=switch,
        scaffold_flip_error=flip,
        candidate_threshold=0,
        max_rank=None,
        beam=None,
        min_weight=0,
        max_open=None,
    )
    assert np.allclose(result.genotype_probabilities, expected_gp)
    for pair in pairs:
        assert np.allclose(result.pair_probabilities[pair], expected_tables[pair])
    assert np.allclose(result.haplotype_probabilities, expected_hp)
    assert np.isclose(result.log_likelihood, expected_ll)
    assert result.num_linking <= len(fragments)


def test_scaffold_flip_error_allows_for_one_wrong_site():
    # Two panel haplotypes that differ at every site. The scaffold has the phase of
    # one site in the middle wrong.
    H = np.array([[0, 1]] * 7, dtype=np.int8)
    scaffold = np.array([[0, 0, 0, 1, 0, 0, 0], [1, 1, 1, 0, 1, 1, 1]], dtype=np.int8)
    result = lshmm.phase_impute_reads(
        H, [], 1e-3, 1e-4, scaffold=scaffold, scaffold_flip_error=0.01, pairs=[(2, 3)]
    )
    assert np.allclose(result.genotype_probabilities[:, 1], 1)
    assert np.all(result.alt_on_first_probability() < 0.01)
    assert result.trans_probability(2, 3) < 0.01
    # A switch error alone needs two errors to explain it.
    switched = lshmm.phase_impute_reads(
        H, [], 1e-3, 1e-4, scaffold=scaffold, scaffold_switch_error=0.01, pairs=[(2, 3)]
    )
    assert result.trans_probability(2, 3) < switched.trans_probability(2, 3)


def test_scaffold_switch_error_allows_for_a_wrong_scaffold():
    # Two panel haplotypes that differ at every site. The scaffold has the phase of
    # its last site wrong: only an error in the scaffold or two mutations explain it.
    H = np.array([[0, 1]] * 6, dtype=np.int8)
    scaffold = np.array([[0, 0, 0, 0, 0, 1], [1, 1, 1, 1, 1, 0]], dtype=np.int8)
    certain = lshmm.phase_impute_reads(H, [], 1e-3, 1e-4, scaffold=scaffold)
    assert np.allclose(certain.alt_on_first_probability()[-1], 1)
    allowed = lshmm.phase_impute_reads(
        H, [], 1e-3, 1e-4, scaffold=scaffold, scaffold_switch_error=0.01
    )
    assert np.allclose(allowed.genotype_probabilities[:, 1], 1)
    first = allowed.alt_on_first_probability()
    assert np.all(first[:5] < 1e-6)
    assert first[-1] < 0.05
    # With no errors allowed for in the limit, the two agree.
    small = lshmm.phase_impute_reads(
        H, [], 1e-3, 1e-4, scaffold=scaffold, scaffold_switch_error=1e-12
    )
    assert np.allclose(
        small.haplotype_probabilities, certain.haplotype_probabilities, atol=1e-5
    )


def test_pairs_with_many_reads_between_them():
    # The likelihood of the reads between the two sites is too small for a double.
    m = 80
    H = np.array([[0, 1, 0, 1], [0, 0, 1, 1]] * (m // 2), dtype=np.int8)
    fragments, scaled = [], []
    for start in range(m - 1):
        for hap in (0, 3):
            sites = np.array([start, start + 1])
            lik = np.where(H[sites, hap][:, np.newaxis] == [0, 1], 0.99, 0.01)
            fragments.extend([(sites, lik * 1e-3)] * 2)
            scaled.extend([(sites, lik)] * 2)
    pairs = [(0, m - 1), (1, 40)]
    result = lshmm.phase_impute_reads(H, fragments, 0.05, 0.01, pairs=pairs)
    expected = lshmm.phase_impute_reads(H, scaled, 0.05, 0.01, pairs=pairs)
    assert result.log_likelihood < -1000
    for pair in pairs:
        assert np.isclose(np.sum(result.pair_probabilities[pair]), 1)
        assert np.allclose(
            result.pair_probabilities[pair], expected.pair_probabilities[pair]
        )
        assert np.isfinite(result.trans_probability(*pair))


def test_bad_inputs():
    H, fragments, r, mu = get_example(0)
    with pytest.raises(ValueError, match="alleles 0 and 1"):
        lshmm.phase_impute_reads(np.where(H == 1, core.NONCOPY, H), fragments, r, mu)
    with pytest.raises(ValueError, match="outside the panel"):
        lshmm.phase_impute_reads(H, [([99], [[0.5, 0.5]])], r, mu)
    with pytest.raises(ValueError, match="size"):
        lshmm.phase_impute_reads(H, [([0, 1], [[0.5, 0.5]])], r, mu)
    with pytest.raises(ValueError, match="more than once"):
        lshmm.phase_impute_reads(H, [([1, 1], [[0.5, 0.5], [0.5, 0.5]])], r, mu)
    with pytest.raises(ValueError, match="pair of sites"):
        lshmm.phase_impute_reads(H, fragments, r, mu, pairs=[(3, 3)])
    with pytest.raises(ValueError, match="Site likelihoods"):
        lshmm.phase_impute_reads(H, fragments, r, mu, site_likelihoods=np.ones((2, 2)))
