"""Test joint phasing and imputation on a tree sequence against a panel of its nodes."""

import msprime
import numpy as np
import pytest
import tskit

import lshmm
import lshmm.core as core

MISSING = core.MISSING


def get_ts(seed, num_samples=8, length=2e5, mutation_rate=2e-8, **kwargs):
    ts = msprime.sim_ancestry(
        num_samples // 2,
        sequence_length=length,
        recombination_rate=1e-8,
        population_size=1e4,
        random_seed=seed,
        **kwargs,
    )
    return msprime.sim_mutations(
        ts, rate=mutation_rate, model="binary", random_seed=seed
    )


def get_node_panel(ts):
    """The alleles of all nodes, with NONCOPY where a node is not in the tree."""
    H = np.full((ts.num_sites, ts.num_nodes), core.NONCOPY, dtype=np.int8)
    for tree in ts.trees():
        for site in tree.sites():
            for u in range(ts.num_nodes):
                if tree.parent(u) != tskit.NULL or tree.num_children(u) > 0:
                    H[site.id, u] = 0
            for mutation in site.mutations:
                allele = int(mutation.derived_state != site.ancestral_state)
                for u in tree.nodes(mutation.node):
                    if H[site.id, u] != core.NONCOPY:
                        H[site.id, u] = allele
    return H


def get_query(ts, seed, typed=0.5):
    """Copy two samples, with errors, and keep some of the genotypes."""
    rng = np.random.default_rng(seed)
    H = ts.genotype_matrix()
    query = np.sum(H[:, rng.choice(ts.num_samples, 2)] > 0, axis=1)
    error = rng.random(ts.num_sites) < 0.05
    query[error] = rng.integers(0, 3, size=np.sum(error))
    query[rng.random(ts.num_sites) >= typed] = MISSING
    r = rng.uniform(0.001, 0.1, size=ts.num_sites)
    mu = rng.uniform(0.001, 0.05, size=ts.num_sites)
    return query[np.newaxis].astype(np.int8), r, mu


def assert_same(ts, a, b, atol=1e-8):
    """Compare the results from the tree sequence and from the panel of its nodes."""
    # The panel starts with a probability of 1 / n for all its haplotypes, including those
    # that can't be copied at the first site.
    n = np.sum(get_node_panel(ts)[0] != core.NONCOPY)
    difference = a.log_likelihood - 2 * np.log10(ts.num_nodes / n) - b.log_likelihood
    assert abs(difference) < atol
    np.testing.assert_allclose(
        a.genotype_probabilities, b.genotype_probabilities, atol=atol
    )
    # The phase is given only that a site is heterozygous, so it's lost to rounding
    # where that is very unlikely.
    ok = b.genotype_probabilities[:, 1] > 1e-5
    np.testing.assert_allclose(a.same_phase[ok], b.same_phase[ok], atol=atol)


class TestAgainstPanel:
    def verify(self, ts, seed=1, typed=0.5, tolerance=1e-12):
        query, r, mu = get_query(ts, seed, typed)
        H = get_node_panel(ts)
        panel = lshmm.phase_impute(H, query, r, mu, max_rank=None)
        result = lshmm.phase_impute_ts(
            ts, query, r, mu, max_rank=None, tolerance=tolerance
        )
        assert_same(ts, result, panel)

    @pytest.mark.parametrize("typed", [0, 0.2, 1])
    @pytest.mark.parametrize("seed", [1, 2, 3])
    def test_one_tree(self, seed, typed):
        ts = msprime.sim_ancestry(5, random_seed=seed, sequence_length=100)
        ts = msprime.sim_mutations(ts, rate=0.1, model="binary", random_seed=seed)
        assert ts.num_mutations > ts.num_sites
        self.verify(ts, seed, typed)

    @pytest.mark.parametrize("tolerance", [0, 1e-12])
    @pytest.mark.parametrize("typed", [0.2, 0.6, 1])
    @pytest.mark.parametrize("seed", [1, 2, 3])
    def test_many_trees(self, seed, typed, tolerance):
        ts = get_ts(seed)
        assert ts.num_trees > 20
        self.verify(ts, seed, typed, tolerance=tolerance)

    def test_trees_without_sites(self):
        ts = get_ts(4, mutation_rate=2e-9)
        assert sum(tree.num_sites == 0 for tree in ts.trees()) > 20
        self.verify(ts)

    def test_node_returns_between_sites(self):
        # Node 3 is in the first and last trees, and there is no site in the other.
        tables = tskit.TableCollection(3)
        for time in [0, 0, 0, 1, 2]:
            tables.nodes.add_row(flags=int(time == 0), time=time)
        for left, right in [(0, 1), (2, 3)]:
            for parent, child in [(3, 0), (3, 1), (4, 2), (4, 3)]:
                tables.edges.add_row(left, right, parent, child)
        for child in range(3):
            tables.edges.add_row(1, 2, 4, child)
        for position, node in [(0, 0), (0.5, 3), (2, 1), (2.5, 2)]:
            site = tables.sites.add_row(position, "A")
            tables.mutations.add_row(site, node, "T")
        tables.sort()
        ts = tables.tree_sequence()
        assert ts.num_trees == 3
        for seed in range(5):
            self.verify(ts, seed, typed=1)

    def test_polytomies(self):
        ts = get_ts(5, model=msprime.BetaCoalescent(alpha=1.1), num_samples=20)
        assert any(
            tree.num_children(u) > 2 for tree in ts.trees() for u in tree.nodes()
        )
        self.verify(ts)

    def test_unary_nodes(self):
        ts = get_ts(6, coalescing_segments_only=False)
        self.verify(ts)

    def test_multiple_roots(self):
        ts = get_ts(7, num_samples=12, end_time=5e3)
        assert max(tree.num_roots for tree in ts.trees()) > 1
        self.verify(ts)

    def test_missing_flanks(self):
        ts = get_ts(8)
        ts = ts.delete_intervals([[5e4, 1e5]], simplify=False)
        self.verify(ts)

    def test_node_order(self):
        # Parents don't have to come after their children.
        ts = get_ts(9)
        self.verify(ts.subset(np.random.default_rng(1).permutation(ts.num_nodes)))

    def test_mutations_above_same_node(self):
        ts = msprime.sim_ancestry(3, random_seed=1, sequence_length=40)
        ts = msprime.sim_mutations(ts, rate=0.6, model="binary", random_seed=1)
        assert any(
            len({x.node for x in site.mutations}) < len(site.mutations)
            for site in ts.sites()
        )
        self.verify(ts)

    def test_no_mutations_at_site(self):
        ts = msprime.sim_ancestry(3, random_seed=1, sequence_length=10)
        tables = ts.dump_tables()
        for x in range(5):
            tables.sites.add_row(x, "A")
        ts = tables.tree_sequence()
        query = np.array([[0, 1, MISSING, 2, 1]])
        a = lshmm.phase_impute_ts(ts, query, 0.1, 0.1, tolerance=0)
        b = lshmm.phase_impute(get_node_panel(ts), query, 0.1, 0.1)
        assert_same(ts, a, b)

    def test_one_site(self):
        ts = msprime.sim_ancestry(3, random_seed=1)
        tables = ts.dump_tables()
        tables.sites.add_row(0, "A")
        tables.mutations.add_row(0, 1, "T")
        ts = tables.tree_sequence()
        for g in [0, 1, 2, MISSING]:
            query = np.array([[g]])
            a = lshmm.phase_impute_ts(ts, query, 0.1, 0.1, tolerance=0)
            b = lshmm.phase_impute(get_node_panel(ts), query, 0.1, 0.1)
            assert_same(ts, a, b)


class TestScaffold:
    @pytest.mark.parametrize("seed", [1, 2, 3])
    def test_same_as_panel(self, seed):
        ts = get_ts(seed)
        query, r, mu = get_query(ts, seed)
        scaffold = np.random.default_rng(seed).random(ts.num_sites) < 0.5
        kwargs = {"max_rank": None, "scaffold": scaffold}
        a = lshmm.phase_impute_ts(ts, query, r, mu, tolerance=0, **kwargs)
        b = lshmm.phase_impute(get_node_panel(ts), query, r, mu, **kwargs)
        assert_same(ts, a, b)

    def test_absent_variants(self):
        # Without these in the scaffold, the others have the same phase as they would if
        # the query was missing there.
        ts = get_ts(4)
        tables = ts.dump_tables()
        tables.sites.clear()
        tables.mutations.clear()
        absent = np.arange(ts.num_sites) % 4 == 0
        for site in ts.sites():
            tables.sites.append(site)
            if not absent[site.id]:
                for mutation in site.mutations:
                    tables.mutations.append(mutation.replace(parent=tskit.NULL))
        ts = tables.tree_sequence()
        query, r, mu = get_query(ts, 1, typed=1)
        query[0, absent] = 1
        a = lshmm.phase_impute_ts(ts, query, r, mu, max_rank=None)
        np.testing.assert_allclose(a.same_phase[absent], 0.5)
        query[0, absent] = MISSING
        b = lshmm.phase_impute_ts(ts, query, r, mu, max_rank=None)
        np.testing.assert_allclose(
            a.same_phase[~absent], b.same_phase[~absent], atol=1e-6
        )


class TestApproximation:
    @pytest.mark.parametrize("max_rank", [1, 4, 8])
    def test_same_as_panel(self, max_rank):
        ts = get_ts(10, num_samples=30)
        query, r, mu = get_query(ts, 1)
        a = lshmm.phase_impute_ts(ts, query, r, mu, max_rank=max_rank)
        b = lshmm.phase_impute(get_node_panel(ts), query, r, mu, max_rank=max_rank)
        assert a.max_rank == b.max_rank == max_rank
        assert_same(ts, a, b, atol=1e-6)

    def test_error_goes_down_with_tolerance(self):
        ts = get_ts(11, num_samples=50)
        query, r, mu = get_query(ts, 1)
        exact = lshmm.phase_impute_ts(ts, query, r, mu, max_rank=None, tolerance=0)
        errors = []
        for tolerance in [1, 1e-2, 1e-6]:
            result = lshmm.phase_impute_ts(
                ts, query, r, mu, max_rank=None, tolerance=tolerance
            )
            errors.append(abs(result.log_likelihood - exact.log_likelihood))
        assert errors[0] > errors[1] > errors[2]
        assert errors[2] < 1e-4


class TestBadInputs:
    def verify(self, match, ts=None, query=None, r=0.1, mu=0.1, **kwargs):
        if ts is None:
            ts = get_ts(1)
        if query is None:
            query = np.zeros((1, ts.num_sites), dtype=int)
        with pytest.raises(ValueError, match=match):
            lshmm.phase_impute_ts(ts, query, r, mu, **kwargs)

    def test_no_sites(self):
        self.verify("no sites", get_ts(1, mutation_rate=0))

    def test_multiallelic(self):
        ts = msprime.sim_ancestry(5, random_seed=1, sequence_length=10)
        ts = msprime.sim_mutations(ts, rate=1, random_seed=1)
        self.verify("more than two alleles", ts)

    def test_no_edges_at_site(self):
        ts = get_ts(1).delete_intervals([[5e4, 1e5]], simplify=False)
        tables = ts.dump_tables()
        tables.sites.add_row(6e4, "0")
        tables.sort()
        self.verify("no edges", tables.tree_sequence())

    def test_query_size(self):
        self.verify("Query", query=np.zeros((1, 3), dtype=int))

    @pytest.mark.parametrize("max_rank", [0, -1])
    def test_max_rank(self, max_rank):
        self.verify("rank", max_rank=max_rank)

    @pytest.mark.parametrize("tolerance", [-1, np.nan])
    def test_tolerance(self, tolerance):
        self.verify("Tolerance", tolerance=tolerance)

    def test_zero_likelihood(self):
        ts = msprime.sim_ancestry(3, random_seed=1)
        tables = ts.dump_tables()
        tables.sites.add_row(0, "A")
        ts = tables.tree_sequence()
        self.verify("zero likelihood", ts, query=np.array([[2]]), mu=0)
