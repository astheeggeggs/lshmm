"""
Joint phasing and imputation on a tree sequence.

This is the model and the algorithm of phase_impute, where the haplotypes in the panel
are the nodes in the local trees, that is, the samples and their ancestors.
Rows of P and Q are almost the same for nodes that have had the same alleles, so they are
stored for a few marked nodes, and any other node has the row of its closest marked
ancestor. Each step then takes time in the number of marked nodes, rather than all nodes.
Every root is marked.

Storing values on a tree is how the haploid algorithm in tskit works. There each value is
a number, and here it is a row of P and a row of Q.
"""

import dataclasses

import numpy as np

from lshmm import core, jit
from lshmm.phase_impute import (
    Factors,
    ZeroLikelihoodError,
    _compress_svd,
    allele_pairs,
    check_query,
    check_scaffold,
    make_result,
    observe,
    same_phase_probability,
)


@jit.numba_njit
def _find_changes(position, left, right, parent, child, insertion, removal, num_nodes):
    """
    Return the net changes of parent between each site and the one before it, starting
    from no edges: the nodes, their old and new parents, and the first change by site.

    Trees without sites are skipped, so a node that is in the trees of two consecutive
    sites is taken to be there in between.
    """
    num_edges = len(left)
    size = 2 * num_edges
    node = np.zeros(size, dtype=np.int32)
    old = np.zeros(size, dtype=np.int32)
    new = np.zeros(size, dtype=np.int32)
    start = np.zeros(len(position) + 1, dtype=np.int64)
    before = np.full(num_nodes, -1, dtype=np.int32)
    after = np.full(num_nodes, -1, dtype=np.int32)
    last_seen = np.full(num_nodes, -1, dtype=np.int64)
    touched = np.zeros(num_nodes, dtype=np.int32)
    num_changes = 0
    a = 0
    b = 0
    for j in range(len(position)):
        x = position[j]
        num_touched = 0
        while True:
            next_in = left[insertion[a]] if a < num_edges else np.inf
            next_out = right[removal[b]] if b < num_edges else np.inf
            if min(next_in, next_out) > x:
                break
            if next_out <= next_in:
                edge = removal[b]
                after[child[edge]] = -1
                b += 1
            else:
                edge = insertion[a]
                after[child[edge]] = parent[edge]
                a += 1
            if last_seen[child[edge]] != j:
                last_seen[child[edge]] = j
                touched[num_touched] = child[edge]
                num_touched += 1
        for u in touched[:num_touched]:
            if before[u] != after[u]:
                node[num_changes] = u
                old[num_changes] = before[u]
                new[num_changes] = after[u]
                before[u] = after[u]
                num_changes += 1
        start[j + 1] = num_changes
    return node[:num_changes], old[:num_changes], new[:num_changes], start


@jit.numba_njit
def _change_tree(parent, size, node, new):
    """
    Give the nodes their new parents, and return the nodes that were not in the tree.

    The number of nodes in the subtree below u, including u, is size[u].
    It is zero if u is not in the tree.
    """
    old = parent[node]
    for u in node:
        p = parent[u]
        while p != -1:
            size[p] -= size[u]
            p = parent[p]
        parent[u] = -1
    arrived = np.zeros(2 * len(node), dtype=np.int32)
    num_arrived = 0
    for i in range(len(node)):
        if new[i] != -1:
            for u in (node[i], new[i]):
                if size[u] == 0:
                    size[u] = 1
                    arrived[num_arrived] = u
                    num_arrived += 1
    for i in range(len(node)):
        parent[node[i]] = new[i]
        p = new[i]
        while p != -1:
            size[p] += size[node[i]]
            p = parent[p]
    # A node with neither parent nor children is not in the tree.
    for i in range(len(node)):
        for u in (node[i], old[i]):
            if u != -1 and size[u] == 1 and parent[u] == -1:
                size[u] = 0
    return arrived[:num_arrived]


@jit.numba_njit
def _find_unmarked(parent, size, mark, nodes, others):
    """
    Return those of the other nodes that are in the tree but not marked, and the index of
    the closest marked ancestor of each.
    """
    mark[nodes] = np.arange(len(nodes))
    found = np.zeros(len(others), dtype=np.int32)
    source = np.zeros(len(others), dtype=np.int64)
    k = 0
    for u in others:
        if size[u] > 0 and mark[u] == -1:
            v = u
            while mark[v] == -1:
                v = parent[v]
            i = mark[v]
            found[k] = u
            source[k] = i if i < len(nodes) else source[i - len(nodes)]
            mark[u] = len(nodes) + k
            k += 1
    mark[nodes] = -1
    mark[found[:k]] = -1
    return found[:k], source[:k]


@jit.numba_njit
def _link(parent, size, mark, nodes):
    """
    Return the index of the closest marked ancestor of each marked node, or -1, and the
    number of nodes that have its row.
    """
    mark[nodes] = np.arange(len(nodes))
    above = np.full(len(nodes), -1, dtype=np.int64)
    count = np.zeros(len(nodes), dtype=np.float64)
    for i in range(len(nodes)):
        count[i] += size[nodes[i]]
        v = parent[nodes[i]]
        while v != -1 and mark[v] == -1:
            v = parent[v]
        if v != -1:
            above[i] = mark[v]
            count[mark[v]] -= size[nodes[i]]
    mark[nodes] = -1
    return above, count


@jit.numba_njit
def _inherit(above, value):
    """Replace each value of -1 by the value of the closest ancestor that has one."""
    for i in range(len(above)):
        k = i
        while value[k] == -1:
            k = above[k]
        found = value[k]
        k = i
        while value[k] == -1:
            value[k] = found
            k = above[k]


@jit.numba_njit
def _find_alleles(mark, nodes, above, mutation_node, mutation_allele):
    """Return the alleles of the marked nodes, which include those with mutations."""
    allele = np.full(len(nodes), -1, dtype=np.int64)
    allele[above == -1] = 0
    mark[nodes] = np.arange(len(nodes))
    for u, a in zip(mutation_node, mutation_allele):
        # The last mutation above a node is the most recent.
        if mark[u] != -1:
            allele[mark[u]] = a
    mark[nodes] = -1
    _inherit(above, allele)
    return allele


@jit.numba_njit
def _count_derived(parent, size, mark, mutation_node, mutation_allele):
    """Return the number of nodes with allele 1."""
    total = 0
    for u, a in zip(mutation_node, mutation_allele):
        v = u
        while v != -1 and mark[v] == -1:
            v = parent[v]
        total += size[u] * (a - (mark[v] if v != -1 else 0))
        mark[u] = a
    mark[mutation_node] = -1
    return total


@jit.numba_njit
def _find_distinct(above, P, Q, scale_P, scale_Q, tolerance):
    """
    Return which marked nodes to keep, so that any other node has a row close to that
    of its closest ancestor which is kept.
    """
    # The index of the row to use for each node.
    row = np.full(len(above), -1, dtype=np.int64)
    stack = np.zeros(len(above), dtype=np.int64)
    for i in range(len(above)):
        k = i
        n = 0
        while k != -1 and row[k] == -1:
            stack[n] = k
            n += 1
            k = above[k]
        while n > 0:
            n -= 1
            k = stack[n]
            row[k] = k
            if above[k] != -1:
                a = row[above[k]]
                diff_P = 0.0
                diff_Q = 0.0
                for c in range(P.shape[1]):
                    diff_P += abs(P[k, c] - P[a, c]) * scale_P[c]
                    diff_Q += abs(Q[k, c] - Q[a, c]) * scale_Q[c]
                if max(diff_P, diff_Q) <= tolerance:
                    row[k] = a
    return row == np.arange(len(above))


@jit.numba_njit
def _join(parent, size, mark, nodes_f, nodes_b, mutation_node, mutation_allele):
    """
    Return the rows of the forward and backward variables, the alleles, and the number of
    nodes, for each group of nodes in which they are all the same.
    """
    nodes = np.zeros(
        len(nodes_f) + len(nodes_b) + len(mutation_node), dtype=nodes_f.dtype
    )
    k = 0
    for group in (nodes_f, nodes_b, mutation_node):
        for u in group:
            if size[u] > 0 and mark[u] == -1:
                mark[u] = k
                nodes[k] = u
                k += 1
    nodes = nodes[:k]
    row_f = np.full(k, -1, dtype=np.int64)
    row_b = np.full(k, -1, dtype=np.int64)
    row_f[mark[nodes_f]] = np.arange(len(nodes_f))
    row_b[mark[nodes_b]] = np.arange(len(nodes_b))
    mark[nodes] = -1
    above, count = _link(parent, size, mark, nodes)
    _inherit(above, row_f)
    _inherit(above, row_b)
    allele = _find_alleles(mark, nodes, above, mutation_node, mutation_allele)
    return row_f, row_b, allele, count


@jit.numba_njit
def _sum_products(X, Y, row_x, row_y, allele, count):
    """Return the sum over nodes of the products of the rows of X and Y, by allele."""
    # First sum the rows of Y for each row of X.
    S = np.zeros((2, X.shape[0], Y.shape[1]))
    for i in range(len(count)):
        s = S[allele[i], row_x[i]]
        y = Y[row_y[i]]
        for t in range(Y.shape[1]):
            s[t] += count[i] * y[t]
    W = np.zeros((2, X.shape[1], Y.shape[1]))
    for a in range(2):
        for i in range(X.shape[0]):
            for s in range(X.shape[1]):
                x = X[i, s]
                for t in range(Y.shape[1]):
                    W[a, s, t] += x * S[a, i, t]
    return W


class _Sites:
    """The changes of the tree, and the mutations, at each site of a tree sequence."""

    def __init__(self, ts):
        tables = ts.tables
        edges = tables.edges
        self.num_sites = ts.num_sites
        self.num_nodes = ts.num_nodes
        self.node, self.old, self.new, self.change_start = _find_changes(
            tables.sites.position,
            edges.left,
            edges.right,
            edges.parent,
            edges.child,
            tables.indexes.edge_insertion_order,
            tables.indexes.edge_removal_order,
            ts.num_nodes,
        )
        self.mutation_start = np.searchsorted(
            tables.mutations.site, np.arange(ts.num_sites + 1)
        )
        self.mutation_node = np.array(tables.mutations.node)
        self.mutation_allele = np.zeros(ts.num_mutations, dtype=np.int64)
        for site in ts.sites():
            derived = [mutation.derived_state for mutation in site.mutations]
            if len(set(derived) - {site.ancestral_state}) > 1:
                raise ValueError(f"Site {site.id} has more than two alleles.")
            start = self.mutation_start[site.id]
            for k, state in enumerate(derived):
                self.mutation_allele[start + k] = state != site.ancestral_state

    def mutations(self, j):
        s = slice(self.mutation_start[j], self.mutation_start[j + 1])
        return self.mutation_node[s], self.mutation_allele[s]


class _LocalTree:
    """The tree at a site. It starts before the first site, without any edges."""

    def __init__(self, sites):
        self.sites = sites
        self.site = -1
        self.parent = np.full(sites.num_nodes, -1, dtype=np.int32)
        self.size = np.zeros(sites.num_nodes, dtype=np.int64)
        # Work space, which is -1 between calls.
        self.mark = np.full(sites.num_nodes, -1, dtype=np.int64)

    def next_change(self, step):
        """Return the nodes and their new parents, for a step of 1 or -1 sites."""
        j = max(self.site, self.site + step)
        s = slice(self.sites.change_start[j], self.sites.change_start[j + 1])
        return self.sites.node[s], (self.sites.new if step == 1 else self.sites.old)[s]

    def move(self, step):
        """Go to the site before or after, and return the nodes that were not there."""
        arrived = _change_tree(self.parent, self.size, *self.next_change(step))
        self.site += step
        return arrived

    def seek(self, j):
        while self.site != j:
            self.move(1 if j > self.site else -1)


@dataclasses.dataclass
class _State:
    """The factors, with a row for each marked node."""

    factors: Factors
    nodes: np.ndarray
    above: np.ndarray = None
    count: np.ndarray = None
    # Whether there are different nodes in the tree since the last emission.
    has_changed: bool = True


class _TreeSmoother:
    def __init__(self, sites, g, scaffold, r, mu, max_rank, tolerance):
        self.sites = sites
        self.g = g
        self.r = r
        self.max_rank = max_rank
        self.tolerance = tolerance
        self.max_rank_used = 1
        m = sites.num_sites
        self.n = np.zeros(m, dtype=np.int64)
        num_alleles = np.zeros(m, dtype=np.int8)
        has_both_alleles = np.zeros(m, dtype=bool)
        tree = _LocalTree(sites)
        for j in range(m):
            tree.move(1)
            self.n[j] = np.sum(tree.size > 0)
            if self.n[j] == 0:
                raise ValueError(f"There are no edges at site {j}.")
            derived = _count_derived(
                tree.parent, tree.size, tree.mark, *sites.mutations(j)
            )
            has_both_alleles[j] = 0 < derived < self.n[j]
            has_allele = [
                derived < self.n[j] or g[j] in [0, 1],
                derived > 0 or g[j] in [1, 2],
            ]
            num_alleles[j] = np.sum(has_allele)
        self.is_scaffold = check_scaffold(scaffold, g, has_both_alleles)
        self.e = core.get_emission_matrix_haploid(
            mu=mu, num_sites=m, num_alleles=num_alleles, scale_mutation_rate=True
        )

    def start(self, tree, value):
        """Give the same value to every node in the tree."""
        roots = np.flatnonzero((tree.size > 0) & (tree.parent == -1)).astype(np.int32)
        x = np.full((len(roots), 1), value)
        state = _State(Factors(x, x, False), roots)
        self.link(state, tree)
        return state

    def link(self, state, tree):
        state.above, state.count = _link(tree.parent, tree.size, tree.mark, state.nodes)

    def mark(self, state, tree, others):
        """Return a state in which the other nodes are marked too."""
        f = state.factors
        found, source = _find_unmarked(
            tree.parent, tree.size, tree.mark, state.nodes, others
        )
        P = np.vstack((f.P, f.P[source]))
        Q = np.vstack((f.Q, f.Q[source]))
        return _State(Factors(P, Q, f.is_phased), np.concatenate((state.nodes, found)))

    def merge(self, state, tree):
        """Remove the marked nodes with almost the same rows as those above them."""
        f = state.factors
        # With these weights, the difference between two rows of P bounds the norm of the
        # difference between the rows of P Q^T, and the same for Q.
        scale_P = np.sqrt(state.count @ f.Q**2)
        scale_Q = np.sqrt(state.count @ f.P**2)
        total = (state.count @ f.P) @ (state.count @ f.Q)
        keep = _find_distinct(
            state.above,
            f.P,
            f.Q,
            scale_P,
            scale_Q,
            self.tolerance * total / np.sum(state.count),
        )
        state = _State(Factors(f.P[keep], f.Q[keep], f.is_phased), state.nodes[keep])
        self.link(state, tree)
        return state

    def transition(self, state, tree, step):
        """Go to the site before or after."""
        f = state.factors
        j = max(tree.site, tree.site + step)
        sum_P = state.count @ f.P
        sum_Q = state.count @ f.Q
        changed, _ = tree.next_change(step)
        if len(changed) > 0:
            state = self.mark(state, tree, changed)
            arrived = tree.move(step)
            f = state.factors
            keep = tree.size[state.nodes] > 0
            zeros = np.zeros((len(arrived), f.P.shape[1]))
            state = _State(
                Factors(
                    np.vstack((f.P[keep], zeros)),
                    np.vstack((f.Q[keep], zeros)),
                    f.is_phased,
                ),
                np.concatenate((state.nodes[keep], arrived)),
            )
            self.link(state, tree)
            f = state.factors
        else:
            tree.move(step)
        r_n = self.r[j] / self.n[j]
        P = (1 - self.r[j]) * f.P + r_n * sum_P
        Q = (1 - self.r[j]) * f.Q + r_n * sum_Q
        state = _State(
            Factors(P, Q, f.is_phased), state.nodes, state.above, state.count
        )
        if len(changed) > 0:
            return self.merge(state, tree)
        state.has_changed = False
        return state

    def observe(self, state, tree):
        """Apply the emission at the site and normalise, returning the factor."""
        j = tree.site
        is_typed = self.g[j] != core.MISSING
        if not is_typed and not state.has_changed:
            # The transition has kept the total.
            return state, 1
        allele = np.zeros(len(state.nodes), dtype=np.int64)
        if is_typed:
            mutation_node, mutation_allele = self.sites.mutations(j)
            state = self.mark(state, tree, mutation_node)
            self.link(state, tree)
            allele = _find_alleles(
                tree.mark, state.nodes, state.above, mutation_node, mutation_allele
            )
        weight = np.sqrt(state.count)[:, np.newaxis]

        def compress(P, Q):
            P, Q = _compress_svd(P * weight, Q * weight, self.max_rank)
            return P / weight, Q / weight

        try:
            f, total = observe(
                state.factors,
                self.g[j],
                allele,
                self.e[j],
                compress,
                self.is_scaffold[j],
                state.count,
            )
        except ZeroLikelihoodError as err:
            raise ZeroLikelihoodError(
                f"The genotypes have zero likelihood at site {j}."
            ) from err
        self.max_rank_used = max(self.max_rank_used, f.P.shape[1])
        state = _State(f, state.nodes, state.above, state.count)
        return self.merge(state, tree) if is_typed else state, total

    def overlaps(self, f, b, tree):
        """Return the products of the forward and backward factors, by allele."""
        groups = _join(
            tree.parent,
            tree.size,
            tree.mark,
            f.nodes,
            b.nodes,
            *self.sites.mutations(tree.site),
        )
        X = np.hstack((f.factors.P, f.factors.Q))
        Y = np.hstack((b.factors.P, b.factors.Q))
        W = _sum_products(X, Y, *groups)
        s = f.factors.P.shape[1]
        t = b.factors.P.shape[1]
        return [(w[:s, :t], w[:s, t:], w[s:, :t], w[s:, t:]) for w in W]

    def run(self):
        """
        Return the log likelihood, the probability of each pair of alleles at the missing
        sites and the heterozygotes outside the scaffold, and the probability of the same
        phase at the heterozygotes in the scaffold.

        The forward variables are kept at the start of each block of about sqrt(m) sites,
        and the others are calculated again when the backward pass gets to the block.
        """
        m = self.sites.num_sites
        size = int(np.ceil(np.sqrt(m)))
        tree = _LocalTree(self.sites)
        tree.seek(0)
        f = self.start(tree, 1 / self.n[0])
        checkpoints = []
        log_likelihood = 0
        for j in range(m):
            if j > 0:
                f = self.transition(f, tree, 1)
            if j % size == 0:
                checkpoints.append(f)
            f, c = self.observe(f, tree)
            log_likelihood += np.log10(c)

        pairs = np.full((m, 2, 2), np.nan)
        same_phase = np.full(m, np.nan)
        next_het = -1
        tree_b = _LocalTree(self.sites)
        tree_b.seek(m - 1)
        b = self.start(tree_b, 1.0)
        for start in range((len(checkpoints) - 1) * size, -1, -size):
            tree.seek(start)
            forward = []
            before = checkpoints.pop()
            for j in range(start, min(start + size, m)):
                if j > start:
                    before = self.transition(f, tree, 1)
                f, _ = self.observe(before, tree)
                is_outside = self.g[j] == 1 and not self.is_scaffold[j]
                forward.append(before if is_outside else f)
            for j in range(start + len(forward) - 1, start - 1, -1):
                f = forward.pop()
                is_phased = f.factors.is_phased
                is_outside = self.g[j] == 1 and not self.is_scaffold[j]
                if self.g[j] == core.MISSING or is_outside:
                    pairs[j] = allele_pairs(
                        self.overlaps(f, b, tree_b),
                        is_phased,
                        self.e[j] if is_outside else None,
                    )
                elif self.g[j] == 1:
                    if next_het != -1:
                        by_allele = self.overlaps(f, b, tree_b)
                        same_phase[next_het] = same_phase_probability(
                            [x + y for x, y in zip(*by_allele)]
                        )
                    next_het = j
                if j > 0:
                    b, _ = self.observe(b, tree_b)
                    b = self.transition(b, tree_b, -1)
        return log_likelihood, pairs, same_phase


def phase_impute_ts(
    ts,
    query,
    prob_recombination,
    prob_mutation,
    *,
    scaffold=None,
    max_rank=32,
    tolerance=1e-8,
):
    """
    Phase and impute the unphased genotypes of an individual at the same time, copying
    from a tree sequence.

    Each haplotype of the query copies from the nodes in the local trees, that is, the
    samples and their ancestors. After a recombination, all the nodes in the tree
    are equally likely. This gives the same result as :func:`phase_impute` with a panel
    of all the nodes, which have NONCOPY at the sites where they are not in the tree,
    except that the first site has a probability of one over the number of nodes in its
    tree, rather than in the panel. This adds a constant to the log likelihood.

    Allele 0 is the ancestral state at each site, and allele 1 is the derived state.

    :param tskit.TreeSequence ts: The reference, with at most two alleles at each site.
    :param numpy.ndarray query: Genotypes of size (1, m), as 0, 1, 2, or MISSING, for the
        m sites of the tree sequence.
    :param prob_recombination: Recombination probability, a scalar or an array of size m.
        The value at the first site is not used.
    :param prob_mutation: Mutation probability, a scalar or an array of size m.
    :param numpy.ndarray scaffold: Whether to use each site in the scaffold, as for
        :func:`phase_impute`. By default, the sites with both alleles in the tree.
    :param int max_rank: Maximum number of components in the forward and backward
        variables, keeping the largest singular values, as for :func:`phase_impute`.
        If None, keep all of them.
    :param float tolerance: A node takes the values of the closest ancestor that has
        values stored, when they differ by at most this fraction of the average over
        nodes. A larger tolerance is faster. If 0, only equal values are shared.
    :return: The phased and imputed genotypes, and their probabilities.
    :rtype: PhaseImputeResult
    """
    if ts.num_sites == 0:
        raise ValueError("The tree sequence has no sites.")
    if max_rank is not None and max_rank < 1:
        raise ValueError("Maximum rank must be at least 1.")
    if not tolerance >= 0:
        raise ValueError("Tolerance must be at least 0.")
    g, r, mu = check_query(query, prob_recombination, prob_mutation, ts.num_sites)
    sites = _Sites(ts)
    try:
        smoother = _TreeSmoother(sites, g, scaffold, r, mu, max_rank, tolerance)
        log_likelihood, pairs, same_phase = smoother.run()
    except ZeroLikelihoodError:
        # This can be the error of the approximations.
        smoother = _TreeSmoother(sites, g, scaffold, r, mu, None, 0)
        log_likelihood, pairs, same_phase = smoother.run()
    return make_result(
        g,
        smoother.is_scaffold,
        log_likelihood,
        pairs,
        same_phase,
        smoother.max_rank_used,
    )
