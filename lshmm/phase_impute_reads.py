"""
Joint phasing and imputation from sequencing reads under the diploid Li & Stephens HMM.

The copying model is that of phase_impute: the two haplotypes of the individual copy
from the panel independently. The data are fragments (reads, or read pairs from one
molecule) instead of genotypes, in three levels:

* at each site, the true allele of a haplotype differs from the allele it copies with
  the mutation probability. This also lets the individual carry a variant that the
  panel does not have;
* each fragment comes from one of the two haplotypes with probability 1/2. This label
  is shared by all the sites the fragment covers, so a fragment that covers two
  heterozygous sites holds their phase;
* at each site it covers, a fragment reports the true allele of its haplotype, with
  a likelihood for each allele.

The forward variable is a sum, over the labels of the fragments which are open at
the current site, of matrices over pairs of haplotypes in the panel. Each matrix is
stored as P Q^T, as in phase_impute, with rows for the haplotype that the fragments
with label 0 come from. Given the labels and the pair of true alleles, the data at
a site act on P and Q separately, so a site is a 2 x 2 matrix over the copied alleles
and at most doubles the number of columns. Three approximations keep this small:

* columns are compressed by singular values, keeping those above a relative tolerance,
  up to max_rank. A small fixed rank is not enough here: its error can exceed the
  prior weight of a rare heterozygote, and confident reads at that site then leave
  no weight at all;
* only fragments that cover at least two candidate heterozygous sites keep a label
  from site to site. All other observations are summed over their label on the spot,
  which gives the usual genotype likelihood;
* labellings with negligible weight are dropped.

With every site a candidate, max_rank=None, beam=None, min_weight=0, and
max_open=None, the result is exact up to rounding.
"""

import dataclasses

import numpy as np

from lshmm import core

# Singular values below this fraction of the largest are rounding error.
SINGULAR_VALUE_TOLERANCE = 1e-13


def compress(P, Q, max_rank, tolerance=SINGULAR_VALUE_TOLERANCE):
    """
    Keep the singular values of P Q^T above tolerance times the largest, and at most
    max_rank of them. Nothing is done until there are more than max_rank columns.
    """
    k = P.shape[1]
    if (max_rank is None and k <= 24) or (max_rank is not None and k <= max_rank):
        return P, Q
    Qp, Rp = np.linalg.qr(P)
    Qq, Rq = np.linalg.qr(Q)
    U, s, Vt = np.linalg.svd(Rp @ Rq.T)
    keep = max(1, int(np.sum(s > max(tolerance, SINGULAR_VALUE_TOLERANCE) * s[0])))
    if max_rank is not None:
        keep = min(keep, max_rank)
    root = np.sqrt(s[:keep])
    return Qp @ (U[:, :keep] * root), Qq @ (Vt[:keep].T * root)


@dataclasses.dataclass
class State:
    active: list  # ids of the open linking fragments
    configs: dict  # labels of the active fragments -> (P, Q)
    logscale: float = 0.0

    def copy(self):
        return State(list(self.active), dict(self.configs), self.logscale)


@dataclasses.dataclass
class PhaseImputeReadsResult:
    """
    The result of phase_impute_reads for one individual at m sites.

    The probabilities are for the alleles of the individual. Those of phase_impute at
    imputed sites are for the alleles it copies, which differ by mutation.

    * `genotype_probabilities` is of size (m, 3), and holds the probability of 0, 1, and 2
      copies of allele 1.
    * `haplotype_probabilities` is of size (2, m), and holds the probability of allele 1
      on each haplotype. With a scaffold, the haplotypes are those of the scaffold, so
      this is the phase of every other site relative to it. Without one, nothing tells
      the haplotypes apart and the two rows are equal: use `pair_probabilities`.
    * `allele_probabilities` is of size (m, 2, 2), and holds the joint probability of
      the alleles on the first and the second haplotype.
    * `pair_probabilities` maps each requested pair of sites (j, k) to an array of size
      (2, 2, 2, 2): the joint probability of the alleles (a_j, b_j, a_k, b_k), where a is
      on one haplotype and b on the other. The array is symmetric under swapping
      the haplotypes.
    * `log_likelihood` is in base 10, as elsewhere in lshmm.
    * `num_linking` is the number of fragments that kept a label from site to site.
    * `max_rank` and `max_labellings` are the largest numbers of components and
      of labellings used.
    * `num_skipped` counts sites where the data were left out because compression had
      lost the weight they point to. It should be zero: if not, raise `max_rank`.
    """

    genotype_probabilities: np.ndarray
    haplotype_probabilities: np.ndarray
    allele_probabilities: np.ndarray
    pair_probabilities: dict
    log_likelihood: float
    num_linking: int
    max_rank: int
    max_labellings: int
    num_skipped: int

    @property
    def dosage(self):
        """The expected number of copies of allele 1 at each site."""
        return self.genotype_probabilities @ np.arange(3)

    def alt_on_first_probability(self):
        """
        Return, for each site, the probability that allele 1 is on the first haplotype
        of the scaffold, given that the site is heterozygous.
        """
        first = self.allele_probabilities[:, 1, 0]
        het = first + self.allele_probabilities[:, 0, 1]
        return np.divide(first, het, out=np.full(len(het), np.nan), where=het > 0)

    def trans_probability(self, j, k):
        """
        Return the probability that allele 1 is on different haplotypes at sites j
        and k, given that both are heterozygous. The pair must have been requested.
        """
        T = self.pair_probabilities[(j, k)]
        cis = T[0, 1, 0, 1] + T[1, 0, 1, 0]
        trans = T[0, 1, 1, 0] + T[1, 0, 0, 1]
        return trans / (cis + trans) if cis + trans > 0 else np.nan

    def both_heterozygous_probability(self, j, k):
        """Return the probability that sites j and k are both heterozygous."""
        T = self.pair_probabilities[(j, k)]
        return T[0, 1, 0, 1] + T[1, 0, 1, 0] + T[0, 1, 1, 0] + T[1, 0, 0, 1]


def genotype_likelihoods(num_sites, fragments):
    """
    Return an array of size (num_sites, 2, 2) with the likelihood of the reads at each
    site for each pair of true alleles, summing over the label of each observation.
    """
    W = np.ones((num_sites, 2, 2))
    for sites, lik in fragments:
        for j, l in zip(sites, np.asarray(lik, dtype=float)):
            W[j] *= 0.5 * (l[:, None] + l[None, :])
    return W


def scaffold_tables(scaffold, phased=True):
    """
    Return the site likelihoods, of size (m, 2, 2), for phased haplotypes of size (2, m),
    with MISSING at the sites which are not in the scaffold. If phased is False they
    stand for the genotypes of the scaffold only.
    """
    scaffold = np.asarray(scaffold)
    if scaffold.ndim != 2 or scaffold.shape[0] != 2:
        raise ValueError("Scaffold must be of size (2, number of sites).")
    if not np.all(np.isin(scaffold, [0, 1, core.MISSING])):
        raise ValueError("Scaffold can only have alleles 0 and 1, and MISSING.")
    typed = scaffold != core.MISSING
    if np.any(typed[0] != typed[1]):
        raise ValueError("Scaffold must have both alleles or neither at each site.")
    W = np.ones((scaffold.shape[1], 2, 2))
    sites = np.flatnonzero(typed[0])
    W[sites] = 0
    W[sites, scaffold[0, sites], scaffold[1, sites]] = 1
    if not phased:
        W[sites, scaffold[1, sites], scaffold[0, sites]] = 1
    return W


def genotype_tables(query):
    """
    Return the site likelihoods, of size (m, 2, 2), which stand for the genotypes
    0, 1, 2, and MISSING of a query of size (1, m), as taken by phase_impute.
    """
    g = np.asarray(query)[0]
    W = np.ones((len(g), 2, 2))
    for value, table in [
        (0, [[1, 0], [0, 0]]),
        (1, [[0, 1], [1, 0]]),
        (2, [[0, 0], [0, 1]]),
    ]:
        W[g == value] = table
    return W


# The label which says which haplotype of the individual the first haplotype of the
# scaffold is. The fragments are numbered from 0.
SCAFFOLD = -1


class _Smoother:
    # Number of sites between the backward states which are kept. None chooses it.
    block_size = None

    def __init__(
        self,
        H,
        r,
        mu,
        fragments,
        site_likelihoods,
        candidates,
        max_rank,
        tolerance,
        beam,
        min_weight,
        max_open,
        orientation=None,
    ):
        self.H1 = np.asarray(H) == 1
        self.m, self.n = self.H1.shape
        self.r = np.broadcast_to(np.asarray(r, dtype=float), self.m)
        mu = np.broadcast_to(np.asarray(mu, dtype=float), self.m)
        self.M = np.empty((self.m, 2, 2))  # M[j, copied, true]
        self.M[:, 0, 0] = self.M[:, 1, 1] = 1 - mu
        self.M[:, 0, 1] = self.M[:, 1, 0] = mu
        self.max_rank, self.beam, self.min_weight = max_rank, beam, min_weight
        self.tolerance = tolerance
        self.skipped = 0
        self.ranks = []
        m = self.m
        self.W0 = np.array(site_likelihoods, dtype=float)
        self.labelled = [[] for _ in range(m)]
        self.first, self.last = {}, {}
        linking = []
        for f, (sites, lik) in enumerate(fragments):
            sites = np.asarray(sites, dtype=int)
            lik = np.asarray(lik, dtype=float)
            is_cand = candidates[sites]
            if np.sum(is_cand) >= 2:
                linking.append((sites[is_cand][0], f))
            else:
                is_cand = np.zeros(len(sites), dtype=bool)
            for j, l in zip(sites[~is_cand], lik[~is_cand]):
                self.W0[j] *= 0.5 * (l[:, None] + l[None, :])
        # Cap the number of open fragments: the rest go back to genotype likelihoods.
        open_until = []
        for start, f in sorted(linking):
            sites, lik = fragments[f]
            sites = np.asarray(sites, dtype=int)
            lik = np.asarray(lik, dtype=float)
            is_cand = candidates[sites]
            open_until = [e for e in open_until if e >= start]
            if max_open is not None and len(open_until) >= max_open:
                for j, l in zip(sites[is_cand], lik[is_cand]):
                    self.W0[j] *= 0.5 * (l[:, None] + l[None, :])
                continue
            cs = sites[is_cand]
            open_until.append(cs[-1])
            self.first[f], self.last[f] = cs[0], cs[-1]
            for j, l in zip(cs, lik[is_cand]):
                self.labelled[j].append((f, l[0], l[1]))
        self.num_linking = len(self.first)
        self.starts = [[] for _ in range(m)]
        self.ends = [[] for _ in range(m)]
        for f in self.first:
            self.starts[self.first[f]].append(f)
            self.ends[self.last[f]].append(f)
        self.config_counts = []
        # A scaffold with errors in its phase. The label is 0 where the first haplotype
        # of the scaffold is the first haplotype of the individual. It is read at each
        # heterozygous site of the scaffold, wrongly with the probability of a flip,
        # and changes between one such site and the next with that of a switch.
        self.has_orientation = orientation is not None
        self.switch, self.switch_into = 0.0, set()
        if self.has_orientation:
            hets, alleles, self.switch, flip = orientation
            for j, allele in zip(hets, alleles):
                lik = (1 - flip, flip) if allele == 0 else (flip, 1 - flip)
                self.labelled[j].append((SCAFFOLD, *lik))
            self.switch_into = {int(j) for j in hets[1:]}

    def switch_orientation(self, state):
        """Let the label of the scaffold change, as it can between two of its sites."""
        if self.switch <= 0 or not state.configs:
            return state
        i = state.active.index(SCAFFOLD)

        def other(key):
            return key[:i] + (1 - key[i],) + key[i + 1 :]

        configs = {}
        for key in set(state.configs) | {other(key) for key in state.configs}:
            parts = []
            for source, weight in ((key, 1 - self.switch), (other(key), self.switch)):
                if source in state.configs:
                    P, Q = state.configs[source]
                    parts.append((np.sqrt(weight) * P, np.sqrt(weight) * Q))
            P = np.hstack([part[0] for part in parts])
            Q = np.hstack([part[1] for part in parts])
            configs[key] = compress(P, Q, self.max_rank, self.tolerance)
        return State(state.active, configs, state.logscale)

    def transition(self, state, j):
        r = self.r[j]
        configs = {}
        for key, (P, Q) in state.configs.items():
            configs[key] = (
                (1 - r) * P + (r / self.n) * P.sum(axis=0),
                (1 - r) * Q + (r / self.n) * Q.sum(axis=0),
            )
        return State(state.active, configs, state.logscale)

    def _site_weights(self, j, labels_by_read):
        """Products of the labelled likelihoods on each haplotype, for known labels."""
        A = np.ones(2)
        B = np.ones(2)
        for f, l0, l1 in self.labelled[j]:
            if labels_by_read[f] == 0:
                A = A * (l0, l1)
            else:
                B = B * (l0, l1)
        return A, B

    def emit(self, state, j, new, done, mask=None):
        """
        Apply the data at site j. `new` are the fragments to open and `done` those to
        close (sum over their label). mask (2, 2) restricts the true alleles.
        """
        H1 = self.H1[j]
        M = self.M[j]
        W0 = self.W0[j] if mask is None else self.W0[j] * mask
        if not state.configs:
            return State(
                [f for f in list(state.active) + list(new) if f not in set(done)],
                {},
                -np.inf,
            )
        pos = {f: i for i, f in enumerate(state.active)}
        new_lik = {f: (l0, l1) for f, l0, l1 in self.labelled[j] if f not in pos}
        assert set(new_lik) == set(new)
        items = []
        for key, (P, Q) in state.configs.items():
            p1, q1 = P[H1].sum(axis=0), Q[H1].sum(axis=0)
            p0, q0 = P.sum(axis=0) - p1, Q.sum(axis=0) - q1
            S = np.array([[p0 @ q0, p0 @ q1], [p1 @ q0, p1 @ q1]])
            A = np.ones(2)
            B = np.ones(2)
            for f, l0, l1 in self.labelled[j]:
                if f in pos:
                    if key[pos[f]] == 0:
                        A = A * (l0, l1)
                    else:
                        B = B * (l0, l1)
            items.append((key, (), A, B, S))

        def masses(items):
            out = np.empty(len(items))
            for i, (_, _, A, B, S) in enumerate(items):
                E = M @ (W0 * np.outer(A, B)) @ M.T
                out[i] = np.sum(E * S)
            return out

        def prune(items):
            if not items:
                return items
            w = np.nan_to_num(masses(items))
            order = np.argsort(-w)
            if self.beam is not None:
                order = order[: self.beam]
            if self.min_weight:
                order = order[w[order] >= self.min_weight * w[order[0]]]
            order = order[w[order] > 0]
            return [items[i] for i in order]

        for f in new:
            l = np.array(new_lik[f])
            items = [
                x
                for key, lab, A, B, S in items
                for x in (
                    (key, lab + (0,), 0.5 * A * l, B, S),
                    (key, lab + (1,), A, 0.5 * B * l, S),
                )
            ]
            if self.beam is not None and len(items) > self.beam:
                items = prune(items)
        if self.beam is not None or self.min_weight:
            items = prune(items)

        active = list(state.active) + list(new)
        keep = [i for i, f in enumerate(active) if f not in set(done)]
        configs = {}
        for key, lab, A, B, _ in items:
            P, Q = state.configs[key]
            E = M @ (W0 * np.outer(A, B)) @ M.T
            U, s, Vt = np.linalg.svd(E)
            if s[0] <= 0:
                continue
            parts_p, parts_q = [], []
            for t in range(2):
                if s[t] > SINGULAR_VALUE_TOLERANCE * s[0]:
                    root = np.sqrt(s[t])
                    alpha = np.where(H1, U[1, t], U[0, t]) * root
                    beta = np.where(H1, Vt[t, 1], Vt[t, 0]) * root
                    parts_p.append(P * alpha[:, None])
                    parts_q.append(Q * beta[:, None])
            P2 = parts_p[0] if len(parts_p) == 1 else np.hstack(parts_p)
            Q2 = parts_q[0] if len(parts_q) == 1 else np.hstack(parts_q)
            full = key + lab
            short = tuple(full[i] for i in keep)
            if short in configs:
                P1, Q1 = configs[short]
                P2, Q2 = np.hstack((P1, P2)), np.hstack((Q1, Q2))
            configs[short] = (P2, Q2)
        total = 0.0
        for key in configs:
            P, Q = compress(*configs[key], self.max_rank, self.tolerance)
            configs[key] = (P, Q)
            total += P.sum(axis=0) @ Q.sum(axis=0)
            self.ranks.append(P.shape[1])
        if not total > 0:
            if mask is None and not new and not done:
                # Compression has left less mass than its own error where the data
                # points. Skip the data at this site rather than lose the state.
                self.skipped += 1
                return state
            return State([active[i] for i in keep], {}, -np.inf)
        root = np.sqrt(total)
        configs = {key: (P / root, Q / root) for key, (P, Q) in configs.items()}
        self.config_counts.append(len(configs))
        return State([active[i] for i in keep], configs, state.logscale + np.log(total))

    def forward_step(self, state, j, mask=None):
        """From the state before the data at j to the state before the data at j + 1."""
        state = self.emit(state, j, self.starts[j], self.ends[j], mask)
        if j + 1 < self.m and state.configs:
            state = self.transition(state, j + 1)
            if j + 1 in self.switch_into:
                state = self.switch_orientation(state)
        return state

    def backward_step(self, state, j):
        """From the suffix after site j to the suffix after site j - 1."""
        state = self.emit(state, j, self.ends[j], self.starts[j])
        if j in self.switch_into:
            state = self.switch_orientation(state)
        return self.transition(state, j)

    def site_posterior(self, f, b, j, strict=True):
        """
        Unnormalised joint of the true alleles (a, b) at j, from the forward state
        before the data at j and the backward state for the suffix after j.
        """
        H1 = self.H1[j]
        M = self.M[j]
        post = np.zeros((2, 2))
        if not f.configs or not b.configs:
            return post
        fpos = {x: i for i, x in enumerate(f.active)}
        bpos = {x: i for i, x in enumerate(b.active)}
        shared = [x for x in f.active if x in bpos]
        index = {}
        for bkey in b.configs:
            index.setdefault(tuple(bkey[bpos[x]] for x in shared), []).append(bkey)
        for fkey, (Pf, Qf) in f.configs.items():
            Pf1, Qf1 = Pf[H1].T, Qf[H1].T
            Pf0, Qf0 = Pf[~H1].T, Qf[~H1].T
            agree = index.get(tuple(fkey[fpos[x]] for x in shared), [])
            for bkey in agree if strict else b.configs:
                Pb, Qb = b.configs[bkey]
                PP = (Pf0 @ Pb[~H1], Pf1 @ Pb[H1])
                QQ = (Qf0 @ Qb[~H1], Qf1 @ Qb[H1])
                O = np.array(
                    [[np.sum(PP[u] * QQ[v]) for v in range(2)] for u in range(2)]
                )
                labels = {x: bkey[i] for x, i in bpos.items()}
                labels.update({x: fkey[i] for x, i in fpos.items()})
                A, B = self._site_weights(j, labels)
                W = self.W0[j] * np.outer(A, B)
                post += W * (M.T @ O @ M)
        post = np.maximum(post, 0)
        if strict and not post.any():
            # The two passes kept no labelling in common: take the forward labels.
            return self.site_posterior(f, b, j, strict=False)
        return post * np.exp(f.logscale - self._ref)

    def run(self, pairs=()):
        """
        pairs: iterable of (j, k), j < k, for which to return the joint of the true
        alleles at both sites.
        """
        m, n = self.m, self.n
        self._ref = 0.0
        one = np.ones((n, 1))
        # The backward states are kept only at the last site of each block of sites,
        # and those within a block are computed again when the forward pass reaches
        # it. Keeping all of them needs memory in proportion to the number of sites
        # times the size of the panel.
        size = self.block_size or max(16, int(np.ceil(np.sqrt(m))))
        tops = {}
        if self.has_orientation:
            b = State([SCAFFOLD], {(0,): (one, one), (1,): (one, one)})
        else:
            b = State([], {(): (one, one)})
        for j in range(m - 1, -1, -1):
            if j == m - 1 or (j + 1) % size == 0:
                tops[j // size] = b
            if j > 0:
                b = self.backward_step(b, j)
                b.logscale = 0.0
        blocks = {}

        def backward_state(k):
            """The backward state for the sites after site k."""
            q = k // size
            if q not in blocks:
                counted = self.skipped, len(self.ranks), len(self.config_counts)
                top = min((q + 1) * size, m) - 1
                b = tops[q]
                blocks[q] = {top: b}
                for i in range(top, q * size, -1):
                    b = self.backward_step(b, i)
                    b.logscale = 0.0
                    blocks[q][i - 1] = b
                # The same steps were counted in the first backward pass.
                self.skipped = counted[0]
                del self.ranks[counted[1] :], self.config_counts[counted[2] :]
            return blocks[q][k]

        wanted = {}
        for j, k in pairs:
            wanted.setdefault(j, []).append(k)
        if self.has_orientation:
            # At its first site the scaffold fixes which haplotype is which.
            f = State([SCAFFOLD], {(0,): (one / n, one / n)})
        else:
            f = State([], {(): (one / n, one / n)})
        genotype_probs = np.zeros((m, 3))
        allele_probs = np.zeros((m, 2, 2))
        tables = {}
        for j in range(m):
            self._ref = f.logscale
            post = self.site_posterior(f, backward_state(j), j)
            post = post / post.sum()
            allele_probs[j] = post
            genotype_probs[j] = post[0, 0], post[0, 1] + post[1, 0], post[1, 1]
            if j in wanted:
                ks = sorted(wanted[j])
                T = {k: np.zeros((2, 2, 2, 2)) for k in ks}
                scales = {k: np.full((2, 2), -np.inf) for k in ks}
                for a in range(2):
                    for c in range(2):
                        mask = np.zeros((2, 2))
                        mask[a, c] = 1
                        g = self.forward_step(f, j, mask)
                        i = j + 1
                        for k in ks:
                            while i < k and g.configs:
                                g = self.forward_step(g, i)
                                i += 1
                            if g.configs:
                                # The likelihood of the reads between j and k can be
                                # too small for a double, so keep its scale apart.
                                self._ref = scales[k][a, c] = g.logscale
                                T[k][a, c] = self.site_posterior(
                                    g, backward_state(k), k
                                )
                for k in ks:
                    if np.any(np.isfinite(scales[k])):
                        T[k] *= np.exp(scales[k] - scales[k].max())[:, :, None, None]
                    total = T[k].sum()
                    tables[(j, k)] = T[k] / total if total > 0 else T[k]
            if (j + 1) % size == 0:
                # Blocks ahead stay only if a pair needed them.
                blocks.pop(j // size, None)
                tops.pop(j // size, None)
            f = self.forward_step(f, j)
        counts = self.config_counts
        return PhaseImputeReadsResult(
            genotype_probabilities=genotype_probs,
            haplotype_probabilities=np.array(
                [allele_probs[:, 1].sum(axis=1), allele_probs[:, :, 1].sum(axis=1)]
            ),
            allele_probabilities=allele_probs,
            pair_probabilities=tables,
            log_likelihood=f.logscale / np.log(10),
            num_linking=self.num_linking,
            max_rank=max(self.ranks) if self.ranks else 1,
            max_labellings=max(counts) if counts else 1,
            num_skipped=self.skipped,
        )


def check_fragments(fragments, m):
    """Return the fragments as pairs of arrays, sorted by site, after checking them."""
    checked = []
    for fragment in fragments:
        try:
            sites, lik = fragment
        except (TypeError, ValueError):
            raise ValueError(
                "Each fragment must be a pair (sites, likelihoods)."
            ) from None
        sites = np.asarray(sites)
        lik = np.asarray(lik, dtype=np.float64)
        if sites.ndim != 1 or not np.issubdtype(sites.dtype, np.integer):
            raise ValueError("The sites of a fragment must be a list of integers.")
        if lik.shape != (len(sites), 2):
            raise ValueError(
                "The likelihoods of a fragment must be of size (number of its sites, 2)."
            )
        if len(sites) == 0:
            continue
        if np.any(sites < 0) or np.any(sites >= m):
            raise ValueError("A fragment has a site outside the panel.")
        if len(np.unique(sites)) != len(sites):
            raise ValueError("A fragment has a site more than once.")
        if not np.all((lik >= 0) & np.isfinite(lik)) or np.any(
            np.sum(lik, axis=1) <= 0
        ):
            raise ValueError(
                "The likelihoods of a fragment must be non-negative and not both zero."
            )
        order = np.argsort(sites)
        checked.append((sites[order], lik[order]))
    return checked


def check_probabilities(prob_recombination, prob_mutation, m):
    """Return the recombination and mutation probabilities by site."""
    probs = []
    for name, value in [
        ("Recombination", prob_recombination),
        ("Mutation", prob_mutation),
    ]:
        value = np.asarray(value, dtype=np.float64)
        if value.shape not in [(), (m,)]:
            raise ValueError(
                f"{name} probability is not a scalar or an array of size m."
            )
        if not np.all((value >= 0) & (value <= 1)):
            raise ValueError(f"{name} probability must be in [0, 1].")
        probs.append(np.array(np.broadcast_to(value, m)))
    return probs


def phase_impute_reads(
    reference_panel,
    fragments,
    prob_recombination,
    prob_mutation,
    *,
    pairs=(),
    scaffold=None,
    scaffold_switch_error=0.0,
    scaffold_flip_error=0.0,
    site_likelihoods=None,
    link_fragments=True,
    candidate_threshold=1e-3,
    max_rank=32,
    tolerance=1e-9,
    beam=64,
    min_weight=1e-6,
    max_open=12,
):
    """
    Phase and impute an individual from sequencing reads.

    A fragment is a read, or the reads of a pair, given as `(sites, likelihoods)`:
    the indexes of the sites it covers, and an array of size (number of those sites, 2)
    with the probability of what was read given that its haplotype has allele 0 or 1.
    For a base that matches allele 1 with error probability e this is `[e, 1 - e]`.

    A fragment that covers two or more candidate heterozygous sites keeps track of
    the haplotype it came from, which gives phase from the reads themselves, also at
    variants that the panel does not have. The candidates are the sites where a first
    pass with genotype likelihoods gives a heterozygote probability above
    `candidate_threshold`.

    Unlike phase_impute, the mutation probability is used as given at every site, so
    that the individual can carry an allele which the panel lacks. The panel must
    have alleles 0 and 1 only.

    :param numpy.ndarray reference_panel: Haplotypes of size (m, n), with alleles 0 and 1.
    :param list fragments: The fragments, as described above.
    :param prob_recombination: Recombination probability, a scalar or an array of size m.
        The value at the first site is not used.
    :param prob_mutation: Probability that an allele of the individual differs from
        the one it copies, a scalar or an array of size m.
    :param pairs: Pairs of sites (j, k), with j < k, for which to return the joint
        probabilities of the alleles, and so the phase of one relative to the other.
    :param numpy.ndarray scaffold: Optional phased haplotypes of the individual, of size
        (2, m), with alleles 0 and 1 at the sites of the scaffold and MISSING elsewhere.
        For an exome this would be array genotypes, phased beforehand. They are taken
        as known, and fix which haplotype is which, so that `haplotype_probabilities`
        gives the phase of all the other sites relative to the scaffold.
    :param float scaffold_switch_error: The probability that the phase of the scaffold
        changes wrongly between one of its heterozygous sites and the next, so that
        all the sites after it are the other way round.
    :param float scaffold_flip_error: The probability that the phase of the scaffold
        is wrong at one of its heterozygous sites alone, with the sites around it
        unchanged. With both at zero, the default, the phase of the scaffold is
        taken as certain, and phase probabilities relative to it are then too
        confident if it has errors. Otherwise the genotypes of the scaffold are still
        taken as known and its first heterozygous site fixes which haplotype is
        which, up to a flip. With a switch error, `haplotype_probabilities` far
        from that site are less certain even where the phase is well known nearby,
        so for the phase of a variant relative to the scaffold around it, ask for it
        in `pairs` with the nearest heterozygous scaffold site.
    :param numpy.ndarray site_likelihoods: Optional array of size (m, 2, 2), with other
        data at each site: its likelihood for each pair of alleles of the individual.
        See genotype_tables for genotypes.
    :param bool link_fragments: If False, use genotype likelihoods only.
    :param float candidate_threshold: See above. Zero makes every site a candidate.
    :param int max_rank: Maximum number of components of each matrix. None keeps all
        those above rounding error.
    :param float tolerance: Singular values below this fraction of the largest
        are dropped.
    :param int beam: Maximum number of labellings of the open fragments. None keeps all.
    :param float min_weight: Labellings with less than this fraction of the weight of
        the best one are dropped.
    :param int max_open: Maximum number of fragments which keep a label at a time.
        Further ones are used as genotype likelihoods. None is no maximum.
    :return: The genotype probabilities, and the probabilities for the pairs.
    :rtype: PhaseImputeReadsResult
    """
    H = np.asarray(reference_panel)
    if H.ndim != 2 or H.shape[0] == 0:
        raise ValueError("Reference panel array has incorrect dimensions.")
    if not np.all(np.isin(H, [0, 1])):
        raise ValueError("Reference panel can only have alleles 0 and 1.")
    m = H.shape[0]
    fragments = check_fragments(fragments, m)
    orientation = None
    r, mu = check_probabilities(prob_recombination, prob_mutation, m)
    if site_likelihoods is None:
        site_likelihoods = np.ones((m, 2, 2))
    site_likelihoods = np.asarray(site_likelihoods, dtype=np.float64)
    if site_likelihoods.shape != (m, 2, 2):
        raise ValueError("Site likelihoods must be of size (number of sites, 2, 2).")
    if not np.all((site_likelihoods >= 0) & np.isfinite(site_likelihoods)):
        raise ValueError("Site likelihoods must be non-negative.")
    for error in (scaffold_switch_error, scaffold_flip_error):
        if not 0 <= error <= 0.5:
            raise ValueError("Errors of the scaffold must be between 0 and 0.5.")
    if scaffold is not None:
        uncertain = scaffold_switch_error > 0 or scaffold_flip_error > 0
        tables = scaffold_tables(scaffold, phased=not uncertain)
        if len(tables) != m:
            raise ValueError("Scaffold must be of size (2, number of sites).")
        site_likelihoods = site_likelihoods * tables
        if uncertain:
            scaffold = np.asarray(scaffold)
            hets = np.flatnonzero(
                (scaffold[0] != scaffold[1]) & (scaffold[0] != core.MISSING)
            )
            orientation = (
                hets,
                scaffold[0, hets],
                scaffold_switch_error,
                scaffold_flip_error,
            )
    pairs = [(int(j), int(k)) for j, k in pairs]
    if any(not 0 <= j < k < m for j, k in pairs):
        raise ValueError("Each pair of sites must have 0 <= j < k < number of sites.")
    if max_rank is not None and max_rank < 1:
        raise ValueError("Maximum rank must be at least 1.")
    if beam is not None and beam < 1:
        raise ValueError("Beam must be at least 1.")

    def run(candidates, pairs):
        smoother = _Smoother(
            H,
            r,
            mu,
            fragments,
            site_likelihoods,
            candidates,
            max_rank,
            tolerance,
            beam,
            min_weight,
            max_open,
            orientation,
        )
        result = smoother.run(pairs)
        if not np.all(np.isfinite(result.genotype_probabilities)):
            raise ValueError(
                "The data have zero likelihood, or its weight was lost in compression."
            )
        return result

    none = np.zeros(m, dtype=bool)
    covered = np.zeros(m, dtype=int)
    for sites, _ in fragments:
        covered[sites] += 1
    can_link = link_fragments and any(
        np.sum(covered[sites] > 0) >= 2 for sites, _ in fragments
    )
    if not can_link:
        return run(none, pairs)
    if candidate_threshold <= 0:
        return run(~none, pairs)
    first = run(none, [])
    return run(first.genotype_probabilities[:, 1] > candidate_threshold, pairs)
