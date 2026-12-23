"""
Li and Stephens forwards-backwards in PBWT prefix order, haploid and diploid.

The cost per site is set by the number of runs in that column of the
positional Burrows-Wheeler transform (PBWT) of the reference panel, not by
the number of haplotypes. This is a plain Python reference implementation:
it is exact where it says so and checked against direct calculations, but
it is not fast.

Model
-----
The reference panel has shape (m, n): m biallelic sites, n haplotypes.
On entering site j a copying path recombines with probability r[j] to a
haplotype drawn uniformly from all n (r[0] is ignored), and the copied allele
is emitted wrongly with probability mu[j]. These are the conventions of the
other algorithms in this package for biallelic sites with
scale_mutation_rate=False, including that mu[j] is taken as zero at a site
where the panel and the query together show one allele. One difference:
log likelihoods here are natural logs.

Method
------
Let a_j be the PBWT prefix order: the haplotypes sorted by their sequences
read backwards from site j. Three facts give the algorithm.

1. The forward and the backward recursion are each one affine map
   x -> A x + b per allele class at a site.
2. In order a_{j-1} the haplotypes with a given allele at site j form the
   runs of PBWT column j. A balanced tree over that order, with subtree sums
   and pending affine maps, applies the forward step by splitting at the run
   boundaries, tagging the pieces and joining them again in order a_j.
3. In order a_j the two allele classes of site j are two blocks, so the
   backward recursion runs through the same orders in reverse. Forward and
   backward values are then aligned, and sums of their products over a
   subtree ("overlaps") give posteriors.

The forward tree is persistent (path copying), so every version stays
readable. The backward pass keeps a second layer on the same nodes and
changes only the nodes that were copied at that site.

The diploid model keeps the joint matrix over ordered pairs of haplotypes as
a sum of outer products of haploid vectors, G = sum_k p_k q_k^T, one term per
phase history of the heterozygotes seen so far (the factorisation used by
tsls). Each haplotype carries the vector (p_1, q_1, ..., p_K, q_K), which
moves by the haploid recursion, so the same tree applies. A heterozygote
doubles K. The terms are then compressed, either by merging histories that
differ only in the oldest phase choice, or by the best low-rank
approximation computed from Gram sums that the tree keeps.
"""

import math
import random
from dataclasses import dataclass

import numpy as np

from lshmm import core, pbwt


def column_runs(reference_panel):
    """
    Return, for each site j, the runs of PBWT column j and its number of zeros.

    Column j is the alleles at site j listed in prefix order a_{j-1}. Each
    entry is (runs, f0), where runs is a list of (allele, run length).

    These are read off the index in lshmm.pbwt. That index is built from the
    last site to the first, so it is built on the panel with its sites
    reversed: rank row m - 1 - j of that index describes column j here.
    """
    panel = np.asarray(reference_panel)
    m, n = panel.shape
    index = pbwt.PBWT(panel[::-1])
    cols = []
    for j in range(m):
        col = 1 - np.diff(index.ranks[m - 1 - j, 0])
        cut = np.flatnonzero(np.diff(col)) + 1
        starts = np.concatenate([[0], cut])
        ends = np.concatenate([cut, [n]])
        runs = [(int(col[s]), int(e - s)) for s, e in zip(starts, ends)]
        cols.append((runs, int(index.ranks[m - 1 - j, 0, -1])))
    return cols


NIL = 0


def _lin(A, v):
    return v if A is None else A @ v


class PTreap:
    """
    Persistent implicit treap over the haplotypes in PBWT prefix order.

    Each node holds one haplotype with a value vector x(h); a subtree stores
    the sum of its values and a pending affine map x -> A x + b for its
    children. The forward pass makes version j of the tree for each site j
    (values F_j, order a_j) by path copying, so version j stays readable.

    The backward pass walks the versions in reverse and keeps a second layer
    on the same nodes: a value vector z(h) per haplotype, subtree sums of z,
    subtree sums of the outer products x(h) z(h)^T, and a pending affine map
    for z. Both layers change only at the nodes copied at that site.
    """

    def __init__(self, H, init_val, seed=1):
        self.H = H
        rng = random.Random(seed)
        self.left, self.right, self.hap, self.prio = [0], [0], [-1], [-1.0]
        self.size, self.val, self.agg = [0], [None], [None]
        self.tA, self.tb, self.stamp = [None], [None], [-2]
        self.gram = [None]
        self.cur = -1
        self.consumed = set()
        root = NIL
        for h in range(H):
            node = self._raw(
                NIL,
                NIL,
                h,
                rng.random(),
                1,
                init_val.copy(),
                init_val.copy(),
                None,
                None,
                np.outer(init_val, init_val),
            )
            root = self.merge(root, node)
        self.root0 = root
        self.roots, self.consumed_log, self.new_nodes = [], [], []

    # ---- forward layer (persistent) ----
    def _raw(self, l, r, hap, prio, size, val, agg, tA, tb, gram):
        self.left.append(l)
        self.right.append(r)
        self.hap.append(hap)
        self.prio.append(prio)
        self.size.append(size)
        self.val.append(val)
        self.agg.append(agg)
        self.tA.append(tA)
        self.tb.append(tb)
        self.stamp.append(self.cur)
        self.gram.append(gram)
        return len(self.left) - 1

    def _note(self, x):
        if self.stamp[x] != self.cur:
            self.consumed.add(x)

    def apply(self, x, A, b):
        if x == NIL:
            return NIL
        self._note(x)
        val = A @ self.val[x] + b
        As = A @ self.agg[x]
        gram = (
            A @ self.gram[x] @ A.T
            + np.outer(As, b)
            + np.outer(b, As)
            + self.size[x] * np.outer(b, b)
        )
        agg = As + b * self.size[x]
        if self.tA[x] is None:
            nA, nb = A, b
        else:
            nA, nb = A @ self.tA[x], A @ self.tb[x] + b
        return self._raw(
            self.left[x],
            self.right[x],
            self.hap[x],
            self.prio[x],
            self.size[x],
            val,
            agg,
            nA,
            nb,
            gram,
        )

    def _pushed(self, x):
        if self.tA[x] is None:
            return self.left[x], self.right[x]
        return self.apply(self.left[x], self.tA[x], self.tb[x]), self.apply(
            self.right[x], self.tA[x], self.tb[x]
        )

    def _mk(self, x, l, r):
        self._note(x)
        agg = self.val[x].copy()
        gram = np.outer(self.val[x], self.val[x])
        if l:
            agg = agg + self.agg[l]
            gram = gram + self.gram[l]
        if r:
            agg = agg + self.agg[r]
            gram = gram + self.gram[r]
        return self._raw(
            l,
            r,
            self.hap[x],
            self.prio[x],
            1 + self.size[l] + self.size[r],
            self.val[x],
            agg,
            None,
            None,
            gram,
        )

    def split(self, x, k):
        if x == NIL or k <= 0:
            return NIL, x
        if k >= self.size[x]:
            return x, NIL
        l, r = self._pushed(x)
        if k <= self.size[l]:
            a, b = self.split(l, k)
            return a, self._mk(x, b, r)
        a, b = self.split(r, k - self.size[l] - 1)
        return self._mk(x, l, a), b

    def merge(self, a, b):
        if a == NIL:
            return b
        if b == NIL:
            return a
        if self.prio[a] > self.prio[b]:
            l, r = self._pushed(a)
            return self._mk(a, l, self.merge(r, b))
        l, r = self._pushed(b)
        return self._mk(b, self.merge(a, l), r)

    def forward(self, model, cols):
        root = self.root0
        for j, (runs, f0) in enumerate(cols):
            self.cur = j
            self.consumed = set()
            first_new = len(self.left)
            pieces, rest = [], root
            for al, ln in runs[:-1]:
                p, rest = self.split(rest, ln)
                pieces.append((al, p))
            pieces.append((runs[-1][0], rest))
            w = len(self.agg[pieces[0][1]])
            s = [np.zeros(w), np.zeros(w)]
            gm = [np.zeros((w, w)), np.zeros((w, w))]
            cnt = [0, 0]
            for al, p in pieces:
                s[al] = s[al] + self.agg[p]
                gm[al] = gm[al] + self.gram[p]
                cnt[al] += self.size[p]
            maps = model.fwd_maps(j, s, cnt, gm)
            z = o = NIL
            for al, p in pieces:
                p2 = self.apply(p, *maps[al])
                if al == 0:
                    z = self.merge(z, p2)
                else:
                    o = self.merge(o, p2)
            root = self.merge(z, o)
            self.roots.append(root)
            self.consumed_log.append(self.consumed)
            self.new_nodes.append(len(self.left) - first_new)
        return self

    # ---- backward layer (mutable, tied to the current version) ----
    def b_init(self, zinit):
        N = len(self.left)
        self.bval = [zinit.copy() for _ in range(self.H)]
        self.bagg = [None] * N
        self.bov = [None] * N
        self.bgram = [None] * N
        self.bA = [None] * N
        self.bb = [None] * N
        self.b_visits = []
        stack = [(self.roots[-1], False)]
        while stack:
            x, done = stack.pop()
            if x == NIL:
                continue
            if done:
                self._b_recompute(x)
            else:
                stack.append((x, True))
                stack.append((self.left[x], False))
                stack.append((self.right[x], False))

    def _b_recompute(self, x):
        zb = self.bval[self.hap[x]]
        s = zb.copy()
        ov = np.outer(self.val[x], zb)
        bg = np.outer(zb, zb)
        for c in (self.left[x], self.right[x]):
            if c:
                s = s + self.bagg[c]
                bg = bg + self.bgram[c]
                if self.tA[x] is None:
                    ov = ov + self.bov[c]
                else:
                    ov = (
                        ov
                        + self.tA[x] @ self.bov[c]
                        + np.outer(self.tb[x], self.bagg[c])
                    )
        self.bagg[x], self.bov[x], self.bgram[x] = s, ov, bg
        self.bA[x] = self.bb[x] = None

    def _b_apply(self, x, A, b):
        if x == NIL:
            return
        h = self.hap[x]
        self.bval[h] = A @ self.bval[h] + b
        self.bov[x] = self.bov[x] @ A.T + np.outer(self.agg[x], b)
        As = A @ self.bagg[x]
        self.bgram[x] = (
            A @ self.bgram[x] @ A.T
            + np.outer(As, b)
            + np.outer(b, As)
            + self.size[x] * np.outer(b, b)
        )
        self.bagg[x] = As + b * self.size[x]
        if self.bA[x] is None:
            self.bA[x], self.bb[x] = A, b
        else:
            self.bA[x], self.bb[x] = A @ self.bA[x], A @ self.bb[x] + b

    def b_step(self, j, maps, f0):
        """Move the backward layer from version j to version j - 1."""
        visits = 0
        stack = [(self.roots[j], 0)]
        while stack:
            x, lo = stack.pop()
            visits += 1
            if self.bA[x] is not None:
                self._b_apply(self.left[x], self.bA[x], self.bb[x])
                self._b_apply(self.right[x], self.bA[x], self.bb[x])
                self.bA[x] = self.bb[x] = None
            l, r = self.left[x], self.right[x]
            pos = lo + self.size[l]
            A, b = maps[0 if pos < f0 else 1]
            h = self.hap[x]
            self.bval[h] = A @ self.bval[h] + b
            for c, clo in ((l, lo), (r, pos + 1)):
                if c == NIL:
                    continue
                if self.stamp[c] == j:
                    stack.append((c, clo))
                else:
                    chi = clo + self.size[c]
                    assert chi <= f0 or clo >= f0
                    self._b_apply(c, *maps[0 if chi <= f0 else 1])
        cons = self.consumed_log[j]
        stack = [(self.roots[j - 1], False)]
        while stack:
            x, done = stack.pop()
            if x == NIL or x not in cons:
                continue
            if done:
                self._b_recompute(x)
                visits += 1
            else:
                stack.append((x, True))
                stack.append((self.left[x], False))
                stack.append((self.right[x], False))
        self.b_visits.append(visits)

    def prefix(self, x, k):
        """(count, sum x, sum z, sum x z^T, sum z z^T) over the first k haplotypes below x."""
        if x == NIL or k <= 0:
            return None
        if k >= self.size[x]:
            return [self.size[x], self.agg[x], self.bagg[x], self.bov[x], self.bgram[x]]
        l = self.left[x]
        parts = [self.prefix(l, k)]
        own = None
        if k > self.size[l]:
            zb = self.bval[self.hap[x]]
            own = [1, self.val[x], zb, np.outer(self.val[x], zb), np.outer(zb, zb)]
            parts.append(self.prefix(self.right[x], k - self.size[l] - 1))
        res = own
        tA, tb, bA, bb = self.tA[x], self.tb[x], self.bA[x], self.bb[x]
        for p in parts:
            if p is None:
                continue
            c, sx, sz, ov, bg = p
            sx2 = sx if tA is None else tA @ sx + tb * c
            sz2 = sz if bA is None else bA @ sz + bb * c
            ov2 = ov
            bg2 = bg
            if bA is not None:
                As = bA @ sz
                bg2 = (
                    bA @ bg @ bA.T
                    + np.outer(As, bb)
                    + np.outer(bb, As)
                    + c * np.outer(bb, bb)
                )
            if tA is not None:
                ov2 = tA @ ov2 + np.outer(tb, sz)
            if bA is not None:
                # sum (x')(bA z + bb)^T with x' the lifted forward values
                ov2 = ov2 @ bA.T + np.outer(sx2, bb)
            if res is None:
                res = [c, sx2, sz2, ov2, bg2]
            else:
                res = [
                    res[0] + c,
                    res[1] + sx2,
                    res[2] + sz2,
                    res[3] + ov2,
                    res[4] + bg2,
                ]
        return res

    def extract(self, root, backward=False):
        """Explicit per-haplotype values (for checking only): order, x, and z."""
        order, xs, zs = [], [], []

        def rec(x, A, b, A2, b2):
            if x == NIL:
                return
            cA, cb = (
                (A, b)
                if self.tA[x] is None
                else (
                    (self.tA[x], self.tb[x])
                    if A is None
                    else (A @ self.tA[x], A @ self.tb[x] + b)
                )
            )
            if backward:
                dA, db = (
                    (A2, b2)
                    if self.bA[x] is None
                    else (
                        (self.bA[x], self.bb[x])
                        if A2 is None
                        else (A2 @ self.bA[x], A2 @ self.bb[x] + b2)
                    )
                )
            else:
                dA = db = None
            rec(self.left[x], cA, cb, dA, db)
            order.append(self.hap[x])
            xs.append(self.val[x] if A is None else A @ self.val[x] + b)
            if backward:
                zb = self.bval[self.hap[x]]
                zs.append(zb if A2 is None else A2 @ zb + b2)
            rec(self.right[x], cA, cb, dA, db)

        rec(root, None, None, None, None)
        return np.array(order), np.array(xs), (np.array(zs) if backward else None)


class HaploidModel:
    def __init__(self, y, r, mu, H):
        self.y, self.r, self.mu, self.H = y, r, mu, H
        self.loglik = 0.0
        self.init_val = np.array([1.0 / H])
        self.init_back = np.array([1.0])

    def e(self, j, a):
        if self.y[j] < 0:
            return 1.0
        return (1 - self.mu[j]) if a == self.y[j] else self.mu[j]

    def fwd_maps(self, j, s, cnt, gm=None):
        rj = self.r[j] if j > 0 else 0.0
        tc = rj / self.H * (s[0] + s[1])
        tot = sum(self.e(j, a) * ((1 - rj) * s[a] + cnt[a] * tc) for a in (0, 1))[0]
        self.loglik += math.log(tot)
        return [
            (np.array([[self.e(j, a) * (1 - rj) / tot]]), self.e(j, a) * tc / tot)
            for a in (0, 1)
        ]

    def bwd_maps(self, j, sz, cnt, gm=None):
        rj = self.r[j]
        tot = self.e(j, 0) * sz[0] + self.e(j, 1) * sz[1]
        b = rj / self.H * tot
        sc = self.H / tot[0]
        return [(np.array([[self.e(j, a) * (1 - rj) * sc]]), b * sc) for a in (0, 1)]


class DiploidModel:
    """
    The joint matrix is kept as a sum of outer products over phase histories,
    G = sum_k p_k q_k^T (the tsls factorisation). A haplotype's value vector
    is (p_1(h), q_1(h), ..., p_K(h), q_K(h)), and every vector moves by the
    haploid recursion, so each site is one affine map per allele class.
    rank=None keeps every history (exact).
    cap="age": rank is a power of two, and histories that differ only in the
    oldest retained phase choice are merged (the tsls rule).
    cap="svd": after every heterozygote the terms are replaced by the best
    approximation of rank at most `rank`, dropping singular values below
    tol times the largest. Only the Gram sums kept by the tree are used.
    """

    def __init__(self, g, r, mu, H, rank=None, cap="age", tol=0.0):
        self.g, self.r, self.mu, self.H, self.rank = g, r, mu, H, rank
        self.cap, self.tol = cap, tol
        self.gram_floor = 1e-26
        self.tol_floor = 0.0
        if cap not in ("age", "svd"):
            raise ValueError("cap must be 'age' or 'svd'")
        if cap == "svd" and rank is None and tol <= 0:
            raise ValueError(
                "cap='svd' needs a rank or a positive tol, or the terms double without limit"
            )
        n = len(g)
        self.loglik = 0.0
        self.init_val = np.array([1.0 / H, 1.0 / H])
        self.init_back = np.array([1.0, 1.0])
        self.fstate = [None] * n  # (symmetric?, K) after site j, set as the pass runs
        self.bstate = [None] * n  # same for the suffix beyond site j
        self.bstate[n - 1] = (True, 1)
        self.kmax = 1

    def _emit(self, j, a, sym, K):
        g = self.g[j]
        e0 = (1 - self.mu[j]) if a == 0 else self.mu[j]
        e1 = (1 - self.mu[j]) if a == 1 else self.mu[j]
        w = 2 * K
        if g < 0:
            return np.eye(w)
        if g == 0:
            return e0 * np.eye(w)
        if g == 2:
            return e1 * np.eye(w)
        if sym:
            return np.diag([e0, e1])
        M = np.zeros((4 * K, 2 * K))
        for k in range(K):
            M[4 * k, 2 * k] = e0  # history "same": p <- e0 p_k
            M[4 * k + 1, 2 * k + 1] = e1  #                  q <- e1 q_k
            M[4 * k + 2, 2 * k + 1] = e0  # history "flip": p <- e0 q_k
            M[4 * k + 3, 2 * k] = e1  #                  q <- e1 p_k
        return M

    def _svd_map(self, G):
        """Compression matrix from the Gram sums G of the value vectors."""
        K = G.shape[0] // 2
        fac = []
        for off in (0, 1):
            d, V = np.linalg.eigh(G[off::2, off::2])
            keep = d > self.gram_floor * d.max()
            d, V = d[keep], V[:, keep]
            fac.append((V / np.sqrt(d), np.sqrt(d)[:, None] * V.T))
        (Wp, Rp), (Wq, Rq) = fac
        A, s, Bt = np.linalg.svd(Rp @ Rq.T)
        k = int((s > max(self.tol, self.tol_floor) * s[0]).sum())
        if self.rank is not None:
            k = min(k, self.rank)
        # split each singular value evenly between the two factors, so that
        # neither Gram matrix spans the square of the range of the values
        rt = np.sqrt(s[:k])
        C = np.zeros((2 * k, 2 * K))
        C[0::2, 0::2] = (Wp @ A[:, :k] * rt).T
        C[1::2, 1::2] = (Wq @ Bt[:k].T * rt).T
        return C

    def _merge(self, S, G=None, doubled=False):
        """Compression matrix for total sums S and Gram sums G, or None."""
        K = len(S) // 2
        if self.cap == "svd":
            return self._svd_map(G) if doubled else None
        if self.rank is None or K <= self.rank:
            return None
        half = K // 2
        C = np.zeros((2 * half, 2 * K))
        for i in range(half):
            i2 = i + half
            sp1, sq1, sp2, sq2 = S[2 * i], S[2 * i + 1], S[2 * i2], S[2 * i2 + 1]
            w = sp1 * sq1 + sp2 * sq2
            C[2 * i, 2 * i], C[2 * i, 2 * i2] = sq1, sq2
            if w != 0:
                C[2 * i + 1, 2 * i + 1], C[2 * i + 1, 2 * i2 + 1] = sp1 / w, sp2 / w
        return C

    @staticmethod
    def _gram_after(A, b, s, cnt, G):
        As = A @ s
        return A @ G @ A.T + np.outer(As, b) + np.outer(b, As) + cnt * np.outer(b, b)

    def fwd_maps(self, j, s, cnt, gm=None):
        sym, K = self.fstate[j - 1] if j > 0 else (True, 1)
        sym2 = sym and self.g[j] != 1
        doubled = self.g[j] == 1 and not sym
        rj = self.r[j] if j > 0 else 0.0
        tc = rj / self.H * (s[0] + s[1])
        M = [self._emit(j, a, sym, K) for a in (0, 1)]
        S = sum(M[a] @ ((1 - rj) * s[a] + cnt[a] * tc) for a in (0, 1))
        G = None
        if self.cap == "svd" and doubled:
            G = sum(
                self._gram_after((1 - rj) * M[a], M[a] @ tc, s[a], cnt[a], gm[a])
                for a in (0, 1)
            )
        C = self._merge(S, G, doubled)
        if C is not None:
            S = C @ S
            M = [C @ m for m in M]
        self.fstate[j] = (sym2, len(S) // 2)
        self.kmax = max(self.kmax, len(S) // 2)
        mass = S[0] * S[1] if sym2 else 2 * float(np.dot(S[0::2], S[1::2]))
        self.loglik += math.log(mass)
        sc = 1 / math.sqrt(mass)
        return [(sc * (1 - rj) * M[a], sc * (M[a] @ tc)) for a in (0, 1)]

    def bwd_maps(self, j, sz, cnt, gm=None):
        sym, K = self.bstate[j]
        doubled = self.g[j] == 1 and not sym
        rj = self.r[j]
        M = [self._emit(j, a, sym, K) for a in (0, 1)]
        S = M[0] @ sz[0] + M[1] @ sz[1]
        G = None
        if self.cap == "svd" and doubled:
            G = M[0] @ gm[0] @ M[0].T + M[1] @ gm[1] @ M[1].T
        C = self._merge(S, G, doubled)
        if C is not None:
            S = C @ S
            M = [C @ m for m in M]
        self.bstate[j - 1] = (sym and self.g[j] != 1, len(S) // 2)
        self.kmax = max(self.kmax, len(S) // 2)
        sc = self.H / np.abs(S).max()
        b = sc * rj / self.H * S
        return [(sc * (1 - rj) * M[a], b) for a in (0, 1)]


def _run(X, model, cols=None, seed=1):
    """
    Lazy forward and backward passes. Returns the treap and, per site j,
    (count, sum x, sum z, sum x z^T) for the whole panel and for the
    haplotypes that carry allele 0 at site j.
    """
    H, n = X.shape
    if cols is None:
        cols = column_runs(X.T)
    tr = PTreap(H, model.init_val, seed=seed).forward(model, cols)
    tr.b_init(model.init_back)
    out = [None] * n
    for j in range(n - 1, -1, -1):
        root, f0 = tr.roots[j], cols[j][1]
        tot = tr.prefix(root, H)
        zero = tr.prefix(root, f0)
        out[j] = (tot, zero)
        if j > 0:
            w = len(tot[2])
            sz0 = zero[2] if zero is not None else np.zeros(w)
            g0 = zero[4] if zero is not None else np.zeros((w, w))
            tr.b_step(
                j,
                model.bwd_maps(j, [sz0, tot[2] - sz0], [f0, H - f0], [g0, tot[4] - g0]),
                f0,
            )
    return tr, out


def _dip_summaries(out, model):
    """Phase and copied allele-count posteriors from the overlap matrices."""
    g = model.g
    n = len(g)
    hets = [j for j in range(n) if g[j] == 1]

    def pair(Wa, Wb):
        # sum_{k,l} Wa[p_k, p'_l] Wb[q_k, q'_l]  and the transposed-suffix version
        same = float((Wa[0::2, 0::2] * Wb[1::2, 1::2]).sum())
        opp = float((Wa[0::2, 1::2] * Wb[1::2, 0::2]).sum())
        return same, opp

    same = []
    for i in range(len(hets) - 1):
        W = out[hets[i]][0][3]
        s, o = pair(W, W)
        same.append(s / (s + o))
    geno = np.zeros((n, 3))
    for j in range(n):
        tot, zero = out[j]
        W = tot[3]
        W0 = zero[3] if zero is not None else np.zeros_like(W)
        Wc = [W0, W - W0]
        for x in (0, 1):
            for z in (0, 1):
                s1, o1 = pair(Wc[x], Wc[z])
                s2, o2 = pair(Wc[z], Wc[x])
                geno[j, x + z] += s1 + o1 + s2 + o2
        geno[j] /= geno[j].sum()
    orient = np.full((n, 2, 2), np.nan)
    for j in range(n):
        if model.fstate[j][0]:
            continue
        tot, zero = out[j]
        W = tot[3]
        W0 = zero[3] if zero is not None else np.zeros_like(W)
        Wc = [W0, W - W0]
        for x in (0, 1):
            for z in (0, 1):
                s, o = pair(Wc[x], Wc[z])
                orient[j, x, z] = s if model.bstate[j][0] else s + o
        orient[j] /= orient[j].sum()
    return np.array(same), geno, orient


def _check(reference_panel, query, prob_recombination, prob_mutation, max_allele):
    panel = np.asarray(reference_panel)
    if panel.ndim != 2:
        raise ValueError("Reference panel array has incorrect dimensions.")
    if not np.all(np.isin(panel, [0, 1])):
        raise ValueError(
            "Only biallelic 0/1 reference panels without NONCOPY or MISSING are supported."
        )
    m, n = panel.shape
    q = np.asarray(query)
    if q.ndim == 2 and q.shape[0] == 1:
        q = q[0]
    if q.shape != (m,):
        raise ValueError(
            "Number of sites in the query and reference panel don't match."
        )
    if not np.all(np.isin(q, list(range(max_allele + 1)) + [core.MISSING])):
        raise ValueError("Query has states that are not allowed.")
    q = np.where(q == core.MISSING, -1, q).astype(int)

    def as_array(x, name):
        x = np.zeros(m) + x if np.isscalar(x) else np.asarray(x, dtype=float)
        if x.shape != (m,) or np.any(x < 0) or np.any(x > 1):
            raise ValueError(
                f"{name} must be a probability or an array of one per site."
            )
        return x

    r = as_array(prob_recombination, "Recombination probability")
    mu = as_array(prob_mutation, "Mutation probability").copy()
    # As in the rest of the package, there is no mutation at a site where the
    # panel and the query together show one allele.
    seen0 = np.any(panel == 0, axis=1)
    seen1 = np.any(panel == 1, axis=1)
    if max_allele == 1:
        seen0 |= q == 0
        seen1 |= q == 1
    else:
        seen0 |= (q == 0) | (q == 1)
        seen1 |= (q == 1) | (q == 2)
    mu[~(seen0 & seen1)] = 0
    return panel.astype(int), q, r, mu


@dataclass
class HaploidResult:
    """
    log_likelihood: natural log of the probability of the query.
    allele_posterior: (m,) posterior probability that the copied haplotype
        carries allele 1 at each site, typed or missing.
    work: (m,) tree nodes created by the forward pass at each site.
    """

    log_likelihood: float
    allele_posterior: np.ndarray
    work: np.ndarray


def forwards_backwards_haploid(
    reference_panel, query, prob_recombination, prob_mutation, seed=1
):
    """
    Exact haploid forwards-backwards in O(runs * log n) tree updates per site.

    :param numpy.ndarray reference_panel: (m, n) array of 0/1 alleles.
    :param numpy.ndarray query: (m,) or (1, m) array of 0/1 or MISSING.
    :param prob_recombination: scalar or (m,) array; entry 0 is ignored.
    :param prob_mutation: scalar or (m,) array.
    :param int seed: seed for the tree's balancing priorities (not the result).
    :rtype: HaploidResult
    """
    panel, q, r, mu = _check(
        reference_panel, query, prob_recombination, prob_mutation, 1
    )
    model = HaploidModel(q, r, mu, panel.shape[1])
    tr, out = _run(panel.T, model, seed=seed)
    post = np.array(
        [
            1 - (0.0 if zero is None else zero[3][0, 0]) / tot[3][0, 0]
            for tot, zero in out
        ]
    )
    return HaploidResult(model.loglik, post, np.array(tr.new_nodes))


@dataclass
class DiploidResult:
    """
    log_likelihood: natural log of the probability of the unphased genotypes.
    genotype_posterior: (m, 3) posterior of the number of copies of allele 1
        on the two copied haplotypes at each site, typed or missing.
    het_sites: sites with an observed heterozygote.
    phase_same: for each consecutive pair of het_sites, the probability that
        the homolog emitting allele 0 at the first also does at the second.
    phased_posterior: (m, 2, 2). Entry [j, a, b] is the probability that the
        homolog which emitted allele 0 at the nearest observed heterozygote
        at or before site j copies allele a at site j and the other homolog
        copies b. NaN before the first heterozygote. This gives phase at
        imputed sites relative to the observed heterozygotes.
    max_terms: largest number of outer-product terms used.
    """

    log_likelihood: float
    genotype_posterior: np.ndarray
    het_sites: np.ndarray
    phase_same: np.ndarray
    phased_posterior: np.ndarray
    max_terms: int


def forwards_backwards_diploid(
    reference_panel,
    query,
    prob_recombination,
    prob_mutation,
    *,
    rank=8,
    cap="svd",
    tol=1e-8,
    seed=1,
):
    """
    Joint phasing and imputation of unphased genotypes on a haplotype panel.

    :param numpy.ndarray reference_panel: (m, n) array of 0/1 alleles.
    :param numpy.ndarray query: (m,) or (1, m) allele dosages 0/1/2 or MISSING.
    :param prob_recombination: scalar or (m,) array; entry 0 is ignored.
    :param prob_mutation: scalar or (m,) array.
    :param rank: most outer-product terms kept, or None for no limit. With
        cap="age" it must be a power of two, and rank=None is exact but
        doubles the terms at every heterozygote after the first.
    :param str cap: "svd" keeps the best approximation of that rank after
        each heterozygote; "age" merges the histories that differ only in
        the oldest retained phase choice.
    :param float tol: with cap="svd", also drop singular values below tol
        times the largest.
    :rtype: DiploidResult
    """
    panel, q, r, mu = _check(
        reference_panel, query, prob_recombination, prob_mutation, 2
    )
    if cap == "age" and rank is not None and (rank < 1 or rank & (rank - 1)):
        raise ValueError("With cap='age' the rank must be a power of two.")
    model = DiploidModel(q, r, mu, panel.shape[1], rank=rank, cap=cap, tol=tol)
    tr, out = _run(panel.T, model, seed=seed)
    same, geno, orient = _dip_summaries(out, model)
    hets = np.flatnonzero(q == 1)
    return DiploidResult(model.loglik, geno, hets, same, orient, model.kmax)
