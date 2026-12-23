"""
Joint phasing and imputation of unphased genotypes under the diploid Li & Stephens HMM.

The forward and backward variables over pairs of haplotypes are matrices of size (n, n),
where n is the number of haplotypes in the reference panel. Here each is stored as a
product P Q^T, where P and Q are of size (n, k). The two haplotypes of the query
recombine and mutate independently, so transitions, homozygotes, and missing genotypes
act on P and Q separately and leave k alone. A heterozygote has two possible phases,
so it doubles k. The first heterozygote does not, because it sets the labels.
If k then exceeds the maximum rank, the factors are compressed in one of two ways:

* "svd" keeps the largest singular values of P Q^T, the closest matrix of that rank.
* "age" averages the pairs of phase histories which differ only in their oldest choice.

Tracking phase histories in factored form, and merging them by age, follow the diploid
algorithm in tsls (https://github.com/tskit-dev/tsls). This is an independent
implementation, which copies from the haplotypes of a panel rather than from the nodes
of a tree sequence. Ancestral haplotypes can be given using NONCOPY.
"""

import dataclasses

import numpy as np

from lshmm import core

# Singular values below this fraction of the largest are rounding error.
SINGULAR_VALUE_TOLERANCE = 1e-14


@dataclasses.dataclass
class PhaseImputeResult:
    """
    The result of phase_impute for one individual at m sites.

    Phase at a site is relative to a typed heterozygote: the previous one, or the first
    one at the sites before it.

    * `genotype_probabilities` is of size (m, 3), and holds the probability of 0, 1, and 2
      copies of allele 1. Typed genotypes are kept as they are.
    * `same_phase` is of size m. It holds the probability that allele 1 is on the same
      haplotype as it is at the relative heterozygote, given that the site is
      heterozygous. This covers typed and imputed sites. It is NaN where there is nothing
      to phase: typed homozygotes, the first typed heterozygote, and every site
      if no typed site is heterozygous.
    * `haplotypes` is of size (2, m), and holds the most probable genotypes, phased.
      The first typed heterozygote has allele 1 on the second haplotype.
      If there is none, the phase of imputed heterozygotes is arbitrary.
    * `haplotype_probabilities` is of size (2, m), and holds the probability of allele 1 on
      each haplotype, given the phase of the typed heterozygotes in `haplotypes`.
    * `log_likelihood` is in base 10, as elsewhere in lshmm.
    * `max_rank` is the largest number of components used.
    """

    genotype_probabilities: np.ndarray
    same_phase: np.ndarray
    haplotypes: np.ndarray
    haplotype_probabilities: np.ndarray
    log_likelihood: float
    max_rank: int

    @property
    def dosage(self):
        """The expected number of copies of allele 1 at each site."""
        return self.genotype_probabilities @ np.arange(3)


@dataclasses.dataclass
class _Factors:
    """
    The matrix P Q^T over pairs of haplotypes. Once a heterozygote has been passed,
    the rows are for the haplotype with allele 0 at the most recent one.
    Before that, the matrix is symmetric.
    """

    P: np.ndarray
    Q: np.ndarray
    is_phased: bool


def _compress_svd(P, Q, max_rank):
    Q_p, R_p = np.linalg.qr(P)
    Q_q, R_q = np.linalg.qr(Q)
    U, s, Vt = np.linalg.svd(R_p @ R_q.T)
    k = max(1, np.sum(s > SINGULAR_VALUE_TOLERANCE * s[0]))
    if max_rank is not None:
        k = min(k, max_rank)
    root = np.sqrt(s[:k])
    return Q_p @ (U[:, :k] * root), Q_q @ (Vt[:k].T * root)


def _compress_age(P, Q, max_rank):
    # Neighbouring columns differ only in the oldest phase choice. Replace each pair by
    # the product of its marginals, which keeps the marginals of P Q^T.
    if P.shape[1] <= max_rank:
        return P, Q
    p = np.sum(P, axis=0)
    q = np.sum(Q, axis=0)
    row = P * q
    col = Q * p
    row = row[:, ::2] + row[:, 1::2]
    col = col[:, ::2] + col[:, 1::2]
    mass = np.sum(row, axis=0)
    return row, col / np.where(mass > 0, mass, 1)


class _Smoother:
    def __init__(self, H, g, r, e, max_rank, compression):
        self.H = H
        self.g = g
        self.r = r
        self.r_n = r / core.get_num_copiable_entries(H)
        self.e = e
        self.max_rank = max_rank
        self.compress = _compress_svd if compression == "svd" else _compress_age
        self.max_rank_used = 1

    def transition(self, M, j):
        """Move the columns of M over the interval between sites j - 1 and j."""
        return (1 - self.r[j]) * M + self.r_n[j] * np.sum(M, axis=0)

    def observe(self, f, j):
        """Apply the emission at site j and normalise, returning the factor."""
        h = self.H[j]
        copiable = h != core.NONCOPY
        scale = 1
        P, Q, is_phased = f.P, f.Q, f.is_phased
        if self.g[j] == core.MISSING:
            P = P * copiable[:, np.newaxis]
            Q = Q * copiable[:, np.newaxis]
        else:
            # The haplotype for the rows has allele 0 at a heterozygote.
            alleles = (self.g[j] // 2, (self.g[j] + 1) // 2)
            e_p, e_q = [
                (self.e[j, (h == a).astype(int)] * copiable)[:, np.newaxis]
                for a in alleles
            ]
            if self.g[j] == 1 and is_phased:
                P, Q = np.hstack((P, Q)) * e_p, np.hstack((Q, P)) * e_q
                P, Q = self.compress(P, Q, self.max_rank)
                self.max_rank_used = max(self.max_rank_used, P.shape[1])
            else:
                P = P * e_p
                Q = Q * e_q
                if self.g[j] == 1:
                    scale = 2
                    is_phased = True
        total = np.sum(P, axis=0) @ np.sum(Q, axis=0)
        if not total > 0:
            raise ValueError(f"The genotypes have zero likelihood at site {j}.")
        root = np.sqrt(total)
        return _Factors(P / root, Q / root, is_phased), scale * total

    def forward_step(self, f, j):
        if j > 0:
            f = _Factors(self.transition(f.P, j), self.transition(f.Q, j), f.is_phased)
        return self.observe(f, j)

    def backward_step(self, b, j):
        """Go from the suffix after site j to the suffix after site j - 1."""
        b, _ = self.observe(b, j)
        return _Factors(self.transition(b.P, j), self.transition(b.Q, j), b.is_phased)

    def run(self):
        """
        Return the log likelihood, the probability of each pair of alleles at the missing
        sites, and the probability of the same phase at the typed heterozygotes.

        The forward variables are kept at the start of each block of about sqrt(m) sites,
        and the others are calculated again when the backward pass gets to the block.
        """
        m, n = self.H.shape
        size = int(np.ceil(np.sqrt(m)))
        f = _Factors(np.full((n, 1), 1 / n), np.full((n, 1), 1 / n), False)
        checkpoints = []
        log_likelihood = 0
        for j in range(m):
            if j % size == 0:
                checkpoints.append(f)
            f, c = self.forward_step(f, j)
            log_likelihood += np.log10(c)

        pairs = np.full((m, 2, 2), np.nan)
        same_phase = np.full(m, np.nan)
        next_het = -1
        b = _Factors(np.ones((n, 1)), np.ones((n, 1)), False)
        for block in range(len(checkpoints) - 1, -1, -1):
            start = block * size
            forward = []
            f = checkpoints.pop()
            for j in range(start, min(start + size, m)):
                f, _ = self.forward_step(f, j)
                forward.append(f)
            for j in range(start + len(forward) - 1, start - 1, -1):
                f = forward.pop()
                if self.g[j] == core.MISSING:
                    pairs[j] = self.allele_pairs(f, b, j)
                elif self.g[j] == 1:
                    if next_het != -1:
                        same_phase[next_het] = self.link(f, b)
                    next_het = j
                if j > 0:
                    b = self.backward_step(b, j)
        return log_likelihood, pairs, same_phase

    def link(self, f, b):
        same = max(0, np.sum((f.P.T @ b.P) * (f.Q.T @ b.Q)))
        other = max(0, np.sum((f.P.T @ b.Q) * (f.Q.T @ b.P)))
        return same / (same + other)

    def allele_pairs(self, f, b, j):
        """
        Return the probability of copying each pair of alleles at a missing site.
        The first allele is on the haplotype with allele 0 at the relative heterozygote.
        """
        PP, PQ, QP, QQ = [], [], [], []
        for a in range(2):
            k = self.H[j] == a
            P, Q, P_b, Q_b = f.P[k], f.Q[k], b.P[k], b.Q[k]
            PP.append(P.T @ P_b)
            PQ.append(P.T @ Q_b)
            QP.append(Q.T @ P_b)
            QQ.append(Q.T @ Q_b)
        pairs = np.zeros((2, 2))
        for x in range(2):
            for y in range(2):
                pairs[x, y] = np.sum(PP[x] * QQ[y])
                if f.is_phased:
                    # The heterozygote after the site can be in either phase. Before
                    # the first heterozygote, the site is relative to the one after.
                    pairs[x, y] += np.sum(PQ[x] * QP[y])
        # Compressing by singular values can give values just below zero.
        pairs = np.maximum(pairs, 0)
        return pairs / np.sum(pairs)


def phase_impute(
    reference_panel,
    query,
    prob_recombination,
    prob_mutation,
    *,
    max_rank=8,
    compression="svd",
):
    """
    Phase and impute the unphased genotypes of an individual at the same time.

    The model is that of the diploid forwards and backwards algorithms: each haplotype
    of the query copies from the panel independently. Time and memory per site
    are linear in the number of haplotypes in the panel.

    :param numpy.ndarray reference_panel: Haplotypes of size (m, n), with alleles 0 and 1,
        and NONCOPY for the parts of ancestral haplotypes that can't be copied.
    :param numpy.ndarray query: Genotypes of size (1, m), as 0, 1, 2, or MISSING.
    :param prob_recombination: Recombination probability, a scalar or an array of size m.
        The value at the first site is not used.
    :param prob_mutation: Mutation probability, a scalar or an array of size m.
    :param int max_rank: Maximum number of components in the forward and backward
        variables. If None, keep all of them, so that the result is exact up to rounding.
        This can be slow for a large panel.
    :param str compression: How to get down to `max_rank`, "svd" or "age".
        With "age", `max_rank` must be a power of two.
    :return: The phased and imputed genotypes, and their probabilities.
    :rtype: PhaseImputeResult
    """
    H = np.asarray(reference_panel)
    if H.ndim != 2 or H.shape[0] == 0:
        raise ValueError("Reference panel array has incorrect dimensions.")
    if not np.all(np.isin(H, [0, 1, core.NONCOPY])):
        raise ValueError("Reference panel can only have alleles 0 and 1, and NONCOPY.")
    m = H.shape[0]
    query = np.asarray(query)
    if query.shape != (1, m):
        raise ValueError("Query array must be of size (1, number of sites).")
    if not np.all(np.isin(query, [0, 1, 2, core.MISSING])):
        raise ValueError("Query can only have genotypes 0, 1, and 2, and MISSING.")
    g = query[0].astype(int)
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
    r, mu = probs
    if compression not in ["svd", "age"]:
        raise ValueError("Compression must be 'svd' or 'age'.")
    if max_rank is not None and max_rank < 1:
        raise ValueError("Maximum rank must be at least 1.")
    if compression == "age" and (max_rank is None or max_rank & (max_rank - 1)):
        raise ValueError("Maximum rank must be a power of two to compress by age.")

    alleles = np.where(g == core.MISSING, core.MISSING, [g // 2, (g + 1) // 2])
    e = core.get_emission_matrix_haploid(
        mu=mu,
        num_sites=m,
        num_alleles=core.get_num_alleles(H, alleles),
        scale_mutation_rate=True,
    )
    smoother = _Smoother(H, g, r, e, max_rank, compression)
    log_likelihood, pairs, same_phase = smoother.run()

    missing = g == core.MISSING
    genotype_probs = np.zeros((m, 3))
    genotype_probs[~missing, g[~missing]] = 1
    genotype_probs[missing] = np.column_stack(
        (pairs[:, 0, 0], pairs[:, 0, 1] + pairs[:, 1, 0], pairs[:, 1, 1])
    )[missing]
    calls = np.where(missing, np.argmax(genotype_probs, axis=1), g)

    # Follow the haplotype with allele 1 along the typed heterozygotes.
    typed_hets = np.flatnonzero(g == 1)
    carrier = np.ones(m, dtype=int)
    if len(typed_hets) > 0:
        het = genotype_probs[:, 1]
        can_phase = missing & (het > 0)
        same_phase[can_phase] = pairs[can_phase, 0, 1] / het[can_phase]
        switch = same_phase[typed_hets[1:]] < 0.5
        carrier[typed_hets[1:]] = (1 + np.cumsum(switch)) % 2
        previous = np.maximum(np.searchsorted(typed_hets, np.arange(m)) - 1, 0)
        carrier[missing] = carrier[typed_hets[previous[missing]]]
    # Now the probability that allele 1 is on the haplotype that carries it at the
    # relative heterozygote.
    on_carrier = np.where(np.isnan(same_phase) | ~missing, 0.5, same_phase)
    haplotype_probs = np.zeros((2, m))
    sites = np.arange(m)
    haplotype_probs[carrier, sites] = (
        genotype_probs[:, 2] + genotype_probs[:, 1] * on_carrier
    )
    haplotype_probs[1 - carrier, sites] = genotype_probs[:, 2] + genotype_probs[
        :, 1
    ] * (1 - on_carrier)
    carrier = np.where(on_carrier >= 0.5, carrier, 1 - carrier)
    haplotypes = np.tile(calls // 2, (2, 1)).astype(np.int8)
    is_het = calls == 1
    haplotypes[carrier[is_het], sites[is_het]] = 1
    haplotype_probs[:, ~missing] = haplotypes[:, ~missing]

    return PhaseImputeResult(
        genotype_probabilities=genotype_probs,
        same_phase=same_phase,
        haplotypes=haplotypes,
        haplotype_probabilities=haplotype_probs,
        log_likelihood=log_likelihood,
        max_rank=smoother.max_rank_used,
    )
