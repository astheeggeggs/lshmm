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
import functools

import numpy as np

from lshmm import core

# Singular values below this fraction of the largest are rounding error.
ROUNDING_TOLERANCE = 1e-14
# With a maximum rank, those below this fraction are left out too. A small error matters at
# a heterozygote for a rare allele, where most of the probability before is on pairs of
# haplotypes without it.
SINGULAR_VALUE_TOLERANCE = 1e-9


@dataclasses.dataclass
class PhaseImputeResult:
    """
    The result of phase_impute for one individual at m sites.

    Phase at a site is relative to a typed heterozygote in the scaffold: the previous one,
    or the first one at the sites before it.

    * `genotype_probabilities` is of size (m, 3), and holds the probability of 0, 1, and 2
      copies of allele 1. Typed genotypes are kept as they are.
    * `same_phase` is of size m. It holds the probability that allele 1 is on the same
      haplotype as it is at the relative heterozygote, given that the site is
      heterozygous. This covers typed and imputed sites. It is NaN where there is nothing
      to phase: typed homozygotes, the first heterozygote in the scaffold, and every site
      if no typed site is heterozygous.
    * `haplotypes` is of size (2, m), and holds the most probable genotypes, phased.
      The first heterozygote in the scaffold has allele 1 on the second haplotype.
      If there is none, the phase of imputed heterozygotes is arbitrary.
    * `haplotype_probabilities` is of size (2, m), and holds the probability of allele 1 on
      each haplotype, given the phase of the scaffold in `haplotypes`.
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
class Factors:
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
    tolerance = ROUNDING_TOLERANCE if max_rank is None else SINGULAR_VALUE_TOLERANCE
    k = max(1, np.sum(s > tolerance * s[0]))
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


def get_compression(name, max_rank):
    """Check the arguments and return a function to compress P and Q."""
    if name not in ["svd", "age"]:
        raise ValueError("Compression must be 'svd' or 'age'.")
    if max_rank is not None and max_rank < 1:
        raise ValueError("Maximum rank must be at least 1.")
    if name == "age" and (max_rank is None or max_rank & (max_rank - 1)):
        raise ValueError("Maximum rank must be a power of two to compress by age.")
    function = _compress_svd if name == "svd" else _compress_age
    return functools.partial(function, max_rank=max_rank)


class ZeroLikelihoodError(ValueError):
    pass


def observe(f, genotype, h, e, compress, is_scaffold=True, count=None):
    """
    Apply the emission at a site and normalise, returning the normalisation factor.

    The alleles of the haplotypes in the panel are h, or the probabilities of allele 1 where
    they are not known, and the probabilities of a mismatch and a match at the site are e. If count is given, each row of the factors
    is for that many haplotypes.

    A heterozygote in the scaffold sets the labels of the rows and the columns.
    Any other keeps those of the scaffold, and adds up the two phases.
    """
    copiable = h != core.NONCOPY
    scale = 1
    P, Q, is_phased = f.P, f.Q, f.is_phased
    if genotype == core.MISSING:
        P = P * copiable[:, np.newaxis]
        Q = Q * copiable[:, np.newaxis]
    else:
        # The haplotype for the rows has allele 0 at a heterozygote.
        e_p, e_q = [
            ((e[0] + (e[1] - e[0]) * match_probability(h, a)) * copiable)[:, np.newaxis]
            for a in (genotype // 2, (genotype + 1) // 2)
        ]
        if genotype == 1 and not is_scaffold:
            P, Q = np.hstack((P * e_p, P * e_q)), np.hstack((Q * e_q, Q * e_p))
            P, Q = compress(P, Q)
        elif genotype == 1 and is_phased:
            P, Q = np.hstack((P, Q)) * e_p, np.hstack((Q, P)) * e_q
            P, Q = compress(P, Q)
        else:
            P = P * e_p
            Q = Q * e_q
            if genotype == 1:
                scale = 2
                is_phased = True
    if count is None:
        count = np.ones(len(P))
    total = (count @ P) @ (count @ Q)
    if not total > 0:
        raise ZeroLikelihoodError()
    root = np.sqrt(total)
    return Factors(P / root, Q / root, is_phased), scale * total


def match_probability(h, allele):
    """Return the probability that each haplotype has the allele. See observe for h."""
    return h if allele == 1 else 1 - h


def same_phase_probability(overlaps):
    """
    Return the probability that the typed heterozygotes on either side of a cut have
    the same phase.

    The overlaps are the products P^T P', P^T Q', Q^T P', and Q^T Q', where P Q^T is for
    the prefix of the sites, and P' Q'^T for the suffix.
    """
    same = max(0, np.sum(overlaps[0] * overlaps[3]))
    other = max(0, np.sum(overlaps[1] * overlaps[2]))
    if same + other == 0:
        raise ZeroLikelihoodError("The genotypes have zero likelihood.")
    return same / (same + other)


def allele_pairs(overlaps, is_phased, e=None):
    """
    Return the probability of copying each pair of alleles at a missing site.
    The first allele is on the haplotype with allele 0 at the relative heterozygote.

    If the probabilities e of a mismatch and a match are given, then the site is typed as
    a heterozygote, and the pairs are of the alleles of the query. In this case, the
    prefix does not include the emission at the site.

    For each allele, overlaps has the products over the haplotypes with the allele, as
    for same_phase_probability. The prefix has had a heterozygote if is_phased.
    """
    pairs = np.zeros((2, 2))
    for x in range(2):
        for y in range(2):
            pairs[x, y] = np.sum(overlaps[x][0] * overlaps[y][3])
            if is_phased:
                # The heterozygote after the site can be in either phase. Before
                # the first heterozygote, the site is relative to the one after.
                pairs[x, y] += np.sum(overlaps[x][1] * overlaps[y][2])
    # Compressing by singular values can give values just below zero.
    pairs = np.maximum(pairs, 0)
    if e is not None:
        E = np.array([[e[1], e[0]], [e[0], e[1]]])
        pairs = (E @ pairs @ E) * [[0, 1], [1, 0]]
    if np.sum(pairs) == 0:
        raise ZeroLikelihoodError("The genotypes have zero likelihood.")
    return pairs / np.sum(pairs)


class _Smoother:
    def __init__(self, H, is_unphased, g, is_scaffold, r, e, max_rank, compression):
        self.H = H
        self.is_unphased = is_unphased
        self.g = g
        self.is_scaffold = is_scaffold
        self.r = r
        self.r_n = r / core.get_num_copiable_entries(H)
        self.e = e
        self.compress = get_compression(compression, max_rank)
        self.max_rank_used = 1

    def alleles(self, j):
        """Return the alleles in the panel, or the probabilities of allele 1."""
        if not self.is_unphased[j]:
            return self.H[j]
        # Each haplotype of an individual is as likely to have either allele.
        pairs = self.H[j].reshape(-1, 2)
        is_copiable = np.all(pairs != core.NONCOPY, axis=1)
        mean = np.repeat(np.mean(pairs, axis=1), 2)
        return np.where(np.repeat(is_copiable, 2), mean, self.H[j])

    def transition(self, M, j):
        """Move the columns of M over the interval between sites j - 1 and j."""
        return (1 - self.r[j]) * M + self.r_n[j] * np.sum(M, axis=0)

    def observe(self, f, j):
        """Apply the emission at site j and normalise, returning the factor."""
        try:
            f, total = observe(
                f,
                self.g[j],
                self.alleles(j),
                self.e[j],
                self.compress,
                self.is_scaffold[j],
            )
        except ZeroLikelihoodError as err:
            raise ZeroLikelihoodError(
                f"The genotypes have zero likelihood at site {j}."
            ) from err
        self.max_rank_used = max(self.max_rank_used, f.P.shape[1])
        return f, total

    def predict(self, f, j):
        """Go from the prefix up to site j - 1 to the prefix before site j."""
        if j == 0:
            return f
        return Factors(self.transition(f.P, j), self.transition(f.Q, j), f.is_phased)

    def backward_step(self, b, j):
        """Go from the suffix after site j to the suffix after site j - 1."""
        b, _ = self.observe(b, j)
        return Factors(self.transition(b.P, j), self.transition(b.Q, j), b.is_phased)

    def run(self):
        """
        Return the log likelihood, the probability of each pair of alleles at the missing
        sites and the heterozygotes outside the scaffold, and the probability of the same
        phase at the heterozygotes in the scaffold.

        The forward variables are kept at the start of each block of about sqrt(m) sites,
        and the others are calculated again when the backward pass gets to the block.
        """
        m, n = self.H.shape
        size = int(np.ceil(np.sqrt(m)))
        f = Factors(np.full((n, 1), 1 / n), np.full((n, 1), 1 / n), False)
        checkpoints = []
        log_likelihood = 0
        for j in range(m):
            if j % size == 0:
                checkpoints.append(f)
            f, c = self.observe(self.predict(f, j), j)
            log_likelihood += np.log10(c)

        pairs = np.full((m, 2, 2), np.nan)
        same_phase = np.full(m, np.nan)
        next_het = -1
        b = Factors(np.ones((n, 1)), np.ones((n, 1)), False)
        for block in range(len(checkpoints) - 1, -1, -1):
            start = block * size
            forward = []
            f = checkpoints.pop()
            for j in range(start, min(start + size, m)):
                before = self.predict(f, j)
                f, _ = self.observe(before, j)
                is_outside = self.g[j] == 1 and not self.is_scaffold[j]
                forward.append(before if is_outside else f)
            for j in range(start + len(forward) - 1, start - 1, -1):
                f = forward.pop()
                is_outside = self.g[j] == 1 and not self.is_scaffold[j]
                if self.g[j] == core.MISSING or is_outside:
                    by_allele = self.overlaps_by_allele(f, b, j)
                    pairs[j] = allele_pairs(
                        by_allele, f.is_phased, self.e[j] if is_outside else None
                    )
                elif self.g[j] == 1:
                    if next_het != -1:
                        same_phase[next_het] = same_phase_probability(
                            self.overlaps(f, b)
                        )
                    next_het = j
                if j > 0:
                    b = self.backward_step(b, j)
        return log_likelihood, pairs, same_phase

    def overlaps_by_allele(self, f, b, j):
        if not self.is_unphased[j]:
            return [self.overlaps(f, b, self.H[j] == a) for a in range(2)]
        h = self.alleles(j)
        by_allele = []
        for a in range(2):
            w = (match_probability(h, a) * (h != core.NONCOPY))[:, np.newaxis]
            by_allele.append(self.overlaps(Factors(f.P * w, f.Q * w, f.is_phased), b))
        return by_allele

    def overlaps(self, f, b, keep=slice(None)):
        """Return the products of the factors over the haplotypes to keep."""
        P, Q = f.P[keep].T, f.Q[keep].T
        P_b, Q_b = b.P[keep], b.Q[keep]
        return P @ P_b, P @ Q_b, Q @ P_b, Q @ Q_b


def check_query(query, prob_recombination, prob_mutation, m):
    """Return the genotypes, and the recombination and mutation probabilities by site."""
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
    return g, *probs


def check_scaffold(scaffold, g, has_both_alleles):
    """
    Return whether each site is in the scaffold, with at least one heterozygote.
    The default is the sites with both alleles in the reference.
    """
    is_scaffold = np.array(has_both_alleles if scaffold is None else scaffold)
    if is_scaffold.shape != g.shape or is_scaffold.dtype != bool:
        raise ValueError("Scaffold must be a boolean array of size m.")
    hets = np.flatnonzero(g == 1)
    if len(hets) > 0 and not np.any(is_scaffold[hets]):
        is_scaffold[hets[0]] = True
    return is_scaffold


def make_result(g, is_scaffold, log_likelihood, pairs, same_phase, max_rank):
    """
    Make a PhaseImputeResult from the genotypes, the sites in the scaffold, the
    probabilities of the pairs of alleles at the sites outside it, and of the same
    phase at the heterozygotes in it.
    """
    m = len(g)
    missing = g == core.MISSING
    genotype_probs = np.zeros((m, 3))
    genotype_probs[~missing, g[~missing]] = 1
    genotype_probs[missing] = np.column_stack(
        (pairs[:, 0, 0], pairs[:, 0, 1] + pairs[:, 1, 0], pairs[:, 1, 1])
    )[missing]
    calls = np.where(missing, np.argmax(genotype_probs, axis=1), g)

    # Follow the haplotype with allele 1 along the heterozygotes in the scaffold.
    scaffold = np.flatnonzero((g == 1) & is_scaffold)
    # The sites that are phased relative to the scaffold.
    outside = missing | ((g == 1) & ~is_scaffold)
    carrier = np.ones(m, dtype=int)
    if len(scaffold) > 0:
        het = genotype_probs[:, 1]
        can_phase = outside & (het > 0)
        same_phase[can_phase] = pairs[can_phase, 0, 1] / het[can_phase]
        switch = same_phase[scaffold[1:]] < 0.5
        carrier[scaffold[1:]] = (1 + np.cumsum(switch)) % 2
        previous = np.maximum(np.searchsorted(scaffold, np.arange(m)) - 1, 0)
        carrier[outside] = carrier[scaffold[previous[outside]]]
    # Now the probability that allele 1 is on the haplotype that carries it at the
    # relative heterozygote.
    on_carrier = np.where(np.isnan(same_phase) | ~outside, 0.5, same_phase)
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
    haplotype_probs[:, ~outside] = haplotypes[:, ~outside]

    return PhaseImputeResult(
        genotype_probabilities=genotype_probs,
        same_phase=same_phase,
        haplotypes=haplotypes,
        haplotype_probabilities=haplotype_probs,
        log_likelihood=log_likelihood,
        max_rank=max_rank,
    )


def phase_impute(
    reference_panel,
    query,
    prob_recombination,
    prob_mutation,
    *,
    scaffold=None,
    unphased=None,
    max_rank=32,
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
    :param numpy.ndarray scaffold: Whether to use each site in the scaffold, a boolean
        array of size m. Heterozygotes in the scaffold are phased relative to the one
        before. Any others are phased relative to the scaffold, so the phase of
        the scaffold does not depend on calls at uncertain sites, such as rare variants.
        By default, the scaffold is the sites with both alleles in the panel. The panel
        has no information about the phase of the others.
    :param numpy.ndarray unphased: Sites at which the phase of the panel is not used, a
        boolean array of size m. Haplotypes 2i and 2i + 1 of the panel must be from the
        same individual. If they differ, each is taken to have either allele with
        probability a half. This is for rare variants, such as singletons, whose
        phase in the panel is often wrong. By default, all of the phase is used.
    :param int max_rank: Maximum number of components in the forward and backward
        variables. With "svd", those that are too small to matter are left out as well, so
        there are usually fewer. If None, keep all of them, so that the result is exact
        up to rounding. This can be slow for a large panel.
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
    g, r, mu = check_query(query, prob_recombination, prob_mutation, m)
    alleles = np.where(g == core.MISSING, core.MISSING, [g // 2, (g + 1) // 2])
    e = core.get_emission_matrix_haploid(
        mu=mu,
        num_sites=m,
        num_alleles=core.get_num_alleles(H, alleles),
        scale_mutation_rate=True,
    )
    has_both_alleles = np.any(H == 0, axis=1) & np.any(H == 1, axis=1)
    is_scaffold = check_scaffold(scaffold, g, has_both_alleles)
    is_unphased = np.zeros(m, dtype=bool) if unphased is None else np.array(unphased)
    if is_unphased.shape != (m,) or is_unphased.dtype != bool:
        raise ValueError("Unphased must be a boolean array of size m.")
    if np.any(is_unphased) and H.shape[1] % 2 == 1:
        raise ValueError("An unphased panel must have two haplotypes per individual.")
    try:
        smoother = _Smoother(
            H, is_unphased, g, is_scaffold, r, e, max_rank, compression
        )
        log_likelihood, pairs, same_phase = smoother.run()
    except ZeroLikelihoodError:
        # This can be the error of the compression.
        smoother = _Smoother(H, is_unphased, g, is_scaffold, r, e, None, "svd")
        log_likelihood, pairs, same_phase = smoother.run()

    return make_result(
        g, is_scaffold, log_likelihood, pairs, same_phase, smoother.max_rank_used
    )
