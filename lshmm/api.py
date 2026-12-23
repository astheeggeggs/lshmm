"""External API definitions."""

import warnings

import numpy as np

from . import core
from .fb_diploid import (
    backward_ls_dip_loop,
    forward_ls_dip_loop,
)
from .fb_haploid import (
    backwards_ls_hap,
    forwards_ls_hap,
)
from .pbwt import PBWT
from .vit_diploid import (
    backwards_viterbi_dip,
    forwards_viterbi_dip_low_mem,
    get_phased_path,
    path_ll_dip,
)
from .vit_haploid import (
    backwards_viterbi_hap,
    forwards_viterbi_hap_lower_mem_rescaling,
    path_ll_hap,
)
from .vit_pbwt import NOT_IN_PANEL, viterbi_dip, viterbi_hap


def check_inputs(
    reference_panel,
    query,
    ploidy,
    prob_recombination,
    prob_mutation,
    scale_mutation_rate,
):
    """
    Check that the input data and parameters are valid, and return data to run
    the HMM algorithms.

    The reference panel and query are arrays of size (m, n) and (k, m), respectively,
    where:
        m = number of sites.
        n = number of haplotypes (not individuals) in the reference panel.
        k = number of haploid or diploid individuals in the query.

    In the haploid case, queries are (phased) haplotypes and can have multiallelic sites.

    In the diploid case queries are unphased genotypes (encoded as allele dosages).
    Currently, only biallelic sites are supported.

    TODO: Support running on multiple queries. Currently, only k = 1 is supported.

    The mutation rate can be scaled according to the set of alleles
    that can be mutated to based on the number of distinct alleles at each site.

    :param numpy.ndarray reference_panel: A panel of reference haplotypes.
    :param numpy.ndarray query: A query (a haplotype or a sequence of allelic dosages).
    :param numpy.ndarray ploidy: Ploidy (only 1 or 2 are supported).
    :param numpy.ndarray prob_recombination: Recombination probability.
    :param numpy.ndarray prob_mutation: Mutation probability.
    :param bool scale_mutation_rate: Scale mutation rate or not.
    :return: Num. ref. hap., num. sites, checked ref. panel, checked query, emission prob. matrix.
    :rtype: tuple
    """
    # Check ploidy.
    if not ploidy in [1, 2]:
        err_msg = "Only ploidy levels 1 and 2 are supported."
        raise ValueError(err_msg)

    # Check the reference panel.
    if not len(reference_panel.shape) == 2:
        err_msg = "Reference panel array has incorrect dimensions."
        raise ValueError(err_msg)

    if np.any(reference_panel == core.MISSING):
        err_msg = "Reference panel cannot have any MISSING values."
        raise ValueError(err_msg)

    if ploidy == 2:
        if not np.all(np.isin(reference_panel, [0, 1, core.NONCOPY])):
            err_msg = "Reference panel has not allowed in diploid mode. "
            err_msg += "Only 0/1 biallelic encoding is supported."
            raise ValueError(err_msg)

    num_sites, num_ref_haps = reference_panel.shape

    # Check the queries.
    if query.shape[0] != 1:
        err_msg = "Query array has incorrect dimensions."
        raise ValueError(err_msg)

    if query.shape[1] != num_sites:
        err_msg = "Number of sites in the query and reference panel don't match."
        raise ValueError(err_msg)

    if np.any(query == core.NONCOPY):
        err_msg = "Query cannot have any NONCOPY values."
        raise ValueError(err_msg)

    if ploidy == 2:
        if not np.all(np.isin(query, [0, 1, 2, core.MISSING])):
            err_msg = "Query has states not allowed in diploid mode. "
            err_msg += "Only 0/1/2 allele dosage encoding is supported."
            raise ValueError(err_msg)

    # Check the recombination probability.
    if isinstance(prob_recombination, (int, float)):
        prob_recombination = np.zeros(num_sites, dtype=np.float64) + prob_recombination
        prob_recombination[0] = 0.0
    elif isinstance(prob_recombination, np.ndarray):
        if len(prob_recombination) != num_sites:
            err_msg = "Recombination probability is an array of unexpected length."
            raise ValueError(err_msg)
    else:
        err_msg = (
            "Recombination probability is not a scalar or an array of expected length."
        )
        raise ValueError(err_msg)

    # Set whether to scale mutation rates if not set already.
    if scale_mutation_rate is None:
        scale_mutation_rate = True

    # Check the mutation probability.
    if prob_mutation is None:
        warn_msg = "No mutation probability is passed; setting it as per Li & Stephens (2003) eqn. A2 and A3."
        warnings.warn(warn_msg)
        prob_mutation = core.estimate_mutation_probability(num_ref_haps)
        prob_mutation = np.zeros(num_sites, dtype=np.float64) + prob_mutation
    elif isinstance(prob_mutation, (int, float)):
        if not scale_mutation_rate:
            warn_msg = "A scalar mutation probability is passed, but not rescaling it."
            warnings.warn(warn_msg)
        prob_mutation = np.zeros(num_sites, dtype=np.float64) + prob_mutation
    elif isinstance(prob_mutation, np.ndarray) and len(prob_mutation) == num_sites:
        if scale_mutation_rate:
            warn_msg = "Rescaling an array of mutation probabilities."
            warnings.warn(warn_msg)
    else:
        err_msg = "Mutation probability is not a scalar or an array of expected length."
        raise ValueError(err_msg)

    # Get the number of distinct alleles per site.
    if ploidy == 1:
        num_alleles = core.get_num_alleles(reference_panel, query)
    else:
        # TODO: This is a hack, because the ref. panel and query have different encodings.
        # This needs to be overhauled when or before we deal with multiallelic sites.
        # Also, this only works if we work with only biallelic sites.
        query_unraveled = np.zeros((2, num_sites), dtype=np.int8) - np.inf
        for i in range(num_sites):
            if query[0, i] == 0:
                query_unraveled[:, i] = np.array([0, 0])
            elif query[0, i] == 1:
                query_unraveled[:, i] = np.array([0, 1])
            elif query[0, i] == 2:
                query_unraveled[:, i] = np.array([1, 1])
            else:
                query_unraveled[:, i] = np.array([core.MISSING, core.MISSING])
        num_alleles = core.get_num_alleles(reference_panel, query_unraveled)

    # Calculate the emission probability matrix.
    if ploidy == 1:
        emission_matrix = core.get_emission_matrix_haploid(
            mu=prob_mutation,
            num_sites=num_sites,
            num_alleles=num_alleles,
            scale_mutation_rate=scale_mutation_rate,
        )
    else:
        emission_matrix = core.get_emission_matrix_diploid(
            mu=prob_mutation,
            num_sites=num_sites,
            num_alleles=num_alleles,
            scale_mutation_rate=scale_mutation_rate,
        )

    if ploidy == 1:
        return (
            num_ref_haps,
            num_sites,
            reference_panel,
            query,
            emission_matrix,
        )
    else:
        ref_panel_genotypes = core.convert_haplotypes_to_phased_genotypes(
            reference_panel
        )
        return (
            num_ref_haps,
            num_sites,
            ref_panel_genotypes,  # Only ref. panel is converted
            query,
            emission_matrix,
        )


def forwards(
    reference_panel,
    query,
    ploidy,
    prob_recombination,
    *,
    prob_mutation=None,
    scale_mutation_rate=None,
    normalise=None,
):
    """Run the forwards algorithm on haploid or diploid genotype data."""
    if normalise is None:
        normalise = True

    num_ref_haps, num_sites, ref_panel_checked, query_checked, emission_matrix = (
        check_inputs(
            reference_panel=reference_panel,
            query=query,
            ploidy=ploidy,
            prob_recombination=prob_recombination,
            prob_mutation=prob_mutation,
            scale_mutation_rate=scale_mutation_rate,
        )
    )

    if ploidy == 1:
        (
            forward_array,
            normalisation_factor_from_forward,
            log_lik,
        ) = forwards_ls_hap(
            num_ref_haps,
            num_sites,
            ref_panel_checked,
            query_checked,
            emission_matrix,
            prob_recombination,
            norm=normalise,
            emission_func=core.get_emission_probability_haploid,
        )
    else:
        (
            forward_array,
            normalisation_factor_from_forward,
            log_lik,
        ) = forward_ls_dip_loop(
            num_ref_haps,
            num_sites,
            ref_panel_checked,
            query_checked,
            emission_matrix,
            prob_recombination,
            norm=normalise,
        )

    return forward_array, normalisation_factor_from_forward, log_lik


def backwards(
    reference_panel,
    query,
    ploidy,
    normalisation_factor_from_forward,
    prob_recombination,
    *,
    prob_mutation=None,
    scale_mutation_rate=None,
):
    """Run the backwards algorithm on haploid or diploid genotype data."""
    num_ref_haps, num_sites, ref_panel_checked, query_checked, emission_matrix = (
        check_inputs(
            reference_panel=reference_panel,
            query=query,
            ploidy=ploidy,
            prob_recombination=prob_recombination,
            prob_mutation=prob_mutation,
            scale_mutation_rate=scale_mutation_rate,
        )
    )

    if ploidy == 1:
        backwards_array = backwards_ls_hap(
            num_ref_haps,
            num_sites,
            ref_panel_checked,
            query_checked,
            emission_matrix,
            normalisation_factor_from_forward,
            prob_recombination,
            emission_func=core.get_emission_probability_haploid,
        )
    else:
        backwards_array = backward_ls_dip_loop(
            num_ref_haps,
            num_sites,
            ref_panel_checked,
            query_checked,
            emission_matrix,
            normalisation_factor_from_forward,
            prob_recombination,
        )

    return backwards_array


def viterbi(
    reference_panel,
    query,
    ploidy,
    prob_recombination,
    *,
    prob_mutation=None,
    scale_mutation_rate=None,
):
    """Run the Viterbi algorithm on haploid or diploid genotype data."""
    num_ref_haps, num_sites, ref_panel_checked, query_checked, emission_matrix = (
        check_inputs(
            reference_panel=reference_panel,
            query=query,
            ploidy=ploidy,
            prob_recombination=prob_recombination,
            prob_mutation=prob_mutation,
            scale_mutation_rate=scale_mutation_rate,
        )
    )

    if ploidy == 1:
        V, P, log_lik = forwards_viterbi_hap_lower_mem_rescaling(
            num_ref_haps,
            num_sites,
            ref_panel_checked,
            query_checked,
            emission_matrix,
            prob_recombination,
            emission_func=core.get_emission_probability_haploid,
        )
        best_path = backwards_viterbi_hap(num_sites, V, P)
    else:
        V, P, log_lik = forwards_viterbi_dip_low_mem(
            num_ref_haps,
            num_sites,
            ref_panel_checked,
            query_checked,
            emission_matrix,
            prob_recombination,
        )
        unphased_path = backwards_viterbi_dip(num_sites, V, P)
        best_path = get_phased_path(num_ref_haps, unphased_path)

    return best_path, log_lik


def viterbi_pbwt(
    reference_panel,
    query,
    ploidy,
    prob_recombination,
    *,
    prob_mutation=None,
    scale_mutation_rate=None,
):
    """
    Run the Viterbi algorithm of Lunter (2019) on haploid or diploid genotype data,
    using the positional Burrows-Wheeler transform (PBWT) of the reference panel.

    This is an exact algorithm. It returns the same kind of output as `viterbi`, but its
    running time per query depends only weakly on the number of reference haplotypes.
    To run many queries, build the index once using `PBWT(reference_panel)`, and pass it
    as the reference panel.

    There are restrictions that `viterbi` does not have:
        * The recombination probability must be the same at all sites (except the first,
          where it is ignored), because the algorithm relies on being able to postpone
          a recombination at no cost. The mutation probability can vary by site.
        * A mismatch must not be more likely than a match at any site.
        * The reference panel cannot have NONCOPY values.

    In the diploid case, the probability of recombining to any given haplotype is
    prob_recombination / n in each of the two paths, as in the haploid case.

    Sites that are MISSING in the query are allowed, but many of them in a row can make
    this slow. If so, leave them out of the reference panel and query. This does not change
    the best paths at the other sites.

    There can be many best paths, so the path can differ from that returned by `viterbi`.

    :param numpy.ndarray/PBWT reference_panel: Reference haplotypes, or an index of them.
    :param numpy.ndarray query: A query (a haplotype or a sequence of allelic dosages).
    :param int ploidy: Ploidy (only 1 or 2 are supported).
    :param float/numpy.ndarray prob_recombination: Recombination probability.
    :param float/numpy.ndarray prob_mutation: Mutation probability.
    :param bool scale_mutation_rate: Scale mutation rate or not.
    :return: Best path (or pair of paths, as rows), and its log-likelihood (base 10).
    :rtype: tuple
    """
    index = reference_panel
    if not isinstance(index, PBWT):
        index = PBWT(reference_panel)
    m, n = index.num_sites, index.num_haps

    if prob_mutation is None:
        warn_msg = "No mutation probability is passed; setting it as per Li & Stephens (2003) eqn. A2 and A3."
        warnings.warn(warn_msg)
        prob_mutation = float(core.estimate_mutation_probability(n))

    # The checks and the emission probabilities depend only on which alleles there are at
    # each site, so use a small panel having one haplotype per allele.
    # This avoids making an array of all pairs of haplotypes in the diploid case.
    _, _, _, query, emission_matrix = check_inputs(
        reference_panel=index.get_distinct_alleles(),
        query=query,
        ploidy=ploidy,
        prob_recombination=prob_recombination,
        prob_mutation=prob_mutation,
        scale_mutation_rate=scale_mutation_rate,
    )

    r = np.zeros(m) + prob_recombination
    if np.any(r[1:] != r[1:2]):
        err_msg = (
            "Recombination probability must be the same at all sites when using PBWT."
        )
        raise ValueError(err_msg)
    r = r[1] if m > 1 else 0.0
    if not 0 <= r <= 1:
        raise ValueError("Recombination probability must be between 0 and 1.")

    # Get the probabilities of a match and a mismatch (per unit of dosage) at each site.
    # Note that a dosage difference of two is only possible if the query is homozygous,
    # and its probability relative to a match is then the square of that of one.
    query = query[0]
    if ploidy == 1:
        prob_match = emission_matrix[:, 1]
        prob_mismatch = emission_matrix[:, 0]
    else:
        prob_match = np.where(
            query == 1,
            emission_matrix[:, core.BOTH_HET],
            emission_matrix[:, core.EQUAL_BOTH_HOM],
        )
        prob_mismatch = np.where(
            query == 1,
            emission_matrix[:, core.REF_HOM_OBS_HET],
            emission_matrix[:, core.REF_HET_OBS_HOM],
        )
    if np.any(prob_mismatch > prob_match):
        err_msg = (
            "Mutation probability is too high; mismatches are likelier than matches."
        )
        raise ValueError(err_msg)

    prob_stay = 1 - r + r / n
    with np.errstate(divide="ignore"):
        mu = np.log10(prob_match) - np.log10(prob_mismatch)
        rho = np.log10(prob_stay) - np.log10(r / n)

    if ploidy == 1:
        query_index = np.full(m, NOT_IN_PANEL, dtype=np.int64)
        for a, allele in enumerate(index.alleles):
            query_index[query == allele] = a
        query_index[query == core.MISSING] = core.MISSING
        best_path, score, _ = viterbi_hap(
            index.ranks, index.order, query_index, mu, rho
        )
    else:
        best_path, score, _ = viterbi_dip(
            index.ranks, index.order, query.astype(np.int64), mu, rho
        )

    # The log-likelihood of a path having no recombinations or mismatches.
    log_lik = ploidy * ((m - 1) * np.log10(prob_stay) - np.log10(n))
    log_lik += np.sum(np.log10(prob_match[query != core.MISSING]))

    return best_path, log_lik - score


def path_loglik(
    reference_panel,
    query,
    ploidy,
    path,
    prob_recombination,
    *,
    prob_mutation=None,
    scale_mutation_rate=None,
):
    """Evaluate the log-likelihood of a copying path for a query through a reference panel."""
    num_ref_haps, num_sites, ref_panel_checked, query_checked, emission_matrix = (
        check_inputs(
            reference_panel=reference_panel,
            query=query,
            ploidy=ploidy,
            prob_recombination=prob_recombination,
            prob_mutation=prob_mutation,
            scale_mutation_rate=scale_mutation_rate,
        )
    )

    if ploidy == 1:
        log_lik = path_ll_hap(
            num_ref_haps,
            num_sites,
            ref_panel_checked,
            path,
            query_checked,
            emission_matrix,
            prob_recombination,
            emission_func=core.get_emission_probability_haploid,
        )
    else:
        log_lik = path_ll_dip(
            num_ref_haps,
            num_sites,
            ref_panel_checked,
            path,
            query_checked,
            emission_matrix,
            prob_recombination,
        )

    return log_lik
