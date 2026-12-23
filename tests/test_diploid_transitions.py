"""
Test the diploid algorithms against a direct calculation on pairs of haplotypes.

The transition matrix between pairs is the Kronecker product of two haploid
transition matrices, so this does not rely on how the library scales
the recombination probability.
"""

import numpy as np
import pytest

import lshmm
import lshmm.core as core


def get_panel(with_noncopy):
    H = np.array(
        [
            [0, 0, 1, 1],
            [0, 1, 0, 1],
            [1, 0, 0, 1],
            [0, 1, 1, 0],
            [1, 1, 0, 0],
            [0, 0, 1, 1],
        ],
        dtype=np.int8,
    )
    if with_noncopy:
        H[:2, 3] = core.NONCOPY
        H[4:, 0] = core.NONCOPY
    return H


def get_pair_hmm(H, query, r, mu):
    """Return the initial, transition, and emission probabilities over pairs."""
    m, n = H.shape
    copiable = H != core.NONCOPY
    transitions = [None]
    for j in range(1, m):
        T = (1 - r[j]) * np.eye(n) + r[j] / np.sum(copiable[j])
        transitions.append(np.kron(T, T))
    emissions = np.zeros((m, n**2))
    for j in range(m):
        # Probability of each query allele given the copied haplotype.
        e = np.array([np.where(H[j] == a, 1 - mu[j], mu[j]) for a in (0, 1)])
        if query[j] == core.MISSING:
            pairs = np.ones((n, n))
        elif query[j] == 1:
            pairs = np.outer(e[0], e[1]) + np.outer(e[1], e[0])
        else:
            a = query[j] // 2
            pairs = np.outer(e[a], e[a])
        emissions[j] = (pairs * np.outer(copiable[j], copiable[j])).ravel()
    return np.full(n**2, 1 / n**2), transitions, emissions


@pytest.mark.parametrize("with_noncopy", [False, True])
@pytest.mark.parametrize(
    "query", [[1, 1, 1, 1, 1, 1], [0, 2, 1, -1, 1, 0], [2, 0, 0, 2, 1, 1]]
)
@pytest.mark.parametrize("recombination", [0.001, 0.1, 0.7])
class TestDiploidAgainstPairs:
    def get_example(self, with_noncopy, query, recombination):
        H = get_panel(with_noncopy)
        m = H.shape[0]
        query = np.array(query, dtype=np.int8)
        r = recombination * np.linspace(0.5, 1, m)
        r[0] = 0
        mu = np.linspace(0.01, 0.1, m)
        kwargs = {"prob_mutation": mu, "scale_mutation_rate": True}
        return H, query, r, kwargs, get_pair_hmm(H, query, r, mu)

    def test_forwards_backwards(self, with_noncopy, query, recombination):
        H, query, r, kwargs, hmm = self.get_example(with_noncopy, query, recombination)
        initial, transitions, emissions = hmm
        m, n = H.shape
        F = np.zeros((m, n**2))
        F[0] = initial * emissions[0]
        for j in range(1, m):
            F[j] = (F[j - 1] @ transitions[j]) * emissions[j]
        B = np.ones((m, n**2))
        for j in range(m - 2, -1, -1):
            B[j] = transitions[j + 1] @ (emissions[j + 1] * B[j + 1])
        likelihood = np.sum(F[-1])

        F_dip, c, ll = lshmm.forwards(H, query[np.newaxis], 2, r, **kwargs)
        B_dip = lshmm.backwards(H, query[np.newaxis], 2, c, r, **kwargs)
        np.testing.assert_allclose(ll, np.log10(likelihood))
        np.testing.assert_allclose(
            F_dip.reshape(m, -1), F / np.sum(F, axis=1, keepdims=True), atol=1e-14
        )
        np.testing.assert_allclose(
            (F_dip * B_dip).reshape(m, -1), F * B / likelihood, atol=1e-14
        )

    def test_viterbi(self, with_noncopy, query, recombination):
        H, query, r, kwargs, hmm = self.get_example(with_noncopy, query, recombination)
        initial, transitions, emissions = hmm
        V = initial * emissions[0]
        for j in range(1, len(query)):
            V = np.max(V[:, np.newaxis] * transitions[j], axis=0) * emissions[j]
        expected = np.log10(np.max(V))

        path, ll = lshmm.viterbi(H, query[np.newaxis], 2, r, **kwargs)
        np.testing.assert_allclose(ll, expected)
        path_ll = lshmm.path_loglik(H, query[np.newaxis], 2, path, r, **kwargs)
        np.testing.assert_allclose(path_ll, expected)
