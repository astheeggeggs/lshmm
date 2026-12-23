"""
Compare the diploid PBWT Viterbi algorithm with the one in Threads
(https://github.com/PalamaraLab/threads), which is a separate implementation of Lunter (2019).

These tests are skipped unless Threads has been built by running tests/threads/build.sh.

Threads does not always find a best pair of paths. When it limits which states to extend,
it compares the score of a group of haplotypes extended by one allele with that of
the same group extended by any allele, whereas Theorem 2 needs it to be the same allele.
So, the paths from Threads must never be better than ours, but can be worse.
"""

import pathlib
import subprocess

import numpy as np
import pytest

import lshmm as ls
import lshmm.vit_pbwt as vp

THREADS = pathlib.Path(__file__).parent.parent / "build" / "threads" / "diploid_ls"

pytestmark = pytest.mark.skipif(
    not THREADS.exists(), reason="Threads is not built; see tests/threads/build.sh"
)


def run_threads(problems, mu, rho):
    """Return the pair of paths found by Threads for each reference panel and query."""
    lines = []
    for H, query in problems:
        m, n = H.shape
        values = np.concatenate([H.T.ravel(), query])
        lines.append(f"{n} {m} {mu} {rho} " + " ".join(map(str, values)))
    result = subprocess.run(
        [THREADS], input="\n".join(lines), capture_output=True, text=True, check=True
    )
    all_paths = []
    for line in result.stdout.splitlines():
        values = line.split()
        # Check that Threads used the penalties that were asked for.
        np.testing.assert_allclose([float(x) for x in values[:2]], [mu, rho])
        all_paths.append(np.array(values[2:], dtype=np.int64).reshape(2, -1))
    assert len(all_paths) == len(problems)
    return all_paths


def run_lshmm(H, query, mu, rho):
    index = ls.PBWT(H)
    m = len(query)
    paths, score, _ = vp.viterbi_dip(
        index.ranks, index.order, query, np.full(m, float(mu)), np.full(m, float(rho))
    )
    return paths, score


def get_score(H, query, paths, mu, rho):
    sites = np.arange(len(query))
    dosage = H[sites, paths[0]] + H[sites, paths[1]]
    num_recombs = np.sum(paths[:, 1:] != paths[:, :-1])
    return mu * np.sum(np.abs(dosage - query)) + rho * num_recombs


@pytest.mark.parametrize(
    "mu, rho", [(1, 1), (1, 2), (1, 4), (2, 1), (5, 1), (3, 4), (2.3, 1.7), (8, 3)]
)
def test_random_mosaics(mu, rho):
    rng = np.random.default_rng(42)
    problems = []
    for _ in range(500):
        m, n = rng.integers(4, 30), rng.integers(2, 12)
        H = rng.integers(0, 2, size=(m, n))
        query = np.zeros(m, dtype=np.int64)
        for _ in range(2):
            hap = H[np.arange(m), np.sort(rng.integers(0, n, size=m))]
            query += hap ^ (rng.random(m) < 0.1)
        problems.append((H, query))

    num_equal = 0
    for (H, query), threads_paths in zip(problems, run_threads(problems, mu, rho)):
        paths, score = run_lshmm(H, query, mu, rho)
        threads_score = get_score(H, query, threads_paths, mu, rho)
        assert np.isclose(score, get_score(H, query, paths, mu, rho))
        assert score < threads_score or np.isclose(score, threads_score)
        num_equal += np.isclose(score, threads_score)
    assert num_equal > 0.9 * len(problems)


def test_threads_not_optimal():
    # Copying the second haplotype in both paths has two mismatches at the first site, and
    # no recombinations. Threads drops this at the first site.
    H = np.array([[1, 0], [1, 1], [0, 1], [1, 0], [1, 0]])
    query = np.array([2, 2, 2, 0, 0])
    mu, rho = 3, 4
    paths, score = run_lshmm(H, query, mu, rho)
    np.testing.assert_array_equal(paths, np.ones((2, 5)))
    assert score == 6
    (threads_paths,) = run_threads([(H, query)], mu, rho)
    assert get_score(H, query, threads_paths, mu, rho) == 7
