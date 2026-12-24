"""Test the alignment of reads to alleles."""

import functools

import numpy as np
import pytest

from lshmm.realign import _align, _encode, _gap_probability, find_span


def sum_over_alignments(read, error, sequence, gap, extend):
    """The likelihood by recursion over all alignments, from the start to the end of both."""

    @functools.lru_cache(maxsize=None)
    def go(i, j, state):
        # i bases of the read and j of the sequence are done. The last one was in state.
        total = 0.0
        opening = gap[j - 1] if j > 0 else 0.0
        if i == len(read) and j == len(sequence):
            return 1.0 if state == "M" else 0.0
        if i < len(read) and j < len(sequence):
            emission = 1 - error[i] if read[i] == sequence[j] else error[i] / 3
            move = 1 - 2 * opening if state == "M" else 1 - extend
            total += move * emission * go(i + 1, j + 1, "M")
        if i < len(read) and state in "MI":
            move = opening if state == "M" else extend
            total += move * 0.25 * go(i + 1, j, "I")
        if j < len(sequence) and state in "MD":
            move = opening if state == "M" else extend
            total += move * go(i, j + 1, "D")
        return total

    return go(0, 0, "M")


@pytest.mark.parametrize("seed", range(8))
def test_align_against_sum(seed):
    rng = np.random.default_rng(seed)
    read = "".join(rng.choice(list("AC"), rng.integers(1, 8)))
    sequence = "".join(rng.choice(list("AC"), rng.integers(1, 8)))
    error = rng.uniform(0.01, 0.5, len(read))
    gap = rng.uniform(0.01, 0.3, len(sequence))
    expected = sum_over_alignments(read, error, sequence, gap, 0.2)
    result = _align(_encode(read), error, _encode(sequence), gap, 0.2)
    np.testing.assert_allclose(result, expected, rtol=1e-12)


@pytest.mark.parametrize(
    ["position", "ref", "alt", "expected"],
    [
        # In GTC AAAA GT, any of the A can be the one that is deleted.
        (2, "CA", "C", (2, 7)),
        (2, "C", "CA", (2, 7)),
        # The same variants, not placed as far to the left as they can be.
        (4, "AA", "A", (3, 7)),
        (5, "A", "AA", (3, 7)),
        # Not in a repeat.
        (6, "AG", "A", (6, 8)),
        (6, "A", "AC", (6, 7)),
        # Neither an insertion nor a deletion.
        (2, "CA", "TG", (2, 4)),
        (7, "GT", "C", (7, 9)),
    ],
)
def test_find_span(position, ref, alt, expected):
    assert find_span(position, ref, alt, "GTCAAAAGT") == expected


def test_find_span_of_longer_unit():
    # Two of the three copies of CAG, and a part of the next.
    assert find_span(1, "TCAG", "T", "GTCAGCAGCAGCATT") == (1, 13)


def test_gaps_are_more_likely_in_repeats():
    gap = _gap_probability(_encode("GTCAAAAAGTACACACT"), 4, 1e-4, 1.0, 4)
    np.testing.assert_allclose(gap[:2], 1e-4)
    # Up to four copies count, from the base before the repeat to its last one.
    np.testing.assert_allclose(gap[2:8], 1e-1)
    assert np.all(gap[9:16] == gap[10]) and np.isclose(gap[10], 1e-2)
