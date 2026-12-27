"""
Test the count of distinct alleles at each site against a count made site by site.
"""

import numpy as np
import pytest

import lshmm.core as core


def get_num_alleles_by_site(ref_panel, query):
    """Count the distinct alleles at each site using a loop over the sites."""
    num_sites = ref_panel.shape[0]
    num_alleles = np.zeros(num_sites, dtype=np.int8)
    for i in range(num_sites):
        uniq_alleles = np.unique(np.append(ref_panel[i, :], query[:, i]))
        is_excluded = np.isin(uniq_alleles, [core.MISSING, core.NONCOPY])
        num_alleles[i] = np.sum(~is_excluded)
    return num_alleles


def get_random_table(rng, shape, dtype, max_allele):
    """Return a table of alleles with special values, if the data type has them."""
    table = rng.integers(0, max_allele, size=shape, endpoint=True).astype(dtype)
    if table.dtype.kind == "u":
        # The values which MISSING and NONCOPY would wrap around to are alleles.
        special_values = np.iinfo(dtype).max - np.arange(2, dtype=dtype)
    elif table.dtype.kind == "f":
        special_values = np.array([core.MISSING, core.NONCOPY, np.nan], dtype=dtype)
    else:
        special_values = np.array([core.MISSING, core.NONCOPY], dtype=dtype)
    is_special = rng.random(shape) < 0.3
    table[is_special] = rng.choice(special_values, size=np.sum(is_special))
    return table


@pytest.mark.parametrize(
    "ref_dtype, query_dtype",
    [
        (np.int8, np.int8),
        (np.int32, np.int32),
        (np.int64, np.int64),
        (np.uint8, np.uint8),
        (np.uint16, np.uint16),
        (np.uint32, np.uint32),
        (np.float32, np.float32),
        (np.float64, np.float64),
        # The data types differ in the diploid case.
        (np.int8, np.float64),
        (np.uint8, np.int8),
    ],
)
@pytest.mark.parametrize("max_allele", [1, 3, 100])
@pytest.mark.parametrize("other_axes", [(1,), (10,), (150,), (4, 4), (2, 3, 4)])
def test_random_tables(ref_dtype, query_dtype, max_allele, other_axes):
    rng = np.random.default_rng(42)
    num_sites = 20
    for num_queries in [1, 2]:
        ref_panel = get_random_table(
            rng, (num_sites,) + other_axes, ref_dtype, max_allele
        )
        query = get_random_table(rng, (num_queries, num_sites), query_dtype, max_allele)
        expected = get_num_alleles_by_site(ref_panel, query)
        actual = core.get_num_alleles(ref_panel, query)
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("dtype", [np.int16, np.uint8, np.float64])
def test_max_num_alleles(dtype):
    ref_panel = np.array([np.zeros(127), np.arange(127)], dtype=dtype)
    # The query has an allele which is not in the reference panel.
    query = np.array([[0, 127]], dtype=dtype)
    actual = core.get_num_alleles(ref_panel[:, 1:], query)
    np.testing.assert_array_equal(actual, [1, 127])

    # Whether a count which does not fit raises an error depends on the NumPy version.
    def get_outcome(func):
        try:
            return func(ref_panel, query).tolist()
        except OverflowError:
            return OverflowError

    assert get_outcome(core.get_num_alleles) == get_outcome(get_num_alleles_by_site)


def test_no_sites():
    with pytest.raises(ValueError):
        core.get_num_alleles(np.zeros((0, 3), np.int8), np.zeros((1, 0), np.int8))


def test_unequal_num_sites():
    with pytest.raises(ValueError, match="do not match"):
        core.get_num_alleles(np.zeros((2, 3), np.int8), np.zeros((1, 3), np.int8))


def test_ref_panel_with_one_axis():
    with pytest.raises(IndexError):
        core.get_num_alleles(np.zeros(2, np.int8), np.zeros((1, 2), np.int8))
