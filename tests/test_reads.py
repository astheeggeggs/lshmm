"""Test reading fragments from an alignment file."""

import numpy as np
import pytest

import lshmm

pysam = pytest.importorskip("pysam")

REFERENCE = "ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT"  # Positions 1 to 40.
# Sites: position 5 is A, 10 is C, 20 is T, 30 is C in the reference.
POSITIONS = [5, 10, 20, 30]
ALLELES = [("A", "G"), ("C", "T"), ("T", "A"), ("C", "G")]


def make_read(header, name, start, sequence, cigar, flag=0, mapq=60, quality=30):
    read = pysam.AlignedSegment(header)
    read.query_name = name
    read.reference_id = 0
    read.reference_start = start
    read.query_sequence = sequence
    read.cigarstring = cigar
    read.flag = flag
    read.mapping_quality = mapq
    read.query_qualities = pysam.qualitystring_to_array(
        chr(33 + quality) * len(sequence)
    )
    return read


def mutate(sequence, start, changes):
    """Return the sequence starting at `start` (from 0) with bases set by position (from 1)."""
    bases = list(sequence)
    for position, base in changes.items():
        bases[position - 1 - start] = base
    return "".join(bases)


@pytest.fixture
def bam(tmp_path):
    header = pysam.AlignmentHeader.from_dict(
        {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": 40}]}
    )
    reads = [
        # A pair: the first read has allele 1 at positions 5 and 10, its mate has
        # allele 1 at position 30.
        make_read(
            header,
            "pair",
            0,
            mutate(REFERENCE[0:12], 0, {5: "G", 10: "T"}),
            "12M",
            0x1 | 0x40,
        ),
        make_read(
            header,
            "pair",
            24,
            mutate(REFERENCE[24:36], 24, {30: "G"}),
            "12M",
            0x1 | 0x80,
        ),
        # Reference alleles at positions 5 and 10, with position 10 at low quality.
        make_read(header, "low", 2, REFERENCE[2:14], "12M", quality=5),
        # A deletion of positions 9 to 11, so position 10 is not read. Allele 1 at 20.
        make_read(
            header,
            "deletion",
            4,
            mutate(REFERENCE[4:8] + REFERENCE[11:22], 7, {20: "A"}).replace("?", ""),
            "4M3D11M",
        ),
        # Neither allele at position 20, and allele 0 at position 30.
        make_read(header, "third", 15, mutate(REFERENCE[15:32], 15, {20: "C"}), "17M"),
        make_read(header, "duplicate", 0, REFERENCE[0:12], "12M", 0x400),
        make_read(header, "poorly_mapped", 0, REFERENCE[0:12], "12M", mapq=3),
    ]
    reads.sort(key=lambda read: read.reference_start)
    path = str(tmp_path / "reads.bam")
    with pysam.AlignmentFile(path, "wb", header=header) as out:
        for read in reads:
            out.write(read)
    pysam.index(path)
    return path


def test_fragments_from_alignments(bam):
    fragments, names = lshmm.fragments_from_alignments(
        bam, "chr1", POSITIONS, ALLELES, return_names=True
    )
    by_name = dict(zip(names, fragments))
    assert set(names) == {"pair", "deletion", "third"}
    e = 10**-3
    sites, lik = by_name["pair"]
    assert sites.tolist() == [0, 1, 3]
    assert np.allclose(lik, [[e / 3, 1 - e]] * 3)
    sites, lik = by_name["deletion"]
    assert sites.tolist() == [0, 2]
    assert np.allclose(lik, [[1 - e, e / 3], [e / 3, 1 - e]])
    sites, lik = by_name["third"]
    assert sites.tolist() == [3]
    assert np.allclose(lik, [[1 - e, e / 3]])
    # In order of their first site.
    assert names == ["deletion", "pair", "third"]

    # Low quality bases are used if asked for.
    fragments, names = lshmm.fragments_from_alignments(
        bam, "chr1", POSITIONS, ALLELES, min_base_quality=0, return_names=True
    )
    sites, lik = dict(zip(names, fragments))["low"]
    assert sites.tolist() == [0, 1]
    assert np.allclose(lik, [[1 - 10**-0.5, 10**-0.5 / 3]] * 2)
    fragments, names = lshmm.fragments_from_alignments(
        bam, "chr1", POSITIONS, ALLELES, min_mapping_quality=0, return_names=True
    )
    assert "poorly_mapped" in names and "duplicate" not in names


def test_fragments_go_into_phase_impute_reads(bam):
    fragments = lshmm.fragments_from_alignments(bam, "chr1", POSITIONS, ALLELES)
    H = np.array(
        [[0, 1, 0, 1], [0, 1, 1, 0], [0, 0, 1, 1], [0, 1, 0, 1]], dtype=np.int8
    )
    result = lshmm.phase_impute_reads(H, fragments, 0.1, 0.01, pairs=[(0, 3)])
    assert result.genotype_probabilities.shape == (4, 3)
    assert np.allclose(np.sum(result.genotype_probabilities, axis=1), 1)
    assert result.num_linking >= 1
    # The pair has allele 1 at the first and last sites, so they are in the same phase.
    assert result.trans_probability(0, 3) < 0.1


def test_open_file_and_bad_inputs(bam):
    with pysam.AlignmentFile(bam) as file:
        fragments = lshmm.fragments_from_alignments(file, "chr1", POSITIONS, ALLELES)
        assert len(fragments) == 3
        assert not file.closed
    assert lshmm.fragments_from_alignments(bam, "chr1", [], []) == []
    with pytest.raises(ValueError, match="increasing"):
        lshmm.fragments_from_alignments(bam, "chr1", [10, 5], ALLELES[:2])
    with pytest.raises(ValueError, match="two different bases"):
        lshmm.fragments_from_alignments(bam, "chr1", [5], [("A", "AT")])
    with pytest.raises(ValueError, match="pair of alleles"):
        lshmm.fragments_from_alignments(bam, "chr1", [5, 10], ALLELES[:1])


def test_overlapping_reads_of_a_pair_count_once(tmp_path):
    header = pysam.AlignmentHeader.from_dict(
        {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": 40}]}
    )
    # Both reads cover positions 5 and 10. They agree at 5 and differ at 10.
    reads = [
        make_read(
            header,
            "pair",
            0,
            mutate(REFERENCE[0:12], 0, {5: "G", 10: "T"}),
            "12M",
            0x1 | 0x40,
            quality=20,
        ),
        make_read(
            header,
            "pair",
            2,
            mutate(REFERENCE[2:22], 2, {5: "G", 20: "A"}),
            "20M",
            0x1 | 0x80,
            quality=30,
        ),
    ]
    path = str(tmp_path / "overlap.bam")
    with pysam.AlignmentFile(path, "wb", header=header) as out:
        for read in reads:
            out.write(read)
    pysam.index(path)
    ((sites, lik),) = lshmm.fragments_from_alignments(path, "chr1", POSITIONS, ALLELES)
    e = 10**-3
    assert sites.tolist() == [0, 2]
    assert np.allclose(lik, [[e / 3, 1 - e]] * 2)
