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
    with pytest.raises(ValueError, match="two different sequences"):
        lshmm.fragments_from_alignments(bam, "chr1", [5], [("A", "<DEL>")])
    with pytest.raises(ValueError, match="need the reference"):
        lshmm.fragments_from_alignments(bam, "chr1", [5], [("A", "AT")])
    with pytest.raises(ValueError, match="same alleles twice"):
        lshmm.fragments_from_alignments(bam, "chr1", [5, 5], [("A", "T")] * 2)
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


def test_multiallelic_single_bases(bam):
    # Position 10 has the alternative alleles T and A, and position 20 has A and C.
    fragments, names = lshmm.fragments_from_alignments(
        bam,
        "chr1",
        [10, 10, 20, 20],
        [("C", "A"), ("C", "T"), ("T", "A"), ("T", "C")],
        return_names=True,
    )
    by_name = dict(zip(names, fragments))
    e = 10**-3
    zero, one = [1 - e, e / 3], [e / 3, 1 - e]
    sites, lik = by_name["pair"]  # Has T at position 10.
    assert sites.tolist() == [0, 1]
    assert np.allclose(lik, [zero, one])
    sites, lik = by_name["deletion"]  # Has A at position 20.
    assert sites.tolist() == [2, 3]
    assert np.allclose(lik, [one, zero])
    sites, lik = by_name["third"]  # Has C at position 20.
    assert sites.tolist() == [2, 3]
    assert np.allclose(lik, [zero, one])


# Position 21 is C, 22 to 27 are A, and 50 is C.
INDEL_REFERENCE = (
    "GATTCGCATGTCCGTAGTGCC" + "AAAAAA" + "GTCTGACGGTCATGCTTGACTG" + "CATCGGTTACGCTAG"
)


def write_indel_files(tmp_path, reads):
    """
    Write a FASTA file and a BAM file. Each read is its name, start from 0, sequence and
    CIGAR string, and optionally other arguments of make_read.
    """
    fasta = str(tmp_path / "reference.fa")
    with open(fasta, "w") as file:
        file.write(f">chr1\n{INDEL_REFERENCE}\n")
    pysam.faidx(fasta)
    length = len(INDEL_REFERENCE)
    header = pysam.AlignmentHeader.from_dict(
        {
            "HD": {"VN": "1.6", "SO": "coordinate"},
            "SQ": [{"SN": "chr1", "LN": length}],
        }
    )
    path = str(tmp_path / "indels.bam")
    with pysam.AlignmentFile(path, "wb", header=header) as out:
        for name, start, sequence, cigar, *other in sorted(reads, key=lambda x: x[1]):
            out.write(make_read(header, name, start, sequence, cigar, *other))
    pysam.index(path)
    return path, fasta


def best_alleles(path, fasta, positions, alleles, **kwargs):
    """Return the site and the most likely allele at each site of each fragment, by name."""
    fragments, names = lshmm.fragments_from_alignments(
        path, "chr1", positions, alleles, reference=fasta, return_names=True, **kwargs
    )
    return {
        name: dict(zip(sites.tolist(), np.argmax(lik, axis=1).tolist()))
        for name, (sites, lik) in zip(names, fragments)
    }


R = INDEL_REFERENCE


def test_indels(tmp_path):
    deleted = R[5:21] + R[22:55]  # One A fewer.
    reads = [
        ("reference", 5, R[5:55], "50M"),
        ("deletion", 5, deleted, "16M1D33M"),
        # The same molecule, with the gap at the other end of the repeat.
        ("deletion_right", 5, deleted, "21M1D28M"),
        # Aligned with mismatches in place of a gap.
        ("no_gap", 5, deleted, "49M"),
        ("insertion", 5, R[5:21] + "A" + R[21:55], "16M1I34M"),
        ("mutated", 5, mutate(R[5:55], 5, {50: "T"}), "50M"),
        # These don't reach far enough on one side of the repeat.
        ("starts_within", 23, R[23:55], "32M"),
        ("ends_within", 5, R[5:29], "24M"),
    ]
    path, fasta = write_indel_files(tmp_path, reads)
    positions = [21, 21, 50]
    alleles = [("CA", "C"), ("C", "CA"), ("C", "T")]
    result = best_alleles(path, fasta, positions, alleles)
    assert result["reference"] == {0: 0, 1: 0, 2: 0}
    assert result["deletion"] == {0: 1, 1: 0, 2: 0}
    assert result["deletion_right"] == {0: 1, 1: 0, 2: 0}
    assert result["no_gap"][0] == 1 and result["no_gap"][1] == 0
    assert result["insertion"] == {0: 0, 1: 1, 2: 0}
    assert result["starts_within"] == {2: 0}
    assert "ends_within" not in result
    # An open file, which is not closed.
    with pysam.FastaFile(fasta) as file:
        assert best_alleles(path, file, positions, alleles) == result
        assert not file.closed


def test_indel_likelihoods(tmp_path):
    reads = [("reference", 5, R[5:55], "50M")]
    path, fasta = write_indel_files(tmp_path, reads)
    # Not in a repeat, and then in a repeat, where gaps are more often errors.
    ((sites, lik),) = lshmm.fragments_from_alignments(
        path, "chr1", [21, 40], [("CA", "C"), ("TG", "T")], reference=fasta
    )
    assert sites.tolist() == [0, 1]
    assert np.all(lik >= 1e-3) and np.allclose(lik[:, 0], 1)
    assert lik[0, 1] > lik[1, 1]
    with pytest.raises(ValueError, match="not the reference"):
        lshmm.fragments_from_alignments(
            path, "chr1", [21], [("GA", "G")], reference=fasta
        )


def test_indel_read_by_both_of_a_pair(tmp_path):
    deleted = R[5:21] + R[22:55]
    first, second = 0x1 | 0x40, 0x1 | 0x80
    reads = [
        ("same", 5, deleted, "16M1D33M", first),
        ("same", 5, deleted, "16M1D33M", second),
        ("differ", 5, deleted, "16M1D33M", first),
        ("differ", 5, R[5:55], "50M", second),
        ("once", 5, deleted, "16M1D33M"),
    ]
    path, fasta = write_indel_files(tmp_path, reads)
    fragments, names = lshmm.fragments_from_alignments(
        path, "chr1", [21], [("CA", "C")], reference=fasta, return_names=True
    )
    assert sorted(names) == ["once", "same"]
    assert np.allclose(fragments[0][1], fragments[1][1])


def test_base_alignment_quality_is_undone(tmp_path):
    header = pysam.AlignmentHeader.from_dict(
        {"SQ": [{"SN": "chr1", "LN": len(INDEL_REFERENCE)}]}
    )
    plain = make_read(header, "plain", 5, R[5:55], "50M", quality=30)
    adjusted = make_read(header, "adjusted", 5, R[5:55], "50M", quality=2)
    adjusted.set_tag("ZQ", chr(64 + 28) * 50)
    _, fasta = write_indel_files(tmp_path, [])
    path = str(tmp_path / "adjusted.bam")
    with pysam.AlignmentFile(path, "wb", header=header) as out:
        out.write(plain)
        out.write(adjusted)
    pysam.index(path)
    (_, a), (_, b) = lshmm.fragments_from_alignments(
        path, "chr1", [21], [("CA", "C")], reference=fasta
    )
    np.testing.assert_allclose(a, b)


def test_two_alternative_alleles_are_in_trans(tmp_path):
    # An individual with a deletion on one haplotype and an insertion on the other.
    reads = [("a", 5, R[5:21] + R[22:55], "16M1D33M")]
    reads.append(("b", 5, R[5:21] + "A" + R[21:55], "16M1I34M"))
    path, fasta = write_indel_files(tmp_path, reads)
    result = lshmm.het_fragments_from_alignments(
        path,
        "chr1",
        [21, 21, 21, 50],
        [("CA", "C"), ("C", "CA"), ("C", "CAA"), ("C", "T")],
        np.array([1, 1, 0, 1]),
        reference=fasta,
    )
    np.testing.assert_array_equal(result.start, [0, 3, 6])
    np.testing.assert_array_equal(result.site, [0, 1, 3, 0, 1, 3])
    x = result.log_ratio.reshape(2, 3)
    np.testing.assert_array_equal(np.sign(x), [[1, -1, -1], [-1, 1, -1]])
    # The two sites share one observation, so together they say no more than one site would.
    alone = lshmm.het_fragments_from_alignments(
        path,
        "chr1",
        [21, 50],
        [("CA", "C"), ("C", "T")],
        np.array([1, 1]),
        reference=fasta,
    )
    assert 0 < x[0, 0] <= alone.log_ratio[0]
