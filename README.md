# lshmm
**lshmm** is a Python library for prototyping, experimenting, and testing implementations of algorithms using the Li & Stephens (2003) Hidden Markov Model.

## Usage

### Inputs
#### Data
* Sample and/or ancestral haplotypes comprising a reference panel.
* Query haplotypes.

In the haploid mode, the alleles in haplotypes can be represented by any integer value (besides `-1` and `-2`, which are special values). In the diploid mode, the genotypes (encoded as allele dosages) can be `0` (homozygous for the reference allele), `1` (heterozygous for the alternative allele), or `2` (homozygous for the alternative allele). Currently, multiallelic sites are supported in the haploid mode, but not the diploid mode.

Note that there are two special values `NONCOPY` and `MISSING`. `NONCOPY` (or `-2`) represent non-copiable states, and can only be found in partial ancestral haplotypes in the reference panel. `MISSING` (or `-1`) representing missing data, and can be found only in query haplotypes.

#### Parameters
* Recombination probabilities.
* Mutation probabilities.

### Models and algorithms
* Haploid LS HMM
  * Forward-backward algorithm
  * Viterbi algorithm
  * Viterbi algorithm using the PBWT
* Diploid LS HMM
  * Forward-backward algorithm
  * Viterbi algorithm
  * Joint phasing and imputation of unphased genotypes (`phase_impute`, and `phase_impute_ts` on a tree sequence)
  * Joint phasing and imputation from sequencing reads (`phase_impute_reads`)
  * Viterbi algorithm using the PBWT
* Phasing of the rare variants of a cohort (`phase_carriers`)

### Viterbi algorithm using the PBWT
`viterbi_pbwt` is an exact algorithm based on [Lunter (2019)](https://doi.org/10.1093/bioinformatics/bty735), whose running time per query depends only weakly on the size of the reference panel. An index of the panel can be built once and used for many queries.

```python
index = lshmm.PBWT(reference_panel)
path, log_lik = lshmm.viterbi_pbwt(index, query, ploidy=2, prob_recombination=1e-3, prob_mutation=1e-4)
```

Unlike the published algorithm, the recombination probability can vary by site, such as when using a recombination map. The mutation probability can also vary by site. `NONCOPY` is not supported.

### Features
* Scaling of mutation rate by the number of distinct alleles per site.
* Non-copiable state in the reference panel (`NONCOPY`).
* Missing state in the query (`MISSING`).
* Multiallelic sites (haploid only).

### Joint phasing and imputation
`phase_impute` takes a reference panel and the unphased genotypes of an individual, with `MISSING` at the sites to impute. It returns genotype probabilities, and phases both the typed and the imputed heterozygotes.

```python
result = lshmm.phase_impute(reference_panel, query, prob_recombination, prob_mutation)
result.haplotypes  # Phased genotypes at every site.
result.haplotype_probabilities  # Probability of allele 1 on each haplotype.
```

The panel's own phase is often wrong for the rarest variants, such as singletons. `unphased` marks sites at which it is not used, only which individuals carry the allele. Haplotypes `2i` and `2i + 1` of the panel must then be from the same individual.

It is approximate, with an error controlled by `max_rank`. Use `max_rank=None` for the exact answer. The approach follows the diploid algorithm in [tsls](https://github.com/tskit-dev/tsls).

`phase_impute_ts` takes a [tskit](https://tskit.dev) tree sequence instead of a panel, and copies from the ancestors in its trees as well as the samples. Nodes with almost the same values share them, as in the tree-based haploid algorithm in tskit, so its running time grows slowly with the number of samples.

```python
result = lshmm.phase_impute_ts(ts, query, prob_recombination, prob_mutation)
```

Both phase rare variants relative to a scaffold of other heterozygotes, so that an uncertain phase at one site doesn't affect the rest. By default, only variants that are absent from the reference are left out of the scaffold. Use `scaffold` to choose the sites, for example the common ones. `same_phase` gives the probability of each phase, and is a half where the reference has no information.

### Phasing and imputation from sequencing reads
`phase_impute_reads` takes reads instead of genotypes, under the same diploid model. Each fragment (a read, or the reads of a pair) is given by the sites it covers and the likelihood of what was read under each allele. A fragment comes from one of the two haplotypes, so one that covers two heterozygous sites holds their phase. This phases variants that the reference lacks, which copying alone cannot do.

```python
e = 0.005  # Probability of a wrong base.
fragments = [
    ([10, 11], [[e, 1 - e], [1 - e, e]]),  # Allele 1 at site 10, and allele 0 at site 11.
    ([11, 14, 15], [[e, 1 - e], [e, 1 - e], [1 - e, e]]),
]
result = lshmm.phase_impute_reads(
    reference_panel, fragments, prob_recombination, prob_mutation, pairs=[(10, 14)]
)
result.genotype_probabilities
result.trans_probability(10, 14)  # Allele 1 is on different haplotypes at the two sites.
```

`fragments_from_alignments` reads the fragments from a sorted and indexed BAM or CRAM file, given the positions and alleles of the sites. It needs [pysam](https://pysam.readthedocs.io). Where the two reads of a pair overlap, a base is counted once. Base qualities are used as given, and near indels they overstate the evidence, which gives false heterozygotes: adjust them first with `samtools calmd -Ar`.

```python
fragments = lshmm.fragments_from_alignments("sample.bam", "chr20", positions, alleles)
```

Indels are written as in VCF, and need the reference sequence as an indexed FASTA file. Each read is realigned to every allele, and used if it extends at least 5 bases beyond the indel, and any repeat it is in, on both sides. A site with more than two alleles is given as several with the same position, one for each alternative allele, as `bcftools norm -m -` writes them.

```python
positions = [1000, 1000, 1200]
alleles = [("CA", "C"), ("C", "CA"), ("G", "T")]
fragments = lshmm.fragments_from_alignments(
    "sample.bam", "chr20", positions, alleles, reference="reference.fa"
)
```

For exomes, pass phased array genotypes of the same individual as `scaffold`, of size (2, m) with `MISSING` at the other sites. `haplotype_probabilities` then gives the phase of every site relative to the scaffold. The phase of the scaffold is taken as certain unless `scaffold_switch_error` gives the probability that it is wrong between one heterozygous site and the next. Set it if the scaffold was phased statistically, or the phase probabilities will be too confident. With it set, ask for the phase of a variant relative to the nearest heterozygous scaffold site with `pairs`, as only the first such site fixes which haplotype is which.

It is approximate. Fragments keep track of their haplotype only where they cover two or more sites that may be heterozygous, and unlikely assignments of fragments to haplotypes are dropped. See the docstring for the arguments which control this, and for the settings that give the exact answer. The mutation probability is used as given at every site. Only biallelic sites are supported, and `NONCOPY` is not.

### Phasing the rare variants of a cohort
`phase_carriers` phases the rare variants of a cohort onto a scaffold of its common variants, which have been phased already by any other program. All the carriers of a variant are phased together: those who share it tend to copy from each other around it, on the haplotypes that have it. As in [SHAPEIT5](https://doi.org/10.1038/s41588-023-01415-w), each haplotype can always copy from the other carriers.

```python
# genotypes is of size (m, n). scaffold is of size (m, 2n), and MISSING at the sites to phase.
result = lshmm.phase_carriers(genotypes, scaffold, genetic_position)
result.haplotypes  # Phased genotypes at every site.
result.probability  # For each heterozygote phased, in the order of result.site and result.individual.
result.trans_probability(individual, site_1, site_2)  # Rare alleles on different haplotypes.
```

The model also has the age of the common ancestor of each pair of haplotypes. It uses this to phase variants with a single carrier, whose mutation is more likely to be on the longer branch. Most of these calls remain uncertain, and their probabilities say so.

Sequencing reads can be added. Those that cover two or more heterozygotes of an individual say which alleles are on the same haplotype, which phases about half of the variants with a single carrier in 30x genomes.

```python
fragments = [
    lshmm.het_fragments_from_alignments(path, contig, positions, alleles, genotypes[:, i])
    for i, path in enumerate(paths)  # The BAM or CRAM file of each individual.
]
result = lshmm.phase_carriers(genotypes, scaffold, genetic_position, fragments=fragments)
```

The evidence from reads is combined with that from the other carriers, for all of them together. `trans_probability` also takes account of reads that connect the two sites directly. Individuals without reads can have `None`. Indels and split multiallelic sites can be included, with `reference` as above.

The scaffold has errors too, and each switch in its phase between two variants changes whether they are on the same haplotype. `scaffold_switches` estimates how likely these are at each heterozygote, which makes the probabilities for pairs of variants more reliable.

```python
switches = lshmm.scaffold_switches(scaffold, genetic_position, fragments=fragments)
result.trans_probability(individual, site_1, site_2, switches=switches)
```

Its probabilities were fitted to trios phased by SHAPEIT5 in a cohort of about 2,000, and could be off for other scaffolds.

It is made for cohorts of thousands of individuals: the longest matches to each haplotype are found with a PBWT, and it only copies from each where they match. Variants with any number of carriers can be phased, but those with a frequency of 1% or more are better left in the scaffold, phased by a method for common variants. Only biallelic sites and unrelated individuals are supported.
