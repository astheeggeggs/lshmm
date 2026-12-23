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
  * Viterbi algorithm using the PBWT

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
