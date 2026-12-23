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
  * Viterbi algorithm using the PBWT

### Viterbi algorithm using the PBWT
`viterbi_pbwt` implements the exact algorithms of [Lunter (2019)](https://doi.org/10.1093/bioinformatics/bty735), whose running time per query depends only weakly on the size of the reference panel. An index of the panel can be built once and used for many queries.

```python
index = lshmm.PBWT(reference_panel)
path, log_lik = lshmm.viterbi_pbwt(index, query, ploidy=2, prob_recombination=1e-3, prob_mutation=1e-4)
```

The recombination probability must be the same at all sites, and `NONCOPY` is not supported. The mutation probability can vary by site.

### Features
* Scaling of mutation rate by the number of distinct alleles per site.
* Non-copiable state in the reference panel (`NONCOPY`).
* Missing state in the query (`MISSING`).
* Multiallelic sites (haploid only).
