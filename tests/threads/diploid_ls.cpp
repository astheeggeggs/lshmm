// Run the diploid Li & Stephens algorithm of Threads on problems read from stdin.
//
// This only calls the public functions of Threads (https://github.com/PalamaraLab/threads),
// which is licensed under GPL-3.0. None of its code is included in lshmm. See build.sh.
//
// Each problem is given as whitespace-separated numbers:
//     num_haps num_sites mu rho
//     alleles of each haplotype (num_haps x num_sites)
//     query genotypes (num_sites)
// where mu and rho are the penalties (natural log) for a mismatch and a recombination.
//
// For each problem, this writes the penalties that Threads used (mu rho), followed by
// the haplotype copied at each site by the first path, and then by the second path.

#include "ThreadsFastLS.hpp"

#include <cmath>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <vector>

int main() {
  int num_haps, num_sites;
  double mu, rho;
  while (std::cin >> num_haps >> num_sites >> mu >> rho) {
    // Threads derives its penalties from positions, rates, and a population size.
    // Invert this, using evenly spaced sites and an expected branch length of one.
    // It charges k for staying (or for a match), and -log(1 - exp(-k)) for a mismatch,
    // or -log((1 - exp(-k)) / num_haps) for a recombination.
    const double ne = (num_haps + 1) / 2.0;
    const double mean_bp = (num_sites - 1.0) / num_sites;
    const double mutation_rate = std::log1p(std::exp(-mu)) / (2 * mean_bp);
    const double spacing_cm = std::log1p(num_haps * std::exp(-rho)) / (2 * 0.01);
    std::vector<double> bp, cm;
    for (int i = 0; i < num_sites; i++) {
      bp.push_back(i);
      cm.push_back(i * spacing_cm);
    }
    const bool sparse_sites = false;
    const bool use_hmm = false;
    ThreadsFastLS threads(bp, cm, mutation_rate, ne, sparse_sites, -1, use_hmm, 0, 0);

    int allele;
    for (int j = 0; j < num_haps; j++) {
      std::vector<bool> hap;
      for (int i = 0; i < num_sites; i++) {
        std::cin >> allele;
        hap.push_back(allele == 1);
      }
      threads.insert(hap);
    }
    std::vector<int> query(num_sites);
    for (int& genotype : query) {
      std::cin >> genotype;
    }
    if (!std::cin) {
      throw std::runtime_error("Incomplete problem.");
    }

    const auto [mu_mismatch, mu_match] = threads.mutation_penalties();
    const auto [rho_recomb, rho_stay] = threads.recombination_penalties_correct();
    // The penalties at the sites in the middle. All sites have the same ones.
    std::printf("%.17g %.17g", mu_mismatch[1] - mu_match[1], rho_recomb[1] - rho_stay[1]);

    for (const auto& path : threads.diploid_ls(query)) {
      for (std::size_t k = 0; k < path.size(); k++) {
        const auto& [start, haps] = path[k];
        const int end = k + 1 < path.size() ? std::get<0>(path[k + 1]) : num_sites;
        for (int i = start; i < end; i++) {
          std::printf(" %d", haps[0]);
        }
      }
    }
    std::printf("\n");
  }
  return 0;
}
