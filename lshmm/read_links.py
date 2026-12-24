"""
Phase of the heterozygotes of each individual from sequencing reads, for phase_carriers.

A fragment that covers two or more heterozygotes says which of their alleles are on the
same haplotype. In each individual, the fragments split the heterozygotes into blocks. A
block has some in the scaffold, whose phase is known up to an error, and some to phase.

Let s be 1 at a heterozygote if allele 1 is on the first haplotype, and -1 if it is on the
second. A fragment is equally likely to come from either haplotype, so its likelihood is
proportional to
    (1 - e) * cosh(sum_h s_h * l_h / 2) + e * prod_h cosh(l_h / 2),
where l_h is the log likelihood ratio of the two alleles at heterozygote h, and e is the
probability that the fragment misleads, for example because it is in the wrong place. The
bases of such a fragment are taken to be independent.

The heterozygotes of a block are in order, so summing over all of their phases is a forwards
and backwards pass. Its state is the phases of those that a later fragment can still cover.
"""

import dataclasses

import numba
import numpy as np

from lshmm import jit
from lshmm.reads import fragments_from_alignments

# The most heterozygotes in the state. Fragments ignore any that are further back.
MAX_WINDOW = 10
# Bases are never taken to be more certain than this, in log likelihood ratio.
MAX_LOG_RATIO = 10.0


@dataclasses.dataclass
class HetFragments:
    """
    The fragments of an individual that cover two or more of its heterozygotes.

    Fragment i covers the sites in site[start[i] : start[i + 1]], in increasing order.
    log_ratio is the log of the likelihood of allele 1 over that of allele 0.
    """

    start: np.ndarray
    site: np.ndarray
    log_ratio: np.ndarray


def het_fragments(fragments, genotypes):
    """
    Keep what fragments say about the phase of an individual.

    :param list fragments: Pairs (sites, likelihoods), as from fragments_from_alignments.
    :param numpy.ndarray genotypes: The genotype of the individual at each site.
    :return: The fragments that cover two or more heterozygotes, only at these.
    :rtype: HetFragments
    """
    is_het = np.asarray(genotypes) == 1
    start, site, log_ratio = [0], [], []
    for sites, likelihoods in fragments:
        sites = np.asarray(sites)
        keep = is_het[sites]
        if np.sum(keep) < 2:
            continue
        with np.errstate(divide="ignore"):
            x = np.log(np.asarray(likelihoods, dtype=float)[keep])
        site.append(sites[keep])
        log_ratio.append(np.clip(x[:, 1] - x[:, 0], -MAX_LOG_RATIO, MAX_LOG_RATIO))
        start.append(start[-1] + len(site[-1]))
    return HetFragments(
        start=np.array(start, dtype=np.int64),
        site=np.concatenate(site or [np.zeros(0)]).astype(np.int32),
        log_ratio=np.concatenate(log_ratio or [np.zeros(0)]).astype(np.float32),
    )


def het_fragments_from_alignments(
    alignments, contig, positions, alleles, genotypes, **kwargs
):
    """
    Read the fragments of an individual that cover two or more of its heterozygotes from a
    BAM or CRAM file, for phase_carriers.

    Sites with more than two alleles are split, as in fragments_from_alignments. Someone with
    two alternative alleles is a heterozygote at two sites with the same position. What a read
    says about these is one observation, so it is shared between them.

    :param numpy.ndarray positions: The positions of all the sites, counting from 1.
    :param alleles: Alleles 0 and 1 of each site.
    :param numpy.ndarray genotypes: The genotype of the individual at each site.
    :param kwargs: The other arguments are those of fragments_from_alignments. Indels need
        `reference`.
    :rtype: HetFragments
    """
    genotypes = np.asarray(genotypes)
    if genotypes.shape != (len(positions),) or len(alleles) != len(positions):
        raise ValueError("There must be a position and alleles for each genotype.")
    hets = np.flatnonzero(genotypes == 1)
    fragments = fragments_from_alignments(
        alignments,
        contig,
        np.asarray(positions)[hets],
        [alleles[j] for j in hets],
        **kwargs,
    )
    result = het_fragments(fragments, np.ones(len(hets)))
    fragment = np.repeat(np.arange(len(result.start) - 1), np.diff(result.start))
    position = np.asarray(positions)[hets][result.site]
    _, which, count = np.unique(
        np.stack([fragment, position]), axis=1, return_inverse=True, return_counts=True
    )
    result.log_ratio /= count[which.ravel()].astype(np.float32)
    result.site = hets[result.site].astype(np.int32)
    return result


def _find_windows(num_hets, start, het):
    """
    Return the number of heterozygotes in the state at each one, which are itself and those
    just before it, back to the first that shares a fragment with it or with a later one.
    """
    first = np.arange(num_hets)
    for i in range(len(start) - 1):
        a, b = het[start[i]], het[start[i + 1] - 1]
        for k in range(a, b + 1):
            first[k] = min(first[k], a)
    return np.minimum(np.arange(num_hets) - first + 1, MAX_WINDOW)


_find_windows = jit.numba_njit(_find_windows)


def _fill_tables(start, het, log_ratio, prob_misleading, width, offset, table):
    """
    Fill in the likelihood of the fragments that end at each heterozygote k, for each state.
    Bit i of the state is 1 if s = 1 at heterozygote k - i.
    """
    for i in range(len(start) - 1):
        k = het[start[i + 1] - 1]
        bits = np.zeros(MAX_WINDOW, dtype=np.int64)
        half = np.zeros(MAX_WINDOW)
        num = 0
        scale = 1.0
        for z in range(start[i], start[i + 1]):
            if k - het[z] < width[k]:
                bits[num] = k - het[z]
                half[num] = log_ratio[z] / 2
                scale *= np.cosh(half[num])
                num += 1
        if num < 2:
            continue
        for state in range(1 << width[k]):
            total = 0.0
            for j in range(num):
                total += half[j] if (state >> bits[j]) & 1 else -half[j]
            v = (1 - prob_misleading) * np.cosh(total) / scale + prob_misleading
            table[offset[k] + state] += np.log(v)
    for k in range(len(width)):
        x = table[offset[k] : offset[k + 1]]
        x[:] = np.exp(x - np.max(x))


_fill_tables = jit.numba_njit(_fill_tables)


def _phase_block(width, offset, table, log_odds, forwards, backwards, posterior):
    """
    Fill in the posterior log odds that s = 1 at each heterozygote of a block, given the log
    odds before the reads. forwards and backwards are temporary space of the size of table.
    """
    num = len(width)
    first = offset[0]
    for k in range(num):
        p = 1 / (1 + np.exp(-log_odds[k])), 1 / (1 + np.exp(log_odds[k]))
        size = 1 << width[k]
        f = forwards[offset[k] - first : offset[k] - first + size]
        f[:] = 0
        if k == 0:
            f[0], f[1] = p[1], p[0]
        else:
            old = forwards[offset[k - 1] - first : offset[k] - first]
            for state in range(len(old)):
                new = (state << 1) & (size - 1)
                f[new] += old[state] * p[1]
                f[new + 1] += old[state] * p[0]
        for state in range(size):
            f[state] *= table[offset[k] + state]
        f /= np.sum(f)
    b = backwards[offset[num - 1] - first : offset[num] - first]
    b[:] = 1
    for k in range(num - 1, -1, -1):
        size = 1 << width[k]
        f = forwards[offset[k] - first : offset[k] - first + size]
        b = backwards[offset[k] - first : offset[k] - first + size]
        # Never exactly 0, so that the log odds are finite.
        no = yes = 1e-300
        for state in range(0, size, 2):
            no += f[state] * b[state]
            yes += f[state + 1] * b[state + 1]
        posterior[k] = np.log(yes / no)
        if k == 0:
            break
        p = 1 / (1 + np.exp(-log_odds[k])), 1 / (1 + np.exp(log_odds[k]))
        new_b = backwards[offset[k - 1] - first : offset[k] - first]
        for state in range(len(new_b)):
            new = (state << 1) & (size - 1)
            new_b[state] = (
                p[1] * table[offset[k] + new] * b[new]
                + p[0] * table[offset[k] + new + 1] * b[new + 1]
            )
        new_b /= np.max(new_b)


_phase_block = jit.numba_njit(_phase_block)


def _phase_blocks(block, width, offset, table, log_odds, posterior):
    for i in numba.prange(len(block) - 1):
        a, b = block[i], block[i + 1]
        size = offset[b] - offset[a]
        _phase_block(
            width[a:b],
            offset[a : b + 1],
            table,
            log_odds[a:b],
            np.zeros(size),
            np.zeros(size),
            posterior[a:b],
        )


_phase_blocks = jit.numba_njit(_phase_blocks, parallel=True)


def _phase_pairs(block, width, offset, table, log_odds, to_pair, first_pair, output):
    """
    For each heterozygote k in to_pair and each later one of its block that is also in it,
    in order, fill in the probability that s is the same at both.
    """
    for i in numba.prange(len(block) - 1):
        a, b = block[i], block[i + 1]
        size = offset[b] - offset[a]
        forwards, backwards = np.zeros(size), np.zeros(size)
        x = log_odds[a:b].copy()
        # Given s = 1, given s = -1, and given neither.
        posterior = np.zeros((3, b - a))
        for k in range(a, b):
            if first_pair[k + 1] == first_pair[k]:
                continue
            for y, v in enumerate((500.0, -500.0, log_odds[k])):
                x[k - a] = v
                _phase_block(
                    width[a:b],
                    offset[a : b + 1],
                    table,
                    x,
                    forwards,
                    backwards,
                    posterior[y],
                )
            p = 1 / (1 + np.exp(-posterior[2, k - a]))
            z = first_pair[k]
            for j in range(k + 1, b):
                if to_pair[j]:
                    yes = 1 / (1 + np.exp(-posterior[0, j - a]))
                    no = 1 / (1 + np.exp(posterior[1, j - a]))
                    output[z] = p * yes + (1 - p) * no
                    z += 1


_phase_pairs = jit.numba_njit(_phase_pairs, parallel=True)


class ReadLinks:
    """
    The blocks of all individuals. The only heterozygotes kept are those in a block with one
    or more of those to phase. They are in order of individual, and then site.

    log_odds holds what is known about each other than from the reads, as the log odds that
    allele 1 is on the first haplotype. This is 0 until set.
    """

    def __init__(self, fragments, is_to_phase, prob_misleading):
        """
        :param list fragments: The HetFragments of each individual.
        :param numpy.ndarray is_to_phase: Whether each site is one of those to phase.
        """
        num_sites = len(is_to_phase)
        keys, widths, tables, blocks = [], [], [], []
        num_hets = 0
        for i, x in enumerate(fragments):
            if x is None:
                continue
            sites, het = np.unique(x.site, return_inverse=True)
            if len(sites) == 0:
                continue
            start = np.asarray(x.start, dtype=np.int64)
            width = _find_windows(len(sites), start, het)
            block = np.flatnonzero(width == 1)
            keep = np.logical_or.reduceat(is_to_phase[sites], block)
            size = np.diff(np.append(block, len(sites)))
            keep_het = np.repeat(keep, size)
            if not np.any(keep):
                continue
            # A fragment is within one block.
            keep_fragment = keep_het[het[start[:-1]]]
            keep_base = np.repeat(keep_fragment, np.diff(start))
            start = np.append(0, np.cumsum(np.diff(start)[keep_fragment]))
            het = (np.cumsum(keep_het) - 1)[het[keep_base]]
            width = width[keep_het]
            offset = np.append(0, np.cumsum(1 << width))
            table = np.zeros(offset[-1])
            log_ratio = np.asarray(x.log_ratio, dtype=float)[keep_base]
            _fill_tables(start, het, log_ratio, prob_misleading, width, offset, table)
            keys.append(sites[keep_het].astype(np.int64) + i * num_sites)
            widths.append(width)
            tables.append(table)
            blocks.append(num_hets + np.append(0, np.cumsum(size[keep]))[:-1])
            num_hets += len(width)
        empty = np.zeros(0, dtype=np.int64)
        self.num_sites = num_sites
        self.key = np.concatenate(keys or [empty])
        self.width = np.concatenate(widths or [empty])
        self.table = np.concatenate(tables or [np.zeros(0)])
        self.offset = np.append(0, np.cumsum(1 << self.width))
        self.block = np.append(np.concatenate(blocks or [empty]), num_hets)
        self.log_odds = np.zeros(num_hets)

    def find(self, site, individual):
        """Return the index of each heterozygote, or -1 if it is not in a block."""
        key = np.asarray(site, dtype=np.int64) + self.num_sites * np.asarray(individual)
        k = np.searchsorted(self.key, key)
        k[k == len(self.key)] = 0
        return np.where(self.key[k] == key, k, -1) if len(self.key) > 0 else k - 1

    def get_evidence(self):
        """
        Return the log odds that allele 1 is on the first haplotype from the reads, and what
        is known about the others in the block, without its own log_odds.
        """
        posterior = np.zeros(len(self.key))
        _phase_blocks(
            self.block, self.width, self.offset, self.table, self.log_odds, posterior
        )
        return posterior - self.log_odds

    def get_pairs(self, to_pair):
        """
        Return the indexes of all pairs of the heterozygotes in to_pair that are in the same
        block, and the probability that allele 1 is on the same haplotype at both.
        """
        num = len(self.key)
        count = np.append(0, np.cumsum(to_pair))
        end = np.repeat(self.block[1:], np.diff(self.block))
        num_after = np.where(to_pair, count[end] - count[1:], 0)
        first_pair = np.append(0, np.cumsum(num_after))
        first = np.repeat(np.arange(num), num_after)
        rank = count[first] + 1 + np.arange(len(first)) - first_pair[first]
        second = np.flatnonzero(to_pair)[rank]
        same = np.zeros(len(first))
        _phase_pairs(
            self.block,
            self.width,
            self.offset,
            self.table,
            self.log_odds,
            to_pair,
            first_pair,
            same,
        )
        return first, second, same
