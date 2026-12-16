"""The split of the OLIDA cases into a held-out Test part and five cross-validation folds (F1-F5), with no gene pair
and no variant in two parts.

The split was computed once, with these functions, and frozen in dataset/olida_digenic_loci_split.json ("cases": the
part and the group of every case). positives.py reads the part and the group of every positive from that file, and
check_dataset.py checks that no group of positives is in two parts and that every patient is in the part of its
positive.

  - Cases: the OLIDA positives with two genes (olida_digenic_loci.json) and the negative cases split with them, N1
    (rare 1000 Genomes variants) and N2 (benign ClinVar variants), each with its unordered gene pair and its variants.
    DiGate uses only the positives.
  - Groups (pair_or_variant_groups): the connected components of the cases linked by the same gene pair or by a
    shared variant, transitively, so that a group shares no gene pair and no variant with another group.
  - Parts (holdout_and_folds): StratifiedGroupKFold(5, shuffle=True, random_state=42) on all the cases, stratified by
    source (Positive, N1, N2) and never splitting a group: its first fold is Test. The same on the rest makes F1-F5.
  - Checks (split_checks): the variants and the gene pairs found in two or more parts, which must be 0. A single gene
    may be in more than one part: only gene pairs and variants are kept apart.

The frozen file records its checks: 0 variants and 0 gene pairs in two or more parts, 712 groups (the largest has
290 cases, 363 are single cases), computed with scikit-learn 1.9.1.
"""

import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

PARTS = ("Test", "F1", "F2", "F3", "F4", "F5")  # the hold-out test part, then the cross-validation folds
SOURCES = ("Positive", "N1", "N2")
CONFIG = {"groups": "cases (Positive, N1, N2) linked by gene pair or shared variant",
          "strata": "source", "seed": 42, "n_outer": 5, "n_folds": 5,
          "test": "first fold of the outer StratifiedGroupKFold"}


def rounds(parts=PARTS) -> dict:
    """R1..R5: evaluate on one fold, train on the other four; final: train on every fold, evaluate on Test."""
    folds = list(parts[1:])
    out = {f"R{k}": {"eval": f, "train": [g for g in folds if g != f]} for k, f in enumerate(folds, 1)}
    out["final"] = {"eval": parts[0], "train": folds}
    return out


def pair_or_variant_groups(pairs, variant_sets) -> np.ndarray:
    """The groups of the split: connected components of the cases linked by a gene pair or a shared variant.

    pairs[i] is the unordered gene pair of case i and variant_sets[i] its variants (any hashable values). Two cases
    with the same pair, or with a variant in common, end in the same group, and so on transitively, so a group never
    shares a pair or a variant with another. Groups are numbered 0, 1, ... in the order of their first case: the
    numbering, and the folds drawn from it, depend only on the order of the cases.
    """
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        parent[find(a)] = find(b)

    for i, (pair, variants) in enumerate(zip(pairs, variant_sets)):
        union(("case", i), ("pair", pair))
        for v in variants:
            union(("case", i), ("variant", v))
    numbers = {}
    return np.array([numbers.setdefault(find(("case", i)), len(numbers)) for i in range(len(pairs))], dtype=np.int64)


def holdout_and_folds(strata, groups, n_outer: int = 5, n_folds: int = 5, seed: int = 42) -> np.ndarray:
    """A hold-out test part and n_folds cross-validation folds, never splitting a group.

    StratifiedGroupKFold(n_outer, shuffle, seed) on all the cases: its first fold (about 1/n_outer of the cases) is
    the test part. StratifiedGroupKFold(n_folds, shuffle, seed) on the rest makes the folds. Both keep the shares of
    `strata` (e.g. the source of each case) as close as the groups allow. Returns the part of each case: "Test",
    "F1", ..., f"F{n_folds}" (object array).
    """
    from sklearn.model_selection import StratifiedGroupKFold

    strata, groups = np.asarray(strata), np.asarray(groups)
    rows = np.arange(len(groups))
    part = np.empty(len(groups), dtype=object)
    with warnings.catch_warnings():     # small strata: sklearn warns that some class has fewer members than folds
        warnings.filterwarnings("ignore", message="The least populated class")
        outer = StratifiedGroupKFold(n_splits=n_outer, shuffle=True, random_state=seed)
        dev, test = next(outer.split(rows, strata, groups))
        part[test] = "Test"
        inner = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        for k, (_, fold) in enumerate(inner.split(dev, strata[dev], groups[dev]), 1):
            part[dev[fold]] = f"F{k}"
    return part


@dataclass
class Cases:
    """The cases to split, in a fixed order."""

    olida_id: list
    source: list            # Positive, N1 or N2
    pair: list              # (gene_a, gene_b), alphabetical
    variants: list          # the variants of each case (any hashable values)


def split_cases(cases: Cases) -> dict:
    """{case index: (part, group)} of every case."""
    groups = pair_or_variant_groups(cases.pair, cases.variants)
    parts = holdout_and_folds(cases.source, groups, CONFIG["n_outer"], CONFIG["n_folds"], CONFIG["seed"])
    return {i: (str(p), int(g)) for i, (p, g) in enumerate(zip(parts, groups))}


def split_checks(cases: Cases, part_of: dict, groups: dict | None = None) -> dict:
    """Leakage and balance of an assignment {case index: part}: what must be 0 is counted, the rest described."""
    variant_parts, pair_parts, gene_parts = defaultdict(set), defaultdict(set), defaultdict(set)
    per_part = {p: Counter() for p in PARTS}
    for i, p in part_of.items():
        per_part[p][cases.source[i]] += 1
        pair_parts[cases.pair[i]].add(p)
        for g in cases.pair[i]:
            gene_parts[g].add(p)
        for v in cases.variants[i]:
            variant_parts[v].add(p)
    shared_pairs = sorted("/".join(pair) for pair, ps in pair_parts.items() if len(ps) > 1)
    out = {
        "cases": len(part_of),
        "variants_in_two_or_more_parts": sum(len(ps) > 1 for ps in variant_parts.values()),
        "gene_pairs_in_two_or_more_parts": len(shared_pairs),
        "gene_pairs_in_two_or_more_parts_examples": shared_pairs[:10],
        "genes_in_two_or_more_parts": f"{sum(len(ps) > 1 for ps in gene_parts.values())}/{len(gene_parts)}",
        "variants_of_these_cases": len(variant_parts),
        "cases_per_part": {p: {s: per_part[p][s] for s in SOURCES if per_part[p][s]}
                           | {"all": sum(per_part[p].values())} for p in PARTS},
    }
    if groups is not None:
        sizes = Counter(groups.values())
        largest = max(sizes.values())
        out["groups"] = {"n": len(sizes), "largest": largest, "largest_share": round(largest / len(groups), 4),
                         "singletons": sum(n == 1 for n in sizes.values())}
    return out
