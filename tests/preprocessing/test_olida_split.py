"""The split of the OLIDA cases (olida_split.py): the groups, the folds, the rounds and the leakage checks, on
synthetic cases."""

import numpy as np
import pytest

from olida_split import PARTS, Cases, holdout_and_folds, pair_or_variant_groups, rounds, split_cases, split_checks


def _components(pairs, variant_sets) -> list:
    """Reference for the groups: connected components by a plain search, numbered in the order of their first case."""
    group = [-1] * len(pairs)
    for start in range(len(pairs)):
        if group[start] >= 0:
            continue
        label, todo = max(group) + 1, [start]
        group[start] = label
        while todo:
            i = todo.pop()
            for j in range(len(pairs)):
                if group[j] < 0 and (pairs[j] == pairs[i] or set(variant_sets[j]) & set(variant_sets[i])):
                    group[j] = label
                    todo.append(j)
    return group


def test_groups_join_the_cases_with_a_gene_pair_or_a_variant_in_common_also_through_chains():
    pairs = [("A", "B"), ("C", "D"), ("A", "B"), ("E", "F"), ("G", "H"), ("I", "J")]
    variants = [[1], [2], [3], [2, 4], [4], [5]]
    # 0 and 2 share the pair A/B; 1 and 3 share variant 2, 3 and 4 variant 4: 1, 3 and 4 are one group through 3
    assert pair_or_variant_groups(pairs, variants).tolist() == [0, 1, 0, 1, 1, 2]
    rng = np.random.default_rng(7)
    genes = [f"G{i}" for i in range(60)]
    pairs = [tuple(sorted(rng.choice(genes, 2, replace=False))) for _ in range(300)]
    variants = [rng.choice(1500, rng.integers(1, 4), replace=False).tolist() for _ in range(300)]
    groups = pair_or_variant_groups(pairs, variants).tolist()
    assert groups == _components(pairs, variants) and len(set(groups)) > 100


def test_holdout_and_folds_never_split_a_group_and_repeat_with_the_same_seed():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(3)
    groups = np.repeat(np.arange(150), rng.integers(1, 5, size=150))
    strata = rng.choice(["Positive", "N1", "N2"], size=len(groups), p=[0.5, 0.35, 0.15])
    part = holdout_and_folds(strata, groups)
    assert sorted(set(part)) == sorted(PARTS)
    assert all(len(set(part[groups == g])) == 1 for g in np.unique(groups))
    assert (holdout_and_folds(strata, groups) == part).all()
    assert (holdout_and_folds(strata, groups, seed=1) != part).any()
    assert 0.15 < np.mean(part == "Test") < 0.25            # the first of 5 outer folds: about a fifth
    for s in ("Positive", "N1", "N2"):                      # stratified by source: every source in every part
        assert all(((part == p) & (strata == s)).any() for p in PARTS)


def test_the_rounds_evaluate_on_one_part_and_never_train_on_test():
    r = rounds()
    assert list(r) == ["R1", "R2", "R3", "R4", "R5", "final"]
    assert r["R2"] == {"eval": "F2", "train": ["F1", "F3", "F4", "F5"]}
    assert r["final"] == {"eval": "Test", "train": ["F1", "F2", "F3", "F4", "F5"]}
    assert all("Test" not in x["train"] for x in r.values())


def test_split_checks_count_the_gene_pairs_and_variants_in_two_parts():
    cases = Cases(["a", "b", "c"], ["Positive", "N1", "Positive"], [("A", "B"), ("A", "B"), ("C", "D")],
                  [[1], [2], [2]])
    checks = split_checks(cases, {0: "Test", 1: "F1", 2: "F2"})
    assert checks["gene_pairs_in_two_or_more_parts"] == 1                   # A/B in Test and F1
    assert checks["gene_pairs_in_two_or_more_parts_examples"] == ["A/B"]
    assert checks["variants_in_two_or_more_parts"] == 1                     # variant 2 in F1 and F2
    assert checks["genes_in_two_or_more_parts"] == "2/4"                    # A and B; a gene alone is not a leak
    assert split_checks(cases, {0: "F3", 1: "F3", 2: "F3"})["variants_in_two_or_more_parts"] == 0


def test_split_cases_puts_no_gene_pair_and_no_variant_in_two_parts():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(11)
    genes = [f"G{i}" for i in range(150)]
    n = 400
    pairs = [tuple(sorted(rng.choice(genes, 2, replace=False))) for _ in range(n)]
    variants = [rng.choice(20000, rng.integers(1, 4), replace=False).tolist() for _ in range(n)]
    for i in range(0, 60, 2):                               # links: a shared variant, then a shared pair
        variants[i + 1].append(variants[i][0])
        pairs[i + 101] = pairs[i + 100]
    source = rng.choice(["Positive", "N1", "N2"], size=n, p=[0.5, 0.35, 0.15]).tolist()
    cases = Cases([f"C{i}" for i in range(n)], source, pairs, variants)
    split = split_cases(cases)
    assert set(split) == set(range(n))
    part_of = {i: p for i, (p, _) in split.items()}
    checks = split_checks(cases, part_of, {i: g for i, (_, g) in split.items()})
    assert checks["variants_in_two_or_more_parts"] == checks["gene_pairs_in_two_or_more_parts"] == 0
    assert set(part_of.values()) == set(PARTS)
    assert split_cases(cases) == split                                         # seed 42: the same split again
