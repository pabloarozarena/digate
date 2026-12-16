import random

import h5py
import pytest

from common import read_tsv, sha256
from patients import admissible, build, draw, enumerate_candidates, label, patient_candidates, position, \
    required_sex


def test_enumeration_counts_sites_per_gene_pair():
    items = [("A", "1:1:A:G"), ("A", "1:2:A:G"), ("B", "2:1:A:G")]
    assert sorted(enumerate_candidates(items)) == [((0,), (2,)), ((0, 1), (2,)), ((1,), (2,))]
    items = [("A", f"1:{i}:A:G") for i in range(2)] + [("B", "2:1:A:G")] + [("C", f"3:{i}:A:G") for i in range(3)]
    # subsets of 1-2 sites: A 2+1, B 1, C 3+3 -> AB 3, AC 18, BC 6
    assert len(list(enumerate_candidates(items))) == 27
    assert list(enumerate_candidates([("A", "1:1:A:G"), ("A", "1:2:A:G")])) == []  # one gene: no pair


def test_a_variant_in_two_genes_is_never_on_both_sides():
    items = [("A", "k1"), ("B", "k1"), ("B", "k2")]
    assert sorted(enumerate_candidates(items)) == [((0,), (2,))]


def test_labels():
    assert label(3, 3, 3) == 1  # exactly the positive
    assert label(2, 2, 3) == -1  # proper subset
    assert label(4, 3, 3) == -1  # all of it plus another variant
    assert label(3, 2, 3) == 0  # some of it with another variant
    assert label(2, 0, 3) == 0
    assert label(2, 1, 2) == 0  # one positive variant with a variant of a wrong gene


def test_patient_candidates_labels_and_levels():
    a1, a2, b1, x, y, c = ("A", "a1"), ("A", "a2"), ("B", "b1"), ("A", "x"), ("B", "y"), ("C", "c")
    items = [a1, a2, x, b1, y, c]
    sides, labels, l2 = patient_candidates(items, {a1, a2, b1}, ("A", "B"))
    got = {}
    for (i, j, k, m), lab, two in zip(sides.tolist(), labels.tolist(), l2.tolist()):
        side_a = frozenset(items[n] for n in (i, j) if n >= 0)
        side_b = frozenset(items[n] for n in (k, m) if n >= 0)
        got[(side_a, side_b)] = (lab, two)
    assert sum(v[0] == 1 for v in got.values()) == 1
    assert got[(frozenset({a1, a2}), frozenset({b1}))] == (1, True)
    assert got[(frozenset({a1}), frozenset({b1}))] == (-1, True)
    assert got[(frozenset({a1, a2}), frozenset({b1, y}))] == (-1, True)
    assert got[(frozenset({a1, x}), frozenset({b1}))] == (0, True)
    assert got[(frozenset({x}), frozenset({y}))] == (0, True)
    assert got[(frozenset({a1}), frozenset({c}))] == (0, False)
    # sides 1-2 sites: A 3+3, B 2+1, C 1 -> AB 18, AC 6, BC 3
    assert len(got) == 27


def test_required_sex_and_par():
    assert required_sex([("G", "X:3000000:A:G", "Hemizygous"), ("H", "1:5:A:G", "Heterozygous")]) == "M"
    assert required_sex([("G", "X:3000000:A:G", "Heterozygous"), ("H", "1:5:A:G", "Heterozygous")]) == "F"
    assert required_sex([("G", "X:20000:A:G", "Heterozygous"), ("H", "1:5:A:G", "Heterozygous")]) is None  # PAR1
    assert required_sex([("G", "X:155800000:A:G", "Heterozygous")]) is None  # PAR2
    assert required_sex([("G", "X:3000000:A:G", "Homozygous"), ("H", "1:5:A:G", "Heterozygous")]) is None
    with pytest.raises(ValueError):
        required_sex([("G", "X:3000000:A:G", "Hemizygous"), ("H", "X:4000000:A:G", "Heterozygous")])


def person(*keys):
    return set(keys), {position(k) for k in keys}


def test_admissible_individuals():
    positive = [("G", "1:100:A:G", "Heterozygous"), ("H", "2:200:C:T", "Heterozygous")]
    assert admissible("F", *person("1:150:A:G"), positive)
    assert not admissible("F", *person("1:100:A:G"), positive)  # carries a variant of the positive
    assert not admissible("M", *person("2:200:C:A"), positive)  # another allele at the same position
    assert not admissible("M", *person("2:200:CA:C"), positive)  # an indel anchored at the same position
    hemizygous = [("G", "X:3000000:A:G", "Hemizygous"), ("H", "2:200:C:T", "Heterozygous")]
    assert admissible("M", *person(), hemizygous) and not admissible("F", *person(), hemizygous)
    x_het = [("G", "X:3000000:A:G", "Heterozygous"), ("H", "2:200:C:T", "Heterozygous")]
    assert admissible("F", *person(), x_het) and not admissible("M", *person(), x_het)


def test_draw_is_seeded_and_needs_enough_individuals():
    pool = [f"S{i}" for i in range(20)]
    assert draw("OLI1", pool) == draw("OLI1", list(reversed(pool)))
    assert len(set(draw("OLI1", pool))) == 5
    assert draw("OLI1", pool) != draw("OLI2", pool)
    with pytest.raises(SystemExit):
        draw("OLI1", pool[:4])


def synthetic():
    rng = random.Random(0)
    individuals, genotypes, eligible = [], {}, {}
    for i in range(40):
        sample = f"S{i:02d}"
        individuals.append({"sample": sample, "sex": "MF"[i % 2], "superpopulation": "EUR",
                            "excluded": "OLI9" if i == 39 else "", "part": "" if i == 39 else ("F1", "Test")[i % 2]})
        genotypes[sample] = []
        for gene, chrom in (("A", "1"), ("B", "2"), ("C", "3")):
            for _ in range(rng.randint(0, 2)):
                key = f"{chrom}:{rng.randint(1, 60)}:A:G"
                genotypes[sample].append((key, "Heterozygous"))
                eligible[key] = gene
    positives = [
        {"olida_id": "OLI1", "part": "F1", "genes": "A;B", "variant_genes": "A;B",
         "variant_keys": "1:500:C:T;2:500:C:T", "zygosities": "Heterozygous;Homozygous"},
        {"olida_id": "OLI2", "part": "Test", "genes": "B;C", "variant_genes": "B;C;C",
         "variant_keys": "2:30:A:G;3:600:C:T;3:601:C:T", "zygosities": "Heterozygous;Heterozygous;Heterozygous"}]
    return positives, individuals, genotypes, eligible


def test_build_same_seed_same_sha256(tmp_path):
    positives, individuals, genotypes, eligible = synthetic()
    runs = []
    for name, seed in (("a", 42), ("b", 42), ("c", 7)):
        out = tmp_path / name
        out.mkdir()
        patients = build(positives, individuals, genotypes, eligible, out, seed=seed)
        runs.append({f: sha256(out / f) for f in ("patients.tsv", "candidates.h5", "individuals.tsv")})
    assert runs[0] == runs[1]
    assert runs[0]["patients.tsv"] != runs[2]["patients.tsv"]
    assert len(patients) == 10


def test_build_outputs_are_consistent(tmp_path):
    positives, individuals, genotypes, eligible = synthetic()
    patients = build(positives, individuals, genotypes, eligible, tmp_path)
    people = {r["sample"]: r for r in read_tsv(tmp_path / "individuals.tsv")}
    assert sum(int(r["n_uses"]) for r in people.values()) == 10 and people["S39"]["n_uses"] == "0"
    with h5py.File(tmp_path / "candidates.h5", "r") as f:
        keys = f["variants/key"].asstr()[()]
        pv_variant, offsets = f["patient_variants/variant"][()], f["patient_variants/offsets"][()]
        labels, c_offsets = f["candidates/label"][()], f["candidates/offsets"][()]
        a1, b1 = f["candidates/a1"][()], f["candidates/b1"][()]
    for i, (p, positive) in enumerate(zip(patients, [positives[0]] * 5 + [positives[1]] * 5)):
        person_row = people[p["sample"]]
        assert person_row["part"] == positive["part"]
        own = {k for k, _ in genotypes[p["sample"]]}
        assert not own & set(positive["variant_keys"].split(";"))
        assert positive["olida_id"] != "OLI2" or "2:30:A:G" not in own  # never a carrier
        mine = labels[c_offsets[i]:c_offsets[i + 1]]
        assert (mine == 1).sum() == 1 and p["n_candidates"] == len(mine)
        assert p["first_candidate"] == c_offsets[i]
        rows = range(offsets[i], offsets[i + 1])
        assert {keys[pv_variant[r]] for r in rows} >= set(positive["variant_keys"].split(";"))
        assert all(offsets[i] <= a < offsets[i + 1] for a in a1[c_offsets[i]:c_offsets[i + 1]])
        assert all(offsets[i] <= b < offsets[i + 1] for b in b1[c_offsets[i]:c_offsets[i + 1]])
