#!/usr/bin/env python3
"""Simulated patients and their candidate combinations.

Inputs (dataset/simulated_patients/)
  positives.tsv            the included positives, their part and variants (gene, key, zygosity)
  individuals.tsv          the individuals, the carriers of an OLIDA combination (excluded) and the parts
  genotypes.tsv            the rare variants each individual carries, with zygosity
  background_variants.tsv  the gene of each rare variant and whether it passes the clinical filter (eligible)
  background_records.h5    which eligible variants have a complete record (resolved)

Patients. Each included positive gets K = 5 individuals of its part, drawn by
random.Random(f"{seed}:{olida_id}").sample over the sorted admissible individuals (seed 42). An individual is
admissible if it is not excluded (a carrier of a whole OLIDA combination), is in the positive's part, and
  - carries none of the positive's variants;
  - has no rare variant at the position (chromosome and position of the normalized VCF record) of one of them;
  - is male if the positive has a hemizygous variant, female if it has a heterozygous one on chrX outside the PARs.
An individual may serve several positives. A patient = the individual's eligible rare variants that have a complete
record + the positive's variants with their zygosity; nothing else of the individual changes.

Candidates. A gene pair (A, B), A < B, both carrying variants of the patient; a subset of 1-2 variants of A with a
subset of 1-2 variants of B (sites, not alleles: zygosity is an attribute of the variant); a variant listed in both
genes is never on both sides. No cap. Labels: 1 = exactly the positive's variants (gene and key); -1 = a proper
subset of them, or all of them plus others (left out of the metrics); 0 = every other candidate. Levels: L1 = every
candidate; L2 = the candidates on the positive's gene pair.

Outputs (dataset/simulated_patients/)
  patients.tsv     patient_id (<olida_id>_P<k>, k in draw order), olida_id, sample, part, sex, superpopulation,
                   n_background (eligible background variants), n_variants (with the inserted ones), n_genes,
                   n_candidates (L1), n_candidates_l2, first_candidate (row of its first candidate in candidates.h5)
  candidates.h5    variants/gene, variants/key           the distinct (gene, key) variants of all patients
                   patient_variants/patient, variant, zygosity, inserted, offsets
                       one row per (patient, variant), patients in the order of patients.tsv and variants sorted by
                       (gene, key) within a patient; variant indexes variants/*; rows offsets[i]:offsets[i+1] belong
                       to patient i
                   candidates/patient, a1, a2, b1, b2, label, l2, offsets
                       a1, a2 (gene A) and b1, b2 (gene B, A < B) index patient_variants rows, -1 when a side has one
                       variant; label 1 / 0 / -1; l2 True on the positive's gene pair; rows offsets[i]:offsets[i+1]
                       belong to patient i
  individuals.tsv  rewritten with n_uses, the number of patients made from each individual

    .venv/bin/python scripts/preprocessing/patients.py
"""

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from itertools import combinations

import h5py
import numpy as np

from common import OUT_DIR, SEED, read_tsv, write_tsv, x_outside_par

K = 5
PATIENT_COLUMNS = ("patient_id", "olida_id", "sample", "part", "sex", "superpopulation", "n_background", "n_variants",
                   "n_genes", "n_candidates", "n_candidates_l2", "first_candidate")
INDIVIDUAL_COLUMNS = ("sample", "sex", "superpopulation", "excluded", "part", "n_uses")


def position(key):
    chrom, pos, _, _ = key.split(":")
    return chrom, int(pos)


def positive_variants(row):
    """[(gene, key, zygosity)] of a row of positives.tsv."""
    return list(zip(row["variant_genes"].split(";"), row["variant_keys"].split(";"), row["zygosities"].split(";")))


def required_sex(variants):
    """'M' if a variant is hemizygous, 'F' if one is heterozygous on chrX outside the PARs, else None."""
    male = any(z == "Hemizygous" for _, _, z in variants)
    female = any(z == "Heterozygous" and x_outside_par(*position(k)) for _, k, z in variants)
    if male and female:
        raise ValueError("a positive needs both a male and a female individual")
    return "M" if male else "F" if female else None


def admissible(sex, keys, positions, positive):
    """Whether an individual (sex; keys and positions of all its rare variants) may receive a positive's variants."""
    positive_keys = {k for _, k, _ in positive}
    if positive_keys & keys or {position(k) for k in positive_keys} & positions:
        return False
    needed = required_sex(positive)
    return needed is None or sex == needed


def draw(olida_id, pool, k=K, seed=SEED):
    """The k individuals of a positive: a seeded sample of the sorted admissible individuals."""
    pool = sorted(pool)
    if len(pool) < k:
        raise SystemExit(f"{olida_id}: only {len(pool)} admissible individuals, {k} needed")
    return random.Random(f"{seed}:{olida_id}").sample(pool, k)


def enumerate_candidates(items):
    """Candidates of a patient. items: [(gene, key)], one per variant. Yields (side_a, side_b), tuples of 1-2 indexes
    into items, for each gene pair A < B: every subset of 1-2 variants of A with every subset of 1-2 variants of B
    that does not share a key with it (a variant listed in two genes is never on both sides)."""
    by_gene = defaultdict(list)
    for i, (gene, _) in enumerate(items):
        by_gene[gene].append(i)
    subsets = {g: [(i,) for i in ix] + [(i, j) for i, j in combinations(ix, 2) if items[i][1] != items[j][1]]
               for g, ix in by_gene.items()}
    for ga, gb in combinations(sorted(by_gene), 2):
        for side_a in subsets[ga]:
            keys_a = {items[i][1] for i in side_a}
            for side_b in subsets[gb]:
                if not keys_a & {items[i][1] for i in side_b}:
                    yield side_a, side_b


def label(n_variants, n_from_positive, positive_size):
    """The label from counts: n_variants in the candidate, n_from_positive of them (gene and key) in the positive."""
    if n_from_positive == 0:
        return 0
    if n_from_positive == n_variants:
        return 1 if n_variants == positive_size else -1  # exactly the positive, or a proper subset of it
    return -1 if n_from_positive == positive_size else 0  # all of it plus others, or a mix


def patient_candidates(items, positive_items, positive_genes):
    """Arrays (a1, a2, b1, b2, label, l2) of a patient's candidates; indexes are into items, -1 for no variant."""
    in_positive = [item in positive_items for item in items]
    rows = []
    for side_a, side_b in enumerate_candidates(items):
        n = len(side_a) + len(side_b)
        hits = sum(in_positive[i] for i in side_a) + sum(in_positive[i] for i in side_b)
        rows.append((side_a[0], side_a[1] if len(side_a) == 2 else -1, side_b[0],
                     side_b[1] if len(side_b) == 2 else -1, label(n, hits, len(positive_items)),
                     (items[side_a[0]][0], items[side_b[0]][0]) == positive_genes))
    if not rows:
        return np.zeros((0, 4), np.int32), np.zeros(0, np.int8), np.zeros(0, bool)
    rows = np.array(rows, dtype=np.int64)
    return rows[:, :4].astype(np.int32), rows[:, 4].astype(np.int8), rows[:, 5].astype(bool)


def build(positives, individuals, genotypes, eligible, out_dir, seed=SEED, k=K):
    """positives: included rows of positives.tsv; individuals: rows of individuals.tsv; genotypes: {sample:
    [(key, zygosity)]}, all rare variants; eligible: {key: gene} of the eligible background variants with a record.
    Writes patients.tsv, candidates.h5 and individuals.tsv (with n_uses) in out_dir; returns the patient rows."""
    people = {r["sample"]: r for r in individuals}
    keys_of = {s: {key for key, _ in genotypes.get(s, [])} for s in people}
    positions_of = {s: {position(key) for key in keys} for s, keys in keys_of.items()}
    by_part = defaultdict(list)
    for s, r in sorted(people.items()):
        if r["part"] and not r["excluded"]:
            by_part[r["part"]].append(s)
    variant_index, patients, pv, cand, uses = {}, [], defaultdict(list), defaultdict(list), Counter()
    n_candidates = 0
    for row in positives:
        positive = positive_variants(row)
        pool = [s for s in by_part[row["part"]]
                if admissible(people[s]["sex"], keys_of[s], positions_of[s], positive)]
        for n, sample in enumerate(draw(row["olida_id"], pool, k, seed), 1):
            uses[sample] += 1
            background = [(eligible[key], key, z, False) for key, z in genotypes.get(sample, []) if key in eligible]
            variants = sorted(background + [(g, key, z, True) for g, key, z in positive])
            items = [(g, key) for g, key, _, _ in variants]
            positive_items = {(g, key) for g, key, _ in positive}
            sides, labels, l2 = patient_candidates(items, positive_items, tuple(sorted(row["genes"].split(";"))))
            p, first_row, first_candidate = len(patients), len(pv["variant"]), n_candidates
            n_candidates += len(labels)
            for g, key, z, inserted in variants:
                pv["patient"].append(p)
                pv["variant"].append(variant_index.setdefault((g, key), len(variant_index)))
                pv["zygosity"].append(z)
                pv["inserted"].append(inserted)
            cand["patient"].append(np.full(len(labels), p, np.int32))
            cand["sides"].append(np.where(sides >= 0, sides + first_row, -1).astype(np.int32))
            cand["label"].append(labels)
            cand["l2"].append(l2)
            patients.append({"patient_id": f"{row['olida_id']}_P{n}", "olida_id": row["olida_id"], "sample": sample,
                             "part": row["part"], "sex": people[sample]["sex"],
                             "superpopulation": people[sample]["superpopulation"], "n_background": len(background),
                             "n_variants": len(variants), "n_genes": len({g for g, _ in items}),
                             "n_candidates": len(labels), "n_candidates_l2": int(l2.sum()),
                             "first_candidate": first_candidate})
            cand["count"].append(len(labels))
            pv["count"].append(len(variants))
    write_tsv(out_dir / "patients.tsv", PATIENT_COLUMNS, patients)
    write_tsv(out_dir / "individuals.tsv", INDIVIDUAL_COLUMNS,
              [{**r, "n_uses": uses[s]} for s, r in sorted(people.items())])
    sides = np.concatenate(cand["sides"]) if patients else np.zeros((0, 4), np.int32)
    text = h5py.string_dtype("utf-8")
    tmp = out_dir / "candidates.h5.tmp"
    with h5py.File(tmp, "w") as f:
        f.create_dataset("variants/gene", data=[g for g, _ in variant_index], dtype=text)
        f.create_dataset("variants/key", data=[key for _, key in variant_index], dtype=text)
        f.create_dataset("patient_variants/patient", data=np.array(pv["patient"], np.int32))
        f.create_dataset("patient_variants/variant", data=np.array(pv["variant"], np.int32))
        f.create_dataset("patient_variants/zygosity", data=pv["zygosity"], dtype=text)
        f.create_dataset("patient_variants/inserted", data=np.array(pv["inserted"], bool))
        f.create_dataset("patient_variants/offsets",
                         data=np.concatenate([[0], np.cumsum(pv["count"])]).astype(np.int64))
        f.create_dataset("candidates/patient", data=np.concatenate(cand["patient"]) if patients else [], dtype=np.int32)
        for j, name in enumerate(("a1", "a2", "b1", "b2")):
            f.create_dataset(f"candidates/{name}", data=sides[:, j], dtype=np.int32, compression="gzip")
        f.create_dataset("candidates/label", data=np.concatenate(cand["label"]) if patients else [], dtype=np.int8)
        f.create_dataset("candidates/l2", data=np.concatenate(cand["l2"]) if patients else [], dtype=bool)
        f.create_dataset("candidates/offsets", data=np.concatenate([[0], np.cumsum(cand["count"])]).astype(np.int64))
        f.attrs["seed"], f.attrs["k"] = seed, k
    tmp.replace(out_dir / "candidates.h5")
    return patients


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args(argv)
    with h5py.File(OUT_DIR / "background_records.h5", "r") as f:
        resolved = {key.decode() for key, ok in zip(f["key"][()], f["resolved"][()]) if ok}
    eligible = {r["key"]: r["gene"] for r in read_tsv(OUT_DIR / "background_variants.tsv")
                if r["eligible"] == "1" and r["key"] in resolved}
    genotypes = defaultdict(list)
    for r in read_tsv(OUT_DIR / "genotypes.tsv"):
        genotypes[r["sample"]].append((r["key"], r["zygosity"]))
    positives = [r for r in read_tsv(OUT_DIR / "positives.tsv") if r["included"] == "1"]
    individuals = [{c: r[c] for c in INDIVIDUAL_COLUMNS[:-1]} for r in read_tsv(OUT_DIR / "individuals.tsv")]
    patients = build(positives, individuals, genotypes, eligible, OUT_DIR, args.seed)
    summary = {"patients": len(patients), "by_part": dict(sorted(Counter(p["part"] for p in patients).items())),
               "candidates": sum(p["n_candidates"] for p in patients),
               "candidates_l2": sum(p["n_candidates_l2"] for p in patients),
               "individuals_used": len({p["sample"] for p in patients})}
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
