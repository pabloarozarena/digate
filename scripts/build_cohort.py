#!/usr/bin/env python3
"""Builds a cohort file of simulated patients (digate.features.load_cohort reads it) from OLIDA and 1000 Genomes.

A simulated patient is a 1000 Genomes individual whose own rare variants receive the variants of one OLIDA digenic
combination (the positive).

    python scripts/build_cohort.py --positives positives.tsv --individuals individuals.tsv \
        --genotypes genotypes.tsv --background background_variants.tsv --scores scores.tsv \
        [--clinvar clinvar.tsv] [--parts F1 F2 F3 F4 F5] --out cohort.h5

Input tables (tab-separated, with a header; lists inside a field joined by ";"):
  positives.tsv            olida_id; variant_genes, variant_keys, zygosities, consequences (one item per variant);
                           FINALmeta (OLIDA evidence score); part (F1-F5 or Test); included (1 = used). The columns
                           of EXTRA are optional: the evaluation reads them for its bootstrap and its strata
  individuals.tsv          sample, sex (M/F), excluded (not empty = never used), part
  genotypes.tsv            sample, key, zygosity: every rare variant of every individual
  background_variants.tsv  key, gene, consequence, eligible (1 = passes the clinical filter)
  scores.tsv               gene, key and the six raw scores of digate.features.VARIANT_COLUMNS (empty = absent) of
                           every variant of the patients and of clinvar.tsv
  clinvar.tsv              (for the pre-training) key, gene, label (1 P/LP, 0 B/LB), consequence
Keys are chrom:pos:ref:alt on GRCh38, normalized, without "chr".

How the study made the tables:
  1. OLIDA digenic combinations, resolved on GRCh38 with Ensembl VEP (consequence on the canonical transcript). A
     combination is used if it has at most two variants per gene, none common in 1000 Genomes, and all of them
     protein-altering or splice variants. Combinations sharing a gene pair or a variant form a group; the groups are
     split into the parts Test and F1-F5.
  2. The 2,504 unrelated individuals of the 1000 Genomes high-coverage release, split into the same parts by
     super-population and sex; an individual carrying a whole OLIDA combination is excluded.
  3. Their rare variants (allele frequency < 1% overall and in every super-population) in the coding exons (+-20 bp)
     of the canonical transcripts of the 786 genes; eligible = protein-altering or splice consequence.
  4. The scores: AlphaMissense; ESM2 650M (masked-marginal LLR, site entropy, PLLR); SpliceAI; CADD GRCh38-v1.6.

This script: every used positive of the parts asked for gets 5 individuals of its part, drawn with
random.Random(f"42:{olida_id}").sample(sorted(admissible individuals), 5); the patient <olida_id>_P<k> is the
individual's eligible rare variants plus the positive's variants. Candidates and labels as in label_candidates.
"""

import argparse
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # the repository, when digate is not installed
from digate.features import VARIANT_COLUMNS, ZYGOSITY, enumerate_candidates  # noqa: E402

PAR = ((10001, 2781479), (155701383, 156030895))     # pseudo-autosomal regions of chrX, GRCh38
# Columns of positives.tsv that the cohort file carries over when it has them, as one value per patient: the group
# of linked combinations (the unit of the bootstrap), whether published tools had seen the combination, and the
# OLIDA sub-scores from which the evidence is recomputed without its variant-level part (digate.metrics).
EXTRA = {"group": "group", "seen": "seen", "fam_manual": "FAMmanual", "stat_meta": "STATmeta",
         "gene_meta": "GENEmeta"}


def read_tsv(path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def position(key: str) -> tuple[str, int]:
    chrom, pos, _, _ = key.split(":")
    return chrom, int(pos)


def admissible(sex: str, keys: set, positions: set, positive: list[tuple]) -> bool:
    """Whether an individual (its sex, the keys and positions of its rare variants) may receive a positive: it carries
    none of its variants and has no rare variant at their positions; it is male if a variant of the positive is
    hemizygous, female if one is heterozygous on chrX outside the PARs."""
    if any(key in keys or position(key) in positions for _, key, _, _ in positive):
        return False
    if any(z == "Hemizygous" for _, _, z, _ in positive):
        return sex == "M"
    on_x = lambda key: position(key)[0] == "X" and not any(a <= position(key)[1] <= b for a, b in PAR)
    if any(z == "Heterozygous" and on_x(key) for _, key, z, _ in positive):
        return sex == "F"
    return True


def label_candidates(candidates: np.ndarray, inserted: np.ndarray, size: int) -> np.ndarray:
    """1: the candidate is exactly the positive's `size` variants; -1: a proper subset of them, or all of them plus
    others; 0: anything else. `inserted` marks the patient's variants that come from the positive."""
    used = candidates >= 0
    n = used.sum(1)
    hits = (inserted[np.maximum(candidates, 0)] & used).sum(1)
    return np.select([hits == 0, hits == n], [0, np.where(n == size, 1, -1)], np.where(hits == size, -1, 0))


def build(positives, individuals, genotypes, background, scores, parts) -> list[dict]:
    """The patients of the used positives of the parts. genotypes: {sample: [(key, zygosity)]}; background: {key: row}
    of the eligible variants; scores: {(gene, key): six raw scores}."""
    people = {r["sample"]: r for r in individuals}
    keys = {s: {key for key, _ in genotypes.get(s, [])} for s in people}
    positions = {s: {position(key) for key in keys[s]} for s in people}
    by_part = defaultdict(list)
    for s, r in sorted(people.items()):
        if r["part"] and not r["excluded"]:
            by_part[r["part"]].append(s)
    patients = []
    for row in positives:
        if row["included"] != "1" or row["part"] not in parts:
            continue
        positive = list(zip(*(row[c].split(";") for c in ("variant_genes", "variant_keys", "zygosities",
                                                          "consequences"))))
        pool = sorted(s for s in by_part[row["part"]] if admissible(people[s]["sex"], keys[s], positions[s], positive))
        for k, sample in enumerate(random.Random(f"42:{row['olida_id']}").sample(pool, 5), 1):
            own = [(background[key]["gene"], key, z, background[key]["consequence"])
                   for key, z in genotypes.get(sample, []) if key in background]
            variants = sorted(own + positive, key=lambda v: (v[0], v[1]))     # by (gene, key)
            gene, key, zygosity, consequence = (list(x) for x in zip(*variants))
            candidates = enumerate_candidates(gene, key)
            inserted = {(g, kk) for g, kk, _, _ in positive}
            patients.append({**{name: row[column] for name, column in EXTRA.items() if column in row},
                             "patient_id": f"{row['olida_id']}_P{k}", "part": row["part"],
                             "finalmeta": float(row["FINALmeta"]), "gene": gene, "key": key,
                             "consequence": consequence, "zygosity": np.array([ZYGOSITY[z] for z in zygosity]),
                             "scores": np.array([scores[gk] for gk in zip(gene, key)]), "sides": candidates,
                             "label": label_candidates(candidates, np.array([gk in inserted for gk in zip(gene, key)]),
                                                       len(inserted))})
    return patients


def write_cohort(path, patients: list[dict], clinvar: dict | None = None) -> None:
    """The cohort file of digate.features.load_cohort."""
    text = h5py.string_dtype()
    cat = lambda name: np.concatenate([p[name] for p in patients])
    offsets = lambda name: np.cumsum([0] + [len(p[name]) for p in patients])
    with h5py.File(path, "w") as f:
        f.attrs["variant_columns"] = list(VARIANT_COLUMNS)
        f.create_dataset("patients/patient_id", data=[p["patient_id"] for p in patients], dtype=text)
        f.create_dataset("patients/part", data=[p["part"] for p in patients], dtype=text)
        f.create_dataset("patients/finalmeta", data=[p["finalmeta"] for p in patients], dtype=np.float64)
        for name in EXTRA:                                   # group as text, the others as small integers
            if name in patients[0]:
                values = [p[name] for p in patients]
                if name == "group":
                    f.create_dataset("patients/group", data=values, dtype=text)
                else:
                    f.create_dataset(f"patients/{name}", data=np.array(values, dtype=np.int8))
        f.create_dataset("patients/var_offsets", data=offsets("key"))
        f.create_dataset("patients/cand_offsets", data=offsets("label"))
        for name in ("gene", "key", "consequence"):
            f.create_dataset(f"variants/{name}", data=cat(name).astype(object), dtype=text)
        f.create_dataset("variants/zygosity", data=cat("zygosity").astype(np.int8))
        f.create_dataset("variants/scores", data=cat("scores").astype(np.float32))
        f.create_dataset("candidates/sides", data=cat("sides").astype(np.int32), compression="gzip")
        f.create_dataset("candidates/label", data=cat("label").astype(np.int8), compression="gzip")
        if clinvar is not None:
            for name in ("key", "gene", "consequence"):
                f.create_dataset(f"clinvar/{name}", data=np.asarray(clinvar[name], dtype=object), dtype=text)
            f.create_dataset("clinvar/label", data=np.asarray(clinvar["label"], dtype=np.int8))
            f.create_dataset("clinvar/scores", data=np.asarray(clinvar["scores"], dtype=np.float32))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Builds a cohort file of simulated patients (module docstring).")
    for name in ("positives", "individuals", "genotypes", "background", "scores"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--clinvar", type=Path, help="ClinVar variants for the pre-training")
    p.add_argument("--parts", nargs="+", default=["F1", "F2", "F3", "F4", "F5"])
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    individuals = read_tsv(args.individuals)
    wanted = {r["sample"] for r in individuals if r["part"] in args.parts and not r["excluded"]}
    genotypes = defaultdict(list)             # only the individuals of the parts asked for
    for r in read_tsv(args.genotypes):
        if r["sample"] in wanted:
            genotypes[r["sample"]].append((r["key"], r["zygosity"]))
    background = {r["key"]: r for r in read_tsv(args.background) if r["eligible"] == "1"}
    number = lambda text: float(text) if text else np.nan
    scores = {(r["gene"], r["key"]): [number(r[c]) for c in VARIANT_COLUMNS] for r in read_tsv(args.scores)}
    patients = build(read_tsv(args.positives), individuals, genotypes, background, scores, args.parts)
    clinvar = None
    if args.clinvar:
        rows = read_tsv(args.clinvar)
        clinvar = {name: [r[name] for r in rows] for name in ("key", "gene", "consequence")}
        clinvar["label"] = np.array([int(r["label"]) for r in rows], dtype=np.int8)
        clinvar["scores"] = np.array([scores[r["gene"], r["key"]] for r in rows], dtype=np.float32)
    write_cohort(args.out, patients, clinvar)
    print(f"{args.out}: {len(patients)} patients, {sum(len(p['label']) for p in patients)} candidates")


if __name__ == "__main__":
    main()
