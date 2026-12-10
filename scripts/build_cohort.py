#!/usr/bin/env python3
"""Builds a cohort file of simulated patients (the format digate.features.load_cohort reads) from OLIDA and
1000 Genomes.

A simulated patient is a 1000 Genomes individual whose own rare variants receive the variants of one OLIDA digenic
combination (the positive). This script makes the patients from five tables; the steps that produce the tables are
described below but not reimplemented here.

    python scripts/build_cohort.py --positives positives.tsv --individuals individuals.tsv \
        --genotypes genotypes.tsv --background background_variants.tsv --scores scores.tsv \
        [--clinvar clinvar.tsv] [--parts F1 F2 F3 F4 F5] --out cohort.h5

Input tables (tab-separated, with a header; lists inside a field are joined by ";"):

  positives.tsv    one row per OLIDA digenic combination: olida_id; variant_genes, variant_keys, zygosities,
                   consequences (parallel lists, one item per variant); FINALmeta (OLIDA evidence score, >= 0); part
                   (F1-F5 or Test); included (1 = used). Keys are chrom:pos:ref:alt on GRCh38, normalized, no "chr".
  individuals.tsv  sample, sex (M/F), excluded (non-empty = never used: the individual carries a whole OLIDA
                   combination), part
  genotypes.tsv    sample, key, zygosity (Heterozygous/Homozygous/Hemizygous): every rare variant of every individual
  background_variants.tsv   key, gene, consequence, eligible (1 = passes the clinical filter)
  scores.tsv       gene, key and the raw scores of every variant of the patients (and of clinvar.tsv):
                   am_pathogenicity, esm_llr_masked, esm_site_entropy, esm_pllr, spliceai_ds_max, cadd_raw; an empty
                   field (or NaN) where a tool gives no score
  clinvar.tsv      (optional, for the pre-training) key, gene, label (1 P/LP, 0 B/LB), consequence

How the study made them (see the README):
  1. OLIDA digenic combinations, each variant resolved on GRCh38 with Ensembl VEP (consequence on the canonical
     transcript). A combination is used if it has at most two variants per gene, none of them common in 1000 Genomes,
     and all of them with a protein-altering or splice consequence (ELIGIBLE below). Combinations that share a gene
     pair or a variant form a group; groups are split into the parts, so that no group spans two.
  2. The 2,504 unrelated individuals of the 1000 Genomes high-coverage release, split into Test and F1-F5 by
     super-population and sex; an individual that carries a whole OLIDA combination is excluded.
  3. Their rare variants (allele frequency < 1% overall and in every super-population) in the coding exons
     (+-20 bp) of the canonical transcripts of the 786 genes; eligible = consequence in ELIGIBLE.
  4. Scores: AlphaMissense (Cheng et al., 2023), ESM2 650M (masked-marginal log-likelihood ratio, entropy at the
     site, pseudo-log-likelihood ratio), SpliceAI (maximum delta score), CADD GRCh38-v1.6 raw score.

What this script does, exactly as the study did:
  - Each used positive of the parts asked for gets K = 5 individuals of its own part, drawn with
    random.Random(f"42:{olida_id}").sample(sorted(admissible individuals), 5). An individual is admissible if it is
    not excluded, carries none of the positive's variants, has no rare variant at the position of one of them, and
    is male if the positive has a hemizygous variant, female if it has a heterozygous one on chrX outside the PARs.
    An individual may serve several positives.
  - Patient <olida_id>_P<k> = the individual's eligible rare variants + the positive's variants with their
    zygosity, sorted by (gene, key).
  - Candidates: for every gene pair A < B of the patient, every subset of 1-2 variants of A with every subset of 1-2
    variants of B. Label 1: exactly the positive's variants; -1: a proper subset of them, or all of them plus others
    (left out of training and of the metrics); 0: any other candidate.
Patients are written in the order of positives.tsv, then of the draw. Only the genotypes of individuals in the parts
asked for are read.
"""

import argparse
import csv
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # the repository, when digate is not installed
from digate.features import VARIANT_COLUMNS, ZYGOSITY, enumerate_candidates  # noqa: E402

K, SEED = 5, 42
CV_PARTS = ("F1", "F2", "F3", "F4", "F5")
PAR = ((10001, 2781479), (155701383, 156030895))     # pseudo-autosomal regions of chrX, GRCh38
ELIGIBLE = frozenset({"missense_variant", "stop_gained", "frameshift_variant", "stop_lost", "start_lost",
                      "inframe_insertion", "inframe_deletion", "protein_altering_variant", "splice_acceptor_variant",
                      "splice_donor_variant", "splice_donor_5th_base_variant"})


def read_tsv(path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def position(key: str) -> tuple[str, int]:
    chrom, pos, _, _ = key.split(":")
    return chrom, int(pos)


def x_outside_par(key: str) -> bool:
    chrom, pos = position(key)
    return chrom == "X" and not any(a <= pos <= b for a, b in PAR)


def positive_variants(row: dict) -> list[tuple[str, str, str, str]]:
    """[(gene, key, zygosity, consequence)] of a row of positives.tsv."""
    fields = [row[c].split(";") for c in ("variant_genes", "variant_keys", "zygosities", "consequences")]
    if len({len(f) for f in fields}) != 1:
        raise ValueError(f"{row['olida_id']}: lists of different lengths")
    return list(zip(*fields))


def required_sex(positive) -> str | None:
    """'M' if a variant is hemizygous, 'F' if one is heterozygous on chrX outside the PARs, else None."""
    male = any(z == "Hemizygous" for _, _, z, _ in positive)
    female = any(z == "Heterozygous" and x_outside_par(key) for _, key, z, _ in positive)
    if male and female:
        raise ValueError("a positive needs both a male and a female individual")
    return "M" if male else "F" if female else None


def admissible(sex: str, keys: set, positions: set, positive) -> bool:
    """Whether an individual (its sex, the keys and positions of all its rare variants) may receive a positive."""
    positive_keys = {key for _, key, _, _ in positive}
    if positive_keys & keys or {position(k) for k in positive_keys} & positions:
        return False
    needed = required_sex(positive)
    return needed is None or sex == needed


def draw(olida_id: str, pool: list[str], k: int = K, seed: int = SEED) -> list[str]:
    """The k individuals of a positive: a seeded sample of the sorted admissible individuals."""
    pool = sorted(pool)
    if len(pool) < k:
        raise SystemExit(f"{olida_id}: only {len(pool)} admissible individuals, {k} needed")
    return random.Random(f"{seed}:{olida_id}").sample(pool, k)


def candidate_labels(candidates: np.ndarray, in_positive: np.ndarray, size: int) -> np.ndarray:
    """1: the candidate is exactly the positive's `size` variants; -1: a proper subset of them, or all of them plus
    others; 0: anything else. in_positive marks the patient's variants (by gene and key) that come from the positive."""
    used = candidates >= 0
    n = used.sum(1)
    hits = (in_positive[np.maximum(candidates, 0)] & used).sum(1)
    return np.select([hits == 0, hits == n], [0, np.where(n == size, 1, -1)], np.where(hits == size, -1, 0))


def build(positives, individuals, genotypes, background, scores, parts, k: int = K, seed: int = SEED) -> list[dict]:
    """The patients of the used positives of `parts`. genotypes: {sample: [(key, zygosity)]}; background: {key: row
    of background_variants.tsv} of the eligible variants; scores: {(gene, key): (6,) raw scores}."""
    people = {r["sample"]: r for r in individuals}
    keys_of = {s: {key for key, _ in genotypes.get(s, [])} for s in people}
    positions_of = {s: {position(key) for key in keys} for s, keys in keys_of.items()}
    by_part = defaultdict(list)
    for s, r in sorted(people.items()):
        if r["part"] and not r["excluded"]:
            by_part[r["part"]].append(s)
    patients = []
    for row in positives:
        if row["included"] != "1" or row["part"] not in parts:
            continue
        positive = positive_variants(row)
        finalmeta = float(row["FINALmeta"])
        if not finalmeta >= 0:
            raise ValueError(f"{row['olida_id']}: FINALmeta must be a number >= 0")
        pool = [s for s in by_part[row["part"]]
                if admissible(people[s]["sex"], keys_of[s], positions_of[s], positive)]
        for n, sample in enumerate(draw(row["olida_id"], pool, k, seed), 1):
            own = [(background[key]["gene"], key, z, background[key]["consequence"])
                   for key, z in genotypes.get(sample, []) if key in background]
            variants = sorted(own + positive, key=lambda v: (v[0], v[1]))
            gene, key, zygosity, consequence = (list(x) for x in zip(*variants))
            if set(consequence) - ELIGIBLE:
                raise ValueError(f"{row['olida_id']}: consequences outside ELIGIBLE: {set(consequence) - ELIGIBLE}")
            missing = [gk for gk in zip(gene, key) if gk not in scores]
            if missing:
                raise ValueError(f"scores.tsv: no row for {missing[:5]}")
            candidates = enumerate_candidates(gene, key)
            positive_items = {(g, kk) for g, kk, _, _ in positive}
            in_positive = np.array([gk in positive_items for gk in zip(gene, key)])
            patients.append({"patient_id": f"{row['olida_id']}_P{n}", "part": row["part"], "finalmeta": finalmeta,
                             "gene": gene, "key": key, "consequence": consequence,
                             "zygosity": np.array([ZYGOSITY[z] for z in zygosity], np.int8),
                             "scores": np.array([scores[gk] for gk in zip(gene, key)], np.float32).reshape(-1, 6),
                             "sides": candidates.astype(np.int32),
                             "label": candidate_labels(candidates, in_positive, len(positive_items)).astype(np.int8)})
    return patients


def write_cohort(path, patients: list[dict], clinvar: dict | None = None) -> None:
    """The cohort file of digate.features.load_cohort."""
    text = h5py.string_dtype("utf-8")
    cat = lambda name: np.concatenate([p[name] for p in patients]) if patients else np.zeros(0)
    offsets = lambda name: np.concatenate([[0], np.cumsum([len(p[name]) for p in patients])]).astype(np.int64)
    with h5py.File(path, "w") as f:
        f.attrs["variant_columns"] = list(VARIANT_COLUMNS)
        f.create_dataset("patients/patient_id", data=[p["patient_id"] for p in patients], dtype=text)
        f.create_dataset("patients/part", data=[p["part"] for p in patients], dtype=text)
        f.create_dataset("patients/finalmeta", data=np.array([p["finalmeta"] for p in patients], np.float64))
        f.create_dataset("patients/var_offsets", data=offsets("key"))
        f.create_dataset("patients/cand_offsets", data=offsets("label"))
        for name in ("gene", "key", "consequence"):
            f.create_dataset(f"variants/{name}", data=[x for p in patients for x in p[name]], dtype=text)
        f.create_dataset("variants/zygosity", data=cat("zygosity").astype(np.int8))
        f.create_dataset("variants/scores", data=cat("scores").astype(np.float32).reshape(-1, 6))
        f.create_dataset("candidates/sides", data=cat("sides").astype(np.int32).reshape(-1, 4), compression="gzip")
        f.create_dataset("candidates/label", data=cat("label").astype(np.int8), compression="gzip")
        if clinvar is not None:
            for name in ("key", "gene", "consequence"):
                f.create_dataset(f"clinvar/{name}", data=list(clinvar[name]), dtype=text)
            f.create_dataset("clinvar/label", data=np.asarray(clinvar["label"], np.int8))
            f.create_dataset("clinvar/scores", data=np.asarray(clinvar["scores"], np.float32).reshape(-1, 6))


def read_scores(path) -> dict[tuple[str, str], tuple[float, ...]]:
    """{(gene, key): raw scores in the order of VARIANT_COLUMNS}, NaN for an empty field."""
    number = lambda text: float(text) if text.strip() else float("nan")
    out = {}
    for r in read_tsv(path):
        if (r["gene"], r["key"]) in out:
            raise ValueError(f"{path}: ({r['gene']}, {r['key']}) on two rows")
        out[r["gene"], r["key"]] = tuple(number(r[c]) for c in VARIANT_COLUMNS)
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for name in ("positives", "individuals", "genotypes", "background", "scores"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--clinvar", type=Path, help="ClinVar variants for the pre-training (clinvar/ of the cohort)")
    p.add_argument("--parts", nargs="+", default=list(CV_PARTS), help="the parts whose patients are built")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    individuals = read_tsv(args.individuals)
    samples = {r["sample"] for r in individuals if r["part"] in args.parts and not r["excluded"]}
    genotypes = defaultdict(list)
    for r in read_tsv(args.genotypes):
        if r["sample"] in samples:
            genotypes[r["sample"]].append((r["key"], r["zygosity"]))
    background = {r["key"]: r for r in read_tsv(args.background) if r["eligible"] == "1"}
    scores = read_scores(args.scores)
    patients = build(read_tsv(args.positives), individuals, genotypes, background, scores, set(args.parts))
    clinvar = None
    if args.clinvar:
        rows = read_tsv(args.clinvar)
        clinvar = {name: [r[name] for r in rows] for name in ("key", "gene", "consequence")}
        clinvar["label"] = [int(r["label"]) for r in rows]
        clinvar["scores"] = [scores[r["gene"], r["key"]] for r in rows]
    write_cohort(args.out, patients, clinvar)
    counts = Counter(p["part"] for p in patients)
    print(f"{args.out}: {len(patients)} patients ({dict(sorted(counts.items()))}), "
          f"{sum(len(p['label']) for p in patients)} candidates"
          + (f", {len(clinvar['key'])} ClinVar variants" if clinvar else ""))


if __name__ == "__main__":
    main()
