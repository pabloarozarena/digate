#!/usr/bin/env python3
"""The ClinVar set DiGate's variant encoder is pre-trained on (stage 1), before its subsample (clinvar_subsample.py).

ClinVar P/LP (label 1) against B/LB (label 0), review status of at least one star, in the 786 genes of the universe,
with the clinical filter of the patients on the consequence. Left out: every OLIDA variant and every background
variant of the individuals of the Test part.

Input: variant_summary.txt.gz of ClinVar (NCBI FTP, tab_delimited), downloaded by the user into a folder of its own.

Steps (filtered_summary.json counts the rows each one removes):
  1. rows on GRCh38;
  2. in a gene of the universe: the HGNC ID of the row (matched through the Ensembl gene IDs of the 786 genes and the
     HGNC table), otherwise one of its gene symbols;
  3. clinical significance exactly Pathogenic, Likely pathogenic, Pathogenic/Likely pathogenic (label 1) or Benign,
     Likely benign, Benign/Likely benign (label 0): anything else is out (uncertain, conflicting, added terms);
  4. at least one star: criteria provided by one or more submitters without conflicts, expert panel, practice
     guideline;
  5. small variants with VCF alleles: chromosome 1-22, X or Y, A/C/G/T alleles of at most 50 bases (no structural
     variants);
  6. one row per (key, gene); a variant with rows of both labels is left out as conflicting;
  7. out: the keys of the resolved OLIDA variants (olida_full_oligogenic.json and olida_digenic_loci.json) and of the
     rare variants carried by an individual of the Test part (genotypes.tsv and individuals.tsv);
  8. consequence, with background.annotate: VEP on "chrom pos . ref alt . . ." (cached answers first, the others
     through the Ensembl client of common.py, release 116), the most severe term on the canonical transcript of the
     gene; eligible if in ELIGIBLE. --no-vep stops before this step (no network).
Keys come from ClinVar's VCF columns (PositionVCF, ReferenceAlleleVCF, AlternateAlleleVCF). The script stops if a
variant of the set is a variant of a patient of the Test part.

Outputs (dataset/clinvar/)
  filtered.tsv               one row per variant left after step 7: key, gene, chrom, pos, ref, alt, label,
                             clinical_significance, review_status, stars, variation_id, allele_id, n_rows, consequence,
                             eligible (1/0; empty with --no-vep), not_eligible, in_patients (1 if a variant of the
                             simulated patients)
  filtered_summary.json      counts of every step, labels, stars, consequences, genes, overlaps, inputs and code with
                             SHA-256
  logs/clinvar_filter.jsonl  Ensembl calls (common.PipelineLog)

    .venv/bin/python scripts/preprocessing/clinvar_filter.py --summary <dir>/variant_summary.txt.gz --no-vep  # minutes
    .venv/bin/python scripts/preprocessing/clinvar_filter.py --summary <dir>/variant_summary.txt.gz           # VEP
"""

import argparse
import csv
import gzip
import json
import platform
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import h5py

from background import annotate
from common import (DATASET_DIR, ENSEMBL_CACHE, ENSEMBL_RELEASE, FULL_OLIGOGENIC_JSON, OUT_DIR, POSITIVES_JSON,
                    REPO_DIR, Cache, Ensembl, PipelineLog, load_kg_genes, read_tsv, sha256, vkey, write_tsv)

CLINVAR_DIR = DATASET_DIR / "clinvar"
HGNC_TABLE = REPO_DIR / "external" / "bio" / "raw" / "hgnc" / "2026-11-26" / "hgnc_complete_set.txt"
CANDIDATES_H5 = OUT_DIR / "candidates.h5"

PATHOGENIC = {"Pathogenic", "Likely pathogenic", "Pathogenic/Likely pathogenic"}
BENIGN = {"Benign", "Likely benign", "Benign/Likely benign"}
STARS = {"criteria provided, single submitter": 1, "criteria provided, multiple submitters, no conflicts": 2,
         "reviewed by expert panel": 3, "practice guideline": 4}
CHROMOSOMES = {str(i) for i in range(1, 23)} | {"X", "Y"}
MAX_ALLELE = 50
BASES = set("ACGT")
COLUMNS = ("AlleleID", "GeneSymbol", "HGNC_ID", "ClinicalSignificance", "ReviewStatus", "Assembly", "Chromosome",
           "VariationID", "PositionVCF", "ReferenceAlleleVCF", "AlternateAlleleVCF")
OUT_COLUMNS = ("key", "gene", "chrom", "pos", "ref", "alt", "label", "clinical_significance", "review_status", "stars",
               "variation_id", "allele_id", "n_rows", "consequence", "eligible", "not_eligible", "in_patients")


def label_of(significance):
    """1 for P/LP, 0 for B/LB, None for anything else."""
    return 1 if significance in PATHOGENIC else 0 if significance in BENIGN else None


def variant_key(row):
    """(key chrom:pos:ref:alt, None) of a small variant with VCF alleles; (None, reason) otherwise."""
    chrom, pos, ref, alt = (row[c] for c in ("Chromosome", "PositionVCF", "ReferenceAlleleVCF", "AlternateAlleleVCF"))
    if chrom not in CHROMOSOMES:
        return None, "chromosome"
    if not pos.isdigit() or int(pos) < 1 or not ref or not alt or ref == alt or not set(ref + alt) <= BASES:
        return None, "no_vcf_alleles"
    if max(len(ref), len(alt)) > MAX_ALLELE:
        return None, "longer_than_50"
    return f"{chrom}:{int(pos)}:{ref}:{alt}", None


def genes_of(row, by_hgnc, symbols):
    """The universe genes of a row: the gene of its HGNC ID, otherwise those of its symbols (';'-separated)."""
    gene = by_hgnc.get(row["HGNC_ID"])
    if gene:
        return [gene]
    return sorted({s for s in row["GeneSymbol"].split(";") if s in symbols})


def hgnc_ids(genes, table):
    """{HGNC ID: symbol} of the universe genes, through their Ensembl gene IDs; and the symbols without one."""
    with open(table, encoding="utf-8", newline="") as fh:
        of_ensembl = {r["ensembl_gene_id"]: r["hgnc_id"] for r in csv.DictReader(fh, delimiter="\t")
                      if r["ensembl_gene_id"]}
    by_hgnc, missing = {}, []
    for symbol, gene in sorted(genes.items()):
        if gene["id"] in of_ensembl:
            by_hgnc[of_ensembl[gene["id"]]] = symbol
        else:
            missing.append(symbol)
    return by_hgnc, missing


def read_summary(path, by_hgnc, symbols):
    """Steps 1-5: {(key, gene): [rows]}, the Counter of the rows each step removes, and the clinical significances
    left out at step 3 (rows of the universe on GRCh38)."""
    counts, other = Counter(), Counter()
    candidates = defaultdict(list)
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        header = fh.readline().rstrip("\n").lstrip("#").split("\t")
        missing = [c for c in COLUMNS if c not in header]
        if missing:
            raise SystemExit(f"{path}: columns {missing} are not in the header: {header}")
        at = {c: header.index(c) for c in COLUMNS}
        for line in fh:
            values = line.rstrip("\n").split("\t")
            row = {c: values[i] for c, i in at.items()}
            counts["0_rows"] += 1
            if row["Assembly"] != "GRCh38":
                counts["1_not_grch38"] += 1
                continue
            genes = genes_of(row, by_hgnc, symbols)
            if not genes:
                counts["2_not_in_universe"] += 1
                continue
            label = label_of(row["ClinicalSignificance"])
            if label is None:
                counts["3_significance"] += 1
                other[row["ClinicalSignificance"]] += 1
                continue
            stars = STARS.get(row["ReviewStatus"])
            if stars is None:
                counts["4_no_star"] += 1
                continue
            key, why = variant_key(row)
            if key is None:
                counts[f"5_{why}"] += 1
                continue
            for gene in genes:
                candidates[(key, gene)].append({**row, "label": label, "stars": stars})
    return candidates, counts, other


def collapse(candidates, counts):
    """Step 6: one variant per (key, gene), from its row with the most stars (then the smallest VariationID); a
    variant with rows of both labels is counted as conflicting and left out."""
    out = []
    for (key, gene), rows in sorted(candidates.items()):
        if len({r["label"] for r in rows}) > 1:
            counts["6_conflicting_rows"] += 1
            continue
        best = min(rows, key=lambda r: (-r["stars"], int(r["VariationID"]) if r["VariationID"].isdigit() else 0))
        chrom, pos, ref, alt = key.split(":")
        out.append({"key": key, "gene": gene, "chrom": chrom, "pos": pos, "ref": ref, "alt": alt,
                    "label": best["label"], "clinical_significance": best["ClinicalSignificance"],
                    "review_status": best["ReviewStatus"], "stars": best["stars"],
                    "variation_id": best["VariationID"], "allele_id": best["AlleleID"], "n_rows": len(rows)})
    return out


def exclude(variants, olida, test, counts):
    """Step 7: without the OLIDA keys and the keys of the Test individuals' background."""
    kept = []
    for v in variants:
        if v["key"] in olida:
            counts["7_olida"] += 1
        elif v["key"] in test:
            counts["7_test_background"] += 1
        else:
            kept.append(v)
    return kept


def olida_keys():
    """Keys of the resolved OLIDA variants, and the number of unresolved ones (which no key can match)."""
    keys, unresolved = set(), 0
    for path in (FULL_OLIGOGENIC_JSON, POSITIVES_JSON):
        for entry in json.loads(path.read_text()):
            for v in entry["variants"]:
                if v.get("resolved") is True:
                    keys.add(vkey(v))
                elif path == FULL_OLIGOGENIC_JSON:
                    unresolved += 1
    return keys, unresolved


def test_background_keys():
    """Keys of the rare variants carried by an individual of the Test part (eligible or not)."""
    test = {r["sample"] for r in read_tsv(OUT_DIR / "individuals.tsv") if r["part"] == "Test"}
    return {r["key"] for r in read_tsv(OUT_DIR / "genotypes.tsv") if r["sample"] in test}, len(test)


def patient_keys_by_part():
    """{part: keys of the variants of its patients}."""
    with h5py.File(CANDIDATES_H5, "r") as f:
        keys = f["variants/key"].asstr()[()]
        patient, variant = f["patient_variants/patient"][()], f["patient_variants/variant"][()]
    parts = [r["part"] for r in read_tsv(OUT_DIR / "patients.tsv")]
    by_part = defaultdict(set)
    for p, v in zip(patient.tolist(), variant.tolist()):
        by_part[parts[p]].add(str(keys[v]))
    return by_part


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--summary", required=True, type=Path, help="variant_summary.txt.gz of ClinVar")
    p.add_argument("--no-vep", action="store_true", help="stop before the consequence (steps 1-7, no network)")
    p.add_argument("--offline", action="store_true", help="take every Ensembl answer from the cache")
    p.add_argument("--vep-batch", type=int, default=200)
    args = p.parse_args(argv)
    (CLINVAR_DIR / "logs").mkdir(parents=True, exist_ok=True)
    log = PipelineLog(CLINVAR_DIR / "logs" / "clinvar_filter.jsonl")
    api = Ensembl(Cache(ENSEMBL_CACHE), log, offline=args.offline or args.no_vep)
    try:
        release = api.release_info()[0]
        if release != ENSEMBL_RELEASE:
            raise SystemExit(f"Ensembl is at release {release}, the patients were annotated with {ENSEMBL_RELEASE}")
        kg = load_kg_genes()
        genes = api.genes_by_symbol(sorted(kg))
        if sorted(s for s in kg if not genes.get(s)):
            raise SystemExit("genes of the universe unknown to Ensembl")
        by_hgnc, no_hgnc = hgnc_ids(genes, HGNC_TABLE)
        print(f"universe: {len(kg)} genes, {len(by_hgnc)} with an HGNC ID; reading {args.summary}", flush=True)

        candidates, counts, other = read_summary(args.summary, by_hgnc, set(kg))
        variants = collapse(candidates, counts)
        olida, unresolved = olida_keys()
        test, n_test = test_background_keys()
        variants = exclude(variants, olida, test, counts)
        print(f"after steps 1-7: {len(variants)} variants ({dict(Counter(v['label'] for v in variants))})", flush=True)
        if not args.no_vep:
            annotate(variants, genes, api, args.vep_batch)

        by_part = patient_keys_by_part()
        in_patients = set().union(*by_part.values())
        for v in variants:
            v["in_patients"] = int(v["key"] in in_patients)
        if any(v["key"] in by_part["Test"] for v in variants):
            raise SystemExit("a variant of the set is a variant of a Test patient: the exclusions are wrong")
        final = variants if args.no_vep else [v for v in variants if v["eligible"]]
        keys = {v["key"] for v in final}
        common = {k for g in kg.values() for k in g["common"]}
        CLINVAR_DIR.mkdir(parents=True, exist_ok=True)
        write_tsv(CLINVAR_DIR / "filtered.tsv", OUT_COLUMNS, variants)

        summary = {
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "mode": "no_vep (steps 1-7: an upper bound of the set)" if args.no_vep else "vep",
            "ensembl_release": release,
            "steps": dict(sorted(counts.items())),
            "other_significance_top": dict(other.most_common(20)),
            "after_step_7": {"variants": len(variants), "keys": len({v["key"] for v in variants}),
                             "by_label": dict(Counter(v["label"] for v in variants)),
                             "by_stars": dict(sorted(Counter(v["stars"] for v in variants).items()))},
            "set": {"variants": len(final), "keys": len(keys),
                    "by_label": dict(Counter(v["label"] for v in final)),
                    "indels": sum(len(v["ref"]) != len(v["alt"]) for v in final),
                    "genes": len({v["gene"] for v in final}),
                    "keys_in_two_genes": sum(c > 1 for c in Counter(v["key"] for v in final).values())},
            "universe": {"genes": len(kg), "without_hgnc_id": no_hgnc,
                         "without_rows": sorted(set(kg) - {g for _, g in candidates})},
            "exclusions": {"olida_keys": len(olida), "olida_unresolved_variants": unresolved,
                           "test_individuals": n_test, "test_background_keys": len(test)},
            "overlap": {"patients": len(keys & in_patients),
                        "patients_by_part": {p: len(keys & by_part[p]) for p in sorted(by_part)},
                        "common_in_1000g": len(keys & common)},
            "inputs": {str(path): sha256(path) for path in (args.summary, FULL_OLIGOGENIC_JSON, POSITIVES_JSON,
                                                             OUT_DIR / "individuals.tsv", OUT_DIR / "genotypes.tsv",
                                                             OUT_DIR / "patients.tsv", CANDIDATES_H5, HGNC_TABLE)},
            "code": {name: sha256(Path(__file__).parent / name)
                     for name in ("clinvar_filter.py", "background.py", "common.py")},
            "versions": {"python": platform.python_version(), "h5py": h5py.__version__},
        }
        if not args.no_vep:
            summary["set"]["by_consequence"] = dict(Counter(v["consequence"] for v in final).most_common())
            summary["not_eligible"] = dict(Counter(v["not_eligible"] for v in variants if not v["eligible"]))
        (CLINVAR_DIR / "filtered_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps({k: summary[k] for k in ("mode", "steps", "set", "overlap")},
                         indent=2))
    finally:
        log.close()


if __name__ == "__main__":
    sys.exit(main())
