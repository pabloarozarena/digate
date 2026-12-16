#!/usr/bin/env python3
"""Checks of the simulated-patient dataset, and its recipe.

Reads the outputs of positives.py, background.py and patients.py, with the records of the background variants
(background_records.h5), and
  - checks that every patient has exactly one label-1 candidate and that it is its positive; that no individual and
    no group of positives is in two parts; that every individual was admissible for its positive; that every
    inserted and every background variant of the patients passes the clinical filter (and has a complete record);
    that patients.tsv agrees with candidates.h5;
  - reports the consequences and the indel share of the inserted and of the background variants, the candidates per
    patient (percentiles) by level and part, the labels, the use of the individuals.
Any failed check stops the script (exit status 1) after the report is printed.

Outputs (dataset/simulated_patients/)
  checks.json   the checks and the report
  recipe.json   inputs and code with SHA-256, the decisions of the dataset, seeds, versions, outputs with SHA-256, main
                counts, split_sha256 (SHA-256 of the sorted 'sample<TAB>part' lines of the individuals with a part)

    .venv/bin/python scripts/preprocessing/check_dataset.py
"""

import hashlib
import json
import platform
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import openpyxl
import requests

from common import (ELIGIBLE, ENSEMBL_CACHE, ENSEMBL_RELEASE, FULL_OLIGOGENIC_JSON, KG_CACHE, OLIDA_XLSX, OUT_DIR,
                    PED, POSITIVES_JSON, RELATED_INDEX, REPO_DIR, SEED, SEEN_IDS, SPLIT_JSON, WORK_DIR, load_kg_genes,
                    read_tsv, sha256, x_outside_par)

DECISIONS = {
    "test_part": "no model is trained or evaluated on the Test part; building and counting its data is allowed",
    "variants_per_gene": "at most 2 variants per gene", "seen": "seen = OLIDA ID in VarCoPP 2.0's OLIDA 2022 file",
    "shox": "the only positive with SHOX is excluded", "year": "year from the oldest PMID (NCBI E-utilities)",
    "rare": "MAF < 1% over the 2,504 unrelated individuals and in each super-population",
    "consequence": "most severe consequence on the canonical transcript in ELIGIBLE",
    "universe": "the 786 OLIDA genes",
    "olida_carriers": "individuals carrying a whole OLIDA combination are excluded",
    "known_variants": "known pathogenic or OLIDA variants in the background stay",
    "individual_parts": "6 disjoint parts of individuals, stratified by super-population x sex, seed 42",
    "individuals_per_positive": "K = 5", "matching": "random within the part, no ancestry matching",
    "reuse": "individuals may be reused, uses counted",
    "labels": "proper subsets and supersets of the true combination: label -1, excluded from the metrics",
    "levels": "L1 (all candidates) and L2 (the positive's gene pair), no cap"}
OUTPUTS = ("positives.tsv", "individuals.tsv", "background_variants.tsv", "genotypes.tsv", "olida_carriers.tsv",
           "background_records.h5", "patients.tsv", "candidates.h5", "checks.json")
PERCENTILES = (10, 50, 90, 99)


def is_indel(key):
    _, _, ref, alt = key.split(":")
    return len(ref) != len(alt)


def distribution(values):
    values = np.asarray(values)
    if not len(values):
        return {}
    return {**{f"p{q}": float(np.percentile(values, q)) for q in PERCENTILES}, "max": int(values.max()),
            "mean": round(float(values.mean()), 1), "total": int(values.sum())}


def variant_profile(keys, consequence_of):
    keys = list(keys)
    return {"variants": len(keys), "indel_share": round(sum(map(is_indel, keys)) / len(keys), 4) if keys else None,
            "consequences": {c: round(n / len(keys), 4) for c, n in
                             Counter(consequence_of[k] for k in keys).most_common()}}


def split_fingerprint(individuals):
    lines = sorted(f"{r['sample']}\t{r['part']}" for r in individuals if r["part"])
    return hashlib.sha256(("\n".join(lines) + "\n").encode()).hexdigest()


def main():
    failures = []

    def check(name, ok, detail=None):
        if not ok:
            failures.append(name if detail is None else f"{name}: {detail}")
        return bool(ok)

    positives = read_tsv(OUT_DIR / "positives.tsv")
    included = {r["olida_id"]: r for r in positives if r["included"] == "1"}
    individuals = read_tsv(OUT_DIR / "individuals.tsv")
    people = {r["sample"]: r for r in individuals}
    background = {r["key"]: r for r in read_tsv(OUT_DIR / "background_variants.tsv")}
    with h5py.File(OUT_DIR / "background_records.h5", "r") as f:
        resolved = {k for k, ok in zip(f["key"].asstr()[()], f["resolved"][()]) if ok}
    patients = read_tsv(OUT_DIR / "patients.tsv")
    with h5py.File(OUT_DIR / "candidates.h5", "r") as f:
        v_gene, v_key = f["variants/gene"].asstr()[()], f["variants/key"].asstr()[()]
        pv_variant, pv_inserted = f["patient_variants/variant"][()], f["patient_variants/inserted"][()]
        pv_offsets = f["patient_variants/offsets"][()]
        labels, l2, c_offsets = f["candidates/label"][()], f["candidates/l2"][()], f["candidates/offsets"][()]
        sides = np.stack([f[f"candidates/{n}"][()] for n in ("a1", "a2", "b1", "b2")], axis=1)
        c_patient = f["candidates/patient"][()]

    # patients and their single true combination
    check("patients = 5 x included positives", len(patients) == 5 * len(included), len(patients))
    check("candidate offsets cover every patient", len(c_offsets) == len(patients) + 1 and c_offsets[-1] == len(labels))
    check("candidates/patient agrees with the offsets",
          np.array_equal(c_patient, np.repeat(np.arange(len(patients)), np.diff(c_offsets))))
    wrong_true = []
    for i, p in enumerate(patients):
        lo, hi = c_offsets[i], c_offsets[i + 1]
        mine = labels[lo:hi]
        if (mine == 1).sum() != 1 or int(p["n_candidates"]) != hi - lo or int(p["n_candidates_l2"]) != l2[lo:hi].sum() \
                or int(p["first_candidate"]) != lo:
            wrong_true.append(p["patient_id"])
            continue
        row = sides[lo + int(np.flatnonzero(mine == 1)[0])]
        got = {(v_gene[pv_variant[r]], v_key[pv_variant[r]]) for r in row if r >= 0}
        pos = included[p["olida_id"]]
        if got != set(zip(pos["variant_genes"].split(";"), pos["variant_keys"].split(";"))):
            wrong_true.append(p["patient_id"])
    check("one label-1 candidate per patient, equal to its positive", not wrong_true, wrong_true[:10])

    # parts
    part_of_sample = defaultdict(set)
    for p in patients:
        part_of_sample[p["sample"]].add(p["part"])
    check("patients use individuals of their own part",
          all(people[p["sample"]]["part"] == p["part"] for p in patients))
    check("no individual in two parts", all(len(v) == 1 for v in part_of_sample.values()))
    check("no excluded individual used", not any(people[p["sample"]]["excluded"] for p in patients))
    group_parts = defaultdict(set)
    for r in positives:
        group_parts[r["group"]].add(r["part"])
    check("no group of positives in two parts", all(len(v) == 1 for v in group_parts.values()))
    check("patients in the part of their positive", all(included[p["olida_id"]]["part"] == p["part"]
                                                        for p in patients))

    # admissible individuals
    own_keys = defaultdict(set)
    for r in read_tsv(OUT_DIR / "genotypes.tsv"):
        own_keys[r["sample"]].add(r["key"])
    broken = []
    for p in patients:
        pos = included[p["olida_id"]]
        zygosity = dict(zip(pos["variant_keys"].split(";"), pos["zygosities"].split(";")))
        own = own_keys[p["sample"]]
        sites = {tuple(k.split(":")[:2]) for k in own}
        male = any(z == "Hemizygous" for z in zygosity.values())
        female = any(z == "Heterozygous" and x_outside_par(*k.split(":")[:2]) for k, z in zygosity.items())
        if set(zygosity) & own or {tuple(k.split(":")[:2]) for k in zygosity} & sites \
                or (male and p["sex"] != "M") or (female and p["sex"] != "F"):
            broken.append(p["patient_id"])
    check("individuals admissible (not a carrier, no rare variant at the same position, sex)", not broken, broken[:10])

    # clinical filter
    common = {k for g in load_kg_genes().values() for k in g["common"]}
    inserted_keys = {k for r in included.values() for k in r["variant_keys"].split(";")}
    inserted_consequence = {k: c for r in included.values()
                            for k, c in zip(r["variant_keys"].split(";"), r["consequences"].split(";"))}
    check("inserted variants pass the filter", all(inserted_consequence[k] in ELIGIBLE and k not in common
                                                   for k in inserted_keys))
    background_rows = [r for r in range(len(pv_variant)) if not pv_inserted[r]]
    background_keys = {v_key[pv_variant[r]] for r in background_rows}
    check("background variants of the patients pass the filter and have a record",
          all(background[k]["eligible"] == "1" and k in resolved for k in background_keys))
    check("inserted rows are the positive's variants", all(
        {v_key[pv_variant[r]] for r in range(pv_offsets[i], pv_offsets[i + 1]) if pv_inserted[r]} ==
        set(included[p["olida_id"]]["variant_keys"].split(";")) for i, p in enumerate(patients)))

    # report
    by_part = defaultdict(list)
    for i, p in enumerate(patients):
        by_part[p["part"]].append(i)
    n_l1 = np.diff(c_offsets)
    n_l2 = np.array([int(p["n_candidates_l2"]) for p in patients])
    uses = Counter(int(r["n_uses"]) for r in individuals if r["part"])
    report = {
        "positives": {"rows": len(positives), "included": len(included),
                      "included_by_part": dict(sorted(Counter(r["part"] for r in included.values()).items())),
                      "unseen_by_part": dict(sorted(Counter(r["part"] for r in included.values()
                                                            if r["seen"] == "0").items()))},
        "individuals": {"unrelated": len(individuals),
                        "excluded_olida_carriers": sum(bool(r["excluded"]) for r in individuals),
                        "by_part": dict(sorted(Counter(r["part"] for r in individuals if r["part"]).items())),
                        "used": sum(1 for r in individuals if r["n_uses"] not in ("", "0")),
                        "uses": dict(sorted(uses.items()))},
        "background": {"rare": len(background), "eligible": sum(r["eligible"] == "1" for r in background.values()),
                       "eligible_with_record": len(resolved)},
        "patients": {"total": len(patients), "by_part": {k: len(v) for k, v in sorted(by_part.items())}},
        "inserted_vs_background": {
            "inserted": variant_profile(inserted_keys, inserted_consequence),
            "background_in_patients": variant_profile(background_keys, {k: background[k]["consequence"]
                                                                        for k in background_keys}),
            "background_variants_per_patient": distribution([int(p["n_background"]) for p in patients])},
        "candidates_per_patient": {
            "L1": {"all": distribution(n_l1), **{k: distribution(n_l1[v]) for k, v in sorted(by_part.items())}},
            "L2": {"all": distribution(n_l2), **{k: distribution(n_l2[v]) for k, v in sorted(by_part.items())}}},
        "labels": {"L1": {str(k): int(n) for k, n in zip(*np.unique(labels, return_counts=True))},
                   "L2": {str(k): int(n) for k, n in zip(*np.unique(labels[l2], return_counts=True))}},
        "failures": failures}
    (OUT_DIR / "checks.json").write_text(json.dumps(report, indent=2) + "\n")

    inputs = {"positives": POSITIVES_JSON, "olida_export": OLIDA_XLSX, "split": SPLIT_JSON, "seen_ids": SEEN_IDS,
              "olida_full_oligogenic": FULL_OLIGOGENIC_JSON, "kg_ped": PED, "kg_related": RELATED_INDEX,
              "kg_cache": KG_CACHE, "ensembl_cache": ENSEMBL_CACHE, "ncbi_cache": WORK_DIR / "ncbi_cache.sqlite",
              "record_cache": WORK_DIR / "background_cache.sqlite"}
    recipe = {
        "written": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "inputs": {k: {"path": str(p.relative_to(REPO_DIR)), "sha256": sha256(p)} for k, p in inputs.items()},
        "code": {p.name: sha256(p) for p in sorted(Path(__file__).resolve().parent.glob("*.py"))},
        "decisions": DECISIONS,
        "seeds": {"split": SEED, "matching": f"random.Random(f'{SEED}:{{olida_id}}').sample(sorted(admissible), 5)"},
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "h5py": h5py.__version__,
                     "openpyxl": openpyxl.__version__, "requests": requests.__version__,
                     "ensembl_release": ENSEMBL_RELEASE},
        "outputs": {name: {"sha256": sha256(OUT_DIR / name)} for name in OUTPUTS},
        "split_sha256": split_fingerprint(individuals),
        "counts": {"positives_included": len(included), "individuals_in_parts": sum(1 for r in individuals
                                                                                   if r["part"]),
                   "eligible_background_variants": len(resolved), "patients": len(patients),
                   "candidates_l1": int(n_l1.sum()), "candidates_l2": int(n_l2.sum())},
        "checks_passed": not failures}
    (OUT_DIR / "recipe.json").write_text(json.dumps(recipe, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if failures:
        print("FAILED CHECKS:\n  " + "\n  ".join(failures))
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
