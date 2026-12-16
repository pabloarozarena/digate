#!/usr/bin/env python3
"""The subsample of the ClinVar set that DiGate's variant encoder is pre-trained on (stage 1): scheme M, P/LP and B/LB
matched 1:1 on the consequence.

From the eligible variants of dataset/clinvar/filtered.tsv (clinvar_filter.py, the run with VEP: its summary must say
so, and its count must match the table), P/LP and B/LB get the same quota of every ELIGIBLE consequence, at most the
smaller of their two counts, so that neither the consequence nor the presence pattern of the protein scores it
implies tells the classes apart. Every consequence other than missense gets that maximum and missense fills each
class up to target / 2 (a target below the non-missense maxima shares them in proportion). Within a (label,
consequence) stratum the variants are drawn by gene: one per gene when the quota covers the genes, the rest in
proportion to the gene sizes (largest remainders, ties by gene name), each class with random.Random("<seed>:<label>").

Stops, before writing anything, when a count does not add up: a summary of --no-vep, a table that differs from its
summary, a subsample whose two classes differ on a consequence, a variant of the subsample in a patient of the Test
part.

Outputs (dataset/clinvar/)
  subsample.tsv            the subsample, labels included (the columns of filtered.tsv): the --clinvar table of
                           scripts/build_cohort.py
  subsample_summary.json   parameters, scheme and quotas, coverage of genes and consequences, inputs, code and outputs
                           with SHA-256

    .venv/bin/python scripts/preprocessing/clinvar_subsample.py --target 43512 [--seed 42]
"""

import argparse
import json
import platform
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import h5py

from common import DATASET_DIR, OUT_DIR, SEED, read_tsv, sha256, write_tsv

CLINVAR_DIR = DATASET_DIR / "clinvar"
CHROMOSOME_ORDER = {**{str(i): i for i in range(1, 23)}, "X": 23, "Y": 24}
MISSENSE = "missense_variant"


def allocate(sizes, n):
    """Variants drawn from each stratum: all of them if n covers them; else one per stratum and the rest in
    proportion to sizes - 1 when n reaches the number of strata, plain proportions otherwise. Largest remainders,
    ties by stratum order. sizes: {stratum: size}, in a fixed order."""
    total = sum(sizes.values())
    if n >= total:
        return dict(sizes)
    floor = 1 if n >= len(sizes) else 0
    base = {s: floor for s in sizes}
    capacity = {s: size - floor for s, size in sizes.items()}
    extra, room = n - floor * len(sizes), sum(capacity.values())
    shares = {s: extra * c / room for s, c in capacity.items()}
    out = {s: base[s] + int(shares[s]) for s in sizes}
    left = n - sum(out.values())
    for s in sorted(sizes, key=lambda s: -(shares[s] - int(shares[s])))[:left]:   # stable: ties keep stratum order
        out[s] += 1
    if any(out[s] > sizes[s] for s in sizes) or sum(out.values()) != n:
        raise ValueError("allocation beyond a stratum or not adding up")
    return out


def quotas(rows, target):
    """{consequence: rows per class}, the same for P/LP and B/LB and at most the smaller of their two counts (scheme
    M): every consequence but missense at that maximum, missense filling each class up to target // 2. When
    target // 2 is below the non-missense maxima, the maxima are shared in proportion (allocate)."""
    counts = Counter((r["label"], r["consequence"]) for r in rows)
    cap = {c: min(counts[("1", c)], counts[("0", c)]) for c in sorted({c for _, c in counts})}
    per_class = min(target // 2, sum(cap.values()))
    fixed = sum(n for c, n in cap.items() if c != MISSENSE)
    if per_class >= fixed:
        return {c: per_class - fixed if c == MISSENSE else n for c, n in cap.items()}
    return {c: 0 for c in cap} | allocate({c: n for c, n in cap.items() if n}, per_class)


def stratified(rows, n, rng):
    """n of the rows of one (label, consequence) stratum, drawn by gene with allocate()."""
    genes = defaultdict(list)
    for r in rows:
        genes[r["gene"]].append(r)
    order = sorted(genes)
    counts = allocate({g: len(genes[g]) for g in order}, n)
    chosen = []
    for g in order:
        chosen += rng.sample(sorted(genes[g], key=lambda r: r["key"]), counts[g])
    return chosen


def subsample(rows, target, seed):
    """({label: rows}, quotas): for every consequence the same number of P/LP and B/LB rows (quotas()), drawn by gene
    within each (label, consequence) with random.Random("<seed>:<label>")."""
    quota = quotas(rows, target)
    strata = defaultdict(list)
    for r in rows:
        strata[(r["label"], r["consequence"])].append(r)
    chosen = {}
    for label in ("1", "0"):
        rng = random.Random(f"{seed}:{label}")
        chosen[label] = [r for c in quota for r in stratified(strata[(label, c)], quota[c], rng)]
    return chosen, quota


def check_matched(chosen):
    """Stops unless the two classes have the same number of rows of every consequence."""
    counts = {label: Counter(r["consequence"] for r in rows) for label, rows in chosen.items()}
    if counts["1"] != counts["0"]:
        raise SystemExit(f"the classes of the subsample differ on the consequences: {counts}")


def keys_of_test_patients(candidates_h5, patients_tsv):
    """Keys of the variants of the patients of the Test part."""
    with h5py.File(candidates_h5, "r") as f:
        keys = f["variants/key"].asstr()[()]
        patient, variant = f["patient_variants/patient"][()], f["patient_variants/variant"][()]
    parts = [r["part"] for r in read_tsv(patients_tsv)]
    return {str(keys[v]) for p, v in zip(patient.tolist(), variant.tolist()) if parts[p] == "Test"}


def position(key):
    chrom, pos, ref, alt = key.split(":")
    return CHROMOSOME_ORDER.get(chrom, 99), int(pos), ref, alt


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--target", type=int, required=True,
                   help="variants of the subsample (DiGate: 43512, the matched maximum)")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--clinvar-dir", type=Path, default=CLINVAR_DIR)
    p.add_argument("--patients-dir", type=Path, default=OUT_DIR)
    args = p.parse_args(argv)
    summary_json, table = args.clinvar_dir / "filtered_summary.json", args.clinvar_dir / "filtered.tsv"
    candidates_h5, patients_tsv = args.patients_dir / "candidates.h5", args.patients_dir / "patients.tsv"

    clinvar_summary = json.loads(summary_json.read_text())
    if clinvar_summary["mode"] != "vep":
        raise SystemExit(f"{summary_json} comes from a run without VEP: wait for the run with VEP")
    table_rows = read_tsv(table)
    eligible = [r for r in table_rows if r["eligible"] == "1"]
    if len(eligible) != clinvar_summary["set"]["variants"]:
        raise SystemExit(f"{table} has {len(eligible)} eligible rows, its summary {clinvar_summary['set']['variants']}")
    chosen, quota = subsample(eligible, args.target, args.seed)
    check_matched(chosen)
    sample = chosen["1"] + chosen["0"]
    test = keys_of_test_patients(candidates_h5, patients_tsv)
    in_test = sum(r["key"] in test for r in sample)
    if in_test:
        raise SystemExit(f"{in_test} variants of the subsample are variants of a Test patient")

    columns = list(table_rows[0]) if table_rows else []
    subsample_tsv = args.clinvar_dir / "subsample.tsv"
    write_tsv(subsample_tsv, columns, sorted(sample, key=lambda r: (position(r["key"]), r["gene"])))

    def coverage(selected):
        return {"variants": len(selected), "genes": len({r["gene"] for r in selected}),
                "by_consequence": dict(Counter(r["consequence"] for r in selected).most_common())}

    summary = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "parameters": {"target": args.target, "seed": args.seed},
        "scheme": {"name": "M",
                   "matching": "P/LP and B/LB get the same quota of every consequence, at most the smaller of their "
                               "two counts; every consequence but missense at that maximum, missense fills each class",
                   "strata": "gene within (label, consequence): one per gene when the quota allows, then in "
                             "proportion to the gene sizes",
                   "subsample_rng": f"random.Random('{args.seed}:<label>')"},
        "clinvar": {"eligible": {label: coverage([r for r in eligible if r["label"] == label]) for label in ("1", "0")},
                    "quota_by_consequence": quota, "per_class": sum(quota.values()),
                    "subsample": {label: coverage(chosen[label]) for label in ("1", "0")},
                    "genes": len({r["gene"] for r in sample}),
                    "in_patients": sum(r["in_patients"] == "1" for r in sample), "in_test_patients": in_test},
        "inputs": {str(path): sha256(path) for path in (summary_json, table, candidates_h5, patients_tsv)},
        "code": {name: sha256(path) for name, path in (("clinvar_subsample.py", Path(__file__)),
                                                        ("common.py", Path(__file__).parent / "common.py"))},
        "outputs": {str(subsample_tsv): sha256(subsample_tsv)},
        "versions": {"python": platform.python_version(), "h5py": h5py.__version__},
    }
    (args.clinvar_dir / "subsample_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["clinvar"], indent=2))


if __name__ == "__main__":
    sys.exit(main())
