#!/usr/bin/env python3
"""Trains and evaluates the ablations of DiGate: each one changes one thing and nothing else.

    python scripts/ablations.py train --cohort cohort.h5 --device cuda        # 15 x 5 rounds x 3 seeds = 225 runs
    python scripts/ablations.py evaluate --cohort cohort.h5                   # the tables, against DiGate

Both commands read only the cross-validation parts F1-F5. `train` writes a run per ablation, round and seed under
--runs, in the layout of checkpoints/, and skips a run whose config.json is already there, so it can be stopped and
started again. `evaluate` scores the held-out part of every round with the three seeds of that round, exactly as
DiGate is scored (the mean log score of the seeds, then the listwise normalization over the candidates of a patient),
and writes report.json and tables.md under --out.

The ablations:
  pair features (value 0 and presence bit 0, in training and in inference)
    no_bioldist, no_bpo_sim, no_kg_dist   one of the three features of the gene pair
    no_pair_features                      all three
  architecture
    var_masked_mean   the variant vector is the mean of its valid tokens instead of the zygosity token
    no_pair_head      the score is p(A) p(B); the pair features are not read at all
    no_side_head      the score is p_pair(A, B)
  loss, patient weights and pre-training (stage 2)
    loss_only_listwise, loss_only_bce            one term of the loss alone
    loss_bce_0.25, loss_bce_0.5, loss_bce_2.0    the weight of the BCE term
    no_clinical_weight                           every patient weighs 1, instead of 1 + FINALmeta
    hard_filter_finalmeta1                       trained on the patients with FINALmeta >= 1 only, weighing 1, and
                                                 evaluated on the whole held-out part
    no_pretrain                                  stage 1 skipped

A difference is read against two things: the paired interval, and the floor of GPU non-determinism, which is about
0.002 in FPR@95 (training the same configuration again moves it that much).
"""

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # the repository, when digate is not installed
from digate import metrics as mt                                                            # noqa: E402
from digate.features import BioFeatures, Patient, load_cohort                               # noqa: E402
from digate.predict import CHECKPOINTS, ROUNDS, SEEDS, Ensemble                              # noqa: E402
from digate.train import Options, load_clinvar, run_round, save_run                          # noqa: E402

REFERENCE = "DiGate"
NO_LISTWISE = "no listwise normalization"
ABLATIONS = {
    "no_bioldist": {"network": {"masked_pair_features": ["bioldist"]}},
    "no_bpo_sim": {"network": {"masked_pair_features": ["bpo_sim"]}},
    "no_kg_dist": {"network": {"masked_pair_features": ["kg_dist"]}},
    "no_pair_features": {"network": {"masked_pair_features": ["bioldist", "bpo_sim", "kg_dist"]}},
    "var_masked_mean": {"network": {"variant_pooling": "masked_mean"}},
    "no_pair_head": {"network": {"pair_head": False}},
    "no_side_head": {"network": {"side_head": False}},
    "loss_only_listwise": {"bce_weight": 0.0},
    "loss_only_bce": {"listwise_weight": 0.0},
    "loss_bce_0.25": {"bce_weight": 0.25},
    "loss_bce_0.5": {"bce_weight": 0.5},
    "loss_bce_2.0": {"bce_weight": 2.0},
    "no_clinical_weight": {"clinical_weight": False},
    "hard_filter_finalmeta1": {"min_finalmeta": 1.0, "clinical_weight": False},
    "no_pretrain": {},                       # stage 1 is skipped, the options do not change
}
PAIR_FEATURE_ABLATIONS = ("no_bioldist", "no_bpo_sim", "no_kg_dist", "no_pair_features")
TABLES = {
    "A. Biological networks and circularity": [REFERENCE, *PAIR_FEATURE_ABLATIONS],
    "B. Architecture, loss and pre-training": [REFERENCE, *[n for n in ABLATIONS if n not in PAIR_FEATURE_ABLATIONS],
                                               NO_LISTWISE],
}
# label, decimals, lower is better
SHOWN = (("p1", "FPR@95", 3), ("fp_per_patient", "FP/pt", 0), ("top1", "Top-1", 3), ("top10", "Top-10", 3),
         ("rank_median", "Median rank", 1), ("auc", "ROC-AUC", 3), ("pr_auc", "PR-AUC", 3))
DIFFERENCES = ("p1", "top1", "top10", "rank_median", "auc", "pr_auc")


def options_of(name: str) -> Options:
    """The options of an ablation, the defaults of DiGate for the reference."""
    return Options(**ABLATIONS[name]) if name in ABLATIONS else Options()


def run_dir(runs, name: str, round_name: str, seed: int) -> Path:
    return Path(runs) / name / round_name / f"seed{seed}"


def train_runs(patients: list[Patient], clinvar, runs, device: str, seeds=SEEDS, log=print, names=tuple(ABLATIONS),
               **kwargs) -> int:
    """Every ablation, round and seed that is not already trained; returns how many runs it trained. A run counts as
    trained when its config.json is there, which digate.train writes last."""
    trained = 0
    for name in names:
        for round_name in ROUNDS:
            for seed in seeds:
                if (run_dir(runs, name, round_name, seed) / "config.json").exists():
                    continue
                pretraining = name != "no_pretrain"
                record = {"ablation": name, "round": round_name, "seed": seed}
                model, std, history = run_round(patients, clinvar if pretraining else None, round_name, seed,
                                                pretraining, device=device, options=options_of(name),
                                                log=lambda line: log(json.dumps({**record, **line})), **kwargs)
                save_run(Path(runs) / name, round_name, seed, model, std, history, pretraining, options_of(name))
                trained += 1
                log(json.dumps({**record, "saved": str(run_dir(runs, name, round_name, seed))}))
    return trained


def patient_fields(path, patients: list[Patient]) -> dict:
    """The per-patient values of the cohort file that the evaluation uses, for the patients given, in their order:
    the bootstrap cluster (the group of linked combinations, or the combination itself when the file has no group)
    and whatever of `seen` and the OLIDA sub-scores the file carries."""
    with h5py.File(path, "r") as f:
        stored = {name: (f[f"patients/{name}"].asstr()[()] if name == "group" else f[f"patients/{name}"][()])
                  for name in ("group", "seen", "fam_manual", "stat_meta", "gene_meta") if f"patients/{name}" in f}
        row_of = {pid: i for i, pid in enumerate(f["patients/patient_id"].asstr()[()])}
    rows = [row_of[p.patient_id] for p in patients]
    out = {name: np.asarray(value)[rows] for name, value in stored.items()}
    out["cluster"] = out.get("group", np.array([p.patient_id.rsplit("_P", 1)[0] for p in patients]))
    out["finalmeta"] = np.array([p.finalmeta for p in patients])
    return out


def round_scores(runs, patients: list[Patient], round_name: str, device: str, seeds=SEEDS, names=None) -> dict:
    """{model: (C,)} for the candidates of the patients, in their order: the listwise score of DiGate and of every
    ablation, from the seeds of this round, and DiGate's log score (the reference without the normalization)."""
    scores = {}
    for name in names or [REFERENCE, *ABLATIONS]:
        path = CHECKPOINTS if name == REFERENCE else Path(runs) / name
        ensemble = Ensemble.load(path, rounds=[round_name], seeds=seeds, device=device)
        predictions = ensemble.predict(patients)
        scores[name] = np.concatenate([s["listwise"] for s in predictions])
        if name == REFERENCE:
            scores[NO_LISTWISE] = np.concatenate([s["log_score"] for s in predictions])
    return scores


def build_rounds(cohort, runs, device: str, seeds=SEEDS, names=None) -> list[dict]:
    """One dict per round for digate.metrics.bootstrap: the scores of every model for the candidates of the held-out
    part, their labels, the flag of level L2, their patient, and the per-patient fields of the strata."""
    patients = load_cohort(cohort, BioFeatures.load(), parts=list(ROUNDS.values()))
    rounds = []
    for round_name, part in ROUNDS.items():
        held_out = [p for p in patients if p.part == part]
        if not held_out:
            raise ValueError(f"{cohort}: no patient of part {part}")
        rounds.append({"scores": round_scores(runs, held_out, round_name, device, seeds, names),
                       "label": np.concatenate([p.label for p in held_out]),
                       "l2": np.concatenate([mt.on_causal_pair(p.candidates, p.var_gene, p.label) for p in held_out]),
                       "patient": np.repeat(np.arange(len(held_out)), [len(p.candidates) for p in held_out]),
                       **patient_fields(cohort, held_out)})
    return rounds


def strata_of(rounds: list[dict]) -> dict:
    """{stratum: [(P,) bool per round]}: the patients of every stratum the cohort file allows."""
    out = {"all": [np.ones(len(R["finalmeta"]), dtype=bool) for R in rounds]}
    if all("seen" in R for R in rounds):
        out["unseen"] = [np.asarray(R["seen"]) == 0 for R in rounds]
    if all(all(k in R for k in ("fam_manual", "stat_meta", "gene_meta")) for R in rounds):
        out["FINALmeta_no_var=0"] = [mt.finalmeta_no_var(R["fam_manual"], R["stat_meta"], R["gene_meta"]) < 1
                                     for R in rounds]
    out["FINALmeta=0"] = [np.asarray(R["finalmeta"]) < 1 for R in rounds]
    out["FINALmeta>=1"] = [np.asarray(R["finalmeta"]) >= 1 for R in rounds]
    return out


def evaluate(rounds: list[dict], n_boot: int = 2000, seed: int = 0) -> dict:
    """The report: per stratum the counts, the metrics of every model and the paired differences from DiGate."""
    models = list(rounds[0]["scores"])
    report = {"reference": REFERENCE, "models": models, "ablations": ABLATIONS, "n_boot": n_boot, "seed": seed,
              "tables": TABLES, "strata": {}}
    for stratum, keep in strata_of(rounds).items():
        restricted = [mt.restrict(R, k) for R, k in zip(rounds, keep)]
        result = mt.bootstrap(restricted, n_boot=n_boot, seed=seed)
        report["strata"][stratum] = {
            "patients": [int(k.sum()) for k in keep],
            "causal": [int((np.asarray(R["label"]) == 1).sum()) for R in restricted],
            "clusters": [len(np.unique(R["cluster"])) for R in restricted],
            "metrics": {m: {lv: {mtr: {"value": result["value"][m][lv][mtr], "ci": result["ci"][m][lv][mtr],
                                       "rounds": result["rounds"][m][lv][mtr],
                                       "n_valid": result["n_valid"][m][lv][mtr]}
                                 for mtr in mt.METRICS} for lv in mt.LEVELS} for m in models},
            "differences": {m: mt.compare(result, REFERENCE, m) for m in models if m != REFERENCE}}
    return report


def number(x: float, places: int, signed: bool = False) -> str:
    if not np.isfinite(x):
        return "--"
    return f"{x:+.{places}f}" if signed else f"{x:.{places}f}"


def table(report: dict, models: list, stratum: str, level: str, differences: bool) -> str:
    """One Markdown table: the values of the models, or their paired differences from DiGate."""
    s = report["strata"][stratum]
    keys = [(k, label, p) for k, label, p in SHOWN if not differences or k in DIFFERENCES]
    rows = ["| Model | " + " | ".join(label for _, label, _ in keys) + " |",
            "|---" * (1 + len(keys)) + "|"]
    for m in models:
        if m not in s["metrics"] or (differences and m == report["reference"]):
            continue
        cells = []
        for key, _, places in keys:
            if differences:
                d = s["differences"][m][level][key]
                lo, hi = d["ci"]
                cells.append(f"{number(d['diff'], places, True)} "
                             f"[{number(lo, places, True)}; {number(hi, places, True)}]")
            else:
                cells.append(number(s["metrics"][m][level][key]["value"], places))
        rows.append(f"| {m} | " + " | ".join(cells) + " |")
    return "\n".join(rows) + "\n"


def tables_md(report: dict) -> str:
    """The tables of the ablations: per table the values and the paired differences on L1 over all the patients, then
    the differences in FPR@95 and top-1 in every stratum and on L2."""
    counts = report["strata"]["all"]
    text = ["# Ablations of DiGate",
            "",
            f"Cross-validation (F1--F5), {sum(counts['patients']):,} patients and "
            f"{sum(counts['causal']):,} combinations over "
            f"the five rounds, every candidate of the patient (L1) unless a table says otherwise. Each ablation is "
            f"scored like DiGate: the mean log score of the three seeds of the round that held the patient out, then "
            f"the listwise normalization over the patient's candidates. Differences are the ablation minus DiGate on "
            f"the same {report['n_boot']:,} bootstrap draws of the groups of linked combinations, with 95% percentile "
            f"intervals. Lower is better for FPR@95, FP/pt and the median rank.",
            ""]
    for title, models in report["tables"].items():
        text += [f"## Table {title}", "", "### Values", "", table(report, models, "all", "L1", False), "",
                 "### Paired differences from DiGate", "", table(report, models, "all", "L1", True), ""]
        for stratum in report["strata"]:
            if stratum == "all":
                continue
            s = report["strata"][stratum]
            text += [f"### {stratum}: {sum(s['patients']):,} patients, {sum(s['causal']):,} combinations", "",
                     table(report, models, stratum, "L1", True), ""]
        text += ["### L2, the candidates on the causal gene pair", "",
                 table(report, models, "all", "L2", True), ""]
    return "\n".join(text)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Trains and evaluates the ablations of DiGate (module docstring).")
    p.add_argument("command", choices=("train", "evaluate"))
    p.add_argument("--cohort", type=Path, required=True, help="a cohort file (scripts/build_cohort.py)")
    p.add_argument("--runs", type=Path, default=Path("ablations"), help="where the runs are written and read")
    p.add_argument("--out", type=Path, default=Path("ablations"), help="where report.json and tables.md are written")
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--ablation", nargs="+", default=list(ABLATIONS), choices=list(ABLATIONS),
                   help="only these ablations; all of them by default")
    p.add_argument("--device", default="cpu")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0, help="the seed of the bootstrap")
    args = p.parse_args(argv)
    log = lambda line: print(line, flush=True)
    if args.command == "train":
        patients = load_cohort(args.cohort, BioFeatures.load(), parts=list(ROUNDS.values()))
        trained = train_runs(patients, load_clinvar(args.cohort), args.runs, args.device, tuple(args.seeds), log,
                             tuple(args.ablation))
        print(f"{trained} runs trained now, under {args.runs}")
        return
    rounds = build_rounds(args.cohort, args.runs, args.device, tuple(args.seeds),
                          [REFERENCE, *args.ablation])
    report = evaluate(rounds, args.n_boot, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=1))
    (args.out / "tables.md").write_text(tables_md(report))
    print(f"{args.out / 'report.json'} and {args.out / 'tables.md'}: {len(report['models'])} models, "
          f"{len(report['strata'])} strata")


if __name__ == "__main__":
    main()
