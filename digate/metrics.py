"""Metrics of the candidates of the simulated patients and their paired cluster bootstrap. A higher score means a
candidate more likely to be the causal combination; any transform that keeps the order within a patient, such as the
listwise normalization, gives the same metrics for top-k and the rank, and a different FPR@95.

Levels. L1: every candidate of a patient with label 0 or 1 (label -1, a subset or a superset of the causal
combination, is left out). L2: the candidates on the gene pair of the causal combination, in the patients where that
pair holds at least one candidate labelled 0; in the other patients the ranking there is decided before any score.

Metrics, computed in every round and then averaged over the rounds, never one metric over candidates of different
rounds. With n+ causal candidates at the level, the threshold tau is the score of the k-th highest of them,
k = ceil(0.95 n+); the causal candidate of a patient has `above` negatives scoring more than it and `tied` negatives
scoring exactly as much.

    p1              FPR@95: the share of the negatives scoring at least tau (a tie with tau counts as called)
    top1, top10     the share of patients whose causal candidate is among their first k, counting a patient as
                    min(1, max(0, (k - above) / (tied + 1))), its expectation over random orders of the ties
    rank_median     the median over the patients of the rank of the causal candidate, 1 + above + tied / 2 (its
                    expectation over random orders of the ties); the mean of the two middle patients when even
    fp_per_patient  the negatives scoring at least tau, over the patients with a causal candidate at the level
    auc             ROC-AUC: the pairs of a causal and a negative candidate with s+ > s-, plus half of those with
                    s+ = s-, over n+ n-
    pr_auc          average precision: over the distinct scores of the causal candidates, the recall each one adds
                    times the precision at that score, with tied candidates entering together

p1, fp_per_patient, auc and pr_auc are NaN without a causal or a negative candidate, the others without a causal one.

Bootstrap. In every round the clusters of patients given (the groups of combinations that share a gene pair or a
variant: the independent units of the split) are drawn with replacement, as many as there are. The same draws serve
every model and level, so the differences between models are paired. A draw weighs every cluster by its multiplicity
and gives exactly the metric of the patients repeated that many times, the median included; its value is the mean over
the rounds. The observed value is the draw with every multiplicity 1. Intervals are 95% percentile intervals of the
draws; a draw where a metric is undefined is left out and counted (n_valid).

Strata. restrict() keeps the patients of a stratum with their candidates; metrics, threshold and draws are then
computed on those patients alone. finalmeta_no_var() recomputes OLIDA's evidence score without its variant-level
part, for the control of circularity: a stratum where the evidence of a combination owes nothing to its variants.
"""

import math

import numpy as np

LEVELS = ("L1", "L2")
TOP_K = (1, 10)
METRICS = ("p1", *(f"top{k}" for k in TOP_K), "rank_median", "fp_per_patient", "auc", "pr_auc")
TARGET = 0.95       # the sensitivity at which the threshold is set

# OLIDA's decision trees (Nachtegael et al., Database 2022) as its export applies them: FUNmeta from (GENEmeta,
# VARmeta) and FINALmeta from (FAMmanual, STATmeta, FUNmeta). With VARmeta = 0, FUNmeta is 1 for GENEmeta 3 and 0
# otherwise. FINAL_TREE gives FINALmeta for FUNmeta 0 and 1; the cells the export never shows, (3, 0, *), (3, 1, 0)
# and (3, 2, *), follow the rule of every cell it does show with FAMmanual 3:
# FINAL(3, s, u) = min(3, FINAL(2, s, u) + 1).
FUN_WITHOUT_VAR = (0, 0, 0, 1)      # by GENEmeta 0-3
FINAL_TREE = {                      # (FAMmanual, STATmeta) -> (FINALmeta with FUNmeta 0, with FUNmeta 1)
    (0, 0): (0, 0), (0, 1): (0, 0), (0, 2): (0, 1),
    (1, 0): (0, 0), (1, 1): (0, 1), (1, 2): (0, 1),
    (2, 0): (0, 1), (2, 1): (0, 1), (2, 2): (1, 2),
    (3, 0): (1, 2), (3, 1): (1, 2), (3, 2): (2, 3),
}


def on_causal_pair(candidates, var_gene, label) -> np.ndarray:
    """Whether each candidate of a patient is on the gene pair of its causal combination: the flag of level L2. All
    False for a patient without a causal candidate."""
    candidates, var_gene, label = np.asarray(candidates), np.asarray(var_gene), np.asarray(label)
    genes = np.stack([var_gene[candidates[:, 0]], var_gene[candidates[:, 2]]], 1)
    causal = genes[label == 1]
    return (genes == causal[0]).all(1) if len(causal) else np.zeros(len(candidates), dtype=bool)


def level_mask(label, l2, patient, level: str) -> np.ndarray:
    """The candidates evaluated at a level (module docstring)."""
    label, l2, patient = np.asarray(label), np.asarray(l2, dtype=bool), np.asarray(patient)
    keep = label >= 0
    if level == "L1":
        return keep
    if level != "L2":
        raise ValueError(f"level must be one of {LEVELS}, got {level!r}")
    on_pair = keep & l2
    n = int(patient.max()) + 1 if len(patient) else 0
    has_causal = np.bincount(patient[on_pair & (label == 1)], minlength=n) > 0
    has_rival = np.bincount(patient[on_pair & (label == 0)], minlength=n) > 0
    return on_pair & (has_causal & has_rival)[patient]


def threshold(y, score, target: float = TARGET) -> float:
    """tau: the score of the k-th highest causal candidate, k = ceil(target n+); NaN without causal candidates."""
    pos = np.sort(np.asarray(score, dtype=float)[np.asarray(y) == 1])[::-1]
    return float(pos[math.ceil(target * len(pos) - 1e-9) - 1]) if len(pos) else math.nan


def fpr_at_tpr(y, score, target: float = TARGET) -> float:
    """The FPR at the highest threshold whose TPR is at least target; NaN without positives or negatives."""
    y, score = np.asarray(y), np.asarray(score, dtype=float)
    neg = score[y == 0]
    if not (y == 1).any() or not len(neg):
        return math.nan
    return float(np.mean(neg >= threshold(y, score, target)))


def causal_ranks(score, label, patient) -> tuple:
    """(the patients with a causal candidate, the negatives above it, the negatives tied with it)."""
    score, label, patient = np.asarray(score, dtype=float), np.asarray(label), np.asarray(patient)
    owners = patient[label == 1]
    if len(np.unique(owners)) != len(owners):
        raise ValueError("a patient with more than one causal candidate")
    if not len(owners):
        return owners, np.zeros(0, np.int64), np.zeros(0, np.int64)
    n = int(patient.max()) + 1
    causal_score = np.full(n, np.nan)
    causal_score[owners] = score[label == 1]
    neg = (label == 0) & np.isin(patient, owners)
    rival, against = score[neg], causal_score[patient[neg]]
    above = np.bincount(patient[neg][rival > against], minlength=n)
    tied = np.bincount(patient[neg][rival == against], minlength=n)
    return owners, above[owners], tied[owners]


def top_k(above, tied, k: int) -> np.ndarray:
    """The probability that a causal candidate is among the first k, the tied candidates in random order."""
    return np.clip((k - np.asarray(above)) / (np.asarray(tied) + 1), 0.0, 1.0)


def ranks(above, tied) -> np.ndarray:
    """The expected rank of a causal candidate, the tied candidates in random order: 1 + above + tied / 2."""
    return 1.0 + np.asarray(above, dtype=float) + np.asarray(tied, dtype=float) / 2


def _stats(score, label, patient, cluster, mask, n_clusters: int) -> dict:
    """What the draws of one round, model and level need: the causal candidates by decreasing score with their cluster
    and the last index of their tie, the negatives of every cluster scoring at least and exactly each of them, the
    expected ranks of the causal candidates (increasing) with their cluster, and per cluster the patients with a causal
    candidate and the sum of their top-k probabilities. cluster: the cluster of every patient."""
    s, y, pat = score[mask], label[mask], patient[mask]
    cl = cluster[pat]
    order = np.argsort(-s[y == 1], kind="stable")
    pos_score, pos_cluster = s[y == 1][order], cl[y == 1][order]
    neg_score, neg_cluster = s[y == 0], cl[y == 0]
    neg_ge = np.zeros((n_clusters, len(pos_score)))
    neg_eq = np.zeros((n_clusters, len(pos_score)))
    for c in np.unique(neg_cluster):
        ranked = np.sort(neg_score[neg_cluster == c])
        left = np.searchsorted(ranked, pos_score, side="left")
        neg_ge[c] = len(ranked) - left
        neg_eq[c] = np.searchsorted(ranked, pos_score, side="right") - left
    owners, above, tied = causal_ranks(s, y, pat)
    rank = ranks(above, tied)
    by_rank = np.argsort(rank, kind="stable")
    return {"pos_cluster": pos_cluster, "tie_end": np.searchsorted(-pos_score, -pos_score, side="right") - 1,
            "neg_ge": neg_ge, "neg_eq": neg_eq, "neg_total": np.bincount(neg_cluster, minlength=n_clusters),
            "n_causal": np.bincount(cluster[owners], minlength=n_clusters),
            "top": {k: np.bincount(cluster[owners], weights=top_k(above, tied, k), minlength=n_clusters)
                    for k in TOP_K},
            "rank": rank[by_rank], "rank_cluster": cluster[owners][by_rank]}


def _weighted_median(values, weights) -> np.ndarray:
    """values (n,) increasing, weights (draws, n) multiplicities: per draw the median of the values repeated by their
    weights (the mean of the two middle ones for an even count); NaN for a draw without any value."""
    if not len(values):
        return np.full(len(weights), np.nan)
    cum = np.cumsum(weights, 1)
    total = cum[:, -1]
    low = np.argmax(cum >= ((total - 1) // 2 + 1)[:, None], 1)
    high = np.argmax(cum >= (total // 2 + 1)[:, None], 1)
    return np.where(total > 0, (values[low] + values[high]) / 2, np.nan)


def _values(st: dict, M: np.ndarray, target: float = TARGET) -> dict:
    """{metric: (draws,)} for the cluster multiplicities M (draws, clusters); NaN where a metric is undefined."""
    out = {name: np.full(len(M), np.nan) for name in METRICS}
    negatives = M @ st["neg_total"]
    patients = M @ st["n_causal"]
    w = M[:, st["pos_cluster"]]                                          # weight of every causal candidate
    with np.errstate(invalid="ignore", divide="ignore"):
        for k in TOP_K:
            out[f"top{k}"] = np.where(patients > 0, (M @ st["top"][k]) / patients, np.nan)
        out["rank_median"] = _weighted_median(st["rank"], M[:, st["rank_cluster"]])
        if w.shape[1]:
            cum = np.cumsum(w, 1)                                        # weighted causal candidates, best first
            total = cum[:, -1]
            both = (total > 0) & (negatives > 0)
            first = np.argmax(cum >= np.ceil(target * total - 1e-9)[:, None], 1)     # the threshold of each draw
            above = np.einsum("dc,cd->d", M, st["neg_ge"][:, first])
            out["p1"] = np.where(both, above / negatives, np.nan)
            out["fp_per_patient"] = np.where(both, above / patients, np.nan)
            below = st["neg_total"][:, None] - st["neg_ge"] + 0.5 * st["neg_eq"]     # per cluster and candidate
            out["auc"] = np.where(both, (w * (M @ below)).sum(1) / (total * negatives), np.nan)
            tp = cum[:, st["tie_end"]]                                   # causal candidates scoring at least each one
            fp = M @ st["neg_ge"]
            precision = np.where(tp > 0, tp / np.where(tp + fp > 0, tp + fp, 1.0), 0.0)
            out["pr_auc"] = np.where(both, (w * precision).sum(1) / total, np.nan)
    return out


def round_metrics(score, label, l2, patient, target: float = TARGET) -> dict:
    """{level: {metric: value}} of one round, from its candidates: what bootstrap() gives as the observed value."""
    score, label, patient = np.asarray(score, dtype=float), np.asarray(label), np.asarray(patient)
    n = int(patient.max()) + 1 if len(patient) else 0
    out = {}
    for level in LEVELS:
        st = _stats(score, label, patient, np.zeros(n, dtype=np.int64), level_mask(label, l2, patient, level), 1)
        out[level] = {name: float(v[0]) for name, v in _values(st, np.ones((1, 1)), target).items()}
    return out


def bootstrap(rounds: list, n_boot: int = 2000, seed: int = 0, target: float = TARGET, cluster: str = "cluster",
              ) -> dict:
    """rounds: one dict per round with "scores" {model: (C,)}, "label" (C,), "l2" (C,), "patient" (C,) the index of
    each candidate's patient, and `cluster` (P,), the bootstrap unit of every patient. The draws of round k come from
    default_rng([seed, k]), the same for every model and level. Returns, per model, level and metric: value (the
    observed mean over the rounds), rounds (the observed value of each round), ci (2.5% and 97.5% of the draws),
    n_valid (the draws where the metric is defined) and draws ((n_boot,) means over the rounds)."""
    models = list(rounds[0]["scores"])
    acc = {m: {lv: {mt: [] for mt in METRICS} for lv in LEVELS} for m in models}
    for k, R in enumerate(rounds):
        label, l2, patient = np.asarray(R["label"]), np.asarray(R["l2"], dtype=bool), np.asarray(R["patient"])
        _, units = np.unique(np.asarray(R[cluster]), return_inverse=True)
        units = units.reshape(-1)
        C = int(units.max()) + 1 if len(units) else 0
        M = (np.vstack([np.ones((1, C)), np.random.default_rng([seed, k]).multinomial(C, np.full(C, 1 / C),
                                                                                      size=n_boot)])
             if C else np.zeros((1 + n_boot, 0)))
        masks = {lv: level_mask(label, l2, patient, lv) for lv in LEVELS}
        for m in models:
            score = np.asarray(R["scores"][m], dtype=float)
            if np.isnan(score).any():
                raise ValueError(f"model {m}: NaN scores in round {k + 1}")
            for lv in LEVELS:
                for mt, v in _values(_stats(score, label, patient, units, masks[lv], C), M, target).items():
                    acc[m][lv][mt].append(v)
    out = {key: {m: {lv: {} for lv in LEVELS} for m in models} for key in ("value", "rounds", "ci", "n_valid", "draws")}
    for m in models:
        for lv in LEVELS:
            for mt in METRICS:
                per_round = np.array(acc[m][lv][mt])                     # (rounds, 1 + n_boot)
                mean = per_round.mean(0)
                draws = mean[1:]
                finite = draws[np.isfinite(draws)]
                out["value"][m][lv][mt] = float(mean[0])
                out["rounds"][m][lv][mt] = per_round[:, 0].tolist()
                out["ci"][m][lv][mt] = interval(finite)
                out["n_valid"][m][lv][mt] = int(len(finite))
                out["draws"][m][lv][mt] = draws
    return out


def interval(values) -> list:
    """The 95% percentile interval of the values; NaN without any."""
    if not len(values):
        return [math.nan, math.nan]
    return [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]


def compare(result: dict, a: str, b: str) -> dict:
    """b - a for every level and metric of a bootstrap() result: the observed difference of the means over the rounds,
    the 95% percentile interval of the paired draws, the number of valid draws, and two descriptive checks, the median
    of the paired draws and the observed difference of every round."""
    out = {}
    for lv in LEVELS:
        out[lv] = {}
        for mt in METRICS:
            d = result["draws"][b][lv][mt] - result["draws"][a][lv][mt]
            d = d[np.isfinite(d)]
            out[lv][mt] = {"diff": result["value"][b][lv][mt] - result["value"][a][lv][mt], "ci": interval(d),
                           "n_valid": int(len(d)), "median": float(np.median(d)) if len(d) else math.nan,
                           "rounds": (np.array(result["rounds"][b][lv][mt], dtype=float)
                                      - np.array(result["rounds"][a][lv][mt], dtype=float)).tolist()}
    return out


def restrict(R: dict, keep) -> dict:
    """The round R with the patients keep ((P,) bool) only: their candidates, numbered again in order, and every
    per-patient array of the round (any key besides scores, label, l2 and patient)."""
    keep = np.asarray(keep, dtype=bool)
    patient = np.asarray(R["patient"])
    rows = keep[patient]
    out = {"scores": {m: np.asarray(s)[rows] for m, s in R["scores"].items()},
           "label": np.asarray(R["label"])[rows], "l2": np.asarray(R["l2"])[rows],
           "patient": (np.cumsum(keep) - 1)[patient[rows]]}
    for key, value in R.items():
        if key not in out:
            value = np.asarray(value)
            if len(value) != len(keep):
                raise ValueError(f"{key}: not one value per patient")
            out[key] = value[keep]
    return out


def finalmeta_no_var(fam, stat, gene) -> np.ndarray:
    """OLIDA's FINALmeta recomputed without its variant-level evidence (VARmeta = 0), from FAMmanual (0-3), STATmeta
    (0-2) and GENEmeta (0-3): FINAL_TREE[FAMmanual, STATmeta] at FUNmeta = FUN_WITHOUT_VAR[GENEmeta]."""
    fam, stat, gene = (np.asarray(x) for x in (fam, stat, gene))
    for name, x, top in (("FAMmanual", fam, 3), ("STATmeta", stat, 2), ("GENEmeta", gene, 3)):
        if not np.isin(x, np.arange(top + 1)).all():
            raise ValueError(f"{name} must be an integer from 0 to {top}")
    table = np.array([[FINAL_TREE[(f, s)] for s in range(3)] for f in range(4)])   # (FAM, STAT, FUN)
    return table[fam.astype(int), stat.astype(int), np.asarray(FUN_WITHOUT_VAR)[gene.astype(int)]]
