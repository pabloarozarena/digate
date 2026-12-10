"""Inference with the 15 checkpoints of DiGate, and the ranking of a patient's candidate combinations.

checkpoints/ holds the models of the five cross-validation rounds (round Rk held out part Fk), three seeds each:

    checkpoints/<round>/standardizer.json     the standardization of the round, fitted on its four training parts
    checkpoints/<round>/seed<seed>/model.pt   the weights: a state_dict of DiGate(DiGateConfig())

Every model reads a patient through the standardization of its round. The score of a candidate is the mean over the
models of their log scores, log p(A) + log p(B) + log p_pair; its listwise version subtracts the logsumexp over the
patient's candidates, so that exp(listwise) is a probability over them: the score the study evaluates. The three
factors are reported as geometric means over the models, so that log p(A) + log p(B) + log p_pair equals the mean log
score up to float rounding.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from digate.features import Patient, Standardizers, collate
from digate.model import DiGate, DiGateConfig

ROUNDS = {"R1": "F1", "R2": "F2", "R3": "F3", "R4": "F4", "R5": "F5"}     # round -> the part it held out
SEEDS = (0, 1, 2)
CHECKPOINTS = Path(__file__).resolve().parents[1] / "checkpoints"
OUTPUTS = ("side_a", "side_b", "pair", "logit", "log_score")


@torch.no_grad()
def model_outputs(model: DiGate, patients: Sequence[Patient], batch_size: int = 16,
                  device="cpu") -> dict[str, np.ndarray]:
    """The outputs of one model (DiGate.forward) for the candidates of the patients, in their order, without dropout.
    The patients must be standardized for the model's round."""
    model.eval()
    out = {name: [] for name in OUTPUTS}
    for i in range(0, len(patients), batch_size):
        o = model(collate(patients[i:i + batch_size], device))
        for name in OUTPUTS:
            out[name].append(o[name].cpu().numpy())
    return {name: np.concatenate(v) if v else np.zeros(0, np.float32) for name, v in out.items()}


def log_sigmoid(x: np.ndarray) -> np.ndarray:
    """log(sigmoid(x)) in float64, without overflow."""
    return -np.logaddexp(0.0, -np.asarray(x, dtype=np.float64))


def listwise(log_score: np.ndarray) -> np.ndarray:
    """log_score - logsumexp(log_score) over the candidates of one patient: the log-probability of each candidate under
    a softmax over them."""
    log_score = np.asarray(log_score, dtype=np.float64)
    if not len(log_score):
        return log_score
    top = log_score.max()
    return log_score - (top + np.log(np.exp(log_score - top).sum()))


@dataclass
class Member:
    """A model of the ensemble and the standardization of its round."""

    round: str
    seed: int
    model: DiGate
    standardizers: Standardizers


class Ensemble:
    """Models of DiGate whose mean log score ranks the candidates of a patient."""

    def __init__(self, members: Sequence[Member], device="cpu"):
        if not members:
            raise ValueError("an ensemble needs at least one model")
        self.members, self.device = list(members), device

    @classmethod
    def load(cls, path=CHECKPOINTS, rounds: Sequence[str] = tuple(ROUNDS), seeds: Sequence[int] = SEEDS,
             device="cpu") -> "Ensemble":
        """The checkpoints of the rounds and seeds given: by default all 15. A directory written by digate.train has
        the same layout."""
        members = []
        for r in rounds:
            standardizers = Standardizers.load(Path(path) / r / "standardizer.json")
            for s in seeds:
                model = DiGate(DiGateConfig())
                state = torch.load(Path(path) / r / f"seed{s}" / "model.pt", map_location="cpu", weights_only=True)
                model.load_state_dict(state)
                members.append(Member(r, s, model.to(device).eval(), standardizers))
        return cls(members, device)

    def predict(self, patients: Sequence[Patient], batch_size: int = 16) -> list[dict[str, np.ndarray]]:
        """Per patient, per candidate: log_p_a, log_p_b and log_p_pair (the means over the models of log p(A),
        log p(B) and log p_pair), log_score (the mean of the models' log scores) and listwise (log_score - logsumexp
        over the patient's candidates)."""
        total = dict.fromkeys(("log_p_a", "log_p_b", "log_p_pair", "log_score"), 0.0)
        current, standardized = None, []
        for m in self.members:
            if m.round != current:
                current, standardized = m.round, [m.standardizers.apply(p) for p in patients]
            o = model_outputs(m.model, standardized, batch_size, self.device)
            total["log_p_a"] = total["log_p_a"] + log_sigmoid(o["side_a"])
            total["log_p_b"] = total["log_p_b"] + log_sigmoid(o["side_b"])
            total["log_p_pair"] = total["log_p_pair"] + log_sigmoid(o["pair"])
            total["log_score"] = total["log_score"] + o["log_score"].astype(np.float64)
        mean = {name: value / len(self.members) for name, value in total.items()}
        bounds = np.cumsum([0] + [len(p.candidates) for p in patients])
        out = []
        for start, end in zip(bounds[:-1], bounds[1:]):
            scores = {name: value[start:end] for name, value in mean.items()}
            scores["listwise"] = listwise(scores["log_score"])
            out.append(scores)
        return out

    def rank(self, patient: Patient) -> pd.DataFrame:
        """The candidate combinations of a patient, best first: the genes and variants of the sides A and B, p(A),
        p(B), p_pair, the score p(A) p(B) p_pair and its probability among the patient's candidates (exp(listwise));
        the label when known."""
        s = self.predict([patient])[0]
        c = patient.candidates
        keys = lambda cols: [";".join(patient.var_key[i] for i in row if i >= 0) for row in c[:, cols]]
        table = pd.DataFrame({"gene_a": patient.genes[patient.var_gene[c[:, 0]]], "variants_a": keys([0, 1]),
                              "gene_b": patient.genes[patient.var_gene[c[:, 2]]], "variants_b": keys([2, 3]),
                              "p_a": np.exp(s["log_p_a"]), "p_b": np.exp(s["log_p_b"]),
                              "p_pair": np.exp(s["log_p_pair"]), "score": np.exp(s["log_score"]),
                              "probability": np.exp(s["listwise"])})
        if patient.label is not None:
            table["label"] = patient.label
        table = table.sort_values("probability", ascending=False, kind="stable", ignore_index=True)
        table.insert(0, "rank", np.arange(1, len(table) + 1))
        return table
