"""Inference with the checkpoints of DiGate: the mean log score of the models, its listwise normalization and its
three factors p(A), p(B), p_pair.

    checkpoints/<round>/standardizer.json     the standardization of the round, fitted on its four training parts
    checkpoints/<round>/seed<seed>/model.pt   the state_dict of DiGate()

Round Rk of the cross-validation held out part Fk.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from digate.features import Patient, Standardizer, collate
from digate.model import DiGate

ROUNDS = {"R1": "F1", "R2": "F2", "R3": "F3", "R4": "F4", "R5": "F5"}     # round -> the part it held out
SEEDS = (0, 1, 2)
CHECKPOINTS = Path(__file__).resolve().parents[1] / "checkpoints"


@torch.no_grad()
def model_outputs(model: DiGate, patients: list[Patient], std: Standardizer, batch_size: int = 16) -> dict:
    """The outputs of one model (DiGate.forward) for the candidates of the patients, in their order, without dropout."""
    model.eval()
    device = next(model.parameters()).device
    outputs = [model(collate(patients[i:i + batch_size], std, device)) for i in range(0, len(patients), batch_size)]
    return {name: torch.cat([o[name] for o in outputs]).cpu().numpy() for name in outputs[0]}


def log_sigmoid(x: np.ndarray) -> np.ndarray:
    return -np.logaddexp(0.0, -x.astype(np.float64))


def listwise(log_score: np.ndarray) -> np.ndarray:
    """log_score - logsumexp(log_score): the log-probability of each candidate under a softmax over the candidates of
    the patient. np.add.reduceat adds the exponentials in the same order as the study's evaluation, to the last bit."""
    top = log_score.max()
    return log_score - (top + np.log(np.add.reduceat(np.exp(log_score - top), [0])))


class Ensemble:
    """Models of DiGate, each with the standardizer of its round."""

    def __init__(self, models: dict[tuple[str, int], DiGate], standardizers: dict[str, Standardizer]):
        self.models, self.standardizers = models, standardizers

    @classmethod
    def load(cls, path=CHECKPOINTS, rounds=tuple(ROUNDS), seeds=SEEDS, device="cpu") -> "Ensemble":
        """The models of the rounds and seeds given, by default all 15. digate.train writes the same layout."""
        path, models = Path(path), {}
        for r in rounds:
            for s in seeds:
                models[r, s] = DiGate()
                models[r, s].load_state_dict(torch.load(path / r / f"seed{s}" / "model.pt", map_location="cpu",
                                                        weights_only=True))
                models[r, s].to(device)
        return cls(models, {r: Standardizer.load(path / r / "standardizer.json") for r in rounds})

    def predict(self, patients: list[Patient]) -> list[dict[str, np.ndarray]]:
        """Per patient, per candidate: log_score, the mean over the models of log p(A) + log p(B) + log p_pair;
        listwise, log_score - logsumexp over the patient's candidates (the score the study evaluates); and log_p_a,
        log_p_b, log_p_pair, the means over the models of the three factors, which add up to log_score."""
        total = {}
        for (r, _), model in self.models.items():
            out = model_outputs(model, patients, self.standardizers[r])
            for name, value in (("log_p_a", log_sigmoid(out["side_a"])), ("log_p_b", log_sigmoid(out["side_b"])),
                                ("log_p_pair", log_sigmoid(out["pair"])),
                                ("log_score", out["log_score"].astype(np.float64))):
                total[name] = total.get(name, 0.0) + value
        mean = {name: value / len(self.models) for name, value in total.items()}
        bounds = np.cumsum([0] + [len(p.candidates) for p in patients])
        return [{**{name: value[a:b] for name, value in mean.items()}, "listwise": listwise(mean["log_score"][a:b])}
                for a, b in zip(bounds[:-1], bounds[1:])]

    def rank(self, patient: Patient) -> pd.DataFrame:
        """The candidate combinations of a patient, best first: genes and variants of the sides A and B, p(A), p(B),
        p_pair, the score p(A) p(B) p_pair and its probability among the patient's candidates; the label if known."""
        s, c = self.predict([patient])[0], patient.candidates
        variants = lambda cols: [";".join(patient.var_key[i] for i in row if i >= 0) for row in c[:, cols]]
        table = pd.DataFrame({"gene_a": patient.genes[patient.var_gene[c[:, 0]]], "variants_a": variants([0, 1]),
                              "gene_b": patient.genes[patient.var_gene[c[:, 2]]], "variants_b": variants([2, 3]),
                              "p_a": np.exp(s["log_p_a"]), "p_b": np.exp(s["log_p_b"]),
                              "p_pair": np.exp(s["log_p_pair"]), "score": np.exp(s["log_score"]),
                              "probability": np.exp(s["listwise"])})
        if patient.label is not None:
            table["label"] = patient.label
        table = table.sort_values("probability", ascending=False, kind="stable", ignore_index=True)
        table.insert(0, "rank", range(1, len(table) + 1))
        return table
