"""Training of DiGate on one round of the cross-validation, or on all five.

Round Rk evaluates the patients of part Fk and trains on the other four parts: the first of them (in the order F1..F5)
is the inner fold, which stops stage 2; the other three train the network. The standardization is fitted on the four
training parts and serves both stages. Patients of any other part (Test) are never read.

Stage 1, pre-training (skipped with --no-pretrain). The variant encoder alone, with a temporary linear head, learns
P/LP against B/LB on the ClinVar variants of the cohort file: binary cross-entropy where the two classes weigh the
same, early stopping on a random 10% of each class. In every batch the AlphaMissense and ESM2 tokens of half of the
missense variants are switched off together, as if absent, so that the absence of protein scores does not come to
mean "truncating, hence pathogenic". The ClinVar variants carried by the evaluated patients are left out. The encoder
of the best epoch is kept, the head is thrown away.

Stage 2, fine-tuning. The whole network on the training patients, 16 at a time. After stage 1 the encoder is frozen
for 2 epochs, then trains at 0.1 times the learning rate of the rest; without stage 1 everything trains from the start
at one learning rate. The loss of a patient is the listwise softmax cross-entropy of its causal combination among its
candidates plus the mean binary cross-entropy of their scores; candidates with label -1 (a subset or a superset of
the causal combination) are left out of both. A patient weighs 1 + FINALmeta, normalized to mean 1. The network of the
epoch with the lowest loss on the inner fold is kept; 5 epochs without a lower one stop the training.

    python -m digate.train --cohort data/demo_cohort.h5 --round R1 --seeds 0
    python -m digate.train --cohort cohort.h5 --cv --seeds 0 1 2 --device cuda

Outputs, in the layout of checkpoints/ (predict.Ensemble.load reads them):
    <out>/<round>/standardizer.json
    <out>/<round>/seed<seed>/model.pt, history.json (configuration and one record per epoch),
                             predictions.h5 (log_score and logit of the candidates of the evaluated patients)
"""

import argparse
import copy
import dataclasses
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from digate.features import BIO_FEATURES, VARIANT_COLUMNS, BioFeatures, Patient, Standardizer, Standardizers, collate, \
    encode, load_cohort
from digate.model import TOKENS, DiGate, DiGateConfig, VariantEncoder
from digate.predict import ROUNDS, model_outputs

# The columns of the AlphaMissense and ESM2 tokens, switched off together by the token dropout of stage 1.
PROTEIN_COLUMNS = [list(VARIANT_COLUMNS).index(c) for token in ("alphamissense", "esm_scores") for c in TOKENS[token]]
MISSENSE = "missense_variant"


@dataclass
class TrainConfig:
    network: DiGateConfig = field(default_factory=DiGateConfig)
    seed: int = 0
    device: str = "cpu"
    pretrain: bool = True
    # stage 1
    s1_lr: float = 1e-3
    s1_batch: int = 256
    s1_max_epochs: int = 50
    s1_patience: int = 5
    s1_val_fraction: float = 0.1
    token_dropout: float = 0.5
    # stage 2
    lr: float = 1e-3
    encoder_lr_mult: float = 0.1
    warmup_epochs: int = 2
    batch_patients: int = 16
    max_epochs: int = 30
    patience: int = 5
    bce_weight: float = 1.0
    # both stages
    weight_decay: float = 0.01
    grad_clip: float = 1.0


class TrainingError(RuntimeError):
    """A loss is not finite."""


# ------------------------------------------------------------------------------------------------ ClinVar variants

@dataclass(frozen=True)
class ClinVar:
    """The ClinVar variants of stage 1: label 1 P/LP, 0 B/LB."""

    key: np.ndarray
    label: np.ndarray
    missense: np.ndarray        # the variants the token dropout may touch
    values: np.ndarray          # (N, 6) VARIANT_COLUMNS
    present: np.ndarray

    def __len__(self) -> int:
        return len(self.key)

    def subset(self, idx) -> "ClinVar":
        return ClinVar(*(getattr(self, f.name)[idx] for f in dataclasses.fields(self)))

    def standardize(self, std: Standardizer) -> "ClinVar":
        return dataclasses.replace(self, values=std(self.values, self.present))

    def tensors(self, idx, device, present=None) -> tuple[torch.Tensor, ...]:
        """(zygosity, values, present, label) of the variants idx; `present` replaces their bits. ClinVar has no
        genotypes: every variant reads as heterozygous."""
        present = self.present[idx] if present is None else present
        return (torch.zeros(len(idx), dtype=torch.long, device=device),
                torch.as_tensor(self.values[idx], dtype=torch.float32, device=device),
                torch.as_tensor(present, dtype=torch.bool, device=device),
                torch.as_tensor(self.label[idx], dtype=torch.float32, device=device))


def load_clinvar(path) -> ClinVar | None:
    """The clinvar/ group of a cohort file (features.load_cohort), or None if it has none."""
    with h5py.File(path, "r") as f:
        if "clinvar" not in f:
            return None
        c = f["clinvar"]
        values, present = encode(c["scores"][()], VARIANT_COLUMNS)
        return ClinVar(c["key"].asstr()[()].astype(str), c["label"][()].astype(np.int64),
                       c["consequence"].asstr()[()].astype(str) == MISSENSE, values, present)


def drop_protein_tokens(present: np.ndarray, missense: np.ndarray, p: float, rng: np.random.Generator) -> np.ndarray:
    """present with the AlphaMissense and ESM2 columns switched off, together, on a random share p of the missense
    variants (one draw per variant)."""
    drop = missense & (rng.random(len(present)) < p)
    out = present.copy()
    out[np.ix_(np.flatnonzero(drop), PROTEIN_COLUMNS)] = False
    return out


def split_clinvar(clinvar: ClinVar, fraction: float, rng: np.random.Generator) -> tuple[ClinVar, ClinVar]:
    """(training, validation) of stage 1: a random share `fraction` of each class goes to validation."""
    val = np.sort(np.concatenate([rng.choice(rows, round(fraction * len(rows)), replace=False)
                                  for rows in (np.flatnonzero(clinvar.label == c) for c in (0, 1))]))
    return clinvar.subset(np.setdiff1d(np.arange(len(clinvar)), val)), clinvar.subset(val)


# ------------------------------------------------------------------------------------------------ losses

def segment_logsumexp(x: torch.Tensor, segment: torch.Tensor, n: int) -> torch.Tensor:
    """log(sum(exp(x))) over each segment of x (segment: (len(x),) indexes in [0, n)); 0 for an empty segment."""
    top = x.new_zeros(n).scatter_reduce(0, segment, x.detach(), "amax", include_self=False)
    total = x.new_zeros(n).index_add(0, segment, torch.exp(x - top[segment]))
    return top + torch.log(torch.where(total > 0, total, 1.0))


def patient_losses(out: dict[str, torch.Tensor], batch) -> tuple[torch.Tensor, torch.Tensor]:
    """Per patient (P,): the listwise cross-entropy of its causal combination among its candidates, and the mean BCE
    of their scores. Only candidates with label 0 or 1 enter: one with label -1 is in no denominator and gets no
    gradient. A patient without a causal combination has no cross-entropy (0)."""
    keep = batch.label >= 0
    P = len(batch.weight)
    segment, y = batch.cand_patient[keep], batch.label[keep].to(out["logit"].dtype)
    log_score = out["log_score"][keep]
    n_true = y.new_zeros(P).index_add(0, segment, y)
    true = y.new_zeros(P).index_add(0, segment, y * log_score)
    ce = torch.where(n_true > 0, segment_logsumexp(log_score, segment, P) - true / n_true.clamp_min(1), 0.0)
    bce = F.binary_cross_entropy_with_logits(out["logit"][keep], y, reduction="none")
    n = y.new_zeros(P).index_add(0, segment, torch.ones_like(y))
    return ce, y.new_zeros(P).index_add(0, segment, bce) / n.clamp_min(1)


def batch_loss(out: dict[str, torch.Tensor], batch, bce_weight: float, weight_scale: float) -> torch.Tensor:
    """The mean over the patients of a batch of (1 + FINALmeta) / weight_scale * (CE + bce_weight * BCE)."""
    ce, bce = patient_losses(out, batch)
    return (batch.weight / weight_scale * (ce + bce_weight * bce)).sum() / len(batch.weight)


# ------------------------------------------------------------------------------------------------ stages

class EarlyStopping:
    """The epoch with the lowest validation loss and the weights of the module then; update() says to stop after
    `patience` epochs without a lower one."""

    def __init__(self, patience: int):
        self.patience, self.best, self.epoch, self.state = patience, math.inf, 0, None

    def update(self, epoch: int, loss: float, module: nn.Module) -> bool:
        if not math.isfinite(loss):
            raise TrainingError("the validation loss is not finite")
        if loss < self.best:
            self.best, self.epoch, self.state = loss, epoch, copy.deepcopy(module.state_dict())
        return epoch - self.epoch >= self.patience


def _step(opt: torch.optim.Optimizer, loss: torch.Tensor, params, clip: float) -> float:
    """One optimizer step on the loss, gradients clipped to norm `clip`; returns the loss."""
    value = float(loss.detach())
    if not math.isfinite(value):
        raise TrainingError("the training loss is not finite")
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(params, clip)
    opt.step()
    return value


def pretrain(encoder: VariantEncoder, train: ClinVar, val: ClinVar, cfg: TrainConfig, rng: np.random.Generator,
             log: Callable = print) -> list[dict]:
    """Stage 1 (module docstring). Returns one record per epoch; the encoder ends with the weights of its best one."""
    if not len(val) or len(np.unique(train.label)) < 2:
        raise ValueError("stage 1 needs a validation split and both classes in training")
    head = nn.Linear(encoder.d, 1).to(cfg.device)
    params = [*encoder.parameters(), *head.parameters()]
    opt = torch.optim.AdamW(params, lr=cfg.s1_lr, weight_decay=cfg.weight_decay)
    class_weight = torch.as_tensor(len(train) / (2 * np.bincount(train.label, minlength=2)), dtype=torch.float32,
                                   device=cfg.device)
    stopper, history = EarlyStopping(cfg.s1_patience), []
    for epoch in range(1, cfg.s1_max_epochs + 1):
        encoder.train()
        head.train()
        order, losses = rng.permutation(len(train)), []
        for i in range(0, len(order), cfg.s1_batch):
            idx = order[i:i + cfg.s1_batch]
            present = drop_protein_tokens(train.present[idx], train.missense[idx], cfg.token_dropout, rng)
            zygosity, values, present, y = train.tensors(idx, cfg.device, present=present)
            logit = head(encoder(zygosity, values, present)).squeeze(-1)
            loss = (class_weight[y.long()] * F.binary_cross_entropy_with_logits(logit, y, reduction="none")).mean()
            losses.append(_step(opt, loss, params, cfg.grad_clip))
        record = {"stage": 1, "epoch": epoch, "loss": float(np.mean(losses)),
                  "val_loss": balanced_bce(encoder, head, val, cfg.device)}
        stop = stopper.update(epoch, record["val_loss"], encoder)
        history.append(record)
        log(record)
        if stop:
            break
    encoder.load_state_dict(stopper.state)
    return history


@torch.no_grad()
def balanced_bce(encoder: VariantEncoder, head: nn.Module, variants: ClinVar, device, chunk: int = 4096) -> float:
    """The mean over the two classes of the mean BCE of their variants, without dropout."""
    encoder.eval()
    head.eval()
    losses = []
    for i in range(0, len(variants), chunk):
        zygosity, values, present, y = variants.tensors(np.arange(i, min(i + chunk, len(variants))), device)
        logit = head(encoder(zygosity, values, present)).squeeze(-1)
        losses.append(F.binary_cross_entropy_with_logits(logit, y, reduction="none").cpu().numpy())
    losses = np.concatenate(losses)
    return float(np.mean([losses[variants.label == c].mean() for c in (0, 1) if (variants.label == c).any()]))


def finetune(model: DiGate, train: Sequence[Patient], inner: Sequence[Patient], cfg: TrainConfig,
             rng: np.random.Generator, pretrained: bool, log: Callable = print) -> list[dict]:
    """Stage 2 (module docstring) on standardized patients. Returns one record per epoch; the network ends with the
    weights of its best epoch on the inner fold."""
    blocks = [p for name, p in model.named_parameters() if not name.startswith("encoder.")]
    mult = cfg.encoder_lr_mult if pretrained else 1.0
    opt = torch.optim.AdamW([{"params": blocks, "lr": cfg.lr},
                             {"params": list(model.encoder.parameters()), "lr": cfg.lr * mult}],
                            weight_decay=cfg.weight_decay)
    warmup = cfg.warmup_epochs if pretrained else 0
    scale = float(np.mean([1.0 + p.finalmeta for p in train]))     # the patient weights have mean 1
    stopper, history = EarlyStopping(cfg.patience), []
    for epoch in range(1, cfg.max_epochs + 1):
        frozen = epoch <= warmup
        model.encoder.requires_grad_(not frozen)
        model.train()
        order, losses = rng.permutation(len(train)), []
        for i in range(0, len(order), cfg.batch_patients):
            batch = collate([train[j] for j in order[i:i + cfg.batch_patients]], cfg.device)
            loss = batch_loss(model(batch), batch, cfg.bce_weight, scale)
            losses.append(_step(opt, loss, model.parameters(), cfg.grad_clip))
        record = {"stage": 2, "epoch": epoch, "frozen_encoder": frozen, "loss": float(np.mean(losses)),
                  "val_loss": inner_loss(model, inner, cfg)}
        stop = stopper.update(epoch, record["val_loss"], model)
        history.append(record)
        log(record)
        if stop:
            break
    model.encoder.requires_grad_(True)
    model.load_state_dict(stopper.state)
    return history


@torch.no_grad()
def inner_loss(model: DiGate, patients: Sequence[Patient], cfg: TrainConfig) -> float:
    """The loss of the patients without dropout: the sum of (1 + FINALmeta) (CE + bce_weight BCE) over the sum of the
    weights."""
    model.eval()
    num = den = 0.0
    for i in range(0, len(patients), cfg.batch_patients):
        batch = collate(patients[i:i + cfg.batch_patients], cfg.device)
        ce, bce = patient_losses(model(batch), batch)
        num += float((batch.weight * (ce + cfg.bce_weight * bce)).sum())
        den += float(batch.weight.sum())
    return num / den


# ------------------------------------------------------------------------------------------------ a round

def split_round(patients: Sequence[Patient], round_name: str) -> tuple[list[Patient], ...]:
    """(train, inner, evaluated, training) patients of a round, each in the order given; training holds the patients
    of the four training parts (train and inner), on which the standardization is fitted."""
    evaluated = ROUNDS[round_name]
    training = [part for part in ROUNDS.values() if part != evaluated]
    take = lambda parts: [p for p in patients if p.part in parts]
    return take(training[1:]), take(training[:1]), take([evaluated]), take(training)


def run_round(patients: Sequence[Patient], clinvar: ClinVar | None, round_name: str, cfg: TrainConfig,
              log: Callable = print) -> dict:
    """Both stages on a round. Returns the model, its standardizers, its history, the evaluated patients
    (standardized) and the outputs of the model for their candidates."""
    train, inner, evaluated, training = split_round(patients, round_name)
    if not (train and inner and evaluated):
        raise ValueError(f"{round_name} needs patients in each of the parts F1-F5")
    if any(p.label is None for p in training):
        raise ValueError("every training patient needs the labels of its candidates")
    standardizers = Standardizers.fit(training)
    train, inner, evaluated = ([standardizers.apply(p) for p in ps] for ps in (train, inner, evaluated))
    r = list(ROUNDS).index(round_name)
    torch.manual_seed(cfg.seed)
    model = DiGate(cfg.network).to(cfg.device)
    history = {"stage1": [], "stage2": []}
    if cfg.pretrain:
        if clinvar is None:
            raise ValueError("stage 1 needs the ClinVar variants (clinvar/ in the cohort file); or --no-pretrain")
        rng = np.random.default_rng([cfg.seed, r, 1])
        keep = ~np.isin(clinvar.key, np.concatenate([p.var_key for p in evaluated]))
        s1_train, s1_val = split_clinvar(clinvar.subset(np.flatnonzero(keep)).standardize(standardizers.variants),
                                         cfg.s1_val_fraction, rng)
        history["stage1"] = pretrain(model.encoder, s1_train, s1_val, cfg, rng, log)
    history["stage2"] = finetune(model, train, inner, cfg, np.random.default_rng([cfg.seed, r, 2]), cfg.pretrain, log)
    return {"model": model, "standardizers": standardizers, "history": history, "evaluated": evaluated,
            "outputs": model_outputs(model, evaluated, cfg.batch_patients, cfg.device)}


def save_run(out: Path, round_name: str, cfg: TrainConfig, result: dict) -> Path:
    """Writes a run in the layout of checkpoints/ (module docstring); returns its directory."""
    run = Path(out) / round_name / f"seed{cfg.seed}"
    run.mkdir(parents=True, exist_ok=True)
    result["standardizers"].save(run.parent / "standardizer.json")
    torch.save({k: v.cpu() for k, v in result["model"].state_dict().items()}, run / "model.pt")
    (run / "history.json").write_text(json.dumps({"round": round_name, "config": dataclasses.asdict(cfg),
                                                  **result["history"]}, indent=1) + "\n")
    patients, text = result["evaluated"], h5py.string_dtype()
    with h5py.File(run / "predictions.h5", "w") as f:
        f.create_dataset("patients/patient_id", data=[p.patient_id for p in patients], dtype=text)
        f.create_dataset("patients/part", data=[p.part for p in patients], dtype=text)
        f.create_dataset("candidates/offsets", data=np.cumsum([0] + [len(p.candidates) for p in patients]))
        for name in ("log_score", "logit"):
            f.create_dataset(f"candidates/{name}", data=result["outputs"][name])
        f.create_dataset("candidates/label", data=np.concatenate([p.label for p in patients]).astype(np.int8))
    return run


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--cohort", type=Path, required=True, help="a cohort file (scripts/build_cohort.py)")
    p.add_argument("--bio", type=Path, default=BIO_FEATURES, help="the gene and pair features")
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--round", choices=list(ROUNDS), help="one round of the cross-validation")
    which.add_argument("--cv", action="store_true", help="the five rounds")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--no-pretrain", action="store_true", help="skip stage 1")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--max-epochs", type=int, default=TrainConfig.max_epochs, help="of stage 2")
    p.add_argument("--s1-max-epochs", type=int, default=TrainConfig.s1_max_epochs, help="of stage 1")
    args = p.parse_args(argv)
    patients = load_cohort(args.cohort, BioFeatures.load(args.bio), parts=tuple(ROUNDS.values()))
    clinvar = None if args.no_pretrain else load_clinvar(args.cohort)
    for round_name in list(ROUNDS) if args.cv else [args.round]:
        for seed in args.seeds:
            cfg = TrainConfig(seed=seed, device=args.device, pretrain=not args.no_pretrain,
                              max_epochs=args.max_epochs, s1_max_epochs=args.s1_max_epochs)
            print(f"{round_name} seed {seed}", flush=True)
            result = run_round(patients, clinvar, round_name, cfg, log=lambda r: print(json.dumps(r), flush=True))
            print(f"saved {save_run(args.out, round_name, cfg, result)}", flush=True)


if __name__ == "__main__":
    main()
