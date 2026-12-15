"""Training of DiGate on one round of the cross-validation, or on all five.

Round Rk evaluates part Fk and trains on the other four: the first of them (in the order F1..F5) is the inner fold,
which stops the training, and the other three train the network. The standardization is fitted on all four.

Stage 1, pre-training (skipped with --no-pretrain). The variant encoder, with a temporary linear head, learns P/LP
against B/LB on the ClinVar variants of the cohort file: BCE with the two classes weighing the same, early stopping
on 10% of each class. In every batch the AlphaMissense and ESM2 tokens of half of the missense variants are switched
off, so that a missing protein score does not come to mean "truncating, hence pathogenic". ClinVar variants carried
by the evaluated patients are left out.

Stage 2, fine-tuning. The whole network, 16 patients at a time. The loss of a patient is the listwise cross-entropy
of its causal combination among its candidates plus the mean BCE of their scores; candidates with label -1 (subsets
or supersets of the causal combination) are left out of both. A patient weighs 1 + FINALmeta, normalized to mean 1.
After stage 1 the encoder is frozen for 2 epochs, then learns at 0.1 times the learning rate.

Both stages keep the weights of the epoch with the lowest validation loss and stop after 5 epochs without a lower one.

    python -m digate.train --cohort data/demo_cohort.h5 --round R1 --seeds 0
    python -m digate.train --cohort cohort.h5 --seeds 0 1 2 --device cuda          # all five rounds

Writes <out>/<round>/standardizer.json and <out>/<round>/seed<seed>/{model.pt, history.json}, the layout of
checkpoints/.
"""

import argparse
import copy
import json
import math
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from digate.features import VARIANT_COLUMNS, Batch, BioFeatures, Patient, Standardizer, collate, encode, load_cohort
from digate.model import DiGate, VariantEncoder
from digate.predict import ROUNDS

LR, WEIGHT_DECAY, GRAD_CLIP, PATIENCE = 1e-3, 0.01, 1.0, 5        # both stages
S1_BATCH, S1_VAL_FRACTION, TOKEN_DROPOUT = 256, 0.1, 0.5           # stage 1
BATCH_PATIENTS, WARMUP_EPOCHS, ENCODER_LR_MULT = 16, 2, 0.1       # stage 2
PROTEIN_COLUMNS = [0, 1, 2, 3]       # the AlphaMissense and ESM2 columns of the variant values


@dataclass
class ClinVar:
    """The ClinVar variants of stage 1: label 1 P/LP, 0 B/LB; values as features.encode gives them."""

    key: np.ndarray
    label: np.ndarray
    missense: np.ndarray
    values: np.ndarray

    def __getitem__(self, rows) -> "ClinVar":
        return ClinVar(self.key[rows], self.label[rows], self.missense[rows], self.values[rows])


def load_clinvar(path) -> ClinVar:
    """The clinvar/ group of a cohort file."""
    with h5py.File(path, "r") as f:
        return ClinVar(f["clinvar/key"].asstr()[()].astype(str), f["clinvar/label"][()].astype(np.int64),
                       f["clinvar/consequence"].asstr()[()] == "missense_variant",
                       encode(f["clinvar/scores"][()], VARIANT_COLUMNS))


def split_clinvar(clinvar: ClinVar, rng: np.random.Generator) -> tuple[ClinVar, ClinVar]:
    """(training, validation) of stage 1: a random 10% of each class goes to validation."""
    val = np.sort(np.concatenate([rng.choice(rows, round(S1_VAL_FRACTION * len(rows)), replace=False)
                                  for rows in (np.flatnonzero(clinvar.label == c) for c in (0, 1))]))
    return clinvar[np.setdiff1d(np.arange(len(clinvar.label)), val)], clinvar[val]


def clinvar_logits(encoder: VariantEncoder, head: nn.Linear, variants: ClinVar, std: Standardizer, device,
                   drop: np.ndarray | None = None) -> torch.Tensor:
    """The logits of stage 1. ClinVar has no genotypes: every variant reads as heterozygous. `drop` switches off the
    AlphaMissense and ESM2 tokens of some variants."""
    present = ~np.isnan(variants.values)
    if drop is not None:
        present[np.ix_(drop, PROTEIN_COLUMNS)] = False
    zygosity = torch.zeros(len(variants.label), dtype=torch.long, device=device)
    values = torch.as_tensor(std("values", variants.values), device=device)
    return head(encoder(zygosity, values, torch.as_tensor(present, device=device))).squeeze(-1)


def segment_logsumexp(x: torch.Tensor, segment: torch.Tensor, n: int) -> torch.Tensor:
    """log(sum(exp(x))) over each of the n segments of x; 0 for an empty segment."""
    top = x.new_zeros(n).scatter_reduce(0, segment, x.detach(), "amax", include_self=False)
    total = x.new_zeros(n).index_add(0, segment, torch.exp(x - top[segment]))
    return top + torch.log(torch.where(total > 0, total, 1.0))


def patient_losses(out: dict[str, torch.Tensor], batch: Batch) -> tuple[torch.Tensor, torch.Tensor]:
    """Per patient: the listwise cross-entropy of its causal combination among its candidates, and the mean BCE of
    their scores. Only candidates with label 0 or 1 enter."""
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


def step(opt: torch.optim.Optimizer, loss: torch.Tensor, params) -> float:
    """One optimizer step, gradients clipped to norm GRAD_CLIP; returns the loss."""
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(params, GRAD_CLIP)
    opt.step()
    return loss.item()


def pretrain(encoder: VariantEncoder, train: ClinVar, val: ClinVar, std: Standardizer, rng: np.random.Generator,
             device, max_epochs: int, log) -> list[dict]:
    """Stage 1. The encoder ends with the weights of its best epoch."""
    head = nn.Linear(encoder.d, 1).to(device)
    params = [*encoder.parameters(), *head.parameters()]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=WEIGHT_DECAY)
    class_weight = torch.as_tensor(len(train.label) / (2 * np.bincount(train.label, minlength=2)),
                                   dtype=torch.float32, device=device)
    history, best, best_epoch, best_state = [], math.inf, 0, None
    for epoch in range(1, max_epochs + 1):
        encoder.train()
        head.train()
        order, losses = rng.permutation(len(train.label)), []
        for i in range(0, len(order), S1_BATCH):
            batch = train[order[i:i + S1_BATCH]]
            drop = batch.missense & (rng.random(len(batch.label)) < TOKEN_DROPOUT)       # token dropout
            y = torch.as_tensor(batch.label, dtype=torch.float32, device=device)
            bce = F.binary_cross_entropy_with_logits(clinvar_logits(encoder, head, batch, std, device, drop), y,
                                                     reduction="none")
            losses.append(step(opt, (class_weight[y.long()] * bce).mean(), params))
        val_loss = balanced_bce(encoder, head, val, std, device)
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "val_loss": val_loss})
        log({"stage": 1, **history[-1]})
        if val_loss < best:
            best, best_epoch, best_state = val_loss, epoch, copy.deepcopy(encoder.state_dict())
        if epoch - best_epoch >= PATIENCE:
            break
    encoder.load_state_dict(best_state)
    return history


@torch.no_grad()
def balanced_bce(encoder: VariantEncoder, head: nn.Linear, val: ClinVar, std: Standardizer, device) -> float:
    """The mean over the two classes of the mean BCE of their variants, without dropout."""
    encoder.eval()
    head.eval()
    bce = []
    for i in range(0, len(val.label), 4096):
        chunk = val[i:i + 4096]
        y = torch.as_tensor(chunk.label, dtype=torch.float32, device=device)
        logits = clinvar_logits(encoder, head, chunk, std, device)
        bce.append(F.binary_cross_entropy_with_logits(logits, y, reduction="none").cpu().numpy())
    bce = np.concatenate(bce)
    return float(np.mean([bce[val.label == c].mean() for c in (0, 1)]))


def finetune(model: DiGate, train: list[Patient], inner: list[Patient], std: Standardizer, rng: np.random.Generator,
             pretrained: bool, device, max_epochs: int, log) -> list[dict]:
    """Stage 2. The network ends with the weights of its best epoch on the inner fold."""
    rest = [p for name, p in model.named_parameters() if not name.startswith("encoder.")]
    encoder_lr = LR * (ENCODER_LR_MULT if pretrained else 1.0)
    opt = torch.optim.AdamW([{"params": rest, "lr": LR},
                             {"params": list(model.encoder.parameters()), "lr": encoder_lr}], weight_decay=WEIGHT_DECAY)
    scale = float(np.mean([1.0 + p.finalmeta for p in train]))         # the patient weights get mean 1
    history, best, best_epoch, best_state = [], math.inf, 0, None
    for epoch in range(1, max_epochs + 1):
        frozen = pretrained and epoch <= WARMUP_EPOCHS
        model.encoder.requires_grad_(not frozen)
        model.train()
        order, losses = rng.permutation(len(train)), []
        for i in range(0, len(order), BATCH_PATIENTS):
            batch = collate([train[j] for j in order[i:i + BATCH_PATIENTS]], std, device)
            ce, bce = patient_losses(model(batch), batch)
            loss = (batch.weight / scale * (ce + bce)).sum() / len(batch.weight)
            losses.append(step(opt, loss, model.parameters()))
        val_loss = inner_loss(model, inner, std, device)
        history.append({"epoch": epoch, "frozen_encoder": frozen, "loss": float(np.mean(losses)),
                        "val_loss": val_loss})
        log({"stage": 2, **history[-1]})
        if val_loss < best:
            best, best_epoch, best_state = val_loss, epoch, copy.deepcopy(model.state_dict())
        if epoch - best_epoch >= PATIENCE:
            break
    model.encoder.requires_grad_(True)
    model.load_state_dict(best_state)
    return history


@torch.no_grad()
def inner_loss(model: DiGate, patients: list[Patient], std: Standardizer, device) -> float:
    """The loss of the patients without dropout: sum of (1 + FINALmeta) (CE + BCE) over the sum of the weights."""
    model.eval()
    num = den = 0.0
    for i in range(0, len(patients), BATCH_PATIENTS):
        batch = collate(patients[i:i + BATCH_PATIENTS], std, device)
        ce, bce = patient_losses(model(batch), batch)
        num += float((batch.weight * (ce + bce)).sum())
        den += float(batch.weight.sum())
    return num / den


def run_round(patients: list[Patient], clinvar: ClinVar | None, round_name: str, seed: int = 0,
              pretraining: bool = True, max_epochs: int = 30, s1_max_epochs: int = 50, device="cpu",
              log=print) -> tuple[DiGate, Standardizer, dict]:
    """Both stages on a round: the model, its standardizer and its history."""
    held_out = ROUNDS[round_name]
    parts = [part for part in ROUNDS.values() if part != held_out]
    take = lambda names: [p for p in patients if p.part in names]
    train, inner, evaluated = take(parts[1:]), take(parts[:1]), take([held_out])
    std = Standardizer.fit(take(parts))
    r = list(ROUNDS).index(round_name)
    torch.manual_seed(seed)
    model = DiGate().to(device)
    history = {"stage1": [], "stage2": []}
    if pretraining:
        rng = np.random.default_rng([seed, r, 1])
        variants = clinvar[~np.isin(clinvar.key, np.concatenate([p.var_key for p in evaluated]))]
        history["stage1"] = pretrain(model.encoder, *split_clinvar(variants, rng), std, rng, device, s1_max_epochs,
                                     log)
    history["stage2"] = finetune(model, train, inner, std, np.random.default_rng([seed, r, 2]), pretraining, device,
                                 max_epochs, log)
    return model, std, history


def save_run(out, round_name: str, seed: int, model: DiGate, std: Standardizer, history: dict) -> Path:
    """Writes a run in the layout of checkpoints/; returns its folder."""
    run = Path(out) / round_name / f"seed{seed}"
    run.mkdir(parents=True, exist_ok=True)
    std.save(run.parent / "standardizer.json")
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, run / "model.pt")
    (run / "history.json").write_text(json.dumps(history, indent=1))
    return run


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Trains DiGate on the rounds of the cross-validation.")
    p.add_argument("--cohort", type=Path, required=True, help="a cohort file (scripts/build_cohort.py)")
    p.add_argument("--round", choices=list(ROUNDS), help="one round; all five by default")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--no-pretrain", action="store_true", help="skip stage 1")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=Path("runs"))
    args = p.parse_args(argv)
    patients = load_cohort(args.cohort, BioFeatures.load(), parts=list(ROUNDS.values()))
    clinvar = None if args.no_pretrain else load_clinvar(args.cohort)
    log = lambda record: print(json.dumps(record), flush=True)
    for round_name in [args.round] if args.round else list(ROUNDS):
        for seed in args.seeds:
            model, std, history = run_round(patients, clinvar, round_name, seed, not args.no_pretrain,
                                            device=args.device, log=log)
            print(f"saved {save_run(args.out, round_name, seed, model, std, history)}")


if __name__ == "__main__":
    main()
