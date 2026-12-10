"""Tests of DiGate on the data shipped with the repository: fixed transforms and standardization, the network, the
candidates, the 15 checkpoints against the outputs they gave when they were trained, the ensemble, a short training,
the cohort builder and the quickstart notebook.

    pytest -q
"""

import dataclasses
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from digate import ROUNDS, BioFeatures, DiGate, Ensemble, Standardizers, enumerate_candidates, load_cohort, \
    make_patient
from digate.features import VARIANT_COLUMNS, ZYGOSITY, Standardizer, collate, encode, fixed_transform
from digate.model import soft_and
from digate.predict import model_outputs
from digate.train import TrainConfig, load_clinvar, run_round, save_run

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "data" / "demo_cohort.h5"
sys.path.insert(0, str(ROOT / "scripts"))
import build_cohort  # noqa: E402

# The reference outputs of the demo file were computed on GPU when the models were trained. On CUDA the checkpoints
# give them back exactly; on CPU within 6e-6 over the 1.86 million candidates of the cross-validation.
TOLERANCE = 1e-4


@pytest.fixture(scope="module")
def bio() -> BioFeatures:
    return BioFeatures.load()


@pytest.fixture(scope="module")
def patients(bio):
    return load_cohort(DEMO, bio)


# ------------------------------------------------------------------------------------------------ features

def test_fixed_transforms():
    eps = 1e-4
    logit = fixed_transform([0.0, 0.5, 1.0, np.nan], "logit")
    assert np.allclose(logit[:3], [np.log(eps / (1 - eps)), 0.0, np.log((1 - eps) / eps)]) and np.isnan(logit[3])
    assert np.allclose(fixed_transform([-2.0, 3.0], "slog", -1.0), [np.log(3.0), -np.log(4.0)])
    assert np.allclose(fixed_transform([1e-3], "slog", -1000.0), [-np.log(2.0)])
    assert np.array_equal(fixed_transform([2.0, -1.0], "identity", -1.0), [-2.0, 1.0])
    with pytest.raises(ValueError):
        fixed_transform([0.0], "log")           # a present value must never turn absent
    values, present = encode([[0.9, np.nan, 1.0, np.nan, 0.01, 3.2]], VARIANT_COLUMNS)
    assert present.tolist() == [[True, False, True, False, True, True]]
    assert values.dtype == np.float32 and np.isnan(values[~present]).all()


def test_standardizer(patients, tmp_path):
    s = Standardizer.fit(np.array([[1.0, np.nan], [3.0, np.nan]], np.float32), np.array([[1, 0], [1, 0]], bool))
    assert s.mean.tolist() == [2.0, 0.0] and s.std.tolist() == [1.0, 1.0]    # never present: mean 0, std 1
    std = Standardizers.fit(patients[:10])
    std.save(tmp_path / "standardizer.json")
    back = Standardizers.load(tmp_path / "standardizer.json")
    for name in ("variants", "genes", "pairs"):
        for stat in ("mean", "std"):
            assert np.array_equal(getattr(getattr(back, name), stat), getattr(getattr(std, name), stat))
    standardized = [back.apply(p) for p in patients[:10]]
    values, present = (np.concatenate([getattr(p, n) for p in standardized]) for n in ("values", "present"))
    assert np.isfinite(values).all() and (values[~present] == 0).all()
    assert np.allclose([values[present[:, j], j].mean() for j in range(values.shape[1])], 0, atol=1e-5)


def test_candidates(patients, bio):
    for p in patients:
        assert np.array_equal(enumerate_candidates(p.genes[p.var_gene], p.var_key), p.candidates)
    # a patient made from its raw variants, in any order, is the patient of the cohort file
    with h5py.File(DEMO, "r") as f:
        rows = slice(*f["patients/var_offsets"][1:3])
        genes, keys = f["variants/gene"].asstr()[rows], f["variants/key"].asstr()[rows]
        zygosity, scores = f["variants/zygosity"][rows], f["variants/scores"][rows]
    shuffle = np.random.default_rng(0).permutation(len(keys))
    names = np.array(list(ZYGOSITY))[zygosity]
    new = make_patient("new", genes[shuffle], keys[shuffle], names[shuffle], scores[shuffle], bio)
    old = patients[1]
    for name in ("genes", "var_gene", "var_key", "zygosity", "present", "gene_present", "candidates", "pair_present"):
        assert np.array_equal(getattr(new, name), getattr(old, name)), name
    for name in ("values", "gene_values", "pair_values"):       # NaN where absent
        assert np.array_equal(getattr(new, name), getattr(old, name), equal_nan=True), name


# ------------------------------------------------------------------------------------------------ network

def test_soft_and():
    x, y = torch.randn(1000, dtype=torch.float64) * 4, torch.randn(1000, dtype=torch.float64) * 4
    assert torch.allclose(soft_and(x, y), torch.logit(torch.sigmoid(x) * torch.sigmoid(y)), atol=1e-6)
    assert torch.equal(soft_and(x, y), soft_and(y, x))


def test_network_is_symmetric_in_the_two_sides(patients):
    torch.manual_seed(0)
    model = DiGate().eval()
    p = Standardizers.fit(patients).apply(patients[0])
    swapped = dataclasses.replace(p, candidates=p.candidates[:, [2, 3, 0, 1]])
    with torch.no_grad():
        a, b = model(collate([p])), model(collate([swapped]))
    for name in ("log_score", "logit", "pair"):
        assert torch.equal(a[name], b[name]), name
    assert torch.equal(a["side_a"], b["side_b"]) and torch.equal(a["side_b"], b["side_a"])


# ------------------------------------------------------------------------------------------------ checkpoints

def test_checkpoints_give_back_their_out_of_fold_outputs(patients):
    """Every model of round Rk on the demo patients of Fk, the part it never saw, against the outputs stored when it
    was trained."""
    with h5py.File(DEMO, "r") as f:
        reference = {name: f[f"reference/{name}"][()] for name in ("log_score", "logit")}
    bounds = np.cumsum([0] + [len(p.candidates) for p in patients])
    for round_name, part in ROUNDS.items():
        rows = [i for i, p in enumerate(patients) if p.part == part]
        assert rows
        for m in Ensemble.load(rounds=[round_name]).members:
            out = model_outputs(m.model, [m.standardizers.apply(patients[i]) for i in rows])
            for name, ref in reference.items():
                expected = np.concatenate([ref[bounds[i]:bounds[i + 1], m.seed] for i in rows])
                assert np.abs(out[name] - expected).max() < TOLERANCE, (round_name, m.seed, name)


def test_ensemble(patients):
    ensemble = Ensemble.load()
    assert [(m.round, m.seed) for m in ensemble.members] == [(r, s) for r in ROUNDS for s in (0, 1, 2)]
    some = patients[:3]
    predictions = ensemble.predict(some)
    each = [model_outputs(m.model, [m.standardizers.apply(p) for p in some])["log_score"] for m in ensemble.members]
    assert np.allclose(np.concatenate([s["log_score"] for s in predictions]), np.mean(each, 0), atol=1e-6)
    for p, s in zip(some, predictions):
        assert len(s["listwise"]) == len(p.candidates)
        assert abs(np.exp(s["listwise"]).sum() - 1) < 1e-9
        assert np.allclose(s["log_p_a"] + s["log_p_b"] + s["log_p_pair"], s["log_score"], atol=1e-5)
    table = ensemble.rank(some[0])
    assert table["rank"].tolist() == list(range(1, len(some[0].candidates) + 1))
    assert table["probability"].is_monotonic_decreasing and (table["label"] == 1).sum() == 1
    assert np.allclose(table["p_a"] * table["p_b"] * table["p_pair"], table["score"], rtol=1e-5)


# ------------------------------------------------------------------------------------------------ training

def test_training(patients, tmp_path):
    cfg = TrainConfig(s1_max_epochs=1, max_epochs=2)
    result = run_round(patients, load_clinvar(DEMO), "R1", cfg, log=lambda record: None)
    assert len(result["history"]["stage1"]) == 1
    assert [r["frozen_encoder"] for r in result["history"]["stage2"]] == [True, True]   # warm-up of 2 epochs
    save_run(tmp_path, "R1", cfg, result)
    member = Ensemble.load(tmp_path, rounds=["R1"], seeds=[0]).members[0]
    out = model_outputs(member.model, [member.standardizers.apply(p) for p in patients if p.part == "F1"])
    assert np.allclose(out["log_score"], result["outputs"]["log_score"], atol=1e-6)
    with h5py.File(tmp_path / "R1" / "seed0" / "predictions.h5", "r") as f:
        assert len(f["candidates/log_score"]) == sum(len(p.candidates) for p in patients if p.part == "F1")


# ------------------------------------------------------------------------------------------------ cohort builder

def test_candidate_labels():
    candidates = enumerate_candidates(["A", "A", "B"], ["k0", "k1", "k2"])
    assert candidates.tolist() == [[0, -1, 2, -1], [1, -1, 2, -1], [0, 1, 2, -1]]
    # inserted: A:k0 and B:k2
    assert build_cohort.candidate_labels(candidates, np.array([True, False, True]), 2).tolist() == [1, 0, -1]
    # inserted: A:k0, A:k1 and B:k2
    assert build_cohort.candidate_labels(candidates, np.array([True, True, True]), 3).tolist() == [-1, -1, 1]


def test_build_cohort(patients, bio, tmp_path):
    a, b, c = patients[0].genes[:3]                     # three genes of DiGate's universe
    positive = {"olida_id": "OLI0", "variant_genes": f"{a};{b}", "variant_keys": "1:100:A:G;2:200:C:T",
                "zygosities": "Heterozygous;Heterozygous", "consequences": "missense_variant;stop_gained",
                "FINALmeta": "1", "part": "F1", "included": "1"}
    individuals = [{"sample": f"s{i}", "sex": "F", "excluded": "OLI9" if i == 7 else "", "part": "" if i == 7 else "F1"}
                   for i in range(8)]
    own = {f"s{i}": f"3:{1000 + i}:G:A" for i in range(2, 8)}
    genotypes = {"s0": [("1:100:A:G", "Heterozygous")],     # carries a variant of the positive
                 "s1": [("2:200:C:A", "Heterozygous")],     # a variant at the position of one of the positive
                 **{s: [(key, "Heterozygous")] for s, key in own.items()}}
    background = {key: {"gene": c, "consequence": "missense_variant"} for key in own.values()}
    background["2:200:C:A"] = {"gene": b, "consequence": "missense_variant"}
    scores = {(g, k): (0.5, -1.0, 2.0, 0.001, 0.01, 1.0) for g, k in
              [(a, "1:100:A:G"), (b, "2:200:C:T"), *[(c, k) for k in own.values()]]}
    built = build_cohort.build([positive], individuals, genotypes, background, scores, {"F1"})
    assert [p["patient_id"] for p in built] == [f"OLI0_P{k}" for k in range(1, 6)]
    # the five admissible individuals: s2-s6 (s0 and s1 are not admissible, s7 is excluded)
    assert sorted(k for p in built for k in p["key"] if k.startswith("3:")) == [own[f"s{i}"] for i in range(2, 7)]
    build_cohort.write_cohort(tmp_path / "toy.h5", built)
    toy = load_cohort(tmp_path / "toy.h5", bio)
    for p in toy:
        assert len(p.var_key) == 3 and (p.label == 1).sum() == 1 and len(p.candidates) == 3


# ------------------------------------------------------------------------------------------------ notebook

def test_quickstart_notebook_runs(monkeypatch):
    notebook = json.loads((ROOT / "notebooks" / "DiGate_Quickstart.ipynb").read_text())
    monkeypatch.chdir(ROOT / "notebooks")
    namespace = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), cell["id"], "exec"), namespace)
    assert len(namespace["oof"]) == len(namespace["patients"]) and namespace["oof"]["rank"].min() >= 1
