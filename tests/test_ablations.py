"""Tests of the ablations: that the options are neutral by default, that each one changes what it says it changes,
that the metrics and their bootstrap agree with each other and with sklearn, and that the runner trains, resumes and
evaluates on the demo cohort.

    pytest -q
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from digate import metrics as mt
from digate.features import BioFeatures, Standardizer, collate, load_cohort
from digate.model import DiGate
from digate.predict import ROUNDS
from digate.train import Options, finetune, inner_loss, load_clinvar, patient_losses, patient_weights, run_round

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "data" / "demo_cohort.h5"
sys.path.insert(0, str(ROOT / "scripts"))
import ablations as ab  # noqa: E402

TRAINED = ("no_pair_features", "no_clinical_weight")     # the ablations the runner test trains


@pytest.fixture(scope="module")
def patients():
    return load_cohort(DEMO, BioFeatures.load(), parts=list(ROUNDS.values()))


@pytest.fixture(scope="module")
def batch(patients):
    return collate(patients[:4], Standardizer.fit(patients))


# ------------------------------------------------------------------------------------- the options are neutral

def test_the_defaults_are_the_network_and_the_training_of_the_study(patients):
    assert Options() == Options(listwise_weight=1.0, bce_weight=1.0, clinical_weight=True, min_finalmeta=0.0,
                                network={})
    torch.manual_seed(0)
    default = DiGate()
    torch.manual_seed(0)
    explicit = DiGate(d=16, heads=4, dropout=0.2, encoder_dropout=0.1, variant_pooling="var", side_head=True,
                      pair_head=True, masked_pair_features=())
    assert list(default.state_dict()) == list(explicit.state_dict())
    for name, tensor in default.state_dict().items():
        assert torch.equal(tensor, explicit.state_dict()[name]), name
    std, batch = Standardizer.fit(patients), collate(patients[:2], Standardizer.fit(patients))
    default.eval(), explicit.eval()
    with torch.no_grad():
        assert torch.equal(default(batch)["log_score"], explicit(batch)["log_score"])
    assert sum(p.numel() for p in default.parameters()) == 7443


def test_a_run_with_the_default_options_is_the_run_without_them(patients):
    """Training a round with Options() gives the weights of training it with no options at all."""
    kwargs = dict(round_name="R1", seed=0, pretraining=False, max_epochs=1, log=lambda record: None)
    a, _, _ = run_round(patients, None, **kwargs)
    b, _, _ = run_round(patients, None, options=Options(), **kwargs)
    for name, tensor in a.state_dict().items():
        assert torch.equal(tensor, b.state_dict()[name]), name


@pytest.mark.parametrize("bad", [{"listwise_weight": 0.0, "bce_weight": 0.0}, {"bce_weight": -1.0},
                                 {"min_finalmeta": -1.0}, {"network": {"variant_pooling": "mean"}},
                                 {"network": {"side_head": False, "pair_head": False}},
                                 {"network": {"masked_pair_features": ["bioldist", "nope"]}},
                                 {"network": {"masked_pair_features": "bioldist"}}])
def test_the_options_are_checked(bad):
    with pytest.raises(ValueError):
        Options(**bad)


# ------------------------------------------------------------------------------------- what each option changes

def test_masked_pair_features_are_read_as_absent(batch):
    """A masked pair feature gives what an absent one gives: value 0 and presence bit 0."""
    torch.manual_seed(0)
    masked = DiGate(masked_pair_features=["bioldist", "kg_dist"]).eval()
    plain = DiGate().eval()
    plain.load_state_dict(masked.state_dict())
    present = batch.pair_present.clone()
    values = batch.pair_values.clone()
    present[:, [0, 2]] = False                                  # bioldist and kg_dist of PAIR_COLUMNS
    values[:, [0, 2]] = 0.0
    with torch.no_grad():
        out = masked(batch)
        same = plain(type(batch)(**{**vars(batch), "pair_values": values, "pair_present": present}))
        other = plain(batch)
    assert torch.equal(out["log_score"], same["log_score"])
    assert not torch.equal(out["log_score"], other["log_score"])


def test_a_network_without_a_head_scores_with_the_other_one(batch):
    torch.manual_seed(0)
    with torch.no_grad():
        sides_only = DiGate(pair_head=False).eval()(batch)
        pair_only = DiGate(side_head=False).eval()(batch)
    assert "pair" not in sides_only and {"side_a", "side_b"} <= set(sides_only)
    assert torch.allclose(sides_only["log_score"], torch.nn.functional.logsigmoid(sides_only["side_a"])
                          + torch.nn.functional.logsigmoid(sides_only["side_b"]))
    assert "side_a" not in pair_only and "pair" in pair_only
    assert torch.allclose(pair_only["log_score"], torch.nn.functional.logsigmoid(pair_only["pair"]))
    assert torch.allclose(pair_only["logit"], pair_only["pair"])
    # the heads that are gone leave no weight behind
    assert not any(name.startswith("pair_head") for name in DiGate(pair_head=False).state_dict())
    assert not any(name.startswith("side_head") for name in DiGate(side_head=False).state_dict())


def test_masked_mean_pooling_is_the_mean_of_the_valid_tokens(batch):
    """The variant vector of "masked_mean" is out_norm of the mean of the tokens the attention keeps."""
    torch.manual_seed(0)
    model = DiGate(variant_pooling="masked_mean").eval()
    tokens = {}
    model.encoder.layer.register_forward_hook(lambda _m, args, out: tokens.update(x=out, valid=args[1]))
    with torch.no_grad():
        z = model.encoder(batch.zygosity, batch.values, batch.present)
        mask = tokens["valid"].unsqueeze(-1).to(tokens["x"].dtype)
        assert torch.equal(z, model.encoder.out_norm((tokens["x"] * mask).sum(1) / mask.sum(1)))
        assert (tokens["valid"][:, 0]).all() and not tokens["valid"].all()      # zygosity always, some tool absent
        var = DiGate().eval()
        var.load_state_dict(model.state_dict())
        assert not torch.equal(z, var.encoder(batch.zygosity, batch.values, batch.present))


def test_the_weights_of_the_loss(batch):
    torch.manual_seed(0)
    model = DiGate().eval()
    with torch.no_grad():
        ce, bce = patient_losses(model(batch), batch)
    assert torch.equal(patient_weights(batch, True), batch.weight)
    assert torch.equal(patient_weights(batch, False), torch.ones_like(batch.weight))
    assert (batch.weight != 1).any()                                 # the demo patients have different FINALmeta
    combine = lambda o: float((patient_weights(batch, o.clinical_weight)
                               * (o.listwise_weight * ce + o.bce_weight * bce)).sum())
    assert combine(Options()) == pytest.approx(float((batch.weight * (ce + bce)).sum()))
    assert combine(Options(bce_weight=0.0)) == pytest.approx(float((batch.weight * ce).sum()))
    assert combine(Options(listwise_weight=0.0)) == pytest.approx(float((batch.weight * bce).sum()))
    assert combine(Options(bce_weight=2.0)) == pytest.approx(float((batch.weight * (ce + 2 * bce)).sum()))
    assert combine(Options(clinical_weight=False)) == pytest.approx(float((ce + bce).sum()))


def test_the_inner_loss_uses_the_same_weights(patients):
    torch.manual_seed(0)
    model, std = DiGate(), Standardizer.fit(patients)
    some = patients[:4]
    assert inner_loss(model, some, std, "cpu") == inner_loss(model, some, std, "cpu", Options())
    assert inner_loss(model, some, std, "cpu", Options(clinical_weight=False)) != inner_loss(model, some, std, "cpu")


def test_min_finalmeta_leaves_the_weak_patients_out_of_stage_2_only(patients, monkeypatch):
    """The filter applies to the training and inner patients of stage 2; the standardization stays the one of the
    round, fitted on its four parts."""
    seen = {}

    def spy(model, train, inner, std, rng, pretrained, device, max_epochs, log, options=None):
        seen.update(train=train, inner=inner, std=std)
        return []

    monkeypatch.setattr("digate.train.finetune", spy)
    run_round(patients, None, "R1", pretraining=False, options=Options(min_finalmeta=1.0), log=lambda r: None)
    assert seen["train"] and seen["inner"]
    assert all(p.finalmeta >= 1 for p in seen["train"] + seen["inner"])
    assert any(p.finalmeta < 1 for p in patients if p.part != "F1")           # there were patients to leave out
    full = Standardizer.fit([p for p in patients if p.part != "F1"])
    for name in full.mean:
        assert np.array_equal(seen["std"].mean[name], full.mean[name])
    with pytest.raises(ValueError, match="FINALmeta"):
        run_round(patients, None, "R1", pretraining=False, options=Options(min_finalmeta=9.0), log=lambda r: None)


# ------------------------------------------------------------------------------------- metrics

def toy_round(seed: int = 0, patients: int = 40, per: int = 12) -> dict:
    """A round of `patients` patients with `per` candidates each, scores rounded so that there are ties."""
    rng = np.random.default_rng(seed)
    patient = np.repeat(np.arange(patients), per)
    label = np.zeros(patients * per, dtype=np.int64)
    label[np.arange(patients) * per] = 1
    label[np.arange(patients) * per + 1] = -1                     # left out of every level
    score = np.round(rng.normal(size=patients * per) + label.clip(0) * 1.5, 1)
    l2 = rng.random(patients * per) < 0.3
    l2[label == 1] = True
    return {"scores": {"a": score, "b": score + rng.normal(scale=0.2, size=score.size)}, "label": label, "l2": l2,
            "patient": patient, "cluster": np.repeat(np.arange(patients // 4), 4)}


def test_levels():
    R = toy_round()
    l1 = mt.level_mask(R["label"], R["l2"], R["patient"], "L1")
    l2 = mt.level_mask(R["label"], R["l2"], R["patient"], "L2")
    assert l1.sum() == (np.asarray(R["label"]) >= 0).sum() and not l1[R["label"] == -1].any()
    assert (l2 <= (l1 & R["l2"])).all()
    for p in np.unique(R["patient"]):
        rows = (R["patient"] == p) & l2
        if rows.any():                                   # a patient enters L2 only with a rival on the pair
            assert (np.asarray(R["label"])[rows] == 1).sum() == 1 and (np.asarray(R["label"])[rows] == 0).any()
    with pytest.raises(ValueError):
        mt.level_mask(R["label"], R["l2"], R["patient"], "L3")


def test_threshold_and_fpr_at_95():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    score = np.array([0.9, 0.8, 0.7, 0.2, 0.85, 0.75, 0.1, 0.05])
    assert mt.threshold(y, score) == 0.2                       # ceil(0.95 * 4) = 4, the 4th highest positive
    assert mt.fpr_at_tpr(y, score) == 0.5                      # 0.85 and 0.75 are at or above 0.2, 0.1 and 0.05 not
    assert mt.threshold(y, score, 0.5) == 0.8 and mt.fpr_at_tpr(y, score, 0.5) == 0.25
    assert math.isnan(mt.fpr_at_tpr(np.array([0, 0]), np.array([1.0, 2.0])))
    assert math.isnan(mt.fpr_at_tpr(np.array([1, 1]), np.array([1.0, 2.0])))


def test_ranks_and_top_k_with_ties():
    score = np.array([1.0, 1.0, 1.0, 0.5])          # the causal candidate ties with one rival
    label = np.array([1, 0, 0, 0])
    patient = np.zeros(4, dtype=int)
    owners, above, tied = mt.causal_ranks(score, label, patient)
    assert owners.tolist() == [0] and above.tolist() == [0] and tied.tolist() == [2]
    assert mt.ranks(above, tied).tolist() == [2.0]                     # 1 + 0 + 2 / 2
    assert mt.top_k(above, tied, 1).tolist() == [1 / 3] and mt.top_k(above, tied, 10).tolist() == [1.0]
    with pytest.raises(ValueError, match="more than one causal candidate"):
        mt.causal_ranks(score, np.array([1, 1, 0, 0]), patient)


def test_the_metrics_of_a_round_match_sklearn():
    sklearn = pytest.importorskip("sklearn.metrics")
    R = toy_round()
    keep = np.asarray(R["label"]) >= 0
    y, s = np.asarray(R["label"])[keep], R["scores"]["a"][keep]
    m = mt.round_metrics(R["scores"]["a"], R["label"], R["l2"], R["patient"])["L1"]
    assert m["auc"] == pytest.approx(sklearn.roc_auc_score(y, s))
    assert m["pr_auc"] == pytest.approx(sklearn.average_precision_score(y, s))
    assert m["p1"] == pytest.approx(mt.fpr_at_tpr(y, s))


def test_the_bootstrap_reproduces_the_metrics_and_pairs_the_draws():
    rounds = [toy_round(0), toy_round(1)]
    result = mt.bootstrap(rounds, n_boot=100, seed=0)
    for level in mt.LEVELS:
        for name in mt.METRICS:
            observed = np.mean([mt.round_metrics(R["scores"]["a"], R["label"], R["l2"], R["patient"])[level][name]
                                for R in rounds])
            assert result["value"]["a"][level][name] == pytest.approx(observed, nan_ok=True), (level, name)
    difference = mt.compare(result, "a", "b")["L1"]["p1"]
    assert difference["diff"] == pytest.approx(result["value"]["b"]["L1"]["p1"] - result["value"]["a"]["L1"]["p1"])
    assert difference["ci"][0] <= difference["median"] <= difference["ci"][1]
    assert len(difference["rounds"]) == 2 and difference["n_valid"] <= 100
    assert mt.compare(result, "a", "a")["L1"]["p1"]["ci"] == [0.0, 0.0]        # the same draws, so paired
    with pytest.raises(ValueError, match="NaN"):
        mt.bootstrap([{**rounds[0], "scores": {"a": rounds[0]["scores"]["a"] * np.nan}}], n_boot=2)


def test_restrict_keeps_the_patients_of_a_stratum():
    R = toy_round()
    keep = np.zeros(40, dtype=bool)
    keep[[0, 5, 7]] = True
    out = mt.restrict(R, keep)
    assert len(out["label"]) == 3 * 12 and out["patient"].tolist() == np.repeat([0, 1, 2], 12).tolist()
    assert out["cluster"].tolist() == np.asarray(R["cluster"])[keep].tolist()
    assert np.array_equal(out["scores"]["a"], R["scores"]["a"][np.isin(R["patient"], [0, 5, 7])])
    with pytest.raises(ValueError, match="one value per patient"):
        mt.restrict({**R, "extra": np.zeros(3)}, keep)


def test_finalmeta_without_the_variant_evidence():
    assert mt.finalmeta_no_var([0, 2, 3], [0, 2, 2], [0, 0, 3]).tolist() == [0, 1, 3]
    assert mt.finalmeta_no_var([2], [0], [3]).tolist() == [1]          # GENEmeta 3 is the only FUNmeta 1
    with pytest.raises(ValueError, match="GENEmeta"):
        mt.finalmeta_no_var([0], [0], [4])


def test_on_causal_pair(patients):
    for p in patients[:5]:
        flag = mt.on_causal_pair(p.candidates, p.var_gene, p.label)
        genes = np.stack([p.var_gene[p.candidates[:, 0]], p.var_gene[p.candidates[:, 2]]], 1)
        causal = genes[p.label == 1][0]
        assert flag[p.label == 1].all() and (genes[flag] == causal).all()
        assert flag.sum() == (genes == causal).all(1).sum()
    assert not mt.on_causal_pair(patients[0].candidates, patients[0].var_gene,
                                np.zeros(len(patients[0].candidates), dtype=int)).any()


# ------------------------------------------------------------------------------------- the runner

def test_the_ablations_are_the_fifteen_of_the_study():
    assert len(ab.ABLATIONS) == 15
    assert ab.options_of("loss_bce_0.5") == Options(bce_weight=0.5)
    assert ab.options_of("hard_filter_finalmeta1") == Options(min_finalmeta=1.0, clinical_weight=False)
    assert ab.options_of("no_pretrain") == Options()           # it changes the stage, not the options
    assert ab.options_of(ab.REFERENCE) == Options()
    assert set(sum(ab.TABLES.values(), [])) == {ab.REFERENCE, ab.NO_LISTWISE, *ab.ABLATIONS}


@pytest.fixture(scope="module")
def trained(tmp_path_factory, patients):
    """Two ablations trained on the demo cohort, one epoch per stage: only the plumbing is being tested."""
    runs = tmp_path_factory.mktemp("ablations")
    n = ab.train_runs(patients, load_clinvar(DEMO), runs, "cpu", seeds=(0,), log=lambda line: None, names=TRAINED,
                      max_epochs=1, s1_max_epochs=1)
    return runs, n


def test_the_runner_trains_every_round_once_and_resumes(trained, patients):
    runs, n = trained
    assert n == len(TRAINED) * len(ROUNDS)
    for name in TRAINED:
        for round_name in ROUNDS:
            run = ab.run_dir(runs, name, round_name, 0)
            assert (run / "model.pt").exists() and (run / "config.json").exists()
            assert (run.parent / "standardizer.json").exists()
    config = ab.json.loads((ab.run_dir(runs, "no_pair_features", "R1", 0) / "config.json").read_text())
    assert config["network"]["masked_pair_features"] == ["bioldist", "bpo_sim", "kg_dist"]
    assert config["options"]["clinical_weight"] is True and config["pretraining"] is True
    again = ab.train_runs(patients, load_clinvar(DEMO), runs, "cpu", seeds=(0,), log=lambda line: None, names=TRAINED,
                          max_epochs=1, s1_max_epochs=1)
    assert again == 0                                          # a finished run is not trained twice


def test_the_runner_evaluates_and_writes_the_tables(trained, patients):
    runs, _ = trained
    rounds = ab.build_rounds(DEMO, runs, "cpu", seeds=(0,), names=[ab.REFERENCE, *TRAINED])
    assert [len(R["patient"]) for R in rounds] == [len(R["label"]) for R in rounds]
    assert list(rounds[0]["scores"]) == [ab.REFERENCE, ab.NO_LISTWISE, *TRAINED]
    # the listwise normalization keeps the order within a patient, so it changes no rank
    first = rounds[0]
    for p in np.unique(first["patient"]):
        rows = first["patient"] == p
        assert np.array_equal(np.argsort(-first["scores"][ab.REFERENCE][rows], kind="stable"),
                              np.argsort(-first["scores"][ab.NO_LISTWISE][rows], kind="stable"))
    report = ab.evaluate(rounds, n_boot=20, seed=0)
    assert sum(report["strata"]["all"]["patients"]) == len(patients)
    assert set(report["strata"]) >= {"all", "FINALmeta=0", "FINALmeta>=1"}
    for name in TRAINED:
        assert report["strata"]["all"]["differences"][name]["L1"]["p1"]["n_valid"] <= 20
    text = ab.tables_md(report)
    assert text.startswith("# Ablations of DiGate") and "| DiGate |" in text
    for name in TRAINED:
        assert f"| {name} |" in text
    assert "no_pair_head" not in text                          # an ablation that was not evaluated is left out
