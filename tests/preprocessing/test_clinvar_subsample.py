"""clinvar_subsample.py: the quotas of scheme M, the draw by gene, and the checks that stop the script before it writes
anything."""

import json
import random
from collections import Counter

import h5py
import numpy as np
import pytest

import clinvar_subsample
from clinvar_subsample import allocate, check_matched, main, quotas, stratified, subsample
from common import read_tsv, write_tsv

CLINVAR_COLUMNS = ("key", "gene", "chrom", "pos", "ref", "alt", "label", "clinical_significance", "review_status",
                   "stars", "variation_id", "allele_id", "n_rows", "consequence", "eligible", "not_eligible",
                   "in_patients")


def clinvar_row(i, gene, label, consequence, eligible="1", chrom="1"):
    return {"key": f"{chrom}:{1000 + i}:A:G", "gene": gene, "chrom": chrom, "pos": str(1000 + i), "ref": "A",
            "alt": "G", "label": label, "clinical_significance": "Pathogenic" if label == "1" else "Benign",
            "review_status": "criteria provided, single submitter", "stars": "1", "variation_id": str(i),
            "allele_id": str(i), "n_rows": "1", "consequence": consequence if eligible == "1" else "intron_variant",
            "eligible": eligible, "not_eligible": "" if eligible == "1" else "consequence", "in_patients": "0"}


def strings(values):
    return np.array(values, dtype=h5py.string_dtype())


def world(tmp_path, mode="vep", test_key_in_clinvar=False):
    """Synthetic inputs: 30 P/LP (15 missense, 15 stop_gained) and 63 B/LB (60 missense, 3 stop_gained) eligible
    ClinVar variants in 3 genes, 10 not eligible; 3 patients, one of them in the Test part."""
    clinvar, patients = tmp_path / "clinvar", tmp_path / "patients"
    clinvar.mkdir(parents=True)
    patients.mkdir(parents=True)
    rows = [clinvar_row(i, f"G{i % 3}", "1", ("missense_variant", "stop_gained")[i % 2]) for i in range(30)]
    rows += [clinvar_row(100 + i, f"G{i % 3}", "0", "missense_variant") for i in range(60)]
    rows += [clinvar_row(300 + i, f"G{i}", "0", "stop_gained") for i in range(3)]
    rows += [clinvar_row(200 + i, "G0", "0", "", eligible="0") for i in range(10)]
    if test_key_in_clinvar:
        rows.append(clinvar_row(900, "G9", "1", "missense_variant", chrom="2"))     # the key of the Test patient
    rows[0]["in_patients"] = "1"                                                     # 1:1000:A:G, a CV patient's
    write_tsv(clinvar / "filtered.tsv", CLINVAR_COLUMNS, rows)
    n = sum(r["eligible"] == "1" for r in rows)
    (clinvar / "filtered_summary.json").write_text(json.dumps({"mode": mode, "set": {"variants": n}}))
    keys = ["1:1000:A:G", "3:5:C:T", "2:1900:A:G", "4:7:G:A"]                   # 2:1900 = clinvar_row(900, chrom 2)
    with h5py.File(patients / "candidates.h5", "w") as f:
        f["variants/key"], f["variants/gene"] = strings(keys), strings(["G0", "G5", "G9", "G6"])
        f["patient_variants/patient"] = np.array([0, 0, 1, 2], dtype=np.int32)
        f["patient_variants/variant"] = np.array([0, 1, 2, 3], dtype=np.int32)
    write_tsv(patients / "patients.tsv", ("patient_id", "part"),
              [{"patient_id": "A_P1", "part": "F1"}, {"patient_id": "B_P1", "part": "Test"},
               {"patient_id": "C_P1", "part": "F2"}])
    return ["--clinvar-dir", str(clinvar), "--patients-dir", str(patients)]


def test_allocate():
    assert allocate({"a": 10, "b": 5, "c": 1}, 8) == {"a": 4, "b": 3, "c": 1}      # one each, then proportions
    assert allocate({"a": 10, "b": 5, "c": 1}, 2) == {"a": 1, "b": 1, "c": 0}      # fewer than the strata
    assert allocate({"a": 2, "b": 1}, 5) == {"a": 2, "b": 1}                       # everything
    rng = random.Random(0)
    for _ in range(200):
        sizes = {i: rng.randint(1, 40) for i in range(rng.randint(1, 12))}
        n = rng.randint(0, sum(sizes.values()))
        out = allocate(sizes, n)
        assert sum(out.values()) == n and all(0 <= out[s] <= sizes[s] for s in sizes)


def test_quotas_are_the_same_for_both_classes_and_shrink_symmetrically():
    rows = [clinvar_row(i, "G0", "1", "missense_variant") for i in range(20)]
    rows += [clinvar_row(100 + i, "G1", "1", "stop_gained") for i in range(10)]
    rows += [clinvar_row(200 + i, "G2", "1", "splice_donor_variant") for i in range(4)]
    rows += [clinvar_row(300 + i, f"G{i % 3}", "0", "missense_variant") for i in range(30)]
    rows += [clinvar_row(400 + i, "G1", "0", "stop_gained") for i in range(2)]
    rows += [clinvar_row(500 + i, "G2", "0", "splice_donor_variant") for i in range(6)]
    rows += [clinvar_row(600 + i, "G0", "0", "inframe_insertion") for i in range(3)]      # no P/LP of it: quota 0
    caps = {"inframe_insertion": 0, "missense_variant": 20, "splice_donor_variant": 4, "stop_gained": 2}
    assert quotas(rows, 10 ** 6) == quotas(rows, 52) == caps                     # the matched maximum, 26 per class
    assert quotas(rows, 20) == {**caps, "missense_variant": 4}                   # smaller: missense gives way
    small = quotas(rows, 8)                                                      # below the non-missense maxima
    assert sum(small.values()) == 4 and all(small[c] <= caps[c] for c in caps)


def test_subsample_is_matched_drawn_by_gene_and_seeded():
    rows = [clinvar_row(i, f"G{i % 2}", "1", "missense_variant") for i in range(20)]
    rows += [clinvar_row(100 + i, f"G{i % 3}", "1", "stop_gained") for i in range(30)]
    rows += [clinvar_row(200 + i, f"G{i % 4}", "0", "missense_variant") for i in range(40)]
    rows += [clinvar_row(300 + i, "G0", "0", "stop_gained") for i in range(5)]
    chosen, quota = subsample(rows, 10 ** 6, 42)
    assert quota == {"missense_variant": 20, "stop_gained": 5}
    counts = {label: Counter(r["consequence"] for r in chosen[label]) for label in ("1", "0")}
    assert counts["1"] == counts["0"] == Counter(quota)
    assert {r["gene"] for r in chosen["0"] if r["consequence"] == "missense_variant"} == {"G0", "G1", "G2", "G3"}
    assert {r["gene"] for r in chosen["1"] if r["consequence"] == "stop_gained"} == {"G0", "G1", "G2"}
    again, _ = subsample(rows, 10 ** 6, 42)
    assert [r["key"] for r in again["0"]] == [r["key"] for r in chosen["0"]]
    assert [r["key"] for r in subsample(rows, 10 ** 6, 7)[0]["0"]] != [r["key"] for r in chosen["0"]]
    smaller, quota = subsample(rows, 20, 42)                                     # 10 per class
    assert quota == {"missense_variant": 5, "stop_gained": 5}
    assert len(smaller["1"]) == len(smaller["0"]) == 10


def test_subsample_keeps_the_classes_equal():
    rows = [clinvar_row(i, "G0", "1", "missense_variant") for i in range(3)]
    rows += [clinvar_row(100 + i, "G0", "0", "missense_variant") for i in range(50)]
    chosen, quota = subsample(rows, 40, 42)
    assert len(chosen["1"]) == len(chosen["0"]) == 3 and quota == {"missense_variant": 3}
    assert len(stratified(rows, len(rows), random.Random(0))) == len(rows)


def test_check_matched():
    plp = [clinvar_row(1, "G0", "1", "missense_variant"), clinvar_row(2, "G0", "1", "stop_gained")]
    blb = [clinvar_row(3, "G1", "0", "missense_variant"), clinvar_row(4, "G2", "0", "stop_gained")]
    check_matched({"1": plp, "0": blb})
    with pytest.raises(SystemExit, match="differ on the consequences"):
        check_matched({"1": plp, "0": [blb[0], blb[0]]})


def test_main_end_to_end(tmp_path):
    argv = world(tmp_path) + ["--target", "20"]
    main(argv)
    sample = read_tsv(tmp_path / "clinvar" / "subsample.tsv")
    summary = json.loads((tmp_path / "clinvar" / "subsample_summary.json").read_text())
    counts = {label: Counter(r["consequence"] for r in sample if r["label"] == label) for label in ("1", "0")}
    assert counts["1"] == counts["0"] == Counter({"missense_variant": 7, "stop_gained": 3})
    assert summary["clinvar"]["quota_by_consequence"] == {"missense_variant": 7, "stop_gained": 3}
    assert summary["scheme"]["name"] == "M" and summary["clinvar"]["in_test_patients"] == 0
    assert tuple(sample[0]) == CLINVAR_COLUMNS and all(r["eligible"] == "1" for r in sample)
    first = (tmp_path / "clinvar" / "subsample.tsv").read_bytes()
    main(argv)
    assert (tmp_path / "clinvar" / "subsample.tsv").read_bytes() == first


def test_main_stops_when_counts_do_not_add_up(tmp_path):
    with pytest.raises(SystemExit, match="without VEP"):
        main(world(tmp_path / "a", mode="no_vep (steps 1-7)") + ["--target", "20"])
    argv = world(tmp_path / "b") + ["--target", "20"]
    summary = tmp_path / "b" / "clinvar" / "filtered_summary.json"
    summary.write_text(json.dumps({"mode": "vep", "set": {"variants": 1}}))
    with pytest.raises(SystemExit, match="eligible rows"):
        main(argv)
    with pytest.raises(SystemExit, match="Test patient"):
        main(world(tmp_path / "c", test_key_in_clinvar=True) + ["--target", "1000"])
    assert not any((tmp_path / d / "clinvar" / "subsample.tsv").exists() for d in "abc")      # nothing written


def test_main_stops_when_the_classes_differ(tmp_path, monkeypatch):
    matched = clinvar_subsample.subsample

    def unmatched(rows, target, seed):
        chosen, quota = matched(rows, target, seed)
        return {"1": chosen["1"], "0": chosen["0"][:-1]}, quota

    monkeypatch.setattr(clinvar_subsample, "subsample", unmatched)
    with pytest.raises(SystemExit, match="differ on the consequences"):
        main(world(tmp_path) + ["--target", "20"])
    assert not (tmp_path / "clinvar" / "subsample.tsv").exists()                    # nothing written
