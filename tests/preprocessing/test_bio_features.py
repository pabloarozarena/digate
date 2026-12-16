"""bio_features.py on a synthetic world: one small file per resource (HGNC, ISPP, HIPred, STRING, GO, BOCK, the OLIDA
export) and a 1000 Genomes cache with four genes. The expected values are worked out by hand in the comments."""

import pytest

pytest.importorskip("openpyxl")
pytest.importorskip("scipy")

import gzip
import json
import sqlite3

import h5py
import numpy as np
import pandas as pd
from openpyxl import Workbook

import bio_features
from common import Status, sha256

GENES = ["AAA1", "BBB2", "CCC3", "XXX4"]       # XXX4 on chrX; BBB2 was OLDB in the 2016-2017 tables
OLIDA_PMID = "12345678"
LN = np.log(4 / 3), np.log(4)                   # IC of GO:2 and of GO:3, GO:4, GO:5 in the toy corpus (4 genes)


def _gaf_line(accession, symbol, term, reference, evidence):
    return "\t".join(["UniProtKB", accession, symbol, "involved_in", term, reference, evidence, "", "P", "name", "",
                      "protein", "taxon:9606", "20211215", "UniProt", "", ""]) + "\n"


def _node(nid, label, ident, name="", rvis=None):
    data = f'<data key="labels">:{label}</data><data key="id">{ident}</data><data key="name">{name}</data>'
    data += f'<data key="rvis_exac">{rvis}</data>' if rvis is not None else ""
    return f'<node id="{nid}" labels=":{label}">{data}</node>\n'


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Every input of bio_features in tmp_path, with the module's paths and SHA-256 pointed at them."""
    raw = tmp_path / "raw"
    raw.mkdir()
    files = {}

    files["hgnc"] = raw / "hgnc.txt"
    pd.DataFrame({"hgnc_id": ["HGNC:1", "HGNC:2", "HGNC:3", "HGNC:4", "HGNC:9"],
                  "symbol": ["AAA1", "BBB2", "CCC3", "XXX4", "ZZZ9"], "locus_group": "protein-coding gene",
                  "location": ["1p36", "2q11", "3p21", "Xq28", "9q34"], "alias_symbol": "",
                  "prev_symbol": ["", "OLDB", "", "", ""],
                  "ensembl_gene_id": ["ENSG1", "ENSG2", "ENSG3", "ENSG4", "ENSG9"],
                  "uniprot_ids": ["P1", "P2", "P3", "P4", "P9"]}).to_csv(files["hgnc"], sep="\t", index=False)

    files["ispp"] = raw / "ISPP.xlsx"
    with pd.ExcelWriter(files["ispp"]) as writer:
        pd.DataFrame({"Gene": ["AAA1", "OLDB", "CCC3", "XXX4"], "AD": [0.1, 0.2, 0.3, 0.4],
                      "AR": [0.5, 0.6, 0.7, 0.8]}).to_excel(writer, sheet_name="AD_AR", index=False)
        pd.DataFrame({"Gene": ["XXX4", "AAA1"], "XL": [0.9, 0.95]}).to_excel(writer, sheet_name="XL_rank", index=False)

    files["hipred"] = raw / "HIPred.tsv"
    pd.DataFrame({"Gene": ["AAA1", "OLDB", "XXX4"], "Prob": [0.11, 0.22, 0.44]}).to_csv(
        files["hipred"], sep="\t", index=False)

    # P1-P2 experiments 0.5 and P2-P3 database 0.5 (D = 2 each); P1-P4 text mining only, which is left out
    files["string_links"] = raw / "links.txt.gz"
    header = ("protein1 protein2 homology experiments experiments_transferred database database_transferred "
              "textmining textmining_transferred combined_score\n")
    edges = [("P1", "P2", "0 500 0 0 0 0 0 500"), ("P2", "P3", "0 0 0 500 0 0 0 500"),
             ("P1", "P4", "0 0 0 0 0 900 0 900")]
    with gzip.open(files["string_links"], "wt") as fh:
        fh.write(header + "".join(f"9606.{a} 9606.{b} {c}\n9606.{b} 9606.{a} {c}\n" for a, b, c in edges))
    files["string_aliases"] = raw / "aliases.txt.gz"
    aliases = [("P1", "ENSG1", "Ensembl_gene"), ("P2", "ENSG2", "Ensembl_gene"), ("P3", "CCC3", "Ensembl_HGNC_symbol"),
               ("P4", "ENSG4", "Ensembl_gene")]
    with gzip.open(files["string_aliases"], "wt") as fh:
        fh.write("#string_protein_id\talias\tsource\n" + "".join(f"9606.{p}\t{a}\t{s}\n" for p, a, s in aliases))

    # GO:1 > GO:2 > {GO:4, GO:5}, GO:1 > GO:3; CCC3's only annotation cites an OLIDA paper, XXX4's IGI one is dropped
    files["go_obo"] = raw / "go.obo"
    terms = [("GO:1", []), ("GO:2", ["GO:1"]), ("GO:3", ["GO:1"]), ("GO:4", ["GO:2"]), ("GO:5", ["GO:2"])]
    files["go_obo"].write_text("format-version: 1.2\ndata-version: releases/toy\n\n" + "".join(
        f"[Term]\nid: {t}\nname: {t}\nnamespace: biological_process\n" + "".join(f"is_a: {p} ! x\n" for p in ps) + "\n"
        for t, ps in terms))
    files["go_gaf"] = raw / "goa.gaf.gz"
    with gzip.open(files["go_gaf"], "wt") as fh:
        fh.write("!gaf-version: 2.2\n" + "".join(_gaf_line(*row) for row in [
            ("P1", "AAA1", "GO:4", "PMID:1", "IDA"), ("P2", "BBB2", "GO:5", "PMID:1", "IDA"),
            ("P3", "CCC3", "GO:3", f"PMID:{OLIDA_PMID}", "IDA"), ("P4", "XXX4", "GO:2", "PMID:1", "IDA"),
            ("P4", "XXX4", "GO:3", "PMID:1", "IGI"), ("P9", "ZZZ9", "GO:3", "PMID:1", "IDA")]))

    # AAA1 -Pathway- BBB2 -Tissue- CCC3; the dropped types would give AAA1-OC-CCC3 and link XXX4 to AAA1 and BBB2
    files["bock"] = raw / "bock.graphml"
    nodes = [_node("n0", "Gene", "ENSG1", "AAA1", 0.5), _node("n1", "Gene", "ENSG2", "BBB2", -0.3),
             _node("n2", "Gene", "ENSG3", "CCC3"), _node("n3", "Gene", "ENSG4", "XXX4", 1.0),
             _node("n4", "Pathway", "R-1"), _node("n5", "Tissue", "T-1"), _node("n6", "OligogenicCombination", "OLI1"),
             _node("n7", "Disease", "D-1"), _node("n8", "Phenotype", "HP:1")]
    links = [(0, 4), (4, 1), (1, 5), (5, 2), (0, 6), (6, 2), (3, 7), (7, 0), (3, 8), (8, 1)]
    files["bock"].write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n<graphml xmlns="http://graphml.graphdrawing.org/xmlns">\n'
        '<graph id="G" edgedefault="directed">\n' + "".join(nodes)
        + "".join(f'<edge id="e{k}" source="n{a}" target="n{b}"/>\n' for k, (a, b) in enumerate(links))
        + "</graph>\n</graphml>\n")

    olida = tmp_path / "OLIDA.xlsx"
    wb = Workbook()
    for row in (["OLIDA export"], ["OLIDA ID", "References"], ["OLI1", f"PMID: {OLIDA_PMID}"],
                ["OLI2", "7654321, 23456789"]):
        wb.active.append(row)
    wb.save(olida)

    universe = tmp_path / "negatives_cache.sqlite"
    db = sqlite3.connect(universe)
    db.execute("CREATE TABLE kv (ns TEXT, key TEXT, value TEXT)")
    for symbol, chrom in (("XXX4", "X"), ("CCC3", "3"), ("AAA1", "1"), ("BBB2", "2")):    # not in symbol order
        db.execute("INSERT INTO kv VALUES (?, ?, ?)", ("kg_gene_v1:maf=0.01", symbol,
                                                      json.dumps({"symbol": symbol, "chrom": chrom})))
    db.commit()
    db.close()

    resources = {name: (path.name, sha256(path)) for name, path in files.items()}
    for name, value in (("RAW", raw), ("RESOURCES", resources), ("OLIDA", olida), ("OLIDA_SHA256", sha256(olida)),
                        ("UNIVERSE", universe), ("OUTPUT", tmp_path / "out" / "bio_features.h5")):
        monkeypatch.setattr(bio_features, name, value)
    return tmp_path


def test_universe_genes_in_symbol_order_with_chrx(world):
    symbols, is_chrx = bio_features.universe_genes()
    assert symbols == GENES and list(is_chrx) == [False, False, False, True]


def test_universe_gene_outside_the_autosomes_and_x_is_an_error(world):
    db = sqlite3.connect(bio_features.UNIVERSE)
    db.execute("INSERT INTO kv VALUES (?, ?, ?)", ("kg_gene_v1:maf=0.01", "YYY5", json.dumps({"chrom": "Y"})))
    db.commit()
    db.close()
    with pytest.raises(ValueError, match="YYY5"):
        bio_features.universe_genes()


def test_check_inputs_reports_every_problem(world):
    (bio_features.RAW / "HIPred.tsv").unlink()
    (bio_features.RAW / "go.obo").write_text("changed\n")
    with pytest.raises(ValueError) as err:
        bio_features.check_inputs()
    assert "hipred" in str(err.value) and "go_obo" in str(err.value) and "hgnc" not in str(err.value)


def test_olida_pmids_from_the_references_column(world):
    assert bio_features.olida_pmids(bio_features.OLIDA) == {OLIDA_PMID, "7654321", "23456789"}


def test_compute_gives_the_values_worked_out_by_hand(world):
    symbols, is_chrx = bio_features.universe_genes()
    data, extra = bio_features.compute(bio_features.check_inputs(), symbols, is_chrx, log=lambda m: None)
    g = {c: (data[f"genes/values/{c}"], list(data[f"genes/status/{c}"])) for c in bio_features.GENE_COLUMNS}
    np.testing.assert_allclose(g["ispp_ad"][0], [0.1, 0.2, 0.3, 0.4], rtol=1e-6)    # BBB2 by its old symbol OLDB
    np.testing.assert_allclose(g["ispp_ar"][0], [0.5, 0.6, 0.7, 0.8], rtol=1e-6)
    assert g["ispp_xl"][1] == [Status.NOT_APPLICABLE] * 3 + [Status.OK]             # AAA1 is in the sheet: autosome
    assert g["ispp_xl"][0][3] == pytest.approx(0.9)
    assert g["hipred"][1] == [Status.OK, Status.OK, Status.NOT_AVAILABLE, Status.OK]
    assert g["hipred"][0][1] == pytest.approx(0.22)
    assert g["rvis"][1] == [Status.OK, Status.OK, Status.NOT_AVAILABLE, Status.OK]
    np.testing.assert_allclose(g["rvis"][0][[0, 1, 3]], [0.5, -0.3, 1.0], rtol=1e-6)

    value, status = data["pairs/values/bioldist"], data["pairs/status/bioldist"]
    assert value[0, 1] == pytest.approx(2.0) and value[1, 2] == pytest.approx(2.0)    # one edge of D = 1 / 0.5
    assert value[0, 2] == pytest.approx(8.0)                                          # 2 edges * (2 + 2)
    assert list(status[3, :3]) == [Status.UNREACHABLE] * 3                            # only a text-mining edge

    value, status = data["pairs/values/kg_dist"], data["pairs/status/kg_dist"]
    assert value[0, 1] == pytest.approx(1.0) and value[1, 2] == pytest.approx(1.0)    # Gene-Pathway-Gene: 2 / 2
    assert value[0, 2] == pytest.approx(4 / 3)                                        # not 1 through the OC node
    assert list(status[3, :3]) == [Status.UNREACHABLE] * 3                            # only through dropped types

    value, status = data["pairs/values/bpo_sim"], data["pairs/status/bpo_sim"]
    assert value[0, 1] == pytest.approx(LN[0] / (LN[0] + 2 * LN[1]), rel=1e-6)       # GO:4 against GO:5
    assert value[0, 3] == pytest.approx(LN[0] / (LN[0] + LN[1]), rel=1e-6)           # GO:4 against GO:2
    assert list(status[2]) == [Status.NOT_AVAILABLE] * 2 + [Status.NOT_APPLICABLE, Status.NOT_AVAILABLE]
    assert extra["go"]["removed"] == {"not_qualifier": 0, "evidence": 1, "blacklisted_pmid": 1, "obsolete_term": 0}

    assert list(data["genes/info/string_route"]) == ["ensembl_gene", "ensembl_gene", "symbol", "ensembl_gene"]
    assert list(data["genes/info/go_route"]) == ["uniprot", "uniprot", "none", "uniprot"]
    assert list(data["genes/index/bock_id"]) == ["ENSG1", "ENSG2", "ENSG3", "ENSG4"]


def test_check_mode_writes_nothing(world, capsys):
    assert bio_features.main(["--check"]) == 0
    report = json.loads(capsys.readouterr().out.split("\n", 1)[1])
    assert report["genes"] == 4 and report["on_chrx"] == 1 and report["hgnc_routes"] == {"symbol": 4}
    assert not bio_features.OUTPUT.exists() and not bio_features.OUTPUT.parent.exists()


def test_file_round_trip_with_presence_in_the_order_of_digate(world):
    assert bio_features.main([]) == 0
    f = bio_features.read_features()
    assert list(f["symbol"]) == GENES
    assert f["gene_values"].shape == (4, 5) and f["pair_values"].shape == (4, 4, 3)
    np.testing.assert_array_equal(f["gene_present"], f["gene_status"] == Status.OK)
    np.testing.assert_array_equal(f["pair_present"], f["pair_status"] == Status.OK)
    assert np.isfinite(f["gene_values"][f["gene_present"]]).all()
    assert np.isnan(f["gene_values"][~f["gene_present"]]).all()
    assert np.isnan(f["pair_values"][~f["pair_present"]]).all()
    np.testing.assert_array_equal(f["pair_status"], f["pair_status"].transpose(1, 0, 2))
    assert f["pair_values"][0, 2, 0] == pytest.approx(8.0) and f["pair_values"][0, 2, 2] == pytest.approx(4 / 3)
    assert f["gene_present"][:, 2].tolist() == [False, False, False, True]          # ispp_xl
    with h5py.File(bio_features.OUTPUT, "r") as h:
        attrs = {k: h.attrs[k] for k in ("genes_sha256", "inputs", "summary")}
    summary = json.loads(attrs["summary"])
    assert summary["pairs/status/bioldist"] == {"ok": 3, "unreachable": 3}            # each pair once
    assert set(json.loads(attrs["inputs"])) == {*bio_features.RESOURCES, "olida"}
    with pytest.raises(SystemExit, match="never replaced"):
        bio_features.main([])


def test_read_features_refuses_a_changed_dataset(world):
    bio_features.main([])
    with h5py.File(bio_features.OUTPUT, "r+") as h:
        h["genes/values/hipred"][0] = 0.5
    with pytest.raises(ValueError, match="genes/values/hipred"):
        bio_features.read_features()


def test_check_blocks_a_value_whose_status_is_not_ok():
    g = 2
    data = {}
    for c in bio_features.GENE_COLUMNS:
        data[f"genes/values/{c}"], data[f"genes/status/{c}"] = np.ones(g, np.float32), np.full(g, Status.OK, np.uint8)
    for c in bio_features.PAIR_COLUMNS:
        value, status = np.ones((g, g), np.float32), np.full((g, g), Status.OK, np.uint8)
        np.fill_diagonal(value, np.nan)
        np.fill_diagonal(status, Status.NOT_APPLICABLE)
        data[f"pairs/values/{c}"], data[f"pairs/status/{c}"] = value, status
    bio_features.check(data, g)
    data["genes/status/hipred"][1] = Status.NOT_AVAILABLE                             # a value is left with it
    data["pairs/status/kg_dist"][0, 1] = Status.UNREACHABLE                           # and the pair is asymmetric
    with pytest.raises(ValueError) as err:
        bio_features.check(data, g)
    assert "genes/hipred" in str(err.value) and "pairs/kg_dist" in str(err.value)
