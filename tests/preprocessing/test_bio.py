"""The building blocks of the gene and pair features: HGNC records, ISPP and HIPred (bio_features.py), STRING and
BiolDist (bio_ppi.py), GO and BPO_sim (bio_go.py), BOCK and KG_dist (bio_kg.py)."""

import gzip

import numpy as np
import pandas as pd
import pytest

import bio_features
import bio_go
import bio_kg
import bio_ppi
from common import Status


# ---------------------------------------------------------------------------------------------------- genes

def _hgnc():
    return pd.DataFrame({"hgnc_id": ["H:1", "H:2", "H:3"], "symbol": ["B3GNT2", "B4GAT1", "ANOS1"],
                         "location": ["2p15", "11q13.2", "Xp22.31"], "ensg": ["E1", "E2", "E3"], "locus_group": "",
                         "prev": [["B3GNT1"], ["B3GNT6", "B3GNT1"], ["KAL1"]], "alias": [[], [], []],
                         "uniprot": [["P1"], ["P2"], ["P3"]]})


def test_previous_symbol_used_only_when_the_other_claimants_have_their_own_row():
    gm = bio_features.map_genes(["B4GAT1", "KAL1"], _hgnc())
    assert gm.route == ["symbol", "prev:KAL1"]
    assert "B3GNT1" in gm.old_symbols(0, {"B3GNT1": 1, "B3GNT2": 2})       # B3GNT2 has its own row
    assert "B3GNT1" not in gm.old_symbols(0, {"B3GNT1": 1})                # B3GNT1 could be B3GNT2's


def test_a_symbol_of_two_records_is_an_error():
    with pytest.raises(ValueError, match="B3GNT1"):
        bio_features.map_genes(["B3GNT1"], _hgnc())                            # a previous symbol of two records


def test_ispp_xl_only_on_chrx_and_hipred_by_previous_symbol(tmp_path):
    pytest.importorskip("openpyxl")
    gm = bio_features.map_genes(["B3GNT2", "ANOS1"], _hgnc())
    ispp = tmp_path / "ISPP.xlsx"
    with pd.ExcelWriter(ispp) as writer:
        pd.DataFrame({"Gene": ["B3GNT2", "KAL1"], "AD": [0.1, 0.2], "AR": [0.3, 0.4]}).to_excel(
            writer, sheet_name="AD_AR", index=False)
        pd.DataFrame({"Gene": ["B3GNT2", "KAL1"], "XL": [0.5, 0.6]}).to_excel(writer, sheet_name="XL_rank", index=False)
    out = bio_features.ispp_scores(ispp, gm, np.array([False, True]))
    np.testing.assert_allclose(out["ispp_ad"][0], [0.1, 0.2])
    assert out["ispp_ad"][2] == ["B3GNT2", "KAL1"]                          # ANOS1 read by its 2016 symbol
    values, status, used = out["ispp_xl"]
    assert list(status) == [Status.NOT_APPLICABLE, Status.OK] and np.isnan(values[0])
    assert values[1] == pytest.approx(0.6)
    assert used == ["", "KAL1"]                                             # an autosome even when the sheet has it
    hipred = tmp_path / "HIPred.tsv"
    pd.DataFrame({"Gene": ["KAL1"], "Prob": [0.7]}).to_csv(hipred, sep="\t", index=False)
    values, status, _ = bio_features.hipred_scores(hipred, gm)
    assert list(status) == [Status.NOT_AVAILABLE, Status.OK] and np.isnan(values[0]) and values[1] == pytest.approx(0.7)


# ---------------------------------------------------------------------------------------------------- STRING

def test_combine_follows_string_formula():
    assert bio_ppi.combine(np.zeros((1, 2)))[0] == pytest.approx(0.041)    # only the prior is left
    assert bio_ppi.combine([[700, 0]])[0] == pytest.approx(0.700)          # one channel keeps its score
    p = 0.041
    a, b = (0.5 - p) / (1 - p), (0.6 - p) / (1 - p)
    expected = np.floor(((1 - (1 - a) * (1 - b)) * (1 - p) + p) * 1000 + 1e-6) / 1000
    assert bio_ppi.combine([[500, 600]])[0] == pytest.approx(expected)


def test_hgc_distance_is_edges_times_path_length():
    # A-B 0.5 (D 2), B-C 0.5 (D 2), A-C 0.2 (D 5); D isolated, E not in the network
    pytest.importorskip("scipy")
    links = pd.DataFrame({"protein1": ["A", "B", "B", "C", "A", "C", "D", "D"],
                          "protein2": ["B", "A", "C", "B", "C", "A", "A", "A"],
                          "experiments": [500, 500, 500, 500, 200, 200, 100, 100]})
    r = bio_ppi.hgc_distance(links, ["experiments"], ["A", "B", "C", "D", ""])
    # Dijkstra A->C: A-B-C (2 + 2 = 4) beats A-C (5); C = 2 edges, so B = 2 * 4 = 8
    assert r["value"][0, 2] == pytest.approx(8.0) and r["hops"][0, 2] == 2
    assert r["value"][0, 1] == pytest.approx(2.0) and r["hops"][0, 1] == 1
    assert r["status"][0, 3] == Status.UNREACHABLE                         # 0.1 < 0.15: no edge
    assert r["status"][0, 4] == Status.NOT_AVAILABLE
    assert r["status"][1, 1] == Status.NOT_APPLICABLE
    np.testing.assert_array_equal(r["value"], r["value"].T)


def test_text_mining_is_not_an_edge_when_left_out_of_the_channels():
    pytest.importorskip("scipy")
    links = pd.DataFrame({"protein1": ["A", "B"], "protein2": ["B", "A"], "experiments": [0, 0],
                          "textmining": [900, 900]})
    assert bio_ppi.hgc_distance(links, ["experiments"], ["A", "B"])["status"][0, 1] == Status.UNREACHABLE
    assert bio_ppi.hgc_distance(links, ["experiments", "textmining"], ["A", "B"])["status"][0, 1] == Status.OK


def test_string_ids_by_ensembl_gene_then_unique_symbol(tmp_path):
    path = tmp_path / "aliases.txt.gz"
    rows = [("9606.P1", "E1", "Ensembl_gene"), ("9606.P2", "S2", "Ensembl_HGNC_symbol"),
            ("9606.P3", "S3", "BioMart_HUGO"), ("9606.P4", "S3", "BioMart_HUGO")]
    with gzip.open(path, "wt") as fh:
        fh.write("#string_protein_id\talias\tsource\n" + "".join("\t".join(r) + "\n" for r in rows))
    ids, routes = bio_ppi.string_ids(path, ["E1", "E2", "E3"], ["S1", "S2", "S3"])
    assert ids == ["9606.P1", "9606.P2", ""] and routes == ["ensembl_gene", "symbol", "missing"]


# ---------------------------------------------------------------------------------------------------- GO

def _toy_go(tmp_path):
    obo = tmp_path / "go.obo"
    terms = [("GO:1", []), ("GO:2", ["GO:1"]), ("GO:3", ["GO:1"]), ("GO:4", ["GO:2"]), ("GO:5", ["GO:2"])]
    body = "format-version: 1.2\ndata-version: releases/toy\n\n" + "".join(
        f"[Term]\nid: {t}\nname: {t}\nnamespace: biological_process\n" + "".join(f"is_a: {p} ! x\n" for p in ps) + "\n"
        for t, ps in terms)
    obo.write_text(body + "[Typedef]\nid: part_of\nname: part of\n")
    rows = [("g1", "GO:4"), ("g2", "GO:5"), ("g3", "GO:3"), ("g4", "GO:2")]
    gaf = pd.DataFrame([{"db": "UniProtKB", "object_id": f"P{g}", "symbol": g, "qualifier": "involved_in",
                         "go_id": t, "reference": "PMID:1", "evidence": "IDA", "with_from": "", "aspect": "P"}
                        for g, t in rows])
    return bio_go.read_obo(obo), gaf


def test_simgic_and_pooled_best_match_average(tmp_path):
    pytest.importorskip("scipy")
    ont, gaf = _toy_go(tmp_path)
    s = bio_go.GoSimilarity(ont, gaf, "P", ["is_a"])
    # 4 genes: GO:1 all 4 (IC 0), GO:2 g1 g2 g4 (ln 4/3), GO:3 g3, GO:4 g1, GO:5 g2 (ln 4 each)
    ic2, ic4 = np.log(4 / 3), np.log(4)
    sim = s.term_matrix(["GO:4", "GO:5", "GO:3"])
    assert sim[0, 1] == pytest.approx(ic2 / (ic2 + 2 * ic4), rel=1e-6)    # common {1, 2}, union {1, 2, 4, 5}
    assert sim[0, 2] == pytest.approx(0.0, abs=1e-7)                       # common {1}: IC 0
    value, status = s.pair_values([["GO:4"], ["GO:5", "GO:3"], []])
    best = sim[0, 1]
    assert value[0, 1] == pytest.approx((best + best + 0.0) / 3, rel=1e-6)  # (sum of row maxima + col maxima) / 3
    assert status[0, 2] == Status.NOT_AVAILABLE and status[1, 1] == Status.NOT_APPLICABLE


def test_gaf_filters_not_evidence_and_blacklist(tmp_path):
    ont, gaf = _toy_go(tmp_path)
    gaf.loc[0, "qualifier"] = "NOT|involved_in"
    gaf.loc[1, "evidence"] = "IGI"
    gaf.loc[2, "reference"] = "PMID:99|GO_REF:1"
    kept, removed = bio_go.filter_gaf(gaf, ont, ["ND", "IGI"], {"99"})
    assert list(kept["symbol"]) == ["g4"]
    assert removed == {"not_qualifier": 1, "evidence": 1, "blacklisted_pmid": 1, "obsolete_term": 0}


# ---------------------------------------------------------------------------------------------------- KG_dist

def test_kg_dist_takes_the_shortest_path_with_most_node_types():
    # genes a, b; two shortest paths a-x-y-b: x, y both Pathway (k = 2) or x Pathway, z Tissue (k = 3)
    pytest.importorskip("scipy")
    types = ["Gene", "Pathway", "Tissue", "OligogenicCombination"]
    names = ["a", "b", "x", "y", "z", "oc", "c"]
    node_type = np.array([0, 0, 1, 1, 2, 3, 0], np.int8)
    edges = [(0, 2), (2, 3), (3, 1), (2, 4), (4, 1), (0, 5), (5, 1), (6, 6)]
    graph = bio_kg.Graph(types, node_type, np.array(names, object), np.array(names, object),
                         np.full(len(names), np.nan, np.float32), np.array([e[0] for e in edges], np.int32),
                         np.array([e[1] for e in edges], np.int32))
    r = bio_kg.kg_dist(graph, ["OligogenicCombination"], np.array([0, 1, 6, -1]))
    assert r["hops"][0, 1] == 3 and r["types"][0, 1] == 3
    assert r["value"][0, 1] == pytest.approx(1.0)                           # 3 / 3, not 3 / 2
    assert r["status"][0, 2] == Status.UNREACHABLE and r["status"][0, 3] == Status.NOT_AVAILABLE
    full = bio_kg.kg_dist(graph, [], np.array([0, 1]))
    assert full["value"][0, 1] == pytest.approx(1.0) and full["hops"][0, 1] == 2   # via the OC node: 2 / 2


def test_read_graphml_and_gene_nodes(tmp_path):
    path = tmp_path / "bock.graphml"
    path.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n<graphml xmlns="http://graphml.graphdrawing.org/xmlns">\n'
        '<graph id="G" edgedefault="directed">\n'
        '<node id="n0" labels=":Gene"><data key="labels">:Gene</data><data key="id">E1</data>'
        '<data key="name">S1</data><data key="rvis_exac">-0.5</data></node>\n'
        '<node id="n1" labels=":Gene"><data key="labels">:Gene</data><data key="id">E9</data>'
        '<data key="name">S2</data></node>\n'
        '<node id="n2" labels=":Pathway"><data key="labels">:Pathway</data><data key="id">R-1</data></node>\n'
        '<edge id="e0" source="n0" target="n2"/><edge id="e1" source="n2" target="n1"/>\n</graph>\n</graphml>\n')
    g = bio_kg.read_graphml(path)
    assert g.types == ["Gene", "Pathway"] and list(g.node_type) == [0, 0, 1]
    assert g.rvis[0] == pytest.approx(-0.5) and np.isnan(g.rvis[1])
    assert list(g.src) == [0, 2] and list(g.dst) == [2, 1]
    nodes, routes = bio_kg.gene_nodes(g, ["E1", "E2", "E3"], [["S1"], ["S2"], ["S3"]])
    assert list(nodes) == [0, 1, -1] and routes == ["ensembl_gene", "name:S2", "missing"]
