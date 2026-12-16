#!/usr/bin/env python3
"""The gene and gene-pair features of DiGate for the 786 genes of the universe, after VarCoPP 2.0 (Versbraegen et al.,
BMC Bioinformatics 2023):

    genes   ispp_ad, ispp_ar, ispp_xl (chrX genes only), hipred, rvis (ExAC, on the gene nodes of BOCK)
    pairs   bioldist  STRING v12.5 physical network, without text mining (bio_ppi.py)
            bpo_sim   GO 2021-12-15 biological process, without NOT qualifiers, the evidence codes ND and IGI and every
                      annotation citing an OLIDA paper (the PMIDs of the References of the OLIDA export; bio_go.py)
            kg_dist   BOCK v1.0 without the OligogenicCombination, Disease and Phenotype nodes (bio_kg.py)

Every gene is matched to one HGNC record: by approved symbol, else by a previous symbol, else by an alias symbol, each
only when it names a single record. The record gives the Ensembl gene ID that joins the networks (STRING, BOCK), the
UniProt accessions that join GO, and the previous symbols that read the 2016-2017 tables (ISPP, HIPred), whose keys
are the symbols of that time. ISPP (Hsu et al., Bioinformatics 2016) and HIPred (Shihab et al., Bioinformatics 2017)
are read as published, raw scores: these files reproduce VarCoPP 2.0's values. ISPP_XL exists only for the genes on
chrX; elsewhere it is not applicable, even for the few autosomal genes listed in the XL sheet (VarCoPP ignores them
too).

The genes are those of the universe, from the 1000 Genomes cache of the dataset (dataset/work/negatives_cache.sqlite:
only their symbol and chromosome are used), in symbol order. No patient, candidate or label is read: the file does not
depend on the split. Nothing is imputed and no sentinel is written: a value that is not ok is NaN, and its status says
why (common.Status). A value is present when its status is ok (read_features).

The resources (external/bio/raw/) are only read, each checked against its SHA-256 below before use. They are
untrusted input: they are only parsed, never executed.

    .venv/bin/python scripts/preprocessing/bio_features.py --check
        the inputs and their SHA-256, the genes and their HGNC records; nothing is written
    .venv/bin/python scripts/preprocessing/bio_features.py
        the file features/bio/bio_features.h5 (CPU, minutes)

The file (G genes):
    /genes/index/{symbol, hgnc_id, hgnc_symbol, ensembl_gene_id, uniprot_ids, string_id, bock_id}   (G,)    str
    /genes/values/{ispp_ad, ispp_ar, ispp_xl, hipred, rvis}                                      (G,)    float32
    /genes/status/{the same names}                                                               (G,)    uint8
    /genes/info/is_chrx                                                                          (G,)    bool
    /genes/info/{hgnc_route, ispp_symbol, hipred_symbol, bock_route, string_route, go_route}       (G,)    str
    /pairs/values/{bioldist, bpo_sim, kg_dist}                                                   (G, G)  float32
    /pairs/status/{the same names}                                                               (G, G)  uint8

Pair matrices are symmetric, rows and columns in gene order, the diagonal not applicable. Attributes: description,
genes_sha256 (the symbols joined by newlines), universe, inputs (path and SHA-256 of every input), parameters,
status_legend, summary (status counts, each pair once; routes; network sizes; GO filters), versions and sha256 (of
every dataset, checked when the file is read). The file is written to a temporary file, read back and renamed into
place; an existing file is never replaced.
"""

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import bio_go
import bio_kg
import bio_ppi
from common import KG_CACHE, OLIDA_XLSX, REPO_DIR, STATUS_LEGEND, Status, load_kg_genes, sha256

RAW = REPO_DIR / "external" / "bio" / "raw"
OUTPUT = REPO_DIR / "features" / "bio" / "bio_features.h5"
UNIVERSE = KG_CACHE
OLIDA = OLIDA_XLSX
RESOURCES = {       # name -> (path under external/bio/raw/, SHA-256): the releases the features are computed on
    "hgnc": ("hgnc/2026-11-26/hgnc_complete_set.txt",
             "46b83736ec351f15e22331575dce2f08416c5233765b26a08c65e6b42e56b651"),
    "ispp": ("ispp/hsu2016_supplementary/ISPP.xlsx",
             "28e9df11eaa37e789752159397914dd354025b3c501ea148e34b07516fec41ce"),
    "hipred": ("hipred/shihab2017_github/HIPred.tsv",
               "d16a187110ec8380edcde064ba5c42410f5fe3eb6f0e0f17961753b025b65e9e"),
    "string_links": ("string/v12.5/9606.protein.physical.links.full.v12.5.txt.gz",
                     "6182e76caef148027491cf7f50c7cc41114aa4326d8a7d4fb31681099ff3eaea"),
    "string_aliases": ("string/v12.5/9606.protein.aliases.v12.5.txt.gz",
                       "b65f730b993ed0c1bd72edf4565d3d425db42861101b29699704810e8f125680"),
    "go_obo": ("go/2021-12-15/go-basic.obo", "1ce9dcc9835de8cb7ea670b009c3ea07285aed45a3fb07b98b49ba0b208d944a"),
    "go_gaf": ("go/2021-12-15/goa_human.gaf.gz", "21d93fd4cf647894ea72dc8d7c2411d50b2d57308de3a019e2555d09711bc7ef"),
    "bock": ("bock/v1.0_2022-12-14/graphml/bock.graphml",
             "817ee465ca0f7451432e6122a8084a80350b19813ef3e70a42e552c0be5ae8ae"),
}
OLIDA_SHA256 = "5cf813aa88b64c537c50a481dc228f5b2b342d3b6c0aeeaed8df978366524c6b"   # the OLIDA export of 14-10-2026
GENE_COLUMNS = ("ispp_ad", "ispp_ar", "ispp_xl", "hipred", "rvis")   # the order of digate.features.GENE_COLUMNS
PAIR_COLUMNS = ("bioldist", "bpo_sim", "kg_dist")                    # the order of digate.features.PAIR_COLUMNS
PARAMETERS = {      # what each network keeps, and what it leaves out because it could carry OLIDA itself
    "string": {"channels": ["experiments", "experiments_transferred", "database", "database_transferred"],
               "prior": bio_ppi.PRIOR, "min_score": bio_ppi.MIN_SCORE},
    "go": {"aspect": "P", "relations": ["is_a"], "exclude_evidence": ["ND", "IGI"],
           "blacklist": "PMIDs of the References column of the OLIDA export"},
    "kg": {"drop_types": ["OligogenicCombination", "Disease", "Phenotype"]},
}
CHROMOSOMES = {str(c) for c in range(1, 23)} | {"X"}


def check_inputs(raw=None, olida=None, resources=None, olida_sha256=None) -> dict:
    """Path of every input, each checked against its SHA-256 (all problems reported at once)."""
    raw, resources = Path(raw or RAW), resources or RESOURCES
    specs = {name: (raw / rel, digest) for name, (rel, digest) in resources.items()}
    specs["olida"] = (Path(olida or OLIDA), olida_sha256 or OLIDA_SHA256)
    paths, problems = {}, []
    for name, (path, expected) in specs.items():
        if not path.exists():
            problems.append(f"{name}: {path} not found")
        elif sha256(path) != expected:
            problems.append(f"{name}: {path} has another SHA-256 than {expected}")
        paths[name] = path
    if problems:
        raise ValueError("inputs:\n  " + "\n  ".join(problems))
    return paths


def universe_genes(path=None) -> tuple[list, np.ndarray]:
    """The genes of the universe in symbol order and whether each is on chrX, from the 1000 Genomes cache."""
    genes = load_kg_genes(path or UNIVERSE)
    symbols = sorted(genes)
    chrom = [str(genes[s].get("chrom", "")) for s in symbols]
    bad = [f"{s} ({c or 'none'})" for s, c in zip(symbols, chrom) if c not in CHROMOSOMES]
    if bad:
        raise ValueError(f"genes outside chromosomes 1-22 and X: {bad}")
    return symbols, np.array([c == "X" for c in chrom])


def olida_pmids(path) -> set[str]:
    """PMIDs of the References column of the OLIDA export (header on the second row)."""
    refs = pd.read_excel(path, header=1)["References"].dropna().astype(str)
    return {p for value in refs for p in re.findall(r"\d{6,9}", value)}


# ------------------------------------------------------------------------------------- genes: HGNC, ISPP and HIPred

def _split_bar(value) -> list[str]:
    if not isinstance(value, str):
        return []
    return [s.strip().strip('"') for s in value.split("|") if s.strip().strip('"')]


def read_hgnc(path) -> pd.DataFrame:
    """HGNC complete set: one row per record, list columns prev, alias and uniprot."""
    hg = pd.read_csv(path, sep="\t", dtype=str, low_memory=False)
    out = pd.DataFrame({"hgnc_id": hg["hgnc_id"], "symbol": hg["symbol"], "location": hg["location"].fillna(""),
                        "ensg": hg["ensembl_gene_id"].fillna(""), "locus_group": hg["locus_group"].fillna("")})
    for column, source in (("prev", "prev_symbol"), ("alias", "alias_symbol"), ("uniprot", "uniprot_ids")):
        out[column] = hg[source].map(_split_bar)
    return out


@dataclass
class GeneMap:
    """One row per gene, in the order of the genes given."""

    symbol: list            # the genes' symbols
    hgnc_row: list          # row of the HGNC table
    route: list             # "symbol", "prev:<old>" or "alias:<old>"
    hgnc: pd.DataFrame      # the HGNC table

    def field(self, name) -> list:
        return [self.hgnc.at[r, name] for r in self.hgnc_row]

    def old_symbols(self, i, table) -> list[str]:
        """Keys this gene may have in a symbol-keyed table of an older release: its approved and own symbols, then
        each previous symbol that is nobody else's approved symbol and whose other claimants (records that had it
        as a previous symbol too) have rows of their own in the table. B3GNT1, for instance, was renamed B3GNT2 in
        2006 and B4GAT1 in 2014: a 2016 table that also lists B3GNT2 means B4GAT1 by B3GNT1."""
        if not hasattr(self, "_claims"):
            approved, claims = {}, {}
            for hid, sym, prev in zip(self.hgnc["hgnc_id"], self.hgnc["symbol"], self.hgnc["prev"]):
                approved.setdefault(sym, set()).add(hid)
                for name in prev:
                    claims.setdefault(name, set()).add(hid)
            self._approved, self._claims = approved, claims
            self._symbol_of = dict(zip(self.hgnc["hgnc_id"], self.hgnc["symbol"]))
        rec = self.hgnc.loc[self.hgnc_row[i]]
        names = [rec["symbol"], self.symbol[i]]
        for old in rec["prev"]:
            if self._approved.get(old, set()) - {rec["hgnc_id"]}:
                continue
            if all(self._symbol_of[h] in table for h in self._claims[old] - {rec["hgnc_id"]}):
                names.append(old)
        return list(dict.fromkeys(names))


def map_genes(symbols, hgnc: pd.DataFrame) -> GeneMap:
    """Match each symbol to a single HGNC record (approved symbol, then previous, then alias)."""
    by = {"symbol": {}, "prev": {}, "alias": {}}
    for row, rec in hgnc.iterrows():
        by["symbol"].setdefault(rec["symbol"], set()).add(row)
        for kind in ("prev", "alias"):
            for name in rec[kind]:
                by[kind].setdefault(name, set()).add(row)
    rows, routes = [], []
    for s in symbols:
        for kind in ("symbol", "prev", "alias"):
            hits = by[kind].get(s, set())
            if len(hits) == 1:
                rows.append(hits.pop())
                routes.append(kind if kind == "symbol" else f"{kind}:{s}")
                break
        else:
            raise ValueError(f"gene {s}: no single HGNC record by symbol, previous or alias symbol")
    return GeneMap(list(symbols), rows, routes, hgnc)


def _table_values(genes: GeneMap, table: dict) -> tuple[np.ndarray, np.ndarray, list]:
    """Values of a symbol-keyed table for every gene, with status and the key used ("" when absent)."""
    n = len(genes.symbol)
    values, status, used = np.full(n, np.nan, np.float32), np.full(n, Status.NOT_AVAILABLE, np.uint8), [""] * n
    for i in range(n):
        for name in genes.old_symbols(i, table):
            if name in table:
                values[i], status[i], used[i] = table[name], Status.OK, name
                break
    return values, status, used


def _symbol_table(df: pd.DataFrame, column: str, what: str) -> dict:
    df = df[["Gene", column]].dropna()
    dup = df[df.duplicated("Gene", keep=False)]
    if (dup.groupby("Gene")[column].nunique() > 1).any():
        raise ValueError(f"{what}: a gene appears twice with different values")
    return dict(zip(df["Gene"].astype(str), df[column].astype(float)))


def ispp_scores(path, genes: GeneMap, is_chrx: np.ndarray) -> dict:
    """ISPP_AD, ISPP_AR (sheet AD_AR) and ISPP_XL (sheet XL_rank, chrX genes only): raw scores."""
    ad_ar = pd.read_excel(path, sheet_name="AD_AR")
    xl = pd.read_excel(path, sheet_name="XL_rank")
    out = {}
    for name, df, column in (("ispp_ad", ad_ar, "AD"), ("ispp_ar", ad_ar, "AR"), ("ispp_xl", xl, "XL")):
        values, status, used = _table_values(genes, _symbol_table(df, column, f"ISPP {column}"))
        if name == "ispp_xl":
            values[~is_chrx], status[~is_chrx] = np.nan, Status.NOT_APPLICABLE
            used = [u if x else "" for u, x in zip(used, is_chrx)]
        out[name] = (values, status, used)
    return out


def hipred_scores(path, genes: GeneMap) -> tuple[np.ndarray, np.ndarray, list]:
    """HIPred probability of haploinsufficiency (column Prob)."""
    df = pd.read_csv(path, sep="\t")
    return _table_values(genes, _symbol_table(df, "Prob", "HIPred"))


def compute(paths: dict, symbols: list, is_chrx: np.ndarray, log=print) -> tuple[dict, dict]:
    """The datasets of the file and what the summary adds (network sizes, GO filters)."""
    g, is_chrx, extra = len(symbols), np.asarray(is_chrx, bool), {}

    log("genes: HGNC, ISPP, HIPred")
    gmap = map_genes(symbols, read_hgnc(paths["hgnc"]))
    ensg, approved, uniprot = gmap.field("ensg"), gmap.field("symbol"), gmap.field("uniprot")
    data = {"genes/index/symbol": np.array(symbols, object),
            "genes/index/hgnc_id": np.array(gmap.field("hgnc_id"), object),
            "genes/index/hgnc_symbol": np.array(approved, object),
            "genes/index/ensembl_gene_id": np.array(ensg, object),
            "genes/index/uniprot_ids": np.array(["|".join(u) for u in uniprot], object),
            "genes/info/is_chrx": is_chrx, "genes/info/hgnc_route": np.array(gmap.route, object)}
    for name, (values, status, used) in ispp_scores(paths["ispp"], gmap, is_chrx).items():
        data[f"genes/values/{name}"], data[f"genes/status/{name}"] = values, status
        if name == "ispp_ad":
            data["genes/info/ispp_symbol"] = np.array(used, object)
    values, status, used = hipred_scores(paths["hipred"], gmap)
    data |= {"genes/values/hipred": values, "genes/status/hipred": status,
             "genes/info/hipred_symbol": np.array(used, object)}

    log("BOCK: reading the graph")
    graph = bio_kg.read_graphml(paths["bock"])
    nodes, routes = bio_kg.gene_nodes(graph, ensg, [[a, s] for a, s in zip(approved, symbols)])
    rvis = np.where(nodes >= 0, graph.rvis[np.maximum(nodes, 0)], np.nan).astype(np.float32)
    data |= {"genes/index/bock_id": np.array([graph.node_id[n] if n >= 0 else "" for n in nodes], object),
             "genes/info/bock_route": np.array(routes, object), "genes/values/rvis": rvis,
             "genes/status/rvis": np.where(np.isfinite(rvis), Status.OK, Status.NOT_AVAILABLE).astype(np.uint8)}
    drop = PARAMETERS["kg"]["drop_types"]
    log(f"KG_dist on BOCK without {drop} ({int((nodes >= 0).sum())}/{g} genes on a node)")
    k = bio_kg.kg_dist(graph, drop, nodes, log)
    data |= {"pairs/values/kg_dist": k["value"], "pairs/status/kg_dist": k["status"]}
    extra["bock"] = {"nodes_with_edges": k["n_nodes"], "edges": k["n_edges"]}
    del graph

    log("STRING: BiolDist")
    sid, routes = bio_ppi.string_ids(paths["string_aliases"], ensg, approved)
    s = PARAMETERS["string"]
    b = bio_ppi.hgc_distance(bio_ppi.read_links(paths["string_links"]), s["channels"], sid, s["prior"], s["min_score"])
    data |= {"genes/index/string_id": np.array(sid, object), "genes/info/string_route": np.array(routes, object),
             "pairs/values/bioldist": b["value"], "pairs/status/bioldist": b["status"]}
    extra["string"] = {"proteins": b["n_proteins"], "edges": b["n_edges"]}

    log("GO: BPO_sim")
    p = PARAMETERS["go"]
    ont = bio_go.read_obo(paths["go_obo"])
    blacklist = olida_pmids(paths["olida"])
    kept, removed = bio_go.filter_gaf(bio_go.read_gaf(paths["go_gaf"]), ont, p["exclude_evidence"], blacklist)
    sim = bio_go.GoSimilarity(ont, kept, p["aspect"], p["relations"])
    found = [sim.gene_terms(uniprot[i], gmap.old_symbols(i, sim.by_symbol)) for i in range(g)]
    data["pairs/values/bpo_sim"], data["pairs/status/bpo_sim"] = sim.pair_values([t for t, _ in found])
    data["genes/info/go_route"] = np.array([r for _, r in found], object)
    extra["go"] = {"ontology": ont.date, "blacklist_pmids": len(blacklist), "annotations_kept": len(kept),
                   "removed": removed, "corpus_genes": sim.n_genes}
    log(f"GO: {sum(bool(t) for t, _ in found)}/{g} genes annotated, corpus {sim.n_genes} genes")
    check(data, g)
    return data, extra


def check(data: dict, g: int) -> None:
    """Blocking: every column has values and status of the right shape, NaN exactly where the status is not ok, no
    status left pending; pair matrices symmetric with the diagonal not applicable."""
    problems = []
    for block, columns, shape in (("genes", GENE_COLUMNS, (g,)), ("pairs", PAIR_COLUMNS, (g, g))):
        for c in columns:
            values, status = data[f"{block}/values/{c}"], data[f"{block}/status/{c}"]
            if values.shape != shape or status.shape != shape:
                problems.append(f"{block}/{c}: shapes {values.shape} and {status.shape}, {shape} expected")
                continue
            if (np.isfinite(values) != (status == Status.OK)).any():
                problems.append(f"{block}/{c}: values must be NaN exactly where the status is not ok")
            if (status == Status.PENDING).any():
                problems.append(f"{block}/{c}: a status is still pending")
            if block == "pairs" and (not np.array_equal(status, status.T)
                                     or not np.array_equal(values, values.T, equal_nan=True)
                                     or (np.diag(status) != Status.NOT_APPLICABLE).any()):
                problems.append(f"pairs/{c}: not symmetric, or the diagonal is not 'not applicable'")
    if problems:
        raise ValueError("blocking checks:\n  " + "\n  ".join(problems))


def summary(data: dict) -> dict:
    """Status counts of every column (the pairs above the diagonal, each once), the routes of the genes and the genes
    on chrX."""
    out = {}
    for name, values in sorted(data.items()):
        if "/status/" in name:
            v = values[np.triu_indices(len(values), 1)] if values.ndim == 2 else values
            out[name] = {STATUS_LEGEND[int(s)]: int(n) for s, n in zip(*np.unique(v, return_counts=True))}
        elif name.endswith("_route"):
            out[name] = dict(sorted(Counter(str(r).split(":")[0] for r in values).items()))
    out["genes/info/is_chrx"] = int(np.sum(data["genes/info/is_chrx"]))
    return out


def write_file(path: Path, data: dict, attrs: dict) -> None:
    """Write atomically (temporary file, read-back check against the SHA-256 of every dataset, fsync, rename)."""
    import h5py

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp, digests = path.with_name(path.name + ".tmp"), {}
    try:
        with h5py.File(tmp, "w") as f:
            for name, values in sorted(data.items()):
                values = np.asarray(values)
                if values.dtype == object:
                    f.create_dataset(name, data=values, dtype=h5py.string_dtype())
                else:
                    f.create_dataset(name, data=values, compression="gzip", shuffle=True)
                digests[name] = _digest(values)
            f.attrs.update({**attrs, "sha256": json.dumps(digests)})
        with h5py.File(tmp, "r") as f:
            for name, digest in digests.items():
                if _digest(_read(f, name)) != digest:
                    raise OSError(f"{tmp}: {name} reads back different from what was written")
        with open(tmp, "rb+") as fh:
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def read_features(path=None) -> dict:
    """The columns of the file in the order of DiGate (GENE_COLUMNS, PAIR_COLUMNS), with their presence (status ok) and
    status; every dataset read is checked against the SHA-256 recorded when the file was written.

        symbol (G,); gene_values (G, 5) float32, gene_present (G, 5) bool, gene_status (G, 5) uint8;
        pair_values (G, G, 3) float32, pair_present (G, G, 3) bool, pair_status (G, G, 3) uint8
    """
    import h5py

    path = Path(path or OUTPUT)
    with h5py.File(path, "r") as f:
        recorded = json.loads(f.attrs["sha256"])

        def read(name):
            values = _read(f, name)
            if _digest(values) != recorded.get(name):
                raise ValueError(f"{path}: {name} differs from the SHA-256 recorded when the file was written")
            return values

        out = {"symbol": read("genes/index/symbol")}
        for block, prefix, columns in (("genes", "gene", GENE_COLUMNS), ("pairs", "pair", PAIR_COLUMNS)):
            status = np.stack([read(f"{block}/status/{c}") for c in columns], axis=-1)
            out |= {f"{prefix}_values": np.stack([read(f"{block}/values/{c}") for c in columns], axis=-1),
                    f"{prefix}_present": status == Status.OK, f"{prefix}_status": status}
    return out


def _read(f, name) -> np.ndarray:
    """A dataset of the file, strings as str."""
    import h5py

    d = f[name]
    return np.asarray(d.asstr()[()] if h5py.check_string_dtype(d.dtype) else d[()])


def _digest(values: np.ndarray) -> str:
    """SHA-256 of a dataset: its strings joined by newlines, or its raw bytes."""
    values = np.asarray(values)
    if values.dtype == object:
        return hashlib.sha256("\n".join(values.ravel()).encode()).hexdigest()
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def _versions() -> dict:
    from importlib import metadata

    found = {}
    for name in ("numpy", "scipy", "pandas", "h5py", "openpyxl"):
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return found


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", action="store_true",
                   help="the inputs, their SHA-256 and the genes' HGNC records only: nothing is written")
    p.add_argument("--out", type=Path, help=f"default: {OUTPUT}")
    args = p.parse_args(argv)
    out, t0 = args.out or OUTPUT, time.time()

    def log(message):
        print(f"[{time.time() - t0:6.0f}s] {message}", flush=True)

    paths = check_inputs()
    symbols, is_chrx = universe_genes()
    log(f"{len(paths)} inputs match their SHA-256; {len(symbols)} genes, {int(is_chrx.sum())} on chrX ({UNIVERSE})")
    if args.check:
        gmap = map_genes(symbols, read_hgnc(paths["hgnc"]))
        print(json.dumps({"genes": len(symbols), "on_chrx": int(is_chrx.sum()),
                          "hgnc_routes": dict(Counter(r.split(":")[0] for r in gmap.route)),
                          "not_by_approved_symbol": [f"{s} -> {r}" for s, r in zip(symbols, gmap.route)
                                                     if r != "symbol"],
                          "output": str(out), "output_exists": out.exists()}, indent=2))
        return 0
    if out.exists():
        raise SystemExit(f"{out} exists: a file is never replaced, move it away first")
    data, extra = compute(paths, symbols, is_chrx, log)
    attrs = {"description": "gene and gene-pair features of DiGate for the universe genes (bio_features.py)",
             "genes_sha256": hashlib.sha256("\n".join(symbols).encode()).hexdigest(), "universe": str(UNIVERSE),
             "inputs": json.dumps({name: {"path": str(paths[name]), "sha256": digest}            # checked above
                                   for name, digest in [*((n, d) for n, (_, d) in RESOURCES.items()),
                                                        ("olida", OLIDA_SHA256)]}),
             "parameters": json.dumps(PARAMETERS), "status_legend": json.dumps(STATUS_LEGEND),
             "summary": json.dumps(summary(data) | extra), "versions": json.dumps(_versions())}
    write_file(out, data, attrs)
    log(f"{out}: written and read back")
    print(json.dumps(json.loads(attrs["summary"]), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
