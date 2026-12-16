#!/usr/bin/env python3
"""The table of the OLIDA digenic-loci positives with every variant resolved (1,121 rows), included or not.

Inputs
  dataset/olida_digenic_loci.json              positives resolved on GRCh38 (Ensembl 116, VEP)
  dataset/OLIDA_14-10-26.xlsx                  OLIDA export, header on row 2: evidence scores, Ethnicity, References
  dataset/olida_digenic_loci_split.json        key `cases`: olida_id -> {part, group} (olida_split.py)
  external/VarCoPP2.0/data/olida_scores.txt    OLIDA IDs in VarCoPP 2.0's data: "seen"
  dataset/work/negatives_cache.sqlite          1000 Genomes per gene: keys of the common variants
  NCBI E-utilities (esummary, db=pubmed)       publication dates of the PMIDs, cached in dataset/work/ncbi_cache.sqlite

Inclusion: every variant resolved (true of every row here); at most 2 variants per gene; every variant rare in 1000
Genomes, i.e. its key is not among the common keys of the cache; every consequence in ELIGIBLE; no SHOX (the only
positive with it). The reasons overlap: all those that apply are listed.

Output: dataset/simulated_patients/positives.tsv, one row per positive, in OLIDA order. Lists are ';'-separated; the
variant lists are parallel, in the order of the JSON:
  olida_id
  genes               the two genes
  n_variants
  variant_ids         <olida_id>_v<n>: the variant records in olida_digenic_loci.json
  variant_genes
  variant_keys        chrom:pos:ref:alt (normalized VCF, GRCh38)
  zygosities
  consequences        most severe consequence on the canonical transcript (Ensembl 116, VEP)
  FAMmanual STATmeta GENEmeta VARmeta FUNmeta FINALmanual FINALmeta     OLIDA evidence scores
  ethnicity           OLIDA Ethnicity, as written
  pmids               OLIDA References
  year                publication year of the oldest PMID (PubMed PubDate; EPubDate, then SortPubDate, if it has none)
  seen                1 if the OLIDA ID is in VarCoPP 2.0's OLIDA file, else 0
  part                F1-F5 or Test
  group               group of positives linked by gene pair or shared variant (a group never spans two parts)
  included            1 or 0
  reasons             why it is excluded: over_2_variants_in_a_gene, common_in_1000g, consequence_not_eligible, SHOX

    .venv/bin/python scripts/preprocessing/positives.py              # NCBI only for PMIDs missing from the cache
    .venv/bin/python scripts/preprocessing/positives.py --offline    # cache only
"""

import argparse
import json
import re
import sys
import time
from collections import Counter

import openpyxl
import requests

from common import (ELIGIBLE, OLIDA_XLSX, OUT_DIR, POSITIVES_JSON, SEEN_IDS, SPLIT_JSON, WORK_DIR, Cache,
                    load_kg_genes, vkey, write_tsv)

SCORES = ("FAMmanual", "STATmeta", "GENEmeta", "VARmeta", "FUNmeta", "FINALmanual", "FINALmeta")
COLUMNS = ("olida_id", "genes", "n_variants", "variant_ids", "variant_genes", "variant_keys", "zygosities",
           "consequences", *SCORES, "ethnicity", "pmids", "year", "seen", "part", "group", "included", "reasons")
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
NCBI_CACHE = WORK_DIR / "ncbi_cache.sqlite"
PUBMED_NS = "pubmed_esummary_v1"
BLOCK = 200  # PMIDs per esummary request
DATE_FIELDS = ("pubdate", "epubdate", "sortpubdate")


def read_olida_table(path):
    """{olida_id: {column: value}} of the OLIDA export (the header is the row that contains 'OLIDA ID')."""
    ws = openpyxl.load_workbook(path, read_only=True, data_only=True).worksheets[0]
    rows = ws.iter_rows(values_only=True)
    for header in rows:
        if header and "OLIDA ID" in header:
            break
    else:
        raise SystemExit(f"{path}: no 'OLIDA ID' header")
    table = {}
    for values in rows:
        record = dict(zip(header, values))
        if record.get("OLIDA ID"):
            table[str(record["OLIDA ID"]).strip()] = record
    return table


def read_seen(path):
    """OLIDA IDs of VarCoPP 2.0's OLIDA file (first column, after the header)."""
    lines = path.read_text().splitlines()[1:]
    return {line.split("\t")[0].strip() for line in lines if line.strip()}


def parse_pmids(value):
    """PMIDs of an OLIDA References cell: an integer or a '; '-separated string."""
    return re.findall(r"\d+", str(value)) if value is not None else []


def inclusion_reasons(entry, common_keys):
    """Why a fully resolved positive is excluded (empty list: included)."""
    reasons = []
    if max(Counter(v["gene"] for v in entry["variants"]).values()) > 2:
        reasons.append("over_2_variants_in_a_gene")
    if any(vkey(v) in common_keys for v in entry["variants"]):
        reasons.append("common_in_1000g")
    if any(v["consequence"] not in ELIGIBLE for v in entry["variants"]):
        reasons.append("consequence_not_eligible")
    if "SHOX" in entry["genes"]:
        reasons.append("SHOX")
    return reasons


def fetch_pubmed(pmids, session, retries=6):
    """{pmid: {pubdate, epubdate, sortpubdate}, or None if PubMed does not know it} for one block of PMIDs.
    The request carries only the database, the PMIDs and the format: no email, tool name or other personal data."""
    error = None
    for attempt in range(1, retries + 1):
        try:
            r = session.post(EUTILS, data={"db": "pubmed", "id": ",".join(pmids), "retmode": "json"}, timeout=60)
            if r.status_code == 200:
                result = r.json()["result"]
                return {p: {k: result[p].get(k, "") for k in DATE_FIELDS}
                        if p in result and "error" not in result[p] else None for p in pmids}
            error = f"HTTP {r.status_code}"
        except (requests.RequestException, ValueError, KeyError) as e:
            error = f"{type(e).__name__}: {e}"
        time.sleep(min(60, 2 ** attempt))
    raise RuntimeError(f"NCBI esummary failed after {retries} attempts: {error}")


def pubmed_dates(pmids, cache, offline=False, session=None):
    """{pmid: dates or None} from the cache; the missing PMIDs are fetched (at most 3 requests per second) and
    stored."""
    pmids = sorted(set(pmids), key=int)
    found = cache.get(PUBMED_NS, pmids)
    missing = [p for p in pmids if p not in found]
    if missing and offline:
        raise SystemExit(f"--offline: {len(missing)} PMID(s) are not in the NCBI cache")
    session = session or requests.Session()
    for i in range(0, len(missing), BLOCK):
        answer = fetch_pubmed(missing[i:i + BLOCK], session)
        cache.put(PUBMED_NS, answer)
        found.update(answer)
        time.sleep(0.4)
    return found


def publication_year(dates):
    """Year of a PubMed summary: from PubDate, else EPubDate, else SortPubDate; None if unknown."""
    for field in DATE_FIELDS:
        m = re.search(r"\b(\d{4})\b", (dates or {}).get(field) or "")
        if m:
            return int(m[1])
    return None


def earliest_year(pmids, dates):
    years = [y for y in (publication_year(dates.get(p)) for p in pmids) if y is not None]
    return min(years) if years else None


def positive_row(entry, olida, case, seen, common_keys, pmids, dates):
    variants = entry["variants"]
    reasons = inclusion_reasons(entry, common_keys)
    return {"olida_id": entry["olida_id"], "genes": ";".join(entry["genes"]), "n_variants": len(variants),
            "variant_ids": ";".join(v["variant_id"] for v in variants),
            "variant_genes": ";".join(v["gene"] for v in variants),
            "variant_keys": ";".join(vkey(v) for v in variants),
            "zygosities": ";".join(v["zygosity"] for v in variants),
            "consequences": ";".join(v["consequence"] for v in variants),
            **{s: olida[s] for s in SCORES}, "ethnicity": olida["Ethnicity"], "pmids": ";".join(pmids),
            "year": earliest_year(pmids, dates), "seen": int(seen), "part": case["part"], "group": case["group"],
            "included": int(not reasons), "reasons": ";".join(reasons)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--offline", action="store_true", help="take every PubMed date from the cache")
    args = p.parse_args(argv)
    entries = [e for e in json.loads(POSITIVES_JSON.read_text()) if all(v["resolved"] for v in e["variants"])]
    olida = read_olida_table(OLIDA_XLSX)
    cases = json.loads(SPLIT_JSON.read_text())["cases"]
    seen = read_seen(SEEN_IDS)
    kg = load_kg_genes()
    common_keys = {k for g in kg.values() for k in g["common"]}
    pmids = {e["olida_id"]: parse_pmids(olida[e["olida_id"]]["References"]) for e in entries}
    dates = pubmed_dates([x for ps in pmids.values() for x in ps], Cache(NCBI_CACHE), args.offline)
    rows = [positive_row(e, olida[e["olida_id"]], cases[e["olida_id"]], e["olida_id"] in seen, common_keys,
                         pmids[e["olida_id"]], dates) for e in entries]
    included = [r for r in rows if r["included"]]
    outside = sorted({g for r in included for g in r["genes"].split(";") if g not in kg})
    if outside:
        raise SystemExit(f"included positives with genes outside the 1000 Genomes universe: {outside}")
    write_tsv(OUT_DIR / "positives.tsv", COLUMNS, rows)
    unknown = sorted(x for x, d in dates.items() if publication_year(d) is None)
    summary = {"positives": len(rows), "included": len(included),
               "excluded_by_reason": dict(Counter(x for r in rows for x in r["reasons"].split(";") if x)),
               "included_by_part": dict(sorted(Counter(r["part"] for r in included).items())),
               "included_unseen_by_part": dict(sorted(Counter(r["part"] for r in included if not r["seen"]).items())),
               "included_seen": sum(r["seen"] for r in included), "pmids": len(dates),
               "pmids_without_year": unknown, "rows_without_year": sum(r["year"] is None for r in rows)}
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
