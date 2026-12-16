"""Paths, constants and helpers shared by the preprocessing scripts: the data layout, the TSV tables, the SQLite
caches, the Ensembl REST client (release 116: genes and VEP) and the status codes of the gene and pair features.

Every path is under the study directory, the root of the data layout these scripts use (dataset/, external/,
features/): the repository root, or the folder named by the environment variable DIGATE_STUDY_DIR. Those folders
are ignored by git: they hold the simulated patients and their labels, those of the Test part included.
"""

import csv
import hashlib
import json
import os
import random
import sqlite3
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from enum import IntEnum
from pathlib import Path

REPO_DIR = Path(os.environ.get("DIGATE_STUDY_DIR") or Path(__file__).resolve().parents[2]).resolve()
DATASET_DIR = REPO_DIR / "dataset"
WORK_DIR = DATASET_DIR / "work"
OUT_DIR = DATASET_DIR / "simulated_patients"

POSITIVES_JSON = DATASET_DIR / "olida_digenic_loci.json"
FULL_OLIGOGENIC_JSON = DATASET_DIR / "olida_full_oligogenic.json"
SPLIT_JSON = DATASET_DIR / "olida_digenic_loci_split.json"
OLIDA_XLSX = DATASET_DIR / "OLIDA_14-10-26.xlsx"
SEEN_IDS = REPO_DIR / "external" / "VarCoPP2.0" / "data" / "olida_scores.txt"
KG_DIR = WORK_DIR / "1kg"
PED = KG_DIR / "20130606_g1k_3202_samples_ped_population.txt"
RELATED_INDEX = KG_DIR / "1000G_698_related_high_coverage.sequence.index"
KG_CACHE = WORK_DIR / "negatives_cache.sqlite"
KG_NAMESPACE = "kg_gene_v1:maf=0.01"  # rare = MAF < 1% over the 2,504 unrelated samples and in each super-population
ENSEMBL_CACHE = WORK_DIR / "ensembl_cache.sqlite"

PARTS = ("Test", "F1", "F2", "F3", "F4", "F5")
SEED = 42
# consequences on the canonical transcript that pass the clinical filter: protein-altering and splice variants
ELIGIBLE = frozenset({"missense_variant", "stop_gained", "frameshift_variant", "stop_lost", "start_lost",
                      "inframe_insertion", "inframe_deletion", "protein_altering_variant", "splice_acceptor_variant",
                      "splice_donor_variant", "splice_donor_5th_base_variant"})
PAR = ((10001, 2781479), (155701383, 156030895))  # chrX pseudo-autosomal regions (GRCh38)

ENSEMBL = "https://rest.ensembl.org"
ENSEMBL_RELEASE = 116  # the release the published datasets were built with: another one would change them
SPECIES = "homo_sapiens"
PRIMARY_CHROMOSOMES = {str(i) for i in range(1, 23)} | {"X", "Y", "MT"}
POST_LIMIT = {"vep": 200, "sequence": 50, "lookup": 1000}  # maximum POST sizes documented by Ensembl
VEP_PARAMS = {"canonical": 1, "hgvs": 1, "mane": 1}
DROPPED = "VEP returned no result for it (batch requests silently drop inputs VEP cannot map)"

# Ensembl's consequence ranking, most severe first
# (https://www.ensembl.org/info/genome/variation/prediction/predicted_data.html)
CONSEQUENCE_ORDER = """transcript_ablation splice_acceptor_variant splice_donor_variant stop_gained frameshift_variant
stop_lost start_lost transcript_amplification feature_elongation feature_truncation inframe_insertion inframe_deletion
missense_variant protein_altering_variant splice_donor_5th_base_variant splice_region_variant
splice_donor_region_variant splice_polypyrimidine_tract_variant incomplete_terminal_codon_variant
start_retained_variant stop_retained_variant synonymous_variant coding_sequence_variant mature_miRNA_variant
5_prime_UTR_variant 3_prime_UTR_variant non_coding_transcript_exon_variant intron_variant NMD_transcript_variant
non_coding_transcript_variant coding_transcript_variant upstream_gene_variant downstream_gene_variant TFBS_ablation
TFBS_amplification TF_binding_site_variant regulatory_region_ablation regulatory_region_amplification
regulatory_region_variant intergenic_variant sequence_variant""".split()
SEVERITY = {term: rank for rank, term in enumerate(CONSEQUENCE_ORDER)}


def vkey(v):
    """Variant key chrom:pos:ref:alt of a record with chrom/pos/ref/alt fields (normalized VCF, GRCh38)."""
    return f"{v['chrom']}:{v['pos']}:{v['ref']}:{v['alt']}"


def x_outside_par(chrom, pos):
    return str(chrom) == "X" and not any(a <= int(pos) <= b for a, b in PAR)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_tsv(path, columns, rows):
    """Tab-separated table with a header line; None is written as an empty field. Written atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t", lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            writer.writerow(["" if row.get(c) is None else row[c] for c in columns])
    os.replace(tmp, path)


def read_tsv(path):
    """Rows of a table written by write_tsv, as dicts of strings."""
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def read_kv(path, namespace):
    """{key: decoded JSON value} of one namespace of a key-value SQLite cache, opened read-only."""
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        return {k: json.loads(v) for k, v in db.execute("SELECT key, value FROM kv WHERE ns = ?", [namespace])}
    finally:
        db.close()


def load_kg_genes(path=KG_CACHE):
    """The 1000 Genomes cache: gene symbol -> {chrom, rare: [...], common: [...], olida: {...}, ...}."""
    return read_kv(path, KG_NAMESPACE)


def most_severe(terms):
    terms = [t for t in terms if t]
    return min(terms, key=lambda t: SEVERITY.get(t, len(SEVERITY))) if terms else None


# --------------------------------------------------------------------------- logging, cache, Ensembl client

class PipelineLog:
    """The JSONL log of a run: one JSON event per line with timestamp, level, pair_id, action and motivation (plus
    optional details)."""

    def __init__(self, path, echo_warnings=False):
        self.fh = open(path, "a", encoding="utf-8")
        self.echo_warnings = echo_warnings
        self.counts = Counter()

    def __call__(self, level, action, motivation, pair_id=None, details=None):
        event = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
                 "level": level, "pair_id": pair_id, "action": action, "motivation": motivation}
        if details:
            event["details"] = details
        self.fh.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
        self.fh.flush()
        self.counts[level] += 1
        if level == "ERROR" or (self.echo_warnings and level == "WARNING"):
            print(f"[{level}] {motivation}", file=sys.stderr, flush=True)

    def close(self):
        self.fh.close()


class Cache:
    """Answers of a web API kept on disk (SQLite table kv: namespace, key, JSON value), so that reruns and resumed runs
    never repeat a call."""

    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS kv (ns TEXT, key TEXT, value TEXT, PRIMARY KEY (ns, key))")

    def get(self, ns, keys):
        found = {}
        for i in range(0, len(keys), 500):
            part = keys[i:i + 500]
            sql = f"SELECT key, value FROM kv WHERE ns = ? AND key IN ({','.join('?' * len(part))})"
            for k, v in self.db.execute(sql, [ns, *part]):
                found[k] = json.loads(v)
        return found

    def put(self, ns, items):
        rows = [(k, json.dumps(v)) for k, v in items.items()]
        self.db.executemany("INSERT OR REPLACE INTO kv VALUES (?, ?, ?)", [(ns, k, v) for k, v in rows])
        self.db.commit()


class EnsemblUnavailable(RuntimeError):
    """Ensembl kept failing after every retry: the run stops (it can be resumed) rather than skip data."""

    def __init__(self, message, splittable=False):
        super().__init__(message)
        self.splittable = splittable  # the failure looks size-related: a smaller batch may go through


def _error_text(response):
    try:
        return str(response.json().get("error", response.text))[:500]
    except ValueError:
        return response.text[:200]


def _gene_summary(g):
    return {k: g.get(k) for k in ("id", "display_name", "seq_region_name", "start", "end", "strand",
                                  "canonical_transcript", "biotype")}


TC_FIELDS = ("transcript_id", "gene_id", "gene_symbol", "biotype", "canonical", "mane_select", "consequence_terms",
             "hgvsc", "hgvsp", "cds_start", "cds_end", "protein_start", "protein_end", "amino_acids", "codons")


def _trim_vep(result):
    """The fields used downstream. `known`: the known variants (dbSNP, ...) VEP finds at the position with matching
    alleles, as [id, allele string, clinical significance]."""
    return {"input": result["input"], "seq_region_name": result.get("seq_region_name"), "start": result.get("start"),
            "end": result.get("end"), "strand": result.get("strand", 1), "allele_string": result.get("allele_string"),
            "most_severe_consequence": result.get("most_severe_consequence"),
            "transcripts": [{k: tc[k] for k in TC_FIELDS if k in tc}
                            for tc in result.get("transcript_consequences", [])],
            "known": [[c.get("id"), c.get("allele_string"), c.get("clin_sig", [])]
                      for c in result.get("colocated_variants", [])]}


class Ensembl:
    """Ensembl REST client: rate limited, retried with exponential backoff, batched and cached. Offline, every
    answer must come from the cache: a missing one stops the run instead of reaching the network."""

    def __init__(self, cache, log, rate=15.0, retries=8, timeout=300, offline=False):
        import requests

        self.cache, self.log, self.offline = cache, log, offline
        self.interval, self.retries, self.timeout = 1.0 / rate, retries, timeout
        self.session = requests.Session()
        self.session.headers.update({"Content-Type": "application/json", "Accept": "application/json",
                                     "User-Agent": "digate-preprocessing/1.0"})
        self.next_slot = 0.0
        self.calls = 0
        self.context = None  # what is being processed, attached to each call in the log

    def _throttle(self):
        now = time.monotonic()
        if self.next_slot > now:
            time.sleep(self.next_slot - now)
        self.next_slot = max(now, self.next_slot) + self.interval

    def _respect_quota(self, response):
        remaining, reset = response.headers.get("X-RateLimit-Remaining"), response.headers.get("X-RateLimit-Reset")
        if remaining and reset and int(remaining) < 10:
            self.log("WARNING", "rate_limit", f"Ensembl hourly quota almost used up ({remaining} requests left): "
                     f"pausing {reset}s until it resets", details={"remaining": remaining, "reset_s": reset})
            time.sleep(float(reset))

    def request(self, method, path, params=None, body=None):
        """One call. Returns (status, payload): the decoded JSON for HTTP 200, the error message for other 4xx
        answers, which are permanent. 429, 5xx, timeouts and non-JSON pages are retried with exponential backoff."""
        import requests

        items = len(next(iter(body.values()))) if body else 1
        where = {"method": method, "endpoint": path, "params": params, "items": items, "rows": self.context}
        if self.offline:
            self.log("ERROR", "api_offline", f"{method} {path} ({items} item(s)) is not in the local cache and the run "
                     "is offline", details=where)
            raise EnsemblUnavailable(f"offline: {method} {path} is not in the local cache")
        error, splittable = None, False
        for attempt in range(1, self.retries + 1):
            self._throttle()
            started, wait = time.monotonic(), None
            try:
                r = self.session.request(method, ENSEMBL + path, params=params, timeout=self.timeout,
                                         data=None if body is None else json.dumps(body))
            except requests.RequestException as e:
                error, splittable = f"{type(e).__name__}: {e}", isinstance(e, requests.Timeout)
            else:
                elapsed = round(time.monotonic() - started, 2)
                if r.status_code == 200:
                    try:
                        payload = r.json()
                    except ValueError:
                        error = "HTTP 200 with a non-JSON body"
                    else:
                        self.calls += 1
                        self.log("INFO", "api_call", f"{method} {path}: HTTP 200 for {items} item(s) in {elapsed}s",
                                 details={**where, "attempt": attempt, "seconds": elapsed, "bytes": len(r.content)})
                        self._respect_quota(r)
                        return 200, payload
                elif r.status_code == 429 or r.status_code >= 500:
                    error, splittable = f"HTTP {r.status_code}", r.status_code == 504
                    if r.status_code == 429:
                        wait = float(r.headers.get("Retry-After") or 0) or None
                else:
                    self.calls += 1
                    message = _error_text(r)
                    self.log("INFO", "api_call", f"{method} {path}: HTTP {r.status_code}, a permanent answer that "
                             f"is not retried: {message}", details={**where, "attempt": attempt, "seconds": elapsed,
                                                                    "status": r.status_code})
                    return r.status_code, message
            wait = wait or min(120.0, 2.0 ** attempt) * random.uniform(0.5, 1.0)
            self.log("WARNING", "api_retry", f"{method} {path}: {error}, a transient failure; retry {attempt}/"
                     f"{self.retries} in {wait:.1f}s (exponential backoff)", details={**where, "attempt": attempt,
                                                                                    "wait_s": round(wait, 1)})
            time.sleep(wait)
        self.log("ERROR", "api_failure", f"{method} {path}: still failing after {self.retries} attempts ({error})",
                 details=where)
        raise EnsemblUnavailable(f"{method} {path}: {error} after {self.retries} attempts", splittable)

    def post_batch(self, path, key, items, params=None):
        """POST `items` as `{key: items}`; returns [(items, status, payload)], one entry per (sub-)batch. A batch
        that is too large (HTTP 413, gateway timeout) or that a 400 rejects as a whole is split in halves, which
        also isolates the item a 400 is about."""
        try:
            status, payload = self.request("POST", path, params=params, body={key: items})
        except EnsemblUnavailable as e:
            if not e.splittable or len(items) == 1:
                raise
            status, payload = None, None
        if status in (None, 400, 413) and len(items) > 1:
            half = len(items) // 2
            self.log("WARNING", "split_batch", f"POST {path} with {len(items)} items failed "
                     f"({status or 'timeout'}); retrying as two batches of {half} and {len(items) - half}",
                     details={"endpoint": path, "items": len(items), "status": status, "rows": self.context})
            return self.post_batch(path, key, items[:half], params) + self.post_batch(path, key, items[half:], params)
        return [(items, status, payload)]

    def cached(self, ns, keys, fetch, batch):
        """Answers for `keys` from the cache; the missing ones are fetched `batch` at a time and stored (None
        records that Ensembl has nothing for a key, so that is not asked again either)."""
        keys = list(dict.fromkeys(keys))
        found = self.cache.get(ns, keys)
        missing = [k for k in keys if k not in found]
        if found:
            self.log("INFO", "api_cache",
                     f"{ns}: {len(found)} answer(s) reused from the local cache of earlier Ensembl calls, "
                     f"{len(missing)} to fetch",
                     details={"namespace": ns, "cached": len(found), "missing": len(missing), "rows": self.context})
        for i in range(0, len(missing), batch):
            part = missing[i:i + batch]
            got = fetch(part)
            answer = {k: got.get(k) for k in part}
            self.cache.put(ns, answer)
            found.update(answer)
        return found

    def release_info(self):
        """Release (the server's; offline, the one the cached answers come from), assembly, chromosome lengths."""
        def fetch(part):
            status, payload = self.request("GET", f"/info/assembly/{SPECIES}")
            return {SPECIES: payload} if status == 200 else {}
        if self.offline:
            release = self.cache.get("meta", ["release"]).get("release")
            if release is None:
                raise EnsemblUnavailable("offline: the local cache does not record its Ensembl release")
        else:
            release = self.request("GET", "/info/data")[1]["releases"][0]
        assembly = self.cached("assembly", [SPECIES], fetch, 1)[SPECIES]
        lengths = {r["name"]: r["length"] for r in assembly["top_level_region"] if r["name"] in PRIMARY_CHROMOSOMES}
        return release, assembly["assembly_name"], lengths

    def genes_by_symbol(self, symbols):
        def fetch(part):  # symbols Ensembl does not know are simply missing from the answer
            found = {}
            for _, status, payload in self.post_batch(f"/lookup/symbol/{SPECIES}", "symbols", part):
                if status == 200:
                    found.update((s, _gene_summary(g)) for s, g in payload.items() if g)
            return found
        return self.cached("gene_symbol", symbols, fetch, 200)

    def vep(self, kind, inputs, batch):
        """VEP answers for HGVS notations (kind 'hgvs') or VCF-like strings (kind 'region'), keyed by input."""
        key = {"hgvs": "hgvs_notations", "region": "variants"}[kind]

        def fetch(part):
            found = {}
            for items, status, payload in self.post_batch(f"/vep/{SPECIES}/{kind}", key, part, VEP_PARAMS):
                if status == 200:
                    for result in payload:
                        found.setdefault(result["input"], _trim_vep(result))
                    for item in items:
                        found.setdefault(item, {"_error": DROPPED})
                else:
                    found.update((item, {"_error": f"HTTP {status}: {payload}"}) for item in items)
            return found
        return self.cached(f"vep_{kind}", inputs, fetch, min(batch, POST_LIMIT["vep"]))


# --------------------------------------------------------------------------- status of the gene and pair features

class Status(IntEnum):
    """Status of a value of a gene or of a gene pair (bio_features.py): why it is present or absent."""

    PENDING = 0         # never computed (a bug if it reaches the file)
    OK = 1              # value present
    NOT_APPLICABLE = 2  # the feature does not exist here (ISPP_XL of a gene outside chrX, the diagonal of a pair)
    FAILED = 3          # the computation failed (two genes on one node of the graph)
    NOT_AVAILABLE = 4   # the resource has no value (gene missing from HIPred, gene without GO annotation, ...)
    UNREACHABLE = 5     # no path between the two genes in the network: "very far", not a hole


STATUS_LEGEND = {s.value: s.name.lower() for s in Status}
