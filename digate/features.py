"""Inputs of DiGate: the fixed transforms of the 14 feature columns and their presence bits, the standardization fitted
per cross-validation round, the gene and gene-pair features, the patients with their candidate digenic combinations,
the batches the network reads, and the cohort file.

Feature columns. Each is y = f(scale * x) with a fixed f: nothing is fitted to the data.

    variants  am_pathogenicity  AlphaMissense pathogenicity                            logit       1
              esm_llr_masked    ESM2 (650M) masked-marginal log-likelihood ratio       slog       -1
              esm_site_entropy  ESM2 entropy of the 20 amino acids at the site         identity   -1
              esm_pllr          ESM2 pseudo-log-likelihood ratio, mutant - wild type   slog    -1000
              spliceai_ds_max   SpliceAI maximum delta score                           logit       1
              cadd_raw          CADD GRCh38-v1.6 raw score                             identity    1
    genes     ispp_ad, ispp_ar  ISPP, dominant and recessive disease gene              logit       1
              ispp_xl           ISPP, X-linked disease gene (chrX genes only)          logit       1
              hipred            HIPred haploinsufficiency                              logit       1
              rvis              RVIS (ExAC)                                            slog       -1
    pairs     bioldist          distance in the STRING v12.5 physical network          log         1
              bpo_sim           similarity of the GO biological-process annotations    logit       1
              kg_dist           distance in the BOCK knowledge graph                   log         1

    identity: x;  slog: sign(x) ln(1 + |x|);  log: ln(x);  logit: ln(p / (1 - p)), p = x clipped to [1e-4, 1 - 1e-4]

Presence. A value is present when its raw value is finite. A tool that gives no score for a variant (ESM2 and
AlphaMissense for a splice variant, for instance) leaves NaN, which stays NaN through the transform: the network reads
every value together with its presence bit and never sees an absent value as a number.

Standardization. (y - mean) / std per column, over the present values of the training patients of a round (variant
rows, gene rows and candidate rows, as they are); absent values become 0. The standardizers of each round ship with
its checkpoints.
"""

import dataclasses
import json
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from itertools import combinations
from pathlib import Path

import h5py
import numpy as np
import torch

# column -> (transform, scale): y = transform(scale * x)
VARIANT_COLUMNS = {"am_pathogenicity": ("logit", 1.0),
                   "esm_llr_masked": ("slog", -1.0),
                   "esm_site_entropy": ("identity", -1.0),
                   "esm_pllr": ("slog", -1000.0),
                   "spliceai_ds_max": ("logit", 1.0),
                   "cadd_raw": ("identity", 1.0)}
GENE_COLUMNS = {"ispp_ad": ("logit", 1.0),
                "ispp_ar": ("logit", 1.0),
                "ispp_xl": ("logit", 1.0),
                "hipred": ("logit", 1.0),
                "rvis": ("slog", -1.0)}
PAIR_COLUMNS = {"bioldist": ("log", 1.0),
                "bpo_sim": ("logit", 1.0),
                "kg_dist": ("log", 1.0)}
LOGIT_EPS = 1e-4
ZYGOSITY = {"Heterozygous": 0, "Homozygous": 1, "Hemizygous": 2}
BIO_FEATURES = Path(__file__).resolve().parents[1] / "data" / "bio_features_786.h5"


# ------------------------------------------------------------------------------------------------ transforms

def fixed_transform(x, name: str, scale: float = 1.0) -> np.ndarray:
    """name(scale * x) in float64; NaN stays NaN. A finite value whose result is not finite (the log of a value <= 0)
    raises: a present value must never turn absent."""
    x = np.asarray(x, dtype=np.float64) * scale
    with np.errstate(divide="ignore", invalid="ignore"):
        if name == "identity":
            y = x.copy()
        elif name == "slog":
            y = np.sign(x) * np.log1p(np.abs(x))
        elif name == "log":
            y = np.log(x)
        elif name == "logit":
            p = np.clip(x, LOGIT_EPS, 1 - LOGIT_EPS)
            y = np.log(p / (1 - p))
        else:
            raise ValueError(f"unknown transform {name!r}")
    if (np.isfinite(x) & ~np.isfinite(y)).any():
        raise ValueError(f"{name}: a finite value gives a non-finite result")
    return y


def encode(raw, columns: dict) -> tuple[np.ndarray, np.ndarray]:
    """Raw values (..., len(columns)) -> (the transformed values as float32, NaN where absent; the presence bits)."""
    raw = np.asarray(raw, dtype=np.float64)
    if raw.shape[-1] != len(columns):
        raise ValueError(f"expected {len(columns)} columns ({list(columns)}), got {raw.shape[-1]}")
    present = np.isfinite(raw)
    values = np.stack([fixed_transform(raw[..., j], *spec) for j, spec in enumerate(columns.values())], -1)
    values = values.astype(np.float32)
    if (present & ~np.isfinite(values)).any():
        raise ValueError("a present value overflows float32")
    values[~present] = np.nan
    return values, present


@dataclass(frozen=True)
class Standardizer:
    """(y - mean) / std per column, fitted on the present values; an absent value becomes 0."""

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray, present: np.ndarray) -> "Standardizer":
        """A column never present keeps mean 0 and std 1; a constant one std 1."""
        n = np.maximum(present.sum(0), 1)
        mean = np.where(present, values, 0.0).astype(np.float64).sum(0) / n
        std = np.sqrt((np.where(present, values - mean, 0.0) ** 2).sum(0) / n)
        return cls(mean, np.where(std > 1e-12, std, 1.0))

    def __call__(self, values: np.ndarray, present: np.ndarray) -> np.ndarray:
        with np.errstate(invalid="ignore"):
            return np.where(present, (values - self.mean) / self.std, 0.0).astype(np.float32)


@dataclass(frozen=True)
class Standardizers:
    """The standardizers of one cross-validation round: variant, gene and pair features."""

    variants: Standardizer
    genes: Standardizer
    pairs: Standardizer

    BLOCKS = {"variants": VARIANT_COLUMNS, "genes": GENE_COLUMNS, "pairs": PAIR_COLUMNS}

    @classmethod
    def fit(cls, patients: Sequence["Patient"]) -> "Standardizers":
        """Fitted on every row of the patients given (the training patients of a round), in their order."""
        rows = lambda name: np.concatenate([getattr(p, name) for p in patients])
        return cls(Standardizer.fit(rows("values"), rows("present")),
                   Standardizer.fit(rows("gene_values"), rows("gene_present")),
                   Standardizer.fit(rows("pair_values"), rows("pair_present")))

    def apply(self, patient: "Patient") -> "Patient":
        """The patient with its features standardized."""
        return dataclasses.replace(patient, values=self.variants(patient.values, patient.present),
                                   gene_values=self.genes(patient.gene_values, patient.gene_present),
                                   pair_values=self.pairs(patient.pair_values, patient.pair_present))

    def save(self, path) -> None:
        """JSON; Python writes floats with all their digits, so loading gives the same numbers back."""
        Path(path).write_text(json.dumps(
            {name: {"columns": list(columns), "mean": getattr(self, name).mean.tolist(),
                    "std": getattr(self, name).std.tolist()} for name, columns in self.BLOCKS.items()}, indent=1) + "\n")

    @classmethod
    def load(cls, path) -> "Standardizers":
        data = json.loads(Path(path).read_text())
        for name, columns in cls.BLOCKS.items():
            if data[name]["columns"] != list(columns):
                raise ValueError(f"{path}: the {name} columns are not {list(columns)}")
        return cls(*(Standardizer(np.array(data[name]["mean"]), np.array(data[name]["std"])) for name in cls.BLOCKS))


# ------------------------------------------------------------------------------------------------ gene features

@dataclass(eq=False)
class BioFeatures:
    """The gene features of the 786 genes of DiGate's universe (the OLIDA genes) and the features of every pair of them,
    encoded (fixed transforms, NaN where absent) with their presence bits."""

    symbol: np.ndarray          # (n,) gene symbols
    gene_values: np.ndarray     # (n, 5) GENE_COLUMNS
    gene_present: np.ndarray    # (n, 5)
    pair_values: np.ndarray     # (n, n, 3) PAIR_COLUMNS, symmetric
    pair_present: np.ndarray    # (n, n, 3)

    def __post_init__(self):
        self.row = {s: i for i, s in enumerate(self.symbol.tolist())}

    @classmethod
    def load(cls, path=BIO_FEATURES) -> "BioFeatures":
        """data/bio_features_786.h5: genes/symbol (n,), genes/values (n, 5) and pairs/values (n, n, 3), raw, NaN where
        a resource has no value."""
        with h5py.File(path, "r") as f:
            if [str(c) for c in f.attrs["gene_columns"]] != list(GENE_COLUMNS) or \
                    [str(c) for c in f.attrs["pair_columns"]] != list(PAIR_COLUMNS):
                raise ValueError(f"{path}: columns other than {list(GENE_COLUMNS)} and {list(PAIR_COLUMNS)}")
            symbol = f["genes/symbol"].asstr()[()]
            genes, pairs = f["genes/values"][()], f["pairs/values"][()]
        return cls(np.asarray(symbol, dtype=str), *encode(genes, GENE_COLUMNS), *encode(pairs, PAIR_COLUMNS))

    def index(self, genes) -> np.ndarray:
        """The rows of the genes; a gene outside the universe raises KeyError."""
        missing = sorted(set(genes) - set(self.row))
        if missing:
            raise KeyError(f"genes outside the {len(self.row)} genes of DiGate: {missing}")
        return np.array([self.row[g] for g in genes], dtype=np.int64)


# ------------------------------------------------------------------------------------------------ patients

@dataclass(eq=False)
class Patient:
    """A patient: its rare variants, sorted by (gene, key), and its candidate digenic combinations, with their
    features (fixed transforms; Standardizers.apply standardizes them). A candidate takes 1-2 variants of a gene A and
    1-2 variants of a gene B, A < B: the rows (a1, a2, b1, b2) of its variants, -1 for a side with one variant."""

    patient_id: str
    genes: np.ndarray           # (G,) gene symbols, sorted
    var_gene: np.ndarray        # (V,) the gene of every variant, as a row of genes
    var_key: np.ndarray         # (V,) chrom:pos:ref:alt on GRCh38
    zygosity: np.ndarray        # (V,) ZYGOSITY codes
    values: np.ndarray          # (V, 6) VARIANT_COLUMNS
    present: np.ndarray         # (V, 6)
    gene_values: np.ndarray     # (G, 5) GENE_COLUMNS
    gene_present: np.ndarray    # (G, 5)
    candidates: np.ndarray      # (C, 4) a1, a2, b1, b2
    pair_values: np.ndarray     # (C, 3) PAIR_COLUMNS of the genes A and B of every candidate
    pair_present: np.ndarray    # (C, 3)
    label: np.ndarray | None = None        # (C,) 1 the causal combination, 0 another, -1 a subset or superset of it
    consequence: np.ndarray | None = None  # (V,) VEP consequence, for display only
    part: str = ""              # F1-F5 (cross-validation) or Test
    finalmeta: float = 0.0      # OLIDA evidence of the causal combination: the patient weighs 1 + finalmeta in training

    @cached_property
    def sides(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The distinct sides of the candidates: side_vars (S, 2), the 1-2 variants of every side, smaller first and -1
        for one; side_gene (S,), its gene; cand_sides (C, 2), the sides A and B of every candidate."""
        s = np.concatenate([self.candidates[:, :2], self.candidates[:, 2:]]).astype(np.int64)    # sides A, then B
        two = s[:, 1] >= 0
        first, second = np.where(two, s.min(1), s[:, 0]), np.where(two, s.max(1), -1)
        base = len(self.var_key) + 2
        unique, inverse = np.unique(first * base + second + 1, return_inverse=True)
        side_vars = np.stack([unique // base, unique % base - 1], 1)
        return side_vars, self.var_gene[side_vars[:, 0]], inverse.reshape(2, -1).T


def enumerate_candidates(genes: Sequence[str], keys: Sequence[str]) -> np.ndarray:
    """Every candidate combination of a patient's variants (genes and keys of each, sorted by (gene, key)): for every
    gene pair A < B, every subset of 1-2 variants of A with every subset of 1-2 variants of B. A variant listed in two
    genes is never on both sides. Rows (a1, a2, b1, b2), -1 for a side with one variant."""
    by_gene = defaultdict(list)
    for i, gene in enumerate(genes):
        by_gene[gene].append(i)
    subsets = {g: [(i, -1) for i in ix] + [(i, j) for i, j in combinations(ix, 2) if keys[i] != keys[j]]
               for g, ix in by_gene.items()}
    rows = []
    for ga, gb in combinations(sorted(by_gene), 2):
        for side_a in subsets[ga]:
            keys_a = {keys[i] for i in side_a if i >= 0}
            for side_b in subsets[gb]:
                if not keys_a & {keys[i] for i in side_b if i >= 0}:
                    rows.append(side_a + side_b)
    return np.array(rows, dtype=np.int64).reshape(-1, 4)


def make_patient(patient_id: str, genes, keys, zygosity, scores, bio: BioFeatures, *, candidates=None, label=None,
                 consequence=None, part: str = "", finalmeta: float = 0.0) -> Patient:
    """A patient from its variants: gene symbols, keys (chrom:pos:ref:alt, GRCh38), zygosity (names or codes of
    ZYGOSITY) and the raw scores (V, 6) of VARIANT_COLUMNS, NaN where a tool gives none. Without candidates the
    variants are sorted by (gene, key) and every candidate combination is enumerated; with candidates (as a cohort file
    stores them) the variants must already be in that order."""
    genes, keys = np.asarray(genes, dtype=str), np.asarray(keys, dtype=str)
    zygosity = np.array([ZYGOSITY[z] if isinstance(z, str) else int(z) for z in zygosity], dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64).reshape(len(keys), len(VARIANT_COLUMNS))
    consequence = None if consequence is None else np.asarray(consequence, dtype=str)
    order = np.lexsort((keys, genes))
    if len(set(zip(genes.tolist(), keys.tolist()))) != len(keys):
        raise ValueError(f"{patient_id}: a (gene, key) listed twice")
    if candidates is None:
        if label is not None:
            raise ValueError(f"{patient_id}: labels need their candidates")
        genes, keys, zygosity, scores = genes[order], keys[order], zygosity[order], scores[order]
        consequence = None if consequence is None else consequence[order]
        candidates = enumerate_candidates(genes, keys)
    elif not np.array_equal(order, np.arange(len(keys))):
        raise ValueError(f"{patient_id}: with candidates, the variants must be sorted by (gene, key)")
    candidates = np.asarray(candidates, dtype=np.int64).reshape(-1, 4)
    symbols, var_gene = np.unique(genes, return_inverse=True)
    var_gene = var_gene.reshape(-1)
    _check_candidates(patient_id, candidates, var_gene)
    rows = bio.index(symbols)
    ga, gb = rows[var_gene[candidates[:, 0]]], rows[var_gene[candidates[:, 2]]]
    return Patient(str(patient_id), symbols, var_gene, keys, zygosity, *encode(scores, VARIANT_COLUMNS),
                   bio.gene_values[rows], bio.gene_present[rows], candidates, bio.pair_values[ga, gb],
                   bio.pair_present[ga, gb], label=None if label is None else np.asarray(label, dtype=np.int64),
                   consequence=consequence, part=str(part), finalmeta=float(finalmeta))


def _check_candidates(patient_id: str, candidates: np.ndarray, var_gene: np.ndarray) -> None:
    """Every side is 1-2 distinct variants of one gene, and the two sides are on different genes."""
    first, second = candidates[:, [0, 2]], candidates[:, [1, 3]]
    n = len(var_gene)
    if ((first < 0) | (first >= n) | (second < -1) | (second >= n) | (second == first)).any():
        raise ValueError(f"{patient_id}: a candidate points outside the variants or repeats one")
    gene_first, gene_second = var_gene[first], var_gene[np.maximum(second, 0)]
    if ((second >= 0) & (gene_first != gene_second)).any() or (gene_first[:, 0] == gene_first[:, 1]).any():
        raise ValueError(f"{patient_id}: a candidate side spans two genes, or both sides are on one gene")


# ------------------------------------------------------------------------------------------------ batches

@dataclass
class Batch:
    """A batch of patients as the network reads it. The variants, genes and sides of all its patients are numbered
    consecutively, patient by patient (DiGate's gene transformer relies on it); -1 pads."""

    zygosity: torch.Tensor      # (N,) variants
    values: torch.Tensor        # (N, 6) standardized, 0 where absent
    present: torch.Tensor       # (N, 6)
    gene_vars: torch.Tensor     # (G, M) the variants of every gene
    gene_values: torch.Tensor   # (G, 5)
    gene_present: torch.Tensor  # (G, 5)
    patient_genes: torch.Tensor  # (P, G_max) the genes of every patient
    side_vars: torch.Tensor     # (S, 2) the 1-2 variants of every distinct candidate side
    side_gene: torch.Tensor     # (S,) its gene
    cand_sides: torch.Tensor    # (C, 2) the sides A and B of every candidate
    pair_values: torch.Tensor   # (C, 3)
    pair_present: torch.Tensor  # (C, 3)
    cand_patient: torch.Tensor  # (C,) the patient of every candidate
    label: torch.Tensor         # (C,) 1 / 0 / -1 (-1 also when unknown): for the loss only
    weight: torch.Tensor        # (P,) 1 + finalmeta: for the loss only


def collate(patients: Sequence[Patient], device="cpu") -> Batch:
    """The Batch of the patients (standardized already), their candidates in the order of the patients."""
    P = len(patients)
    sides = [p.sides for p in patients]
    nv = np.array([len(p.var_key) for p in patients], dtype=np.int64)
    ng = np.array([len(p.genes) for p in patients], dtype=np.int64)
    ns = np.array([len(s[0]) for s in sides], dtype=np.int64)
    nc = np.array([len(p.candidates) for p in patients], dtype=np.int64)
    voff, goff, soff = (np.concatenate([[0], np.cumsum(n)]) for n in (nv, ng, ns))
    G = int(goff[-1])
    var_gene = np.concatenate([p.var_gene + goff[i] for i, p in enumerate(patients)])
    count = np.bincount(var_gene, minlength=G)
    order = np.argsort(var_gene, kind="stable")
    gene_vars = np.full((G, max(int(count.max(initial=0)), 1)), -1, np.int64)
    gene_vars[var_gene[order], np.arange(len(order)) - np.repeat(np.cumsum(count) - count, count)] = order
    patient_genes = np.full((P, max(int(ng.max(initial=0)), 1)), -1, np.int64)
    patient_genes[np.repeat(np.arange(P), ng), np.arange(G) - np.repeat(goff[:-1], ng)] = np.arange(G)
    cat = lambda arrays: np.concatenate(arrays)
    index = lambda x: torch.as_tensor(np.asarray(x, dtype=np.int64), device=device)
    real = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device)
    flag = lambda x: torch.as_tensor(x, dtype=torch.bool, device=device)
    return Batch(
        zygosity=index(cat([p.zygosity for p in patients])), values=real(cat([p.values for p in patients])),
        present=flag(cat([p.present for p in patients])), gene_vars=index(gene_vars),
        gene_values=real(cat([p.gene_values for p in patients])), gene_present=flag(cat([p.gene_present for p in patients])),
        patient_genes=index(patient_genes),
        side_vars=index(cat([np.where(s[0] >= 0, s[0] + voff[i], -1) for i, s in enumerate(sides)])),
        side_gene=index(cat([s[1] + goff[i] for i, s in enumerate(sides)])),
        cand_sides=index(cat([s[2] + soff[i] for i, s in enumerate(sides)])),
        pair_values=real(cat([p.pair_values for p in patients])), pair_present=flag(cat([p.pair_present for p in patients])),
        cand_patient=index(np.repeat(np.arange(P), nc)),
        label=index(cat([np.full(len(p.candidates), -1) if p.label is None else p.label for p in patients])),
        weight=real(np.array([1.0 + p.finalmeta for p in patients])))


# ------------------------------------------------------------------------------------------------ cohort file

def load_cohort(path, bio: BioFeatures, parts: Sequence[str] | None = None) -> list[Patient]:
    """The patients of a cohort file (scripts/build_cohort.py writes one, data/demo_cohort.h5 is one), or only those
    of some parts; the rows of the other patients are never read. Layout:

        attrs        variant_columns: the order of the columns of variants/scores (VARIANT_COLUMNS)
        patients/    patient_id, part, finalmeta (P,); var_offsets, cand_offsets (P + 1,): the rows of patient i are
                     offsets[i]:offsets[i + 1] of variants/ and candidates/
        variants/    gene, key, consequence, zygosity (ZYGOSITY codes), scores (V, 6) raw, NaN where absent; sorted by
                     (gene, key) within a patient
        candidates/  sides (C, 4) a1, a2, b1, b2: variant rows of the patient, -1 for a side with one variant; label
        clinvar/     (optional, for the pre-training) key, gene, label (1 P/LP, 0 B/LB), consequence, scores (N, 6)
    """
    with h5py.File(path, "r") as f:
        if [str(c) for c in f.attrs["variant_columns"]] != list(VARIANT_COLUMNS):
            raise ValueError(f"{path}: variant columns other than {list(VARIANT_COLUMNS)}")
        ids, part = f["patients/patient_id"].asstr()[()], f["patients/part"].asstr()[()]
        finalmeta, voff, coff = (f[f"patients/{n}"][()] for n in ("finalmeta", "var_offsets", "cand_offsets"))
        v, c = f["variants"], f["candidates"]
        patients = []
        for i in range(len(ids)):
            if parts is not None and part[i] not in parts:
                continue
            rv, rc = slice(voff[i], voff[i + 1]), slice(coff[i], coff[i + 1])
            patients.append(make_patient(
                ids[i], v["gene"].asstr()[rv], v["key"].asstr()[rv], v["zygosity"][rv], v["scores"][rv], bio,
                candidates=c["sides"][rc], label=c["label"][rc], consequence=v["consequence"].asstr()[rv],
                part=part[i], finalmeta=finalmeta[i]))
    return patients
