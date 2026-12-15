"""Inputs of DiGate: the feature transforms, the standardization of a round, the patients with their candidate
digenic combinations, the batches the network reads, and the cohort file.

Every feature is y = f(scale * x) with a fixed f; nothing is fitted to the data:

    variants  am_pathogenicity  AlphaMissense pathogenicity                         logit      1
              esm_llr_masked    ESM2 650M masked-marginal log-likelihood ratio      slog      -1
              esm_site_entropy  ESM2 650M entropy of the amino acids at the site    identity  -1
              esm_pllr          ESM2 650M pseudo-log-likelihood ratio               slog   -1000
              spliceai_ds_max   SpliceAI maximum delta score                        logit      1
              cadd_raw          CADD GRCh38-v1.6 raw score                          identity   1
    genes     ispp_ad/ar/xl     ISPP dominant / recessive / X-linked disease gene   logit      1
              hipred            HIPred haploinsufficiency                           logit      1
              rvis              RVIS                                                slog      -1
    pairs     bioldist          distance in the STRING v12.5 physical network       log        1
              bpo_sim           GO biological-process similarity                    logit      1
              kg_dist           distance in the BOCK knowledge graph                log        1

slog(x) = sign(x) ln(1 + |x|); logit clips x to [1e-4, 1 - 1e-4]. A missing value stays NaN: it is absent, and the
network reads it as 0 with a presence bit 0.
"""

import json
from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property
from itertools import combinations
from pathlib import Path

import h5py
import numpy as np
import torch

VARIANT_COLUMNS = {"am_pathogenicity": ("logit", 1.0), "esm_llr_masked": ("slog", -1.0),
                   "esm_site_entropy": ("identity", -1.0), "esm_pllr": ("slog", -1000.0),
                   "spliceai_ds_max": ("logit", 1.0), "cadd_raw": ("identity", 1.0)}
GENE_COLUMNS = {"ispp_ad": ("logit", 1.0), "ispp_ar": ("logit", 1.0), "ispp_xl": ("logit", 1.0),
                "hipred": ("logit", 1.0), "rvis": ("slog", -1.0)}
PAIR_COLUMNS = {"bioldist": ("log", 1.0), "bpo_sim": ("logit", 1.0), "kg_dist": ("log", 1.0)}
ZYGOSITY = {"Heterozygous": 0, "Homozygous": 1, "Hemizygous": 2}
FEATURES = ("values", "gene_values", "pair_values")      # the feature blocks of a Patient
BIO_FEATURES = Path(__file__).resolve().parents[1] / "data" / "bio_features_786.h5"


def transform(x, name: str, scale: float) -> np.ndarray:
    """name(scale * x), in float64."""
    x = np.asarray(x, dtype=np.float64) * scale
    if name == "slog":
        return np.sign(x) * np.log1p(np.abs(x))
    if name == "log":
        return np.log(x)
    if name == "logit":
        p = np.clip(x, 1e-4, 1 - 1e-4)
        return np.log(p / (1 - p))
    return x


def encode(raw, columns: dict) -> np.ndarray:
    """Raw values (..., len(columns)) -> features as float32, NaN where absent."""
    raw = np.asarray(raw, dtype=np.float64)
    values = np.stack([transform(raw[..., j], *spec) for j, spec in enumerate(columns.values())], -1)
    values = values.astype(np.float32)
    values[~np.isfinite(values)] = np.nan
    return values


@dataclass
class Standardizer:
    """(y - mean) / std per column of each feature block, over the present values of the training patients of a
    round; an absent value becomes 0."""

    mean: dict[str, np.ndarray]
    std: dict[str, np.ndarray]

    @classmethod
    def fit(cls, patients: list["Patient"]) -> "Standardizer":
        mean, std = {}, {}
        for name in FEATURES:
            x = np.concatenate([getattr(p, name) for p in patients])
            present = ~np.isnan(x)
            n = np.maximum(present.sum(0), 1)
            mean[name] = np.where(present, x, 0.0).astype(np.float64).sum(0) / n
            s = np.sqrt((np.where(present, x - mean[name], 0.0) ** 2).sum(0) / n)
            std[name] = np.where(s > 1e-12, s, 1.0)     # a constant column, or one never present, keeps std 1
        return cls(mean, std)

    def __call__(self, name: str, x: np.ndarray) -> np.ndarray:
        """The standardized features of block `name`, 0 where absent."""
        return np.where(np.isnan(x), 0.0, (x - self.mean[name]) / self.std[name]).astype(np.float32)

    def save(self, path) -> None:
        stats = {name: {"mean": self.mean[name].tolist(), "std": self.std[name].tolist()} for name in FEATURES}
        Path(path).write_text(json.dumps(stats, indent=1))

    @classmethod
    def load(cls, path) -> "Standardizer":
        stats = json.loads(Path(path).read_text())
        return cls({name: np.array(stats[name]["mean"]) for name in FEATURES},
                   {name: np.array(stats[name]["std"]) for name in FEATURES})


@dataclass
class BioFeatures:
    """The features of the 786 genes of DiGate (the OLIDA genes) and of every pair of them, NaN where absent."""

    symbol: np.ndarray     # (n,)
    genes: np.ndarray      # (n, 5) GENE_COLUMNS
    pairs: np.ndarray      # (n, n, 3) PAIR_COLUMNS

    def __post_init__(self):
        self.row = {s: i for i, s in enumerate(self.symbol)}

    @classmethod
    def load(cls, path=BIO_FEATURES) -> "BioFeatures":
        """data/bio_features_786.h5: genes/symbol, genes/values (n, 5) and pairs/values (n, n, 3), raw."""
        with h5py.File(path, "r") as f:
            return cls(f["genes/symbol"].asstr()[()], encode(f["genes/values"][()], GENE_COLUMNS),
                       encode(f["pairs/values"][()], PAIR_COLUMNS))


@dataclass(eq=False)
class Patient:
    """A patient: its rare variants, sorted by (gene, key), and its candidate combinations. A candidate is a row
    (a1, a2, b1, b2) of variant indexes: 1-2 variants of a gene A and 1-2 of a gene B, -1 for a side of one variant."""

    patient_id: str
    genes: np.ndarray           # (G,) symbols, sorted
    var_gene: np.ndarray        # (V,) index in genes of the gene of each variant
    var_key: np.ndarray         # (V,) chrom:pos:ref:alt on GRCh38
    zygosity: np.ndarray        # (V,) ZYGOSITY codes
    values: np.ndarray          # (V, 6) VARIANT_COLUMNS
    gene_values: np.ndarray     # (G, 5) GENE_COLUMNS
    candidates: np.ndarray      # (C, 4)
    pair_values: np.ndarray     # (C, 3) PAIR_COLUMNS of the genes A and B
    label: np.ndarray | None = None     # (C,) 1 causal combination, 0 other, -1 subset or superset of the causal one
    part: str = ""                      # F1-F5 (cross-validation) or Test
    finalmeta: float = 0.0              # OLIDA evidence score; the patient weighs 1 + finalmeta in training

    @cached_property
    def sides(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The distinct candidate sides: their 1-2 variants (S, 2), smaller first, -1 for one; their gene (S,); and
        the sides A and B of every candidate (C, 2)."""
        s = np.concatenate([self.candidates[:, :2], self.candidates[:, 2:]])     # the A sides, then the B sides
        two = s[:, 1] >= 0
        first, second = np.where(two, s.min(1), s[:, 0]), np.where(two, s.max(1), -1)
        base = len(self.var_key) + 2
        unique, inverse = np.unique(first * base + second + 1, return_inverse=True)
        side_vars = np.stack([unique // base, unique % base - 1], 1)
        return side_vars, self.var_gene[side_vars[:, 0]], inverse.reshape(2, -1).T


def enumerate_candidates(genes, keys) -> np.ndarray:
    """The candidates of variants sorted by (gene, key): for every gene pair A < B, every subset of 1-2 variants of A
    with every subset of 1-2 variants of B. A variant listed in two genes is never on both sides."""
    by_gene = defaultdict(list)
    for i, gene in enumerate(genes):
        by_gene[gene].append(i)
    sides = {g: [(i, -1) for i in ix] + [(i, j) for i, j in combinations(ix, 2) if keys[i] != keys[j]]
             for g, ix in by_gene.items()}
    keys_of = lambda side: {keys[i] for i in side if i >= 0}
    rows = [a + b for ga, gb in combinations(sorted(by_gene), 2) for a in sides[ga] for b in sides[gb]
            if not keys_of(a) & keys_of(b)]
    return np.array(rows, dtype=np.int64).reshape(-1, 4)


def make_patient(patient_id: str, genes, keys, zygosity, scores, bio: BioFeatures, candidates=None, label=None,
                 part: str = "", finalmeta: float = 0.0) -> Patient:
    """A patient from its rare variants: gene symbols (of the 786), keys, zygosity (names or ZYGOSITY codes) and raw
    scores (V, 6) of VARIANT_COLUMNS, NaN where a tool gives none. Without candidates, the variants are sorted by
    (gene, key) and every candidate combination is enumerated."""
    genes, keys = np.asarray(genes, dtype=str), np.asarray(keys, dtype=str)
    zygosity = np.array([ZYGOSITY.get(z, z) for z in zygosity], dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    if candidates is None:
        order = np.lexsort((keys, genes))
        genes, keys, zygosity, scores = genes[order], keys[order], zygosity[order], scores[order]
        candidates = enumerate_candidates(genes, keys)
    candidates = np.asarray(candidates, dtype=np.int64)
    if len(candidates) == 0:
        raise ValueError(f"{patient_id}: no candidate combination; the variants must fall in at least two genes")
    symbols, var_gene = np.unique(genes, return_inverse=True)
    var_gene = var_gene.reshape(-1)
    rows = np.array([bio.row[g] for g in symbols])       # KeyError for a gene outside the 786
    a, b = rows[var_gene[candidates[:, 0]]], rows[var_gene[candidates[:, 2]]]
    return Patient(str(patient_id), symbols, var_gene, keys, zygosity, encode(scores, VARIANT_COLUMNS),
                   bio.genes[rows], candidates, bio.pairs[a, b], None if label is None else np.asarray(label, np.int64),
                   str(part), float(finalmeta))


@dataclass
class Batch:
    """Patients as the network reads them. Variants, genes and sides are numbered consecutively over the batch,
    patient by patient; -1 pads."""

    zygosity: torch.Tensor       # (N,)
    values: torch.Tensor         # (N, 6) standardized, 0 where absent
    present: torch.Tensor        # (N, 6)
    gene_vars: torch.Tensor      # (G, M) the variants of every gene
    gene_values: torch.Tensor    # (G, 5)
    gene_present: torch.Tensor   # (G, 5)
    patient_genes: torch.Tensor  # (P, G_max) the genes of every patient
    side_vars: torch.Tensor      # (S, 2) the 1-2 variants of every distinct candidate side
    side_gene: torch.Tensor      # (S,)
    cand_sides: torch.Tensor     # (C, 2) the sides A and B of every candidate
    pair_values: torch.Tensor    # (C, 3)
    pair_present: torch.Tensor   # (C, 3)
    cand_patient: torch.Tensor   # (C,) for the loss
    label: torch.Tensor          # (C,) for the loss; -1 when unknown
    weight: torch.Tensor         # (P,) for the loss: 1 + finalmeta


def pad(rows: list) -> np.ndarray:
    """Lists of indexes -> a matrix, padded with -1."""
    out = np.full((len(rows), max([1, *map(len, rows)])), -1, dtype=np.int64)
    for i, row in enumerate(rows):
        out[i, :len(row)] = row
    return out


def collate(patients: list[Patient], std: Standardizer, device="cpu") -> Batch:
    """The Batch of the patients, standardized with the standardizer of the model's round."""
    gene_vars, patient_genes, side_vars, side_gene, cand_sides = [], [], [], [], []
    nv = ng = ns = 0                                     # variants, genes and sides of the previous patients
    for p in patients:
        vars_, gene, cands = p.sides
        gene_vars += [nv + np.flatnonzero(p.var_gene == g) for g in range(len(p.genes))]
        patient_genes.append(range(ng, ng + len(p.genes)))
        side_vars.append(np.where(vars_ >= 0, vars_ + nv, -1))
        side_gene.append(gene + ng)
        cand_sides.append(cands + ns)
        nv, ng, ns = nv + len(p.var_key), ng + len(p.genes), ns + len(vars_)
    cat = lambda name: np.concatenate([getattr(p, name) for p in patients])
    tensor = lambda x, dtype=None: torch.as_tensor(x, dtype=dtype, device=device)
    values, gene_values, pair_values = cat("values"), cat("gene_values"), cat("pair_values")
    labels = [np.full(len(p.candidates), -1) if p.label is None else p.label for p in patients]
    return Batch(
        zygosity=tensor(cat("zygosity")),
        values=tensor(std("values", values)), present=tensor(~np.isnan(values)),
        gene_vars=tensor(pad(gene_vars)),
        gene_values=tensor(std("gene_values", gene_values)), gene_present=tensor(~np.isnan(gene_values)),
        patient_genes=tensor(pad(patient_genes)),
        side_vars=tensor(np.concatenate(side_vars)), side_gene=tensor(np.concatenate(side_gene)),
        cand_sides=tensor(np.concatenate(cand_sides)),
        pair_values=tensor(std("pair_values", pair_values)), pair_present=tensor(~np.isnan(pair_values)),
        cand_patient=tensor(np.repeat(np.arange(len(patients)), [len(p.candidates) for p in patients])),
        label=tensor(np.concatenate(labels), torch.int64),
        weight=tensor([1.0 + p.finalmeta for p in patients], torch.float32))


def load_cohort(path, bio: BioFeatures, parts=None) -> list[Patient]:
    """The patients of a cohort file (scripts/build_cohort.py), or those of some parts. Layout:

        patients/    patient_id, part, finalmeta; var_offsets, cand_offsets: the rows offsets[i]:offsets[i + 1] of
                     variants/ and candidates/ belong to patient i
        variants/    gene, key, consequence, zygosity (ZYGOSITY codes), scores (V, 6): raw VARIANT_COLUMNS, NaN where
                     absent; sorted by (gene, key) within a patient
        candidates/  sides (C, 4): a1, a2, b1, b2, -1 for a side of one variant; label
        clinvar/     (for the pre-training) key, gene, label (1 P/LP, 0 B/LB), consequence, scores (N, 6)
    """
    with h5py.File(path, "r") as f:
        ids, part = f["patients/patient_id"].asstr()[()], f["patients/part"].asstr()[()]
        finalmeta, voff, coff = (f[f"patients/{n}"][()] for n in ("finalmeta", "var_offsets", "cand_offsets"))
        gene, key = f["variants/gene"].asstr()[()], f["variants/key"].asstr()[()]
        zygosity, scores = f["variants/zygosity"][()], f["variants/scores"][()]
        sides, label = f["candidates/sides"][()], f["candidates/label"][()]
    patients = []
    for i in range(len(ids)):
        if parts is None or part[i] in parts:
            v, c = slice(voff[i], voff[i + 1]), slice(coff[i], coff[i + 1])
            patients.append(make_patient(ids[i], gene[v], key[v], zygosity[v], scores[v], bio, sides[c], label[c],
                                         part[i], finalmeta[i]))
    return patients
