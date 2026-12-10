"""DiGate, the network: a score for every candidate digenic combination of a patient.

Block 1, VariantEncoder. A variant is a short set of tokens: VAR, a learned embedding of its zygosity, and one token
per source of scores (AlphaMissense; the three ESM2 scores; SpliceAI; CADD), the linear projection of the source's
standardized values and presence bits plus a token-type embedding. A source without values is masked out of the
attention, never replaced by a number. One pre-LN transformer layer; the variant vector is the updated VAR token.

Block 2, genes. SetPool, a gated attention pooling (Ilse et al., 2018) followed by a linear map of [pooled, log(set
size)], makes the vector of a gene from all its variants and, with the same weights, the vector of every candidate
side (the 1-2 variants of a gene that a candidate takes). The gene features enter through a small MLP. GeneTransformer,
pre-LN self-attention over the genes of the patient without positional encoding, puts every gene in the context of the
others; a candidate side is its gene vector plus its side vector.

Block 3, pairs. A shared head gives p(A) and p(B) from the two sides, a pair head gives p_pair(A, B) from
[A + B, |A - B|, A * B] and the pair features. The score is the soft AND p(A) p(B) p_pair(A, B): one factor near 0
keeps it near 0. The network returns the log of the score (listwise loss and ranking) and its logit (BCE), both exactly
symmetric in A and B.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from digate.features import GENE_COLUMNS, PAIR_COLUMNS, VARIANT_COLUMNS, ZYGOSITY, Batch

# The tokens of a variant after VAR: source -> its columns of VARIANT_COLUMNS.
TOKENS = {"alphamissense": ("am_pathogenicity",),
          "esm_scores": ("esm_llr_masked", "esm_site_entropy", "esm_pllr"),
          "spliceai": ("spliceai_ds_max",),
          "cadd": ("cadd_raw",)}
HEAD_BIAS = -1.5    # last bias of both heads: the scores start near sigmoid(-1.5)^3, about 0.6%


@dataclass
class DiGateConfig:
    d: int = 16
    heads: int = 4
    gene_layers: int = 1
    dropout: float = 0.2            # gene transformer and heads
    encoder_dropout: float = 0.1


def masked_softmax(scores: torch.Tensor, valid: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Softmax over the valid entries of `dim`; a row without valid entries gives zeros, never NaN (the invalid entries
    get the smallest finite score, not -inf, so that the gradient stays finite)."""
    scores = scores.masked_fill(~valid, torch.finfo(scores.dtype).min)
    return torch.softmax(scores, dim=dim).masked_fill(~valid, 0.0)


class Attention(nn.Module):
    """Multi-head self-attention with an explicit mask of the valid keys (True = attended)."""

    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        if d % heads:
            raise ValueError(f"d ({d}) must be a multiple of heads ({heads})")
        self.heads, self.scale = heads, (d // heads) ** -0.5
        self.query, self.key, self.value, self.out = (nn.Linear(d, d) for _ in range(4))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """x (B, L, d), valid (B, L) -> (B, L, d)."""
        B, L, d = x.shape
        split = lambda t: t.view(B, L, self.heads, d // self.heads).transpose(1, 2)     # (B, heads, L, d / heads)
        q, k, v = split(self.query(x)), split(self.key(x)), split(self.value(x))
        weights = self.drop(masked_softmax((q @ k.transpose(-1, -2)) * self.scale, valid[:, None, None, :]))
        return self.out((weights @ v).transpose(1, 2).reshape(B, L, d))


class EncoderLayer(nn.Module):
    """A pre-LN transformer layer over a set: no positional encoding."""

    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.norm_attn, self.norm_ff = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = Attention(d, heads, dropout)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))
        self.drop_attn, self.drop_ff = nn.Dropout(dropout), nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_attn(self.attn(self.norm_attn(x), valid))
        return x + self.drop_ff(self.ff(self.norm_ff(x)))


class VariantEncoder(nn.Module):
    """Block 1: the zygosity, values and presence bits of N variants -> their vectors (N, d)."""

    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.d = d
        self.columns = {name: [list(VARIANT_COLUMNS).index(c) for c in cols] for name, cols in TOKENS.items()}
        self.project = nn.ModuleDict({name: nn.Linear(2 * len(cols), d) for name, cols in TOKENS.items()})
        self.zygosity = nn.Embedding(len(ZYGOSITY), d)
        self.token_type = nn.Parameter(torch.randn(1 + len(TOKENS), d) * 0.02)     # VAR first
        self.token_norm = nn.LayerNorm(d)
        self.layer = EncoderLayer(d, heads, dropout)
        self.out_norm = nn.LayerNorm(d)

    def forward(self, zygosity: torch.Tensor, values: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        """zygosity (N,); values (N, 6), anything where absent; present (N, 6). VAR is always valid, so no attention
        row is ever empty."""
        tokens, valid = [self.zygosity(zygosity)], [torch.ones_like(zygosity, dtype=torch.bool)]
        for name, project in self.project.items():
            bits = present[:, self.columns[name]]
            x = torch.where(bits, values[:, self.columns[name]], 0.0)
            tokens.append(project(torch.cat([x, bits.to(x.dtype)], -1)))
            valid.append(bits.any(-1))
        x = self.token_norm(torch.stack(tokens, 1) + self.token_type)
        x = self.layer(x, torch.stack(valid, 1))
        return self.out_norm(x[:, 0])


class SetPool(nn.Module):
    """Gated attention pooling (Ilse et al., 2018) of a set of vectors, then a linear map of [pooled, log(set size)]:
    one vector per set, whatever the order of its members."""

    def __init__(self, d: int):
        super().__init__()
        self.tanh_branch, self.gate_branch, self.weight = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, 1)
        self.out = nn.Linear(d + 1, d)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """x (S, M, d) the members of S sets, mask (S, M) the real ones (at least one per set) -> (S, d)."""
        score = self.weight(torch.tanh(self.tanh_branch(x)) * torch.sigmoid(self.gate_branch(x))).squeeze(-1)
        pooled = (masked_softmax(score, mask).unsqueeze(-1) * x).sum(1)
        size = mask.sum(1, keepdim=True).to(x.dtype)
        return self.out(torch.cat([pooled, torch.log(size)], -1))


class GeneTransformer(nn.Module):
    """Block 2: pre-LN self-attention over the genes of every patient (no positional encoding), then a LayerNorm."""

    def __init__(self, d: int, heads: int, dropout: float, layers: int):
        super().__init__()
        self.layers = nn.ModuleList(EncoderLayer(d, heads, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(d)

    def forward(self, e: torch.Tensor, patient_genes: torch.Tensor) -> torch.Tensor:
        """e (G, d) the genes of a batch, numbered patient by patient; patient_genes (P, G_max) the genes of every
        patient, -1 pads -> (G, d)."""
        valid = patient_genes >= 0
        x = e[patient_genes.clamp_min(0)]
        for layer in self.layers:
            x = layer(x, valid)
        return self.norm(x)[valid]


def with_bits(values: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
    """[values, bits], 0 where a value is absent (whatever it was)."""
    return torch.cat([torch.where(present, values, 0.0), present.to(values.dtype)], -1)


def head(d_in: int, d: int, dropout: float) -> nn.Sequential:
    """An MLP to one logit."""
    net = nn.Sequential(nn.Linear(d_in, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, 1))
    nn.init.constant_(net[-1].bias, HEAD_BIAS)
    return net


def soft_and(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """The logit of sigmoid(x) * sigmoid(y), -log(e^-x + e^-y + e^-(x + y)), without overflow. Computed on (min, max),
    so swapping x and y gives the same bits."""
    lo, hi = torch.minimum(x, y), torch.maximum(x, y)
    return -torch.logsumexp(torch.stack([-lo, -hi, -(lo + hi)], -1), -1)


class DiGate(nn.Module):
    """The network: a Batch of patients -> the scores of their candidates."""

    def __init__(self, cfg: DiGateConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or DiGateConfig()
        d = cfg.d
        self.encoder = VariantEncoder(d, cfg.heads, cfg.encoder_dropout)
        self.pool = SetPool(d)
        self.gene_prior = nn.Sequential(nn.Linear(2 * len(GENE_COLUMNS), d), nn.GELU(), nn.Linear(d, d),
                                        nn.LayerNorm(d))
        self.genes = GeneTransformer(d, cfg.heads, cfg.dropout, cfg.gene_layers)
        self.side_head = head(d, d, cfg.dropout)
        self.pair_head = head(3 * d + 2 * len(PAIR_COLUMNS), d, cfg.dropout)

    def forward(self, b: Batch) -> dict[str, torch.Tensor]:
        """Per candidate (C,): the logits of p(A), p(B) and p_pair ("side_a", "side_b", "pair"), the logit of the score
        ("logit") and its log ("log_score"). The labels and weights of the batch are never read."""
        z = self.encoder(b.zygosity, b.values, b.present)                                  # (N, d) variants
        g = self.pool(z[b.gene_vars.clamp_min(0)], b.gene_vars >= 0)                       # (G, d) genes
        h = self.genes(g + self.gene_prior(with_bits(b.gene_values, b.gene_present)), b.patient_genes)
        u = self.pool(z[b.side_vars.clamp_min(0)], b.side_vars >= 0)                       # (S, d) sides
        sides = h[b.side_gene] + u
        side_logit = self.side_head(sides).squeeze(-1)
        ia, ib = b.cand_sides[:, 0], b.cand_sides[:, 1]
        A, B = sides[ia], sides[ib]
        pair_in = torch.cat([A + B, (A - B).abs(), A * B, with_bits(b.pair_values, b.pair_present)], -1)
        pair_logit = self.pair_head(pair_in).squeeze(-1)
        la, lb = side_logit[ia], side_logit[ib]
        return {"side_a": la, "side_b": lb, "pair": pair_logit,
                "logit": soft_and(soft_and(la, lb), pair_logit),
                "log_score": F.logsigmoid(la) + F.logsigmoid(lb) + F.logsigmoid(pair_logit)}
