"""DiGate, the network: a score for every candidate digenic combination of a patient.

1. VariantEncoder. A variant is a short set of tokens: its zygosity, then one token per tool (AlphaMissense, the three
   ESM2 scores, SpliceAI, CADD), the projection of the tool's standardized values and presence bits plus a token-type
   embedding. A tool without values is masked out of the attention. One pre-LN transformer layer; the variant vector
   is the zygosity token.
2. Genes. SetPool (gated attention pooling, Ilse et al. 2018, with the log of the set size) makes the vector of a gene
   from all its variants and, with the same weights, the vector of every candidate side from its 1-2 variants. The
   gene features enter through an MLP; one self-attention layer runs over the genes of the patient. A candidate side
   is its gene vector plus its side vector.
3. Heads. A shared head gives p(A) and p(B); a pair head gives p_pair(A, B) from [A + B, |A - B|, A * B] and the pair
   features. The score p(A) p(B) p_pair is a soft AND: one factor near 0 keeps it near 0. The network returns its log
   and its logit, both exactly symmetric in A and B.

The options of the ablations (scripts/ablations.py) change one operation each; their defaults are the network above:

    variant_pooling       "var" (default): the variant vector is the zygosity token after the layer;
                          "masked_mean": the mean of the valid tokens instead
    side_head             False: no p(A), p(B); the score is p_pair(A, B)
    pair_head             False: no p_pair; the score is p(A) p(B), and the pair features are not read
    masked_pair_features  names of PAIR_COLUMNS switched off: value 0 and presence bit 0, in training and inference
"""

import torch
from torch import nn
from torch.nn import functional as F

from digate.features import PAIR_COLUMNS, Batch

TOKENS = {"alphamissense": [0], "esm_scores": [1, 2, 3], "spliceai": [4], "cadd": [5]}   # columns of the values
HEAD_BIAS = -1.5    # the scores start near sigmoid(-1.5)^3, about 0.6%
VARIANT_POOLINGS = ("var", "masked_mean")
OPTIONS = ("d", "heads", "dropout", "encoder_dropout", "variant_pooling", "side_head", "pair_head",
           "masked_pair_features")


def masked_softmax(scores: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Softmax over the valid entries of the last dimension; zeros where there is none."""
    scores = scores.masked_fill(~valid, torch.finfo(scores.dtype).min)
    return torch.softmax(scores, dim=-1).masked_fill(~valid, 0.0)


class Attention(nn.Module):
    """Multi-head self-attention over the valid entries of a set."""

    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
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
    """A pre-LN transformer layer, without positional encoding."""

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
    """Zygosity codes (N,), standardized values (N, 6) and presence bits (N, 6) -> variant vectors (N, d)."""

    def __init__(self, d: int, heads: int, dropout: float, pooling: str = "var"):
        super().__init__()
        self.d, self.pooling = d, pooling
        self.project = nn.ModuleDict({name: nn.Linear(2 * len(cols), d) for name, cols in TOKENS.items()})
        self.zygosity = nn.Embedding(3, d)
        self.token_type = nn.Parameter(torch.randn(1 + len(TOKENS), d) * 0.02)
        self.token_norm = nn.LayerNorm(d)
        self.layer = EncoderLayer(d, heads, dropout)
        self.out_norm = nn.LayerNorm(d)

    def forward(self, zygosity: torch.Tensor, values: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        """The zygosity token is always valid, so no attention row is ever empty. With pooling "masked_mean" the
        variant vector is the mean of the valid tokens, that one included, instead of the zygosity token."""
        tokens, valid = [self.zygosity(zygosity)], [torch.ones_like(present[:, 0])]
        for name, project in self.project.items():
            bits = present[:, TOKENS[name]]
            tokens.append(project(torch.cat([torch.where(bits, values[:, TOKENS[name]], 0.0), bits.float()], -1)))
            valid.append(bits.any(-1))
        valid = torch.stack(valid, 1)
        x = self.layer(self.token_norm(torch.stack(tokens, 1) + self.token_type), valid)
        if self.pooling == "masked_mean":
            mask = valid.unsqueeze(-1).to(x.dtype)                                  # (N, 1 + len(TOKENS), 1)
            return self.out_norm((x * mask).sum(1) / mask.sum(1).clamp(min=1.0))
        return self.out_norm(x[:, 0])


class SetPool(nn.Module):
    """Gated attention pooling of a set of vectors, then a linear map of [pooled, log(set size)]."""

    def __init__(self, d: int):
        super().__init__()
        self.tanh_branch, self.gate_branch, self.weight = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, 1)
        self.out = nn.Linear(d + 1, d)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """x (S, M, d) the members of S sets, mask (S, M) the real ones -> (S, d)."""
        score = self.weight(torch.tanh(self.tanh_branch(x)) * torch.sigmoid(self.gate_branch(x))).squeeze(-1)
        pooled = (masked_softmax(score, mask).unsqueeze(-1) * x).sum(1)
        return self.out(torch.cat([pooled, torch.log(mask.sum(1, keepdim=True).float())], -1))


def with_bits(values: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
    return torch.cat([torch.where(present, values, 0.0), present.float()], -1)


def head(d_in: int, d: int, dropout: float) -> nn.Sequential:
    net = nn.Sequential(nn.Linear(d_in, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, 1))
    nn.init.constant_(net[-1].bias, HEAD_BIAS)
    return net


def soft_and(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """The logit of sigmoid(x) sigmoid(y), -log(e^-x + e^-y + e^-(x + y)), computed on (min, max) so that it is
    exactly symmetric."""
    lo, hi = torch.minimum(x, y), torch.maximum(x, y)
    return -torch.logsumexp(torch.stack([-lo, -hi, -(lo + hi)], -1), -1)


class DiGate(nn.Module):
    """A Batch of patients -> per candidate (C,): the logits of p(A), p(B) and p_pair ("side_a", "side_b", "pair";
    only those of the heads in the network), the logit of the score ("logit") and its log ("log_score"). The options
    are those of the module docstring; `options` holds them, to be saved with a run."""

    def __init__(self, d: int = 16, heads: int = 4, dropout: float = 0.2, encoder_dropout: float = 0.1,
                 variant_pooling: str = "var", side_head: bool = True, pair_head: bool = True,
                 masked_pair_features=()):
        super().__init__()
        if variant_pooling not in VARIANT_POOLINGS:
            raise ValueError(f"variant_pooling must be one of {VARIANT_POOLINGS}, got {variant_pooling!r}")
        if not (side_head or pair_head):
            raise ValueError("a network without side heads and without a pair head has no score")
        if isinstance(masked_pair_features, str) or any(c not in PAIR_COLUMNS for c in masked_pair_features):
            raise ValueError(f"masked_pair_features must be names of {tuple(PAIR_COLUMNS)}, "
                             f"got {masked_pair_features!r}")
        masked_pair_features = tuple(masked_pair_features)
        self.options = dict(d=d, heads=heads, dropout=dropout, encoder_dropout=encoder_dropout,
                            variant_pooling=variant_pooling, side_head=side_head, pair_head=pair_head,
                            masked_pair_features=list(masked_pair_features))
        self.encoder = VariantEncoder(d, heads, encoder_dropout, variant_pooling)
        self.pool = SetPool(d)
        self.gene_prior = nn.Sequential(nn.Linear(10, d), nn.GELU(), nn.Linear(d, d), nn.LayerNorm(d))
        self.gene_layer = EncoderLayer(d, heads, dropout)
        self.gene_norm = nn.LayerNorm(d)
        self.side_head = head(d, d, dropout) if side_head else None
        self.pair_head = head(3 * d + 2 * len(PAIR_COLUMNS), d, dropout) if pair_head else None
        self.masked_pairs = [tuple(PAIR_COLUMNS).index(c) for c in masked_pair_features]

    def forward(self, b: Batch) -> dict[str, torch.Tensor]:
        z = self.encoder(b.zygosity, b.values, b.present)                                  # (N, d) variants
        g = self.pool(z[b.gene_vars.clamp_min(0)], b.gene_vars >= 0)                       # (G, d) genes
        g = g + self.gene_prior(with_bits(b.gene_values, b.gene_present))
        valid = b.patient_genes >= 0
        h = self.gene_norm(self.gene_layer(g[b.patient_genes.clamp_min(0)], valid))[valid]  # (G, d) in context
        sides = h[b.side_gene] + self.pool(z[b.side_vars.clamp_min(0)], b.side_vars >= 0)  # (S, d)
        ia, ib = b.cand_sides[:, 0], b.cand_sides[:, 1]
        out = {}
        if self.side_head is not None:
            side_logit = self.side_head(sides).squeeze(-1)
            out["side_a"], out["side_b"] = side_logit[ia], side_logit[ib]
        if self.pair_head is not None:
            A, B = sides[ia], sides[ib]
            present = b.pair_present
            if self.masked_pairs:
                present = present.clone()
                present[:, self.masked_pairs] = False
            out["pair"] = self.pair_head(torch.cat([A + B, (A - B).abs(), A * B,
                                                    with_bits(b.pair_values, present)], -1)).squeeze(-1)
        if self.side_head is None:
            return {**out, "logit": out["pair"], "log_score": F.logsigmoid(out["pair"])}
        la, lb = out["side_a"], out["side_b"]
        logit, log_score = soft_and(la, lb), F.logsigmoid(la) + F.logsigmoid(lb)
        if self.pair_head is not None:
            logit, log_score = soft_and(logit, out["pair"]), log_score + F.logsigmoid(out["pair"])
        return {**out, "logit": logit, "log_score": log_score}
