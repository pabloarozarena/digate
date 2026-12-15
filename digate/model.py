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
"""

import torch
from torch import nn
from torch.nn import functional as F

from digate.features import Batch

TOKENS = {"alphamissense": [0], "esm_scores": [1, 2, 3], "spliceai": [4], "cadd": [5]}   # columns of the values
HEAD_BIAS = -1.5    # the scores start near sigmoid(-1.5)^3, about 0.6%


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

    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.d = d
        self.project = nn.ModuleDict({name: nn.Linear(2 * len(cols), d) for name, cols in TOKENS.items()})
        self.zygosity = nn.Embedding(3, d)
        self.token_type = nn.Parameter(torch.randn(1 + len(TOKENS), d) * 0.02)
        self.token_norm = nn.LayerNorm(d)
        self.layer = EncoderLayer(d, heads, dropout)
        self.out_norm = nn.LayerNorm(d)

    def forward(self, zygosity: torch.Tensor, values: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        tokens, valid = [self.zygosity(zygosity)], [torch.ones_like(present[:, 0])]
        for name, project in self.project.items():
            bits = present[:, TOKENS[name]]
            tokens.append(project(torch.cat([torch.where(bits, values[:, TOKENS[name]], 0.0), bits.float()], -1)))
            valid.append(bits.any(-1))
        x = self.layer(self.token_norm(torch.stack(tokens, 1) + self.token_type), torch.stack(valid, 1))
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
    """A Batch of patients -> per candidate (C,): the logits of p(A), p(B) and p_pair ("side_a", "side_b", "pair"),
    the logit of the score ("logit") and its log ("log_score")."""

    def __init__(self, d: int = 16, heads: int = 4, dropout: float = 0.2, encoder_dropout: float = 0.1):
        super().__init__()
        self.encoder = VariantEncoder(d, heads, encoder_dropout)
        self.pool = SetPool(d)
        self.gene_prior = nn.Sequential(nn.Linear(10, d), nn.GELU(), nn.Linear(d, d), nn.LayerNorm(d))
        self.gene_layer = EncoderLayer(d, heads, dropout)
        self.gene_norm = nn.LayerNorm(d)
        self.side_head = head(d, d, dropout)
        self.pair_head = head(3 * d + 6, d, dropout)

    def forward(self, b: Batch) -> dict[str, torch.Tensor]:
        z = self.encoder(b.zygosity, b.values, b.present)                                  # (N, d) variants
        g = self.pool(z[b.gene_vars.clamp_min(0)], b.gene_vars >= 0)                       # (G, d) genes
        g = g + self.gene_prior(with_bits(b.gene_values, b.gene_present))
        valid = b.patient_genes >= 0
        h = self.gene_norm(self.gene_layer(g[b.patient_genes.clamp_min(0)], valid))[valid]  # (G, d) in context
        sides = h[b.side_gene] + self.pool(z[b.side_vars.clamp_min(0)], b.side_vars >= 0)  # (S, d)
        side_logit = self.side_head(sides).squeeze(-1)
        ia, ib = b.cand_sides[:, 0], b.cand_sides[:, 1]
        A, B = sides[ia], sides[ib]
        pair = self.pair_head(torch.cat([A + B, (A - B).abs(), A * B, with_bits(b.pair_values, b.pair_present)],
                                        -1)).squeeze(-1)
        la, lb = side_logit[ia], side_logit[ib]
        return {"side_a": la, "side_b": lb, "pair": pair, "logit": soft_and(soft_and(la, lb), pair),
                "log_score": F.logsigmoid(la) + F.logsigmoid(lb) + F.logsigmoid(pair)}
