"""STRING physical network and BiolDist, the biological distance of the Human Gene Connectome (HGC; Itan et al.,
PNAS 2013;110(14):5558-63, Materials and Methods, Eq. 1-2) that VarCoPP 2.0 uses.

Edge score. From the STRING v12.5 physical subnetwork (protein.physical.links.full), the combined score is
recomputed with STRING's own formula on the channels given (bio_features: experiments and database, direct and
transferred); textmining is left out, because co-mentions in the literature include the OLIDA papers themselves. Each
channel score loses the prior p = 0.041, s' = (max(s, p) - p) / (1 - p); the channels combine as 1 - prod(1 - s'); the
prior is put back once, S = c (1 - p) + p, and truncated to three decimals as STRING does. Edges with S < 0.15 are
dropped (STRING's lowest published score, the range the HGC used).

Distance. Eq. 1: direct distance D_ij = 1 / S_ij. Eq. 2: Dijkstra on the weights D picks the path between two
genes; with C its number of edges, B_ij = D_ij if C = 1, else C * (D_i,1 + D_1,2 + ... + D_C-1,j), i.e. B = C * the
path length. Genes in different components have no distance (status unreachable).
"""

import gzip

import numpy as np
import pandas as pd

from common import Status

PRIOR = 0.041
MIN_SCORE = 0.15
CHANNELS = ("experiments", "experiments_transferred", "database", "database_transferred", "textmining",
            "textmining_transferred")


def combine(channels: np.ndarray, prior: float = PRIOR) -> np.ndarray:
    """STRING's combined score of channel scores (n, k) in per mille: (n,) in [0, 1], three decimals."""
    s = (np.maximum(np.asarray(channels, float) / 1000.0, prior) - prior) / (1.0 - prior)
    combined = (1.0 - np.prod(1.0 - s, axis=1)) * (1.0 - prior) + prior
    return np.floor(combined * 1000.0 + 1e-6) / 1000.0


def read_links(path) -> pd.DataFrame:
    """protein.physical.links.full: protein1 protein2 homology, the channels and combined_score (per mille)."""
    df = pd.read_csv(path, sep=" ")
    missing = sorted({"protein1", "protein2", "combined_score", *CHANNELS} - set(df.columns))
    if missing:
        raise ValueError(f"{path}: columns {missing} not found")
    return df


def string_ids(aliases_path, ensgs, symbols) -> tuple[list[str], list[str]]:
    """STRING protein of each gene, by Ensembl gene ID, else by HGNC symbol; each only when unique."""
    by_ensg, by_symbol = {}, {}
    with gzip.open(aliases_path, "rt") as fh:
        next(fh)
        for line in fh:
            protein, alias, source = line.rstrip("\n").split("\t")
            if source == "Ensembl_gene":
                by_ensg.setdefault(alias, set()).add(protein)
            elif source in ("Ensembl_HGNC_symbol", "BioMart_HUGO"):
                by_symbol.setdefault(alias, set()).add(protein)
    ids, routes = [], []
    for ensg, symbol in zip(ensgs, symbols):
        for route, table, key in (("ensembl_gene", by_ensg, ensg), ("symbol", by_symbol, symbol)):
            hits = table.get(key, set())
            if len(hits) == 1:
                ids.append(next(iter(hits)))
                routes.append(route)
                break
        else:
            ids.append("")
            routes.append("missing")
    return ids, routes


def hgc_distance(links: pd.DataFrame, channels, gene_ids, prior: float = PRIOR,
                 min_score: float = MIN_SCORE) -> dict[str, np.ndarray]:
    """BiolDist between every two genes (G, G), with the number of edges of the path and a status per pair."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra

    score = combine(links[list(channels)].to_numpy(), prior)
    keep = score >= min_score
    proteins = sorted(set(links["protein1"]) | set(links["protein2"]) | {p for p in gene_ids if p})
    node = {p: k for k, p in enumerate(proteins)}
    a = links["protein1"].map(node).to_numpy()[keep]
    b = links["protein2"].map(node).to_numpy()[keep]
    graph = csr_matrix((1.0 / score[keep], (a, b)), shape=(len(proteins), len(proteins)))   # Eq. 1: D = 1 / S

    g = len(gene_ids)
    dist = np.full((g, g), np.nan, np.float32)
    hops = np.full((g, g), -1, np.int16)
    status = np.full((g, g), Status.NOT_AVAILABLE, np.uint8)
    mapped = np.array([bool(p) for p in gene_ids])
    rows = np.flatnonzero(mapped)
    targets = np.array([node[gene_ids[r]] for r in rows])
    path_len, pred = dijkstra(graph, directed=False, indices=targets, return_predecessors=True)
    for k, r in enumerate(rows):
        length = path_len[k, targets]
        steps = _hops(pred[k], targets[k], targets)
        reach = np.isfinite(length)
        dist[r, rows[reach]] = steps[reach] * length[reach]                  # Eq. 2: B = C * sum of D
        hops[r, rows[reach]] = steps[reach]
        status[r, rows] = np.where(reach, Status.OK, Status.UNREACHABLE)
    np.fill_diagonal(dist, np.nan)
    np.fill_diagonal(hops, -1)
    np.fill_diagonal(status, Status.NOT_APPLICABLE)
    n_edges = int(keep.sum()) // 2 if _symmetric(links, keep) else int(keep.sum())
    return {"value": dist, "hops": hops, "status": status, "n_proteins": len(proteins), "n_edges": n_edges}


def _hops(pred_row: np.ndarray, source: int, targets: np.ndarray) -> np.ndarray:
    """Number of edges from source to every target along Dijkstra's predecessors (0 for the source or unreachable)."""
    cur = targets.copy()
    steps = np.zeros(len(targets), np.int16)
    active = (cur != source) & (pred_row[cur] >= 0)
    while active.any():
        cur[active] = pred_row[cur[active]]
        steps[active] += 1
        active &= cur != source
    return steps


def _symmetric(links: pd.DataFrame, keep: np.ndarray) -> bool:
    """True when every kept edge is listed in both directions (STRING lists each pair twice)."""
    kept = links.loc[keep, ["protein1", "protein2"]]
    forward = set(zip(kept["protein1"], kept["protein2"]))
    return all((q, p) in forward for p, q in forward)
