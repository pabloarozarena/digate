"""BOCK knowledge graph and KG_dist, VarCoPP 2.0's knowledge-graph distance between two genes.

KG_dist(A, B) = L / k: L is the length of the shortest path between the two genes (unweighted edges), k the number of
distinct node types on it. When several shortest paths exist, the smallest value is kept, i.e. the path with the most
node types: this rule reproduces VarCoPP's hg38 values (verified on BOCK v1.0, 2026-11-26).

Graph: BOCK v1.0 (Renaux et al., BMC Bioinformatics 2023; Zenodo 8124854), the public sibling of VarCoPP's in-house
graph, without the node types given (bio_features: OligogenicCombination, Disease, Phenotype). OligogenicCombination
nodes are OLIDA's own cases (every OLIDA pair would sit at Gene-OC-Gene, KG_dist = 1, by construction); Disease is
reached only through them or through phenotypes; Phenotype (HPO) carries the disease annotations. Without these three
types BOCK v1.0 reproduces VarCoPP's hg38 KG_dist.

Gene nodes also carry RVIS (ExAC, from dbNSFP): the RVIS feature of DiGate, and VarCoPP's order of the two genes
of a case (gene A = lower).
"""

import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np

from common import Status

_NS = "{http://graphml.graphdrawing.org/xmlns}"


@dataclass
class Graph:
    types: list             # node type names
    node_type: np.ndarray   # (N,) int8 index into types
    node_id: np.ndarray     # (N,) str: ENSG for genes
    node_name: np.ndarray   # (N,) str: symbol for genes
    rvis: np.ndarray        # (N,) float32 rvis_exac, NaN where absent
    src: np.ndarray         # (E,) int32
    dst: np.ndarray         # (E,) int32


def read_graphml(path) -> Graph:
    """Stream-parse BOCK's GraphML (630 MB in ~20 s): node type, id, name, RVIS, and the edges."""
    index, types = {}, {}
    node_type, node_id, node_name, rvis, src, dst = [], [], [], [], [], []
    for _, el in ET.iterparse(path, events=("end",)):
        if el.tag == _NS + "node":
            data = {c.get("key"): c.text or "" for c in el.findall(_NS + "data")}
            index[el.get("id")] = len(node_type)
            label = data.get("labels", el.get("labels", "")).strip(":")
            node_type.append(types.setdefault(label, len(types)))
            node_id.append(data.get("id", ""))
            node_name.append(data.get("name", ""))
            rvis.append(float(data["rvis_exac"]) if data.get("rvis_exac") else np.nan)
            el.clear()
        elif el.tag == _NS + "edge":
            src.append(index[el.get("source")])
            dst.append(index[el.get("target")])
            el.clear()
    names = sorted(types, key=types.get)
    return Graph(names, np.array(node_type, np.int8), np.array(node_id, object), np.array(node_name, object),
                 np.array(rvis, np.float32), np.array(src, np.int32), np.array(dst, np.int32))


def gene_nodes(graph: Graph, ensgs, symbol_lists) -> tuple[np.ndarray, list]:
    """Node of each gene: by Ensembl ID, else by a unique gene-node name among the gene's symbols (-1 if none)."""
    gene = graph.types.index("Gene")
    rows = np.flatnonzero(graph.node_type == gene)
    by_id, by_name = {}, {}
    for r in rows:
        by_id.setdefault(graph.node_id[r], []).append(r)
        by_name.setdefault(graph.node_name[r], []).append(r)
    nodes, routes = np.full(len(ensgs), -1, np.int64), []
    for i, (ensg, symbols) in enumerate(zip(ensgs, symbol_lists)):
        if len(by_id.get(ensg, [])) == 1:
            nodes[i], route = by_id[ensg][0], "ensembl_gene"
        else:
            route = "missing"
            for s in symbols:
                if len(by_name.get(s, [])) == 1:
                    nodes[i], route = by_name[s][0], f"name:{s}"
                    break
        routes.append(route)
    return nodes, routes


def adjacency(graph: Graph, drop_types):
    """Undirected 0/1 adjacency (CSR) without the nodes of the dropped types, self-loops or repeated edges."""
    from scipy.sparse import csr_matrix

    keep = ~np.isin(graph.node_type, [graph.types.index(t) for t in drop_types])
    m = keep[graph.src] & keep[graph.dst] & (graph.src != graph.dst)
    a, b = graph.src[m], graph.dst[m]
    n = len(graph.node_type)
    adj = csr_matrix((np.ones(2 * len(a), np.float32), (np.concatenate([a, b]), np.concatenate([b, a]))), shape=(n, n))
    adj.sum_duplicates()
    adj.data[:] = 1.0
    return adj


def bfs_depths(adj, sources: np.ndarray, batch: int = 64) -> np.ndarray:
    """Unweighted distance from every source to every node, (S, N) int16, -1 where unreachable."""
    n = adj.shape[0]
    depth = np.full((len(sources), n), -1, np.int16)
    for s0 in range(0, len(sources), batch):
        src = sources[s0:s0 + batch]
        cols = np.arange(len(src))
        frontier = np.zeros((n, len(src)), np.float32)
        frontier[src, cols] = 1.0
        seen = frontier > 0
        depth[s0 + cols, src] = 0
        d = 0
        while True:
            d += 1
            new = ((adj @ frontier) > 0) & ~seen
            if not new.any():
                break
            r, c = np.nonzero(new)
            depth[s0 + c, r] = d
            seen |= new
            frontier = new.astype(np.float32)
    return depth


def max_types(adj, node_type: np.ndarray, depth_a: np.ndarray, depth_b: np.ndarray, a: int, b: int) -> tuple[int, int]:
    """(L, k): shortest-path length between nodes a and b and the most distinct node types on one such path.

    The nodes of the shortest paths form layers (depth from a = i, depth from b = L - i). A dynamic programme carries,
    layer by layer, the set of node types met so far (a bit mask) together with the nodes reachable with that set."""
    length = int(depth_a[b])
    if length <= 0:
        return length, 0
    layers = [np.array([a])] + [np.flatnonzero((depth_a == i) & (depth_b == length - i)) for i in range(1, length)]
    layers.append(np.array([b]))
    masks = {1 << int(node_type[a]): np.array([True])}
    for i in range(length):
        rows, nxt = adj[layers[i]], layers[i + 1]
        kinds, new = node_type[nxt], {}
        for mask, here in masks.items():
            reach = (np.asarray(rows[np.flatnonzero(here)].sum(axis=0)).ravel() > 0)[nxt]
            for t in np.unique(kinds[reach]):
                bits, sel = mask | (1 << int(t)), reach & (kinds == t)
                new[bits] = new[bits] | sel if bits in new else sel
        masks = new
    return length, max(bin(m).count("1") for m in masks)


def kg_dist(graph: Graph, drop_types, nodes: np.ndarray, log=None) -> dict[str, np.ndarray]:
    """KG_dist between every two genes (G, G), with L, k and a status per pair."""
    adj = adjacency(graph, drop_types)
    g = len(nodes)
    value = np.full((g, g), np.nan, np.float32)
    hops = np.full((g, g), -1, np.int8)
    kinds = np.full((g, g), -1, np.int8)
    status = np.full((g, g), Status.NOT_AVAILABLE, np.uint8)
    mapped = np.flatnonzero(nodes >= 0)
    depth = bfs_depths(adj, nodes[mapped])
    node_type = graph.node_type.astype(np.int64)
    for x, i in enumerate(mapped):
        for y in range(x + 1, len(mapped)):
            j = mapped[y]
            length, k = max_types(adj, node_type, depth[x], depth[y], nodes[i], nodes[j])
            if length < 0:
                status[i, j] = status[j, i] = Status.UNREACHABLE
            elif length == 0:
                status[i, j] = status[j, i] = Status.FAILED      # two genes on one node
            else:
                value[i, j] = value[j, i] = length / k
                hops[i, j] = hops[j, i] = length
                kinds[i, j] = kinds[j, i] = k
                status[i, j] = status[j, i] = Status.OK
        if log and (x + 1) % 100 == 0:
            log(f"  KG_dist: {x + 1}/{len(mapped)} genes")
    np.fill_diagonal(status, Status.NOT_APPLICABLE)
    return {"value": value, "hops": hops, "types": kinds, "status": status,
            "n_nodes": int((np.asarray(adj.sum(axis=1)).ravel() > 0).sum()), "n_edges": int(adj.nnz // 2)}
