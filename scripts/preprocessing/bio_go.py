"""GO semantic similarity of two genes (BPO_sim for biological process), as VarCoPP 2.0 adapted hpo_similarity
(J. McRae): simGIC for each pair of terms, best-match average over the terms of the two genes. DiGate uses the
biological process only.

Ontology: go-basic.obo of the chosen release; the ancestors of a term (the term included) follow the relations
given. Annotations: goa_human.gaf of the same release, minus NOT qualifiers, the excluded evidence codes (ND carries
no information; IGI is a genetic interaction, a fact about a pair of genes that may be the very pair of an OLIDA case)
and every annotation citing a blacklisted PMID (the OLIDA papers). The corpus unit is the gene product symbol of the
GAF; a gene takes the direct terms of its UniProt accessions (HGNC), else those of its symbols.

    IC(t) = -ln(n_t / n)      n_t genes annotated to t or a descendant, n genes annotated in the aspect
    simGIC(t, u) = sum IC(anc(t) & anc(u)) / sum IC(anc(t) | anc(u))
    BMA(A, B) = (sum over t in A of max over u in B of simGIC + sum over u in B of max over t in A) / (|A| + |B|)

These choices (is_a only, all evidence codes, IC over the genes of the aspect, best matches pooled over both
directions) reproduce VarCoPP's hg19 BP_similarity best on its 302 OLIDA positives with GO 2021-12-15, the release
that also fits best among those of 2021-11 to 2022-03 (Spearman 0.98; part_of, dropping IEA, other IC corpora or
the mean of the two directions fit worse).
"""

import gzip
from dataclasses import dataclass

import numpy as np
import pandas as pd

from common import Status

ASPECTS = {"P": "biological_process", "F": "molecular_function", "C": "cellular_component"}
GAF_COLUMNS = ["db", "object_id", "symbol", "qualifier", "go_id", "reference", "evidence", "with_from", "aspect"]


@dataclass
class Ontology:
    namespace: dict         # term -> namespace
    parents: dict           # term -> list of (relation, parent)
    primary: dict           # alt_id or id -> id (obsolete terms are left out)
    date: str               # data-version / date line of the file


def read_obo(path) -> Ontology:
    namespace, parents, primary, date = {}, {}, {}, ""
    term, alts, obsolete, in_term = None, [], False, False

    def close():
        if term and not obsolete:
            primary[term] = term
            for alt in alts:
                primary[alt] = term
        elif term:
            namespace.pop(term, None)
            parents.pop(term, None)

    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith("["):
                close()
                term, alts, obsolete = None, [], False
                in_term = line == "[Term]"
                continue
            if not date and line.startswith("data-version:"):
                date = line.split(":", 1)[1].strip()
            if line.startswith("id: GO:") and in_term:
                term = line[4:]
                parents[term] = []
            elif term is None:
                continue
            elif line.startswith("namespace:"):
                namespace[term] = line.split(":", 1)[1].strip()
            elif line.startswith("alt_id:"):
                alts.append(line.split(":", 1)[1].strip())
            elif line.startswith("is_obsolete: true"):
                obsolete = True
            elif line.startswith("is_a:"):
                parents[term].append(("is_a", line.split()[1]))
            elif line.startswith("relationship:"):
                _, relation, parent = line.split()[:3]
                parents[term].append((relation, parent))
    close()
    return Ontology(namespace, parents, primary, date)


def ancestors(ont: Ontology, terms, relations) -> dict:
    """term -> frozenset of its ancestors (the term included) through the given relations, within its namespace."""
    relations, memo = set(relations), {}

    def up(t):
        if t not in memo:
            memo[t] = frozenset({t}).union(*(up(p) for r, p in ont.parents.get(t, ()) if r in relations
                                            and ont.namespace.get(p) == ont.namespace.get(t)))
        return memo[t]

    return {t: up(t) for t in terms}


def read_gaf(path) -> pd.DataFrame:
    """The first 9 columns of a GAF 2.x file (gzip)."""
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("!"):
                continue
            rows.append(line.rstrip("\n").split("\t")[:9])
    return pd.DataFrame(rows, columns=GAF_COLUMNS)


def filter_gaf(gaf: pd.DataFrame, ont: Ontology, exclude_evidence, blacklist) -> tuple[pd.DataFrame, dict]:
    """Annotations kept, with go_id mapped to primary IDs, and how many were removed by each rule (in order)."""
    removed = {}
    keep = np.ones(len(gaf), bool)

    def drop(name, mask):
        removed[name] = int((keep & mask).sum())
        keep[mask] = False

    pmids = gaf["reference"].str.findall(r"PMID:(\d+)")
    drop("not_qualifier", gaf["qualifier"].str.contains("NOT", regex=False).to_numpy())
    drop("evidence", gaf["evidence"].isin(set(exclude_evidence)).to_numpy())
    drop("blacklisted_pmid", pmids.map(lambda ids: any(p in blacklist for p in ids)).to_numpy())
    mapped = gaf["go_id"].map(ont.primary)
    drop("obsolete_term", mapped.isna().to_numpy())
    out = gaf[keep].assign(go_id=mapped[keep])
    return out, removed


class GoSimilarity:
    """IC and simGIC in one aspect of a filtered GAF."""

    def __init__(self, ont: Ontology, gaf: pd.DataFrame, aspect: str, relations):
        rows = gaf[gaf["aspect"] == aspect]
        rows = rows[rows["go_id"].map(ont.namespace) == ASPECTS[aspect]]
        self.by_object = rows.groupby("object_id")["go_id"].agg(lambda s: sorted(set(s))).to_dict()
        self.by_symbol = rows.groupby("symbol")["go_id"].agg(lambda s: sorted(set(s))).to_dict()
        anc = ancestors(ont, sorted(set(rows["go_id"])), relations)
        counts = {}
        for terms in self.by_symbol.values():
            for t in frozenset().union(*(anc[t] for t in terms)):
                counts[t] = counts.get(t, 0) + 1
        self.n_genes = len(self.by_symbol)
        self.ic = {t: -np.log(c / self.n_genes) for t, c in counts.items()}
        self.anc = anc

    def gene_terms(self, accessions, symbols) -> tuple[list, str]:
        """Direct terms of a gene and how they were found: by its UniProt accessions, else by its symbols."""
        terms = set().union(*(self.by_object.get(a, ()) for a in accessions))
        if terms:
            return sorted(terms), "uniprot"
        for s in symbols:
            if s in self.by_symbol:
                return list(self.by_symbol[s]), f"symbol:{s}"
        return [], "none"

    def term_matrix(self, terms) -> np.ndarray:
        """simGIC between every two of the given terms, (T, T) float32."""
        from scipy.sparse import csr_matrix

        universe = sorted(set().union(*(self.anc[t] for t in terms)))
        col = {t: k for k, t in enumerate(universe)}
        ic = np.array([self.ic[t] for t in universe])
        r, c = zip(*[(i, col[a]) for i, t in enumerate(terms) for a in self.anc[t]])
        member = csr_matrix((np.ones(len(r)), (r, c)), shape=(len(terms), len(universe)))
        common = (member.multiply(ic[None, :]) @ member.T).toarray()
        total = np.asarray(member @ ic).ravel()
        union = total[:, None] + total[None, :] - common
        with np.errstate(invalid="ignore", divide="ignore"):
            sim = np.where(union > 0, common / union, 0.0)
        return sim.astype(np.float32)

    def pair_values(self, gene_terms: list) -> tuple[np.ndarray, np.ndarray]:
        """BMA between every two genes (G, G) and its status (not available when a gene has no term)."""
        terms = sorted(set().union(*map(set, gene_terms)))
        sim = self.term_matrix(terms) if terms else np.zeros((0, 0), np.float32)
        pos = {t: k for k, t in enumerate(terms)}
        rows = [np.array([pos[t] for t in ts], int) for ts in gene_terms]
        g = len(gene_terms)
        value = np.full((g, g), np.nan, np.float32)
        status = np.full((g, g), Status.NOT_AVAILABLE, np.uint8)
        have = [i for i in range(g) if len(rows[i])]
        for x, i in enumerate(have):
            block = sim[rows[i]]
            for j in have[x + 1:]:
                sub = block[:, rows[j]]
                value[i, j] = value[j, i] = (sub.max(axis=1).sum() + sub.max(axis=0).sum()) / sum(sub.shape)
                status[i, j] = status[j, i] = Status.OK
        np.fill_diagonal(status, Status.NOT_APPLICABLE)
        np.fill_diagonal(value, np.nan)
        return value, status
