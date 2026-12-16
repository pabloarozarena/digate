import gzip
from collections import Counter

from clinvar_filter import COLUMNS, collapse, exclude, genes_of, hgnc_ids, label_of, read_summary, variant_key


def row(**kw):
    base = {"AlleleID": "1", "GeneSymbol": "AAA", "HGNC_ID": "HGNC:1", "ClinicalSignificance": "Pathogenic",
            "ReviewStatus": "criteria provided, single submitter", "Assembly": "GRCh38", "Chromosome": "1",
            "VariationID": "10", "PositionVCF": "100", "ReferenceAlleleVCF": "A", "AlternateAlleleVCF": "G"}
    return {**base, **kw}


def test_label_of_is_exact():
    assert [label_of(s) for s in ("Pathogenic", "Likely pathogenic", "Pathogenic/Likely pathogenic")] == [1, 1, 1]
    assert [label_of(s) for s in ("Benign", "Likely benign", "Benign/Likely benign")] == [0, 0, 0]
    for other in ("Uncertain significance", "Pathogenic; risk factor", "Conflicting classifications of pathogenicity",
                  "Pathogenic, low penetrance", "not provided"):
        assert label_of(other) is None


def test_variant_key():
    assert variant_key(row()) == ("1:100:A:G", None)
    assert variant_key(row(PositionVCF="100", ReferenceAlleleVCF="AT", AlternateAlleleVCF="A")) == ("1:100:AT:A", None)
    assert variant_key(row(Chromosome="MT"))[1] == "chromosome"
    assert variant_key(row(ReferenceAlleleVCF="na", AlternateAlleleVCF="na"))[1] == "no_vcf_alleles"
    assert variant_key(row(PositionVCF="-1"))[1] == "no_vcf_alleles"
    assert variant_key(row(AlternateAlleleVCF="A"))[1] == "no_vcf_alleles"           # ref == alt
    assert variant_key(row(ReferenceAlleleVCF="A" * 51))[1] == "longer_than_50"
    assert variant_key(row(ReferenceAlleleVCF="A" * 50, AlternateAlleleVCF="A"))[0] is not None


def test_genes_of_prefers_the_hgnc_id():
    by_hgnc, symbols = {"HGNC:1": "AAA"}, {"AAA", "BBB"}
    assert genes_of(row(HGNC_ID="HGNC:1", GeneSymbol="OLDNAME"), by_hgnc, symbols) == ["AAA"]
    assert genes_of(row(HGNC_ID="-", GeneSymbol="BBB;CCC"), by_hgnc, symbols) == ["BBB"]
    assert genes_of(row(HGNC_ID="HGNC:9", GeneSymbol="CCC"), by_hgnc, symbols) == []


def test_hgnc_ids_through_ensembl(tmp_path):
    table = tmp_path / "hgnc.txt"
    table.write_text("hgnc_id\tsymbol\tensembl_gene_id\nHGNC:1\tAAA\tENSG1\nHGNC:2\tBBB\t\n")
    by_hgnc, missing = hgnc_ids({"AAA": {"id": "ENSG1"}, "BBB": {"id": "ENSG2"}}, table)
    assert by_hgnc == {"HGNC:1": "AAA"} and missing == ["BBB"]


def test_read_summary_counts_every_step(tmp_path):
    rows = [row(),                                                                    # kept
            row(Assembly="GRCh37"),                                                   # 1
            row(HGNC_ID="HGNC:9", GeneSymbol="ZZZ"),                                  # 2
            row(ClinicalSignificance="Uncertain significance"),                       # 3
            row(ReviewStatus="no assertion criteria provided"),                       # 4
            row(Chromosome="MT"),                                                     # 5
            row(VariationID="11", ClinicalSignificance="Likely benign", PositionVCF="200")]   # kept, label 0
    header = ["#AlleleID", "Type", *COLUMNS[1:]]                                     # an extra column, '#' prefix
    path = tmp_path / "variant_summary.txt.gz"
    with gzip.open(path, "wt") as fh:
        fh.write("\t".join(header) + "\n")
        for r in rows:
            fh.write("\t".join(["snv" if c == "Type" else r[c.lstrip("#")] for c in header]) + "\n")
    candidates, counts, other = read_summary(path, {"HGNC:1": "AAA"}, {"AAA"})
    assert sorted(candidates) == [("1:100:A:G", "AAA"), ("1:200:A:G", "AAA")]
    assert counts == Counter({"0_rows": 7, "1_not_grch38": 1, "2_not_in_universe": 1, "3_significance": 1,
                              "4_no_star": 1, "5_chromosome": 1})
    assert other == Counter({"Uncertain significance": 1})
    assert candidates[("1:200:A:G", "AAA")][0]["label"] == 0


def test_collapse_and_exclude():
    p1 = {**row(VariationID="7"), "label": 1, "stars": 1}
    p2 = {**row(VariationID="5", ReviewStatus="reviewed by expert panel"), "label": 1, "stars": 3}
    b = {**row(VariationID="3"), "label": 0, "stars": 2}
    counts = Counter()
    out = collapse({("1:100:A:G", "AAA"): [p1, p2], ("1:300:A:G", "AAA"): [p1, b]}, counts)
    assert counts["6_conflicting_rows"] == 1 and len(out) == 1
    assert out[0]["variation_id"] == "5" and out[0]["stars"] == 3 and out[0]["n_rows"] == 2 and out[0]["label"] == 1
    variants = [{"key": k} for k in ("1:1:A:G", "1:2:A:G", "1:3:A:G")]
    kept = exclude(variants, {"1:1:A:G"}, {"1:2:A:G"}, counts)
    assert kept == [{"key": "1:3:A:G"}] and counts["7_olida"] == 1 and counts["7_test_background"] == 1
