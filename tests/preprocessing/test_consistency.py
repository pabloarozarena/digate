"""The preprocessing and DiGate agree: DiGate reads the gene and pair columns that bio_features.py writes, in the same
order; no feature carries an allele frequency, a phenotype or a label; the biological networks leave out what could
carry OLIDA itself."""

import bio_features
from digate import features

FORBIDDEN = {"af", "maf", "freq", "frequency", "gnomad", "popmax", "hpo", "phenotype", "disease", "label", "olida",
             "evidence", "finalmeta"}


def test_digate_reads_the_gene_and_pair_columns_of_bio_features_in_their_order():
    assert tuple(features.GENE_COLUMNS) == bio_features.GENE_COLUMNS
    assert tuple(features.PAIR_COLUMNS) == bio_features.PAIR_COLUMNS


def test_no_feature_is_an_allele_frequency_a_phenotype_or_a_label():
    names = [*features.VARIANT_COLUMNS, *features.GENE_COLUMNS, *features.PAIR_COLUMNS]
    tokens = {t for n in names for t in n.lower().split("_")}
    assert len(names) == 14 and not tokens & FORBIDDEN


def test_the_networks_leave_out_text_mining_homology_olida_cases_diseases_and_phenotypes():
    string = bio_features.PARAMETERS["string"]
    assert string["channels"] == ["experiments", "experiments_transferred", "database", "database_transferred"]
    assert not {"textmining", "textmining_transferred", "homology"} & set(string["channels"])
    go = bio_features.PARAMETERS["go"]
    assert go["exclude_evidence"] == ["ND", "IGI"] and "OLIDA" in go["blacklist"]
    assert bio_features.PARAMETERS["kg"]["drop_types"] == ["OligogenicCombination", "Disease", "Phenotype"]
