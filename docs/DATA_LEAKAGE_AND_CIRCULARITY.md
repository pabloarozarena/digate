# Data leakage and circularity

How the data of DiGate keep every evaluated patient, variant and gene pair out of training, and the OLIDA labels out
of the features. Each point names the code that enforces it. The tests run on synthetic data:

```bash
pip install -e ".[dev,preprocessing]"
pytest -q
```

Unless a path says otherwise, modules are in [`scripts/preprocessing/`](../scripts/preprocessing/) and tests in
[`tests/preprocessing/`](../tests/preprocessing/).

## 1. Cohort split and simulated patients

* **Linked combinations stay together.** OLIDA cases that share a gene pair or a variant, directly or through a chain
  of cases, form one group (`olida_split.pair_or_variant_groups`). `olida_split.holdout_and_folds` splits the groups
  with `StratifiedGroupKFold` (5 folds, shuffled, seed 42, stratified by source): the first fold is the Test part, the
  rest makes the folds F1–F5. The split was computed once and frozen in `olida_digenic_loci_split.json`: 712 groups,
  no variant and no gene pair in two parts (`olida_split.split_checks`).
* **Disjoint individuals.** The 2,504 unrelated 1000 Genomes individuals (`background.read_individuals`) are split
  into six disjoint parts, stratified by super-population × sex, seed 42 (`background.split_individuals`). Each
  positive receives 5 individuals of its own part (`patients.draw`).
* **Rare variants, one filter.** Inserted and background variants pass the same filter: MAF < 1% over the 2,504
  individuals and in each super-population (the rule of the 1000 Genomes cache, `common.KG_NAMESPACE`), and a most
  severe consequence on the canonical transcript in `common.ELIGIBLE`. `positives.inclusion_reasons` excludes a
  positive with a common variant, an ineligible consequence or more than two variants in a gene.
* **No OLIDA carriers.** Individuals who carry every variant of an OLIDA combination are excluded
  (`background.olida_status`). An individual receives a positive only if it carries none of its variants, has no
  rare variant at their positions and has the sex that hemizygous and chrX variants require (`patients.admissible`).
* **Exact labels.** Label 1 goes only to the inserted combination. Its proper subsets and supersets get −1 and are
  left out of the metrics; every other candidate gets 0 (`patients.label`).

`check_dataset.py` checks the built dataset and exits with status 1 if a group of positives or an individual is in two
parts, a patient uses an individual of another part, an excluded or an inadmissible one, a variant of a patient fails
the filter, or a patient does not have exactly one label-1 candidate, equal to its positive. Tests:
`test_olida_split.py`, `test_background.py`, `test_positives.py`, `test_patients.py`, `test_check_dataset.py`.

## 2. ClinVar pre-training

* **Exclusions upstream.** `clinvar_filter.py` keeps the P/LP (label 1) and B/LB (label 0) variants of the 786 genes
  with at least one review star; uncertain and conflicting variants are dropped (`clinvar_filter.label_of`,
  `collapse`). Before the consequences are annotated, `clinvar_filter.exclude` removes every resolved OLIDA variant
  (`olida_keys`) and every rare variant carried by a Test individual (`test_background_keys`). `clinvar_filter.py`
  and `clinvar_subsample.py` stop, before writing, if a variant of their output belongs to a Test patient.
* **Re-check after normalization.** Keys come from ClinVar's normalized VCF columns (`clinvar_filter.variant_key`).
  When the variants of the subsample were prepared for scoring (reference check, left normalization, VEP), the
  exclusions were checked again on the normalized keys: none of the 41,848 keys that are not variants of the
  simulated patients moved, and none fell on an OLIDA variant or on a variant of a Test individual or patient.
* **Scheme M.** P/LP and B/LB are matched 1:1 on each consequence and drawn by gene, seed 42
  (`clinvar_subsample.quotas`, `subsample`); `clinvar_subsample.check_matched` stops otherwise. The subsample has
  43,512 variants, 21,756 per class. In training, the AlphaMissense and ESM2 tokens of half of the missense variants
  are switched off (`TOKEN_DROPOUT` in `digate/train.py`). Before matching, the consequence alone told P/LP from B/LB
  with an AUC of 0.90, and the presence pattern of the tokens 0.85 despite the dropout; after matching, both are 0.50.
* **Evaluated fold left out.** In each cross-validation round, stage 1 drops every ClinVar variant found among the
  variants of the evaluated fold's patients (`run_round` in `digate/train.py`).

Tests: `test_clinvar_filter.py`, `test_clinvar_subsample.py`.

## 3. Circularity in the biological networks

The pair features would be circular if a network held the OLIDA combinations or the papers that reported them.
`bio_features.PARAMETERS` fixes what each network leaves out. `bio_features.py` reads no patient, candidate or label:
only the 786 genes, the releases of the resources (SHA-256 checked by `bio_features.check_inputs`) and the
References column of the OLIDA export.

* **BOCK (`kg_dist`).** BOCK v1.0 holds the OLIDA combinations themselves: the path Gene–OligogenicCombination–Gene
  would give every OLIDA pair a distance of 1, and Disease and Phenotype nodes link the genes of one disease.
  `bio_kg.adjacency` removes the OligogenicCombination, Disease and Phenotype nodes before `bio_kg.kg_dist`.
* **STRING (`bioldist`).** Only the experiments and database channels, direct and transferred, enter the combined
  score (`bio_ppi.combine`, prior 0.041) and the network (`bio_ppi.hgc_distance`, minimum score 0.15). Text mining,
  which counts co-mentions in papers, OLIDA's included, and homology, which links paralogs, are left out.
* **GO (`bpo_sim`).** `bio_go.filter_gaf` drops NOT qualifiers, the ND and IGI (genetic interaction) evidence codes,
  and every annotation that cites one of the 399 PMIDs of the OLIDA export (`bio_features.olida_pmids`). In the GO
  release of 2021-12-15 this removed 1,313 NOT, 3,760 ND or IGI and 64 OLIDA-cited annotations out of 611,171.
* **Gene features.** ISPP and HIPred come from published tables, RVIS from BOCK's gene nodes; none depends on a
  patient, a label or the split.

Tests: `test_bio.py`, `test_bio_features.py`, `test_consistency.py`.

## 4. Test set isolation and known limits

* **Features.** DiGate reads 6 variant scores (AlphaMissense; ESM2 masked LLR, site entropy and PLLR; SpliceAI;
  CADD), 5 gene features and 3 pair features (`digate/features.py`). None is an allele frequency, a phenotype or a
  label (`test_consistency.py`). The OLIDA evidence score (FINALmeta) serves only as the training weight
  1 + FINALmeta (`finetune` and `inner_loss` in `digate/train.py`). The transforms are fixed; the standardization is
  fitted in each round on its four training parts (`Standardizer.fit` in `run_round`), and early stopping uses the
  first of them.
* **Test read once.** Training (`digate/train.py`) and `scripts/build_cohort.py` read only F1–F5 by default, no round
  trains on Test (`olida_split.rounds`, `ROUNDS` in `digate/predict.py`), and `data/demo_cohort.h5` holds no Test
  data. The Test part was read once, after the models, thresholds, metrics and strata had been registered.
* **Known limits.**
  * Inserted and background variants differ in consequence: 80.0% against 95.2% missense, 18.3% against 2.4% loss of
    function or splicing, 10.1% against 2.8% indels. A model could favour truncating variants without learning
    pathogenicity: `check_dataset.py` reports these profiles, and results should also be read by consequence.
  * Genes, unlike gene pairs and variants, are shared between parts: 420 of the 777 genes of the split's cases are in
    two or more parts. The gene features depend on no patient or label.
  * The literature filters are partial. The PMID filter removes only the GO annotations that cite an OLIDA paper;
    STRING's curated databases and the other GO annotations may still reflect the same literature.
  * Some upstream steps are not in this repository: the resolution of OLIDA on GRCh38, the rare-variant cache of
    1000 Genomes, the preparation of the variants for scoring and the scores themselves. Their outputs are the
    inputs of these scripts.
