# DiGate
<p align="center">
  <img src="digate_architecture.svg" width="900" alt="DiGate Architecture">
</p>

DiGate ranks the candidate digenic combinations among a patient's rare variants. A candidate takes one or two
variants of a gene A and one or two variants of a gene B. DiGate scores it as

    score(A, B) = p(A) · p(B) · p_pair(A, B)

where p(A) and p(B) say whether each side looks damaging and p_pair(A, B) whether the two genes act together. The
product works as a soft AND: one weak factor is enough to keep the score low. Each of the three factors is returned
with the score, so every ranking can be explained.

DiGate was trained on simulated patients. Each one is a 1000 Genomes individual whose own rare variants receive the
variants of one digenic combination from OLIDA, the oligogenic disease database. The study has 4,290 patients:
3,355 in the cross-validation parts F1–F5 and 935 in a held-out Test set.

## Contents

```
digate/
├── digate/
│   ├── features.py   fixed transforms of the 14 features, standardization, patients and candidates, cohort files
│   ├── metrics.py    levels, FPR@95, top-k, ranks, areas, and their paired bootstrap over groups of combinations
│   ├── model.py      variant encoder, gated pooling, gene self-attention, the two heads and the soft AND
│   ├── predict.py    ensemble of the 15 checkpoints, listwise normalization, p(A) / p(B) / p_pair
│   └── train.py      training: one round or the 5-fold cross-validation, with or without pre-training
├── checkpoints/      R1..R5 × seed0..2: model.pt, plus standardizer.json per round
├── data/
│   ├── bio_features_786.h5   gene features (5) and gene-pair features (3) of the 786 genes
│   └── demo_cohort.h5        25 patients of F1–F5 and 500 ClinVar variants (no Test data)
├── docs/DATA_LEAKAGE_AND_CIRCULARITY.md   the safeguards against leakage and circularity, their code and tests
├── scripts/
│   ├── ablations.py          trains and evaluates the 15 ablations, and writes their tables
│   ├── build_cohort.py       rebuilds the cohort from OLIDA and 1000 Genomes tables
│   └── preprocessing/        split, simulated patients, ClinVar pre-training set, gene and pair features
├── notebooks/DiGate_Quickstart.ipynb
└── tests/
    ├── test_digate.py
    ├── test_ablations.py     the options of the ablations, the metrics and the runner
    └── preprocessing/        tests of scripts/preprocessing/ on synthetic data
```

## Installation

```bash
git clone https://github.com/pabloarozarena/digate.git
cd digate
pip install -e ".[dev]"      # Python >= 3.10; numpy, torch, h5py, pandas
pytest -q                    # a few seconds on a CPU
```

Install in editable mode (`-e`): the package finds `data/` and `checkpoints/` next to it.

## Quickstart

```python
from digate import BioFeatures, Ensemble, load_cohort, make_patient

bio = BioFeatures.load()                                 # data/bio_features_786.h5
patients = load_cohort("data/demo_cohort.h5", bio)
ensemble = Ensemble.load()                               # the 15 checkpoints
ensemble.rank(patients[0]).head()                        # best candidates first, with p_a, p_b, p_pair

# a new patient: one row per rare variant
patient = make_patient("P1", genes, keys, zygosity, scores, bio)
ensemble.rank(patient)
```

The inputs of a new patient are:

* `genes`: gene symbols, each one of the 786 genes; any other gene raises an error. The variants must fall in at
  least two genes, or there is no candidate to rank.
* `keys`: `chrom:pos:ref:alt` on GRCh38.
* `zygosity`: `Heterozygous`, `Homozygous` or `Hemizygous`.
* `scores`: an array of shape (variants, 6) with the raw scores below, NaN where a tool gives none.

[`notebooks/DiGate_Quickstart.ipynb`](notebooks/DiGate_Quickstart.ipynb) walks through the demo cohort, the
out-of-fold ranks and a new patient. It is stored without outputs; to run it and store them, use
`jupyter nbconvert --to notebook --execute --inplace notebooks/DiGate_Quickstart.ipynb`.

## Inputs

Each feature is a fixed transform y = f(s · x) of a raw score. Nothing is fitted to the data.

| block | column | source | f | s |
|---|---|---|---|---|
| variant | `am_pathogenicity` | AlphaMissense | logit | 1 |
| | `esm_llr_masked` | ESM2 650M, masked-marginal log-likelihood ratio | slog | −1 |
| | `esm_site_entropy` | ESM2 650M, entropy at the site | identity | −1 |
| | `esm_pllr` | ESM2 650M, pseudo-log-likelihood ratio | slog | −1000 |
| | `spliceai_ds_max` | SpliceAI, maximum delta score | logit | 1 |
| | `cadd_raw` | CADD GRCh38-v1.6, raw score | identity | 1 |
| gene | `ispp_ad`, `ispp_ar`, `ispp_xl` | ISPP, dominant / recessive / X-linked disease gene | logit | 1 |
| | `hipred` | HIPred, haploinsufficiency | logit | 1 |
| | `rvis` | RVIS | slog | −1 |
| pair | `bioldist` | distance in the STRING v12.5 physical network | log | 1 |
| | `bpo_sim` | similarity of the GO biological-process annotations | logit | 1 |
| | `kg_dist` | distance in the BOCK knowledge graph | log | 1 |

The transforms are slog(x) = sign(x) ln(1 + |x|) and logit(p) = ln(p / (1 − p)), with p clipped to
[10⁻⁴, 1 − 10⁻⁴].

**Absent values.** A missing raw value (NaN) is absent. For example, AlphaMissense and ESM2 give no score for a
splice variant. The network reads every value together with its presence bit and never sees an absent value as a
number.

**Standardization.** Each cross-validation round fits its own standardization on its training patients and ships it
with its checkpoints.

**Candidates.** For every pair of genes A < B that carry variants in the patient, a candidate pairs each subset of
one or two variants of A with each subset of one or two variants of B.

## Model

The network has 7,443 parameters, with d = 16 ([`digate/model.py`](digate/model.py)). It works in three blocks:

1. **Variant encoder.** Each variant is a small set of tokens: its zygosity, then one token per tool (AlphaMissense,
   ESM2, SpliceAI, CADD). One transformer layer reads them. A tool without values is masked out of the attention.
2. **Genes.** Gated attention pooling builds a gene vector from all its variants and a side vector from
   the one or two variants a candidate takes. The gene features are added to the gene vectors, then one layer of
   self-attention runs over the patient's genes.
3. **Heads.** A shared head gives p(A) and p(B). A pair head gives p_pair from [A + B, |A − B|, A ⊙ B] and the pair
   features.

The network returns log score = log p(A) + log p(B) + log p_pair and the logit of the score. Both are exactly
symmetric in A and B.

## Checkpoints

The study ran a 5-fold cross-validation over the parts F1–F5. Round Rk held out Fk and trained on the other four
parts:

* the first of them, in the order F1..F5, is the inner fold used for early stopping;
* the other three train the network.

Each round was trained with seeds 0, 1 and 2, which gives 15 models. Each model reads a patient through the
standardization of its round.

`Ensemble.predict` returns, for each candidate:

* `log_score`: the mean of the 15 log scores;
* `listwise`: `log_score` minus the logsumexp over the patient's candidates, so that exp(listwise) is a probability
  over them. This is the score the study evaluates. Within a patient it ranks the candidates as `log_score` does;
  across patients it puts them on a common scale;
* `log_p_a`, `log_p_b`, `log_p_pair`: the three factors, averaged over the models. Their sum equals `log_score` up
  to rounding.

Every patient of F1–F5, including the demo patients, was in the training set of 12 of the 15 models. For an honest
estimate on these patients, use only the round that held them out, e.g. `Ensemble.load(rounds=["R1"])` for F1.

The weights are those of the study's runs. Two module names changed for this package: `patient.0.*` became
`gene_layer.*` and `patient_norm.*` became `gene_norm.*`. The tensors are unchanged.

## Evaluation

**How a ranking is scored.** Metrics are computed over the candidates of the held-out patients, at two levels: every
candidate of the patient, over the 786 genes; and only the candidates on the gene pair of the causal combination, for
the patients that have a competitor there. Candidates labelled −1 (a subset or a superset of the causal combination)
are left out of every metric. The operating threshold of a model is the score of the k-th highest causal combination,
k = ⌈0.95 n⌉, which fixes sensitivity at 95%; a candidate at or above it counts as called. At that threshold come the
false-positive rate per candidate (FPR@95 below, lower is better) and the false positives per patient. Independent of
it come top-1, top-10 and the median rank of the causal combination, ROC-AUC and PR-AUC; ties take their expected
value over a random order. Every metric is computed inside one round and then averaged over the five, never over
candidates of different rounds. The intervals quoted below are percentile intervals of a paired bootstrap that
resamples the groups of combinations — those sharing a gene pair or a variant — with all their patients, 2,000 draws,
the same draws for every model.

Thresholds belong on `listwise`, not on `log_score`. The two rank the candidates of one patient alike, but
`log_score` is not comparable across patients: the cross-validation below gives FPR@95 0.372 with it, against 0.287.

**Cross-validation**, 3,355 patients, mean of the five rounds, every candidate. The two forests are balanced random
forests of 400 trees that score one candidate at a time, with no patient context: the first on the same features as
DiGate, which isolates what the set architecture adds; the second on the 14 features of VarCoPP 2.0 (Versbraegen et
al. 2023), retrained here on the same patients.

| model | FPR@95 | FP per patient | top-1 | top-10 | median rank | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| DiGate | 0.287 | 158 | 0.324 | 0.571 | 7.8 | 0.942 | 0.294 |
| forest, same features | 0.414 | 227 | 0.252 | 0.510 | 11.2 | 0.914 | 0.163 |
| forest, VarCoPP 2.0 features | 0.500 | 276 | 0.225 | 0.482 | 12.4 | 0.888 | 0.120 |

**Held-out Test**, 935 patients and 187 combinations, read once, after the models, their thresholds, the metrics and
the strata had been registered. Every other look at it is exploratory.

| model | FPR@95 | FP per patient | top-1 | top-10 | median rank | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| DiGate | 0.334 | 181 | 0.153 | 0.412 | 16 | 0.924 | 0.119 |
| forest, same features | 0.412 | 223 | 0.133 | 0.407 | 16 | 0.903 | 0.071 |
| forest, VarCoPP 2.0 features | 0.418 | 226 | 0.138 | 0.405 | 18 | 0.892 | 0.045 |

**What the Test supports, and what it does not.** Two hypotheses were registered before it was read: that DiGate has
a lower false-positive rate than the forest on the same features, and that it ranks the causal combination first more
often. Neither is confirmed. The difference in FPR@95 is −0.077 [−0.133; +0.168] and the difference in top-1 is
+0.020 [−0.026; +0.076]; both intervals contain 0. Top-1 itself falls from 0.324 in cross-validation to 0.153. One
group of related combinations holds 710 of the 935 patients and is missing from 36% of the bootstrap draws, which is
why the intervals on the Test are wide and asymmetric.

Three things do hold. Against the VarCoPP-feature forest, ROC-AUC is +0.032 [+0.012; +0.072] and PR-AUC +0.075
[+0.029; +0.149]; against the forest on the same features, PR-AUC is +0.048 [+0.003; +0.102]. At the thresholds
frozen on the cross-validation, DiGate calls fewer false positives at the same sensitivity: 0.321 of the non-causal
candidates against 0.410 for the forest on the same features (−0.089 [−0.098; −0.041], with a difference in
sensitivity of 0.000) and against 0.514 for the VarCoPP-feature forest (−0.193 [−0.202; −0.147]). The third is the
comparison with the published tools, below.

On the causal gene pair alone, DiGate has no advantage: at 95% sensitivity it calls 86% of the competing candidates
there against 80% for the forest on the same features (+0.061 [0.000; +0.257]), with 0.92 against 0.83 in
cross-validation. Picking the genes is what the patient context helps with; choosing among the variants of a pair it
already knows is not.

**Combinations the published tools never saw.** 93 of the 187 combinations are absent from the 2022 OLIDA release on
which those tools were built; on their 465 patients, every candidate:

| model | FPR@95 | top-1 | median rank | ROC-AUC |
|---|---|---|---|---|
| DiGate | 0.368 | 0.135 | 16 | 0.919 |
| VarCoPP 2.0, as published | 0.694 | 0.055 | 94.5 | 0.703 |
| DIEP (Yuan et al. 2022) | 0.851 | 0.097 | 25 | 0.785 |
| ARBOCK without phenotypes (Renaux et al. 2023) | 1.000 | 0.014 | 109.5 | 0.606 |

Against VarCoPP 2.0 as published, top-1 is +0.081 [+0.029; +0.164] and ROC-AUC +0.215 [+0.084; +0.239]; at the frozen
thresholds DiGate calls 0.367 of the non-causal candidates against 0.656, at the same sensitivity (−0.289 [−0.301;
−0.210]). DIEP and ARBOCK score a pair of genes and not its variants, so they give every candidate of a pair the same
score; DIEP also reads gene annotations that can carry the disease of the combination, which works in its favour.

The numbers above come from the study's own evaluation, which also covers the baselines and the published tools and
is not part of this package: here the cohort and the checkpoints reproduce the scores they were computed from, and
section 3 of the notebook shows the out-of-fold ranking on the demo patients.
[`digate/metrics.py`](digate/metrics.py) holds the metrics and the bootstrap described here, which
[`scripts/ablations.py`](scripts/ablations.py) applies to the ablations below.

## Training

```bash
python -m digate.train --cohort data/demo_cohort.h5 --round R1 --seeds 0    # one round
python -m digate.train --cohort cohort.h5 --seeds 0 1 2 --device cuda       # all five rounds: the 15 runs of the study
```

Training has two stages ([`digate/train.py`](digate/train.py)):

1. **Pre-training.** The variant encoder learns P/LP against B/LB on the ClinVar variants of the cohort file. In
   each batch, the AlphaMissense and ESM2 tokens of half of the missense variants are switched off. Skip this stage
   with `--no-pretrain`.
2. **Fine-tuning.** The whole network trains on the patients. The loss is a listwise softmax cross-entropy of the
   causal combination among the patient's candidates, plus the BCE of every candidate. Candidates that are a subset
   or a superset of the causal combination (label −1) are left out. Each patient is weighted by 1 + its OLIDA
   evidence score (FINALmeta).

The defaults are those of the study: AdamW (lr 10⁻³, weight decay 0.01), early stopping with patience 5, and the
encoder frozen for 2 epochs, then trained at 0.1 × the learning rate. Runs are written in the layout of
`checkpoints/`, so `Ensemble.load("runs")` reads them. A run on the full cohort takes about a minute on one GPU.

## Ablations

[`scripts/ablations.py`](scripts/ablations.py) retrains DiGate fifteen times, each time changing one thing and
nothing else, and compares every variant with DiGate on the cross-validation:

```bash
python scripts/ablations.py train --cohort cohort.h5 --device cuda    # 15 × 5 rounds × 3 seeds = 225 runs
python scripts/ablations.py evaluate --cohort cohort.h5               # ablations/report.json and tables.md
```

| ablation | what changes |
|---|---|
| `no_bioldist`, `no_bpo_sim`, `no_kg_dist` | one feature of the gene pair is read as absent |
| `no_pair_features` | all three are |
| `var_masked_mean` | the variant vector is the mean of its valid tokens instead of the zygosity token |
| `no_pair_head` | the score is p(A) p(B); the pair features are then not read at all |
| `no_side_head` | the score is p_pair(A, B) |
| `loss_only_listwise`, `loss_only_bce` | one term of the loss alone |
| `loss_bce_0.25`, `loss_bce_0.5`, `loss_bce_2.0` | the weight of the BCE term |
| `no_clinical_weight` | every patient weighs 1, instead of 1 + FINALmeta |
| `hard_filter_finalmeta1` | stage 2 trains on the FINALmeta ≥ 1 patients only, weighing 1; the held-out part is whole |
| `no_pretrain` | stage 1 is skipped |

A pair feature is switched off inside the network, value 0 and presence bit 0, in training and in inference alike, so
the network reads it as missing rather than as a number. The options that do this live in `DiGate` and in
`digate.train.Options`; their defaults are the configuration of the checkpoints, to the bit.

`train` writes a run per ablation, round and seed under `ablations/`, in the layout of `checkpoints/`, and skips a run
whose `config.json` is already there, so it can be stopped and started again. `evaluate` scores the held-out part of
every round with the three seeds of that round, exactly as DiGate is scored, and writes the values of every variant,
its paired differences from DiGate with 95% intervals, the same differences in the strata that the cohort file allows
(combinations unseen by the published tools, and the evidence strata), and the differences on the causal gene pair.
A row for DiGate without the listwise normalization comes free, from the same scores. Two readings of a difference are
needed: its interval, and the floor of GPU non-determinism, about 0.002 in FPR@95 — what training the same
configuration again moves it by.

Running the ablations needs the study's cohort, which is not distributed; on `data/demo_cohort.h5` the commands run
end to end, on 25 patients, which says nothing about the model.

## Building the cohort

[`scripts/build_cohort.py`](scripts/build_cohort.py) makes the simulated patients from the study's tables of OLIDA
combinations, 1000 Genomes individuals, genotypes, background variants and scores. Its docstring documents the
tables and the steps that produce them. The script itself does the following:

* **Individuals.** Each OLIDA combination gets 5 individuals of its own part, drawn with a fixed seed among the
  admissible ones. An admissible individual carries none of the combination's variants, has no rare variant at
  their positions, and has the right sex for hemizygous and chrX variants.
* **Candidates and labels.** It enumerates every candidate and labels it: 1 for the inserted combination, −1 for a
  subset or a superset of it, 0 for any other.
* **Output.** It writes the cohort file read by `load_cohort`. When the table of combinations has them, it carries
  over the group of linked combinations, whether the published tools had seen the combination and the OLIDA
  sub-scores: the evaluation of the ablations uses the group as the unit of its bootstrap and the rest for its strata.

By default it builds only F1–F5 and reads the genotypes of those parts only.

## Data leakage and circularity

[`scripts/preprocessing/`](scripts/preprocessing/) holds the scripts that built the split, the simulated patients,
the ClinVar pre-training set and the gene and pair features.
[`docs/DATA_LEAKAGE_AND_CIRCULARITY.md`](docs/DATA_LEAKAGE_AND_CIRCULARITY.md) explains how they prevent leakage and
circularity, with the code and the tests that check it. The main safeguards:

* **Split.** Combinations that share a gene pair or a variant are grouped, and no group spans two parts. The
  individuals are split into disjoint parts, and a patient only receives individuals of its own part.
* **Pre-training.** The ClinVar set leaves out every OLIDA variant and every variant of the Test individuals; the
  scripts stop if a variant of a Test patient remains. Pathogenic and benign variants are matched 1:1 on the
  consequence (scheme M), and each round drops the variants of the fold it evaluates.
* **Features.** There is no allele frequency, phenotype or label among them. Every transform is fixed, and the
  standardization is fitted on the training parts of each round.
* **Networks.** STRING keeps its experimental and curated-database channels only. GO loses NOT, ND and IGI
  annotations and those citing an OLIDA paper. BOCK loses its OLIDA-combination, disease and phenotype nodes.

Running the scripts needs the study's inputs, which are not distributed. Some of their tests need the
`preprocessing` extra (`pip install -e ".[preprocessing]"`); without it they are skipped.

## Reproducibility

DiGate is a port of the study's implementation, limited to the final configuration. Run on the study's data, it
gives back the study's numbers:

* **Cohort.** `build_cohort.py` reproduces the F1–F5 cohort bit for bit: patients, variants, candidates, labels and
  feature values. It also gives the same standardization in every round.
* **Inference.** The checkpoints give back the out-of-fold outputs stored when they were trained: exactly on CUDA,
  and within 6 × 10⁻⁶ on CPU, over the 1.86 million candidates of F1–F5. `tests/` checks this on the demo
  patients.
* **Training.** On CPU with one thread (`OMP_NUM_THREADS=1`), training matches the study's code bit for bit. With
  several threads, or on GPU, some PyTorch kernels add numbers in a varying order, so runs drift apart in the last
  digits. A GPU retraining of round R1 with seed 0 stopped at the same epochs as the original run. On the 740
  patients of F1 it gave a top-1 rate of 20.0%, a top-5 rate of 32.0% and an MRR of 0.271, as the original run;
  its top-10 rate was 39.7% (the original 40.0%).

## Data and terms

* **`data/bio_features_786.h5`** holds raw gene and pair values, NaN where a resource has none. `kg_dist` derives
  from BOCK v1.0, licensed CC BY-NC 4.0, so this file is for non-commercial use.
* **`data/demo_cohort.h5`** holds 25 patients and 500 ClinVar variants with their raw scores. AlphaMissense scores
  are licensed CC BY 4.0.

Check the terms of the other sources before any reuse: OLIDA, 1000 Genomes, ClinVar, ESM2, SpliceAI, CADD, ISPP,
HIPred, RVIS, STRING and GO.

No license has been chosen for the code yet.
