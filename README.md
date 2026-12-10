# DiGate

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
│   ├── features.py   fixed transforms of the 14 features, presence bits, standardization, patients, cohort files
│   ├── model.py      VariantEncoder, SetPool, GeneTransformer, the two heads and the soft AND
│   ├── predict.py    ensemble of the 15 checkpoints, listwise normalization, p(A) / p(B) / p_pair
│   └── train.py      training: one round or the 5-fold cross-validation, with or without pre-training
├── checkpoints/      R1..R5 × seed0..2: model.pt, plus standardizer.json per round
├── data/
│   ├── bio_features_786.h5   gene features (5) and gene-pair features (3) of the 786 genes
│   └── demo_cohort.h5        25 patients of F1–F5 and 500 ClinVar variants (no Test data)
├── scripts/build_cohort.py   rebuilds the cohort from OLIDA and 1000 Genomes tables
├── notebooks/DiGate_Quickstart.ipynb
└── tests/test_digate.py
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

* `genes`: gene symbols, each one of the 786 genes; any other gene raises an error.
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
2. **Gene transformer.** Gated attention pooling builds a gene vector from all its variants and a side vector from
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

The weights are those of the study's runs. Two module names changed for this package: `patient.*` became
`genes.layers.*` and `patient_norm.*` became `genes.norm.*`. The tensors are unchanged.

## Training

```bash
python -m digate.train --cohort data/demo_cohort.h5 --round R1 --seeds 0       # one round
python -m digate.train --cohort cohort.h5 --cv --seeds 0 1 2 --device cuda    # the 15 runs of the study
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

## Building the cohort

[`scripts/build_cohort.py`](scripts/build_cohort.py) makes the simulated patients from the study's tables of OLIDA
combinations, 1000 Genomes individuals, genotypes, background variants and scores. Its docstring documents the
tables and the steps that produce them. The script itself does the following:

* **Individuals.** Each OLIDA combination gets 5 individuals of its own part, drawn with a fixed seed among the
  admissible ones. An admissible individual carries none of the combination's variants, has no rare variant at
  their positions, and has the right sex for hemizygous and chrX variants.
* **Candidates and labels.** It enumerates every candidate and labels it: 1 for the inserted combination, −1 for a
  subset or a superset of it, 0 for any other.
* **Output.** It writes the cohort file read by `load_cohort`.

By default it builds only F1–F5 and reads the genotypes of those parts only.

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
  patients of F1 it gave a top-1 rate of 20.0% (the original also 20.0%), a top-5 rate of 32.2% (32.0%) and an MRR
  of 0.271 (0.271).

## Data and terms

* **`data/bio_features_786.h5`** holds raw gene and pair values, NaN where a resource has none. `kg_dist` derives
  from BOCK v1.0, licensed CC BY-NC 4.0, so this file is for non-commercial use.
* **`data/demo_cohort.h5`** holds 25 patients and 500 ClinVar variants with their raw scores. AlphaMissense scores
  are licensed CC BY 4.0.

Check the terms of the other sources before any reuse: OLIDA, 1000 Genomes, ClinVar, ESM2, SpliceAI, CADD, ISPP,
HIPred, RVIS, STRING and GO.

No license has been chosen for the code yet.
