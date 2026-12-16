#!/usr/bin/env python3
"""The background: the 2,504 unrelated 1000 Genomes individuals and their rare variants in the 786 genes, annotated
and filtered like the positives; the individuals that carry a whole OLIDA combination; the split of the others into
six parts.

Inputs
  dataset/work/1kg/20130606_g1k_3202_samples_ped_population.txt    sex (1 = M, 2 = F) and super-population
  dataset/work/1kg/1000G_698_related_high_coverage.sequence.index   the 698 related samples, left out
  dataset/work/negatives_cache.sqlite, ns kg_gene_v1:maf=0.01      per gene: rare variants with their carriers
  dataset/work/ensembl_cache.sqlite                                Ensembl 116: genes, canonical models, VEP answers
  dataset/olida_full_oligogenic.json                               every OLIDA combination
  dataset/simulated_patients/positives.tsv                         for a coverage check of the included positives

Steps
  1. Individuals: the 3,202 samples of the panel minus the related ones, i.e. 2,504.
  2. Variants: the 42,373 rare variants of the cache (MAF < 1% overall and in each super-population).
  3. Consequence: VEP on the 1000 Genomes record, input "chrom pos . ref alt . . ." (cached answers; the others
     through the Ensembl client of common.py, release 116); the most severe term on the gene's canonical transcript,
     chosen as for the positives. Eligible if in ELIGIBLE.
  4. OLIDA carriers: an individual is excluded if it carries every variant of an OLIDA combination, whatever the
     zygosity. A variant can be checked if it is resolved and lies in the regions of the panel that were read (coding
     exons +-20 bp of the canonical transcripts of the 786 genes); a checked variant that is not in the panel is
     carried by no one. A combination with variants that cannot be checked is settled only if its checkable variants
     have no common carrier; otherwise it is reported as unverifiable and its possible carriers are not excluded.
  5. Parts: the remaining individuals are split into 6 disjoint parts (Test, F1-F5), stratified by super-population x
     sex, seed 42 (split_individuals).

Outputs (dataset/simulated_patients/)
  individuals.tsv          sample, sex (M/F), superpopulation, excluded (the OLIDA IDs it carries, ';'), part
                           (patients.py adds n_uses)
  background_variants.tsv  key, gene, chrom, pos, ref, alt, af, af_popmax, n_carriers, consequence, eligible (1/0),
                           not_eligible (consequence | no_canonical | vep_error | wrong_chromosome)
  genotypes.tsv            sample, key, zygosity: every carrier of every rare variant (excluded individuals too)
  olida_carriers.tsv       one row per OLIDA combination: olida_id, n_variants, status (carried | not_carried |
                           unverifiable), carriers (who carries every variant; for unverifiable ones, who carries every
                           checkable variant, 'all' if none can be checked), unchecked (variant ids and why)
  logs/background.jsonl    Ensembl calls and decisions (common.PipelineLog)

    .venv/bin/python scripts/preprocessing/background.py             # Ensembl only for answers missing from the cache
    .venv/bin/python scripts/preprocessing/background.py --offline   # cache only
"""

import argparse
import bisect
import json
import random
import sys
from collections import Counter, defaultdict

from common import (ELIGIBLE, ENSEMBL_CACHE, ENSEMBL_RELEASE, FULL_OLIGOGENIC_JSON, OUT_DIR, PARTS, PED,
                    RELATED_INDEX, SEED, Cache, Ensembl, EnsemblUnavailable, PipelineLog, load_kg_genes, most_severe,
                    read_tsv, vkey, write_tsv)

EXON_FLANK = 20  # bp around each coding exon read from the 1000 Genomes panel
PANEL_CHROMOSOMES = {str(i) for i in range(1, 23)} | {"X"}
SEX = {"1": "M", "2": "F"}


def read_individuals(ped=PED, related_index=RELATED_INDEX):
    """{sample: {sex, superpopulation}} of the unrelated samples of the panel."""
    related = {line.split("\t")[9] for line in related_index.read_text().splitlines()
               if line.strip() and not line.startswith("#")}
    lines = [line.split() for line in ped.read_text().splitlines() if line.strip()]
    people = {}
    for values in lines[1:]:
        r = dict(zip(lines[0], values))
        if r["SampleID"] not in related:
            people[r["SampleID"]] = {"sex": SEX[r["Sex"]], "superpopulation": r["Superpopulation"]}
    return people


def vep_input(key):
    chrom, pos, ref, alt = key.split(":")
    return f"{chrom} {pos} . {ref} {alt} . . ."


def canonical_consequence(answer, gene):
    """(consequence, None) for a VEP answer: the most severe term on the gene's canonical transcript, chosen as for
    the positives; (None, reason) if there is none."""
    if not answer or "_error" in answer:
        return None, "vep_error"
    if answer.get("seq_region_name") != gene["seq_region_name"]:
        return None, "wrong_chromosome"
    canonical = gene["canonical_transcript"].split(".")[0]
    tc = next((t for t in answer.get("transcripts", [])
               if t.get("gene_id") == gene["id"] and t.get("transcript_id") == canonical), None)
    if tc is None:
        return None, "no_canonical"
    return most_severe(tc["consequence_terms"]), None


def coding_regions(model, flank=EXON_FLANK):
    """The regions of the panel read for a gene: coding exons +-flank bp of its canonical transcript, merged."""
    tl, merged = model["translation"], []
    for a, b in sorted((max(s, tl["start"]) - flank, min(e, tl["end"]) + flank)
                       for s, e in model["exons"] if max(s, tl["start"]) <= min(e, tl["end"])):
        if merged and a <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return merged


class Regions:
    """Union of the regions read, per chromosome, to tell whether a variant position could be seen in the panel."""

    def __init__(self, regions_by_chrom):
        self.by_chrom = {}
        for chrom, regions in regions_by_chrom.items():
            merged = []
            for a, b in sorted(regions):
                if merged and a <= merged[-1][1] + 1:
                    merged[-1][1] = max(merged[-1][1], b)
                else:
                    merged.append([a, b])
            self.by_chrom[chrom] = ([a for a, _ in merged], merged)

    def covers(self, chrom, pos):
        if str(chrom) not in PANEL_CHROMOSOMES or str(chrom) not in self.by_chrom:
            return False
        starts, merged = self.by_chrom[str(chrom)]
        i = bisect.bisect_right(starts, pos) - 1
        return i >= 0 and pos <= merged[i][1]


def olida_status(entry, carriers, regions):
    """Whether one OLIDA combination is carried: (status, carriers, unchecked). carriers: key -> set of samples, for the
    keys seen in the panel."""
    known, unchecked = [], []
    for v in entry["variants"]:
        if not v["resolved"]:
            unchecked.append(f"{v['variant_id']} unresolved")
        elif not regions.covers(v["chrom"], v["pos"]):
            unchecked.append(f"{v['variant_id']} outside the regions read")
        else:
            known.append(carriers.get(vkey(v), set()))
    samples = set.intersection(*known) if known else None  # None: no variant can be checked
    if not unchecked:
        return ("carried" if samples else "not_carried"), samples, unchecked
    if samples is not None and not samples:
        return "not_carried", samples, unchecked
    return "unverifiable", samples, unchecked


def split_individuals(people, seed=SEED, parts=PARTS):
    """{sample: part}. Within each super-population x sex stratum (in sorted order) the samples, sorted then shuffled,
    are dealt to the parts in turn, continuing from where the previous stratum stopped: parts differ by at most one
    sample overall and within each stratum."""
    rng = random.Random(seed)
    strata = defaultdict(list)
    for sample in sorted(people):
        strata[(people[sample]["superpopulation"], people[sample]["sex"])].append(sample)
    part_of, turn = {}, 0
    for stratum in sorted(strata):
        members = strata[stratum]
        rng.shuffle(members)
        for sample in members:
            part_of[sample] = parts[turn % len(parts)]
            turn += 1
    return part_of


def annotate(variants, genes, api, batch=200):
    """Adds consequence, eligible and not_eligible to each variant (VEP answers from the cache or the API)."""
    inputs = sorted({vep_input(v["key"]) for v in variants})
    answers = {}
    for i in range(0, len(inputs), 2000):
        api.context = f"background VEP {i + 1}-{min(i + 2000, len(inputs))} of {len(inputs)}"
        answers.update(api.vep("region", inputs[i:i + 2000], batch))
        print(f"[VEP {min(i + 2000, len(inputs))}/{len(inputs)}] {api.calls} API calls", flush=True)
    for v in variants:
        consequence, why = canonical_consequence(answers.get(vep_input(v["key"])), genes[v["gene"]])
        eligible = consequence in ELIGIBLE
        v.update(consequence=consequence, eligible=int(eligible),
                 not_eligible=None if eligible else (why or "consequence"))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--offline", action="store_true", help="take every Ensembl answer from the cache")
    p.add_argument("--vep-batch", type=int, default=200)
    args = p.parse_args(argv)
    (OUT_DIR / "logs").mkdir(parents=True, exist_ok=True)
    log = PipelineLog(OUT_DIR / "logs" / "background.jsonl")
    api = Ensembl(Cache(ENSEMBL_CACHE), log, offline=args.offline)
    try:
        release = api.release_info()[0]
        if release != ENSEMBL_RELEASE:
            raise SystemExit(f"Ensembl is at release {release}, the positives were annotated with {ENSEMBL_RELEASE}")

        people = read_individuals()
        kg = load_kg_genes()
        genes = api.genes_by_symbol(sorted(kg))
        missing = sorted(s for s in kg if not genes.get(s))
        if missing:
            raise SystemExit(f"genes of the cache unknown to Ensembl: {missing}")
        variants = [{"key": r["key"], "gene": symbol, "chrom": g["chrom"], "pos": r["pos"], "ref": r["ref"],
                     "alt": r["alt"], "af": r["af"], "af_popmax": r["af_popmax"], "n_carriers": len(r["carriers"])}
                    for symbol, g in sorted(kg.items()) for r in g["rare"]]
        annotate(variants, genes, api, args.vep_batch)

        models = api.cache.get("canonical_model", [g["canonical_transcript"].split(".")[0] for g in genes.values()
                                                   if g["seq_region_name"] in PANEL_CHROMOSOMES])
        regions_by_chrom, mismatched = defaultdict(list), []
        for symbol in kg:
            regions = coding_regions(models[genes[symbol]["canonical_transcript"].split(".")[0]])
            regions_by_chrom[genes[symbol]["seq_region_name"]] += regions
            if len(regions) != kg[symbol]["intervals"]:
                mismatched.append(symbol)
        if mismatched:
            raise SystemExit(f"the regions read cannot be reproduced for {mismatched}")
        regions = Regions(regions_by_chrom)

        carriers = defaultdict(set)
        for g in kg.values():
            for r in g["rare"]:
                carriers[r["key"]].update(r["carriers"])
            for key, samples in g["olida"].items():
                carriers[key].update(samples)
        olida_rows, excluded = [], defaultdict(list)
        for e in json.loads(FULL_OLIGOGENIC_JSON.read_text()):
            status, samples, unchecked = olida_status(e, carriers, regions)
            samples = sorted(samples & set(people)) if samples is not None else None
            if status == "carried":
                for s in samples:
                    excluded[s].append(e["olida_id"])
            olida_rows.append({"olida_id": e["olida_id"], "n_variants": len(e["variants"]), "status": status,
                               "carriers": "all" if samples is None else ";".join(samples),
                               "unchecked": ";".join(unchecked)})

        kept = {s: p for s, p in people.items() if s not in excluded}
        part_of = split_individuals(kept)
        individuals = [{"sample": s, **people[s], "excluded": ";".join(excluded.get(s, [])) or None,
                        "part": part_of.get(s)} for s in sorted(people)]
        genotypes = sorted(({"sample": s, "key": r["key"], "zygosity": z}
                            for g in kg.values() for r in g["rare"] for s, z in r["carriers"].items()),
                           key=lambda x: (x["sample"], x["key"]))
        write_tsv(OUT_DIR / "individuals.tsv", ("sample", "sex", "superpopulation", "excluded", "part"), individuals)
        write_tsv(OUT_DIR / "background_variants.tsv", ("key", "gene", "chrom", "pos", "ref", "alt", "af", "af_popmax",
                                                        "n_carriers", "consequence", "eligible", "not_eligible"),
                  variants)
        write_tsv(OUT_DIR / "genotypes.tsv", ("sample", "key", "zygosity"), genotypes)
        write_tsv(OUT_DIR / "olida_carriers.tsv", ("olida_id", "n_variants", "status", "carriers", "unchecked"),
                  olida_rows)

        positives = [r for r in read_tsv(OUT_DIR / "positives.tsv") if r["included"] == "1"]
        outside = [f"{r['olida_id']} {k}" for r in positives for k in r["variant_keys"].split(";")
                   if not regions.covers(k.split(":")[0], int(k.split(":")[1]))]
        eligible = [v for v in variants if v["eligible"]]
        summary = {
            "individuals": len(people), "by_superpopulation": dict(sorted(Counter(p["superpopulation"]
                                                                              for p in people.values()).items())),
            "by_sex": dict(sorted(Counter(p["sex"] for p in people.values()).items())),
            "rare_variants": len(variants), "eligible": len(eligible),
            "not_eligible": dict(Counter(v["not_eligible"] for v in variants if not v["eligible"]).most_common()),
            "eligible_by_consequence": dict(Counter(v["consequence"] for v in eligible).most_common()),
            "not_eligible_by_consequence": dict(Counter(v["consequence"] for v in variants
                                                        if not v["eligible"]).most_common()),
            "olida_combinations": dict(Counter(r["status"] for r in olida_rows)),
            "excluded_individuals": {s: ids for s, ids in sorted(excluded.items())},
            "unverifiable": [f"{r['olida_id']} (possible carriers: "
                             f"{'all' if r['carriers'] == 'all' else len(r['carriers'].split(';'))}; {r['unchecked']})"
                             for r in olida_rows if r["status"] == "unverifiable"],
            "parts": dict(Counter(part_of.values())),
            "included_positive_variants_outside_regions": outside, "api_calls": api.calls}
        print(json.dumps(summary, indent=2))
    except EnsemblUnavailable as e:
        print(f"Ensembl is unavailable ({e}): rerun the same command to resume (answers already fetched are cached)")
        return 2
    finally:
        log.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
