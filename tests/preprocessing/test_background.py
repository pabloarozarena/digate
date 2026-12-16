from collections import Counter, defaultdict

from background import Regions, canonical_consequence, coding_regions, olida_status, read_individuals, \
    split_individuals

GENE = {"id": "ENSG1", "seq_region_name": "7", "canonical_transcript": "ENST1.4"}


def test_read_individuals_drops_related_samples(tmp_path):
    ped = tmp_path / "ped.txt"
    ped.write_text("FamilyID SampleID FatherID MotherID Sex Population Superpopulation\n"
                   "A HG1 0 0 1 GBR EUR\nB HG2 0 0 2 YRI AFR\nC HG3 0 0 2 CHS EAS\n\n")
    index = tmp_path / "related.index"
    index.write_text("#ENA_FILE_PATH\tMD5\tRUN\tSTUDY\tNAME\tCENTER\tSUB\tDATE\tSAMPLE_ID\tSAMPLE_NAME\tPOP\n"
                     "ftp://x\tm\tr\ts\tn\tc\tsub\td\tid\tHG3\tCHS\n")
    assert read_individuals(ped, index) == {"HG1": {"sex": "M", "superpopulation": "EUR"},
                                            "HG2": {"sex": "F", "superpopulation": "AFR"}}


def tc(transcript, gene, *terms):
    return {"transcript_id": transcript, "gene_id": gene, "consequence_terms": list(terms)}


def test_canonical_consequence_uses_the_canonical_transcript_of_the_gene():
    answer = {"seq_region_name": "7", "transcripts": [
        tc("ENST9", "ENSG1", "stop_gained"),  # another isoform of the gene: ignored
        tc("ENST1", "ENSG2", "frameshift_variant"),  # same id, other gene: ignored
        tc("ENST1", "ENSG1", "splice_region_variant", "missense_variant")]}
    assert canonical_consequence(answer, GENE) == ("missense_variant", None)
    assert canonical_consequence({"seq_region_name": "7", "transcripts": [tc("ENST9", "ENSG1", "stop_gained")]},
                                 GENE) == (None, "no_canonical")
    assert canonical_consequence({"_error": "dropped"}, GENE) == (None, "vep_error")
    assert canonical_consequence(None, GENE) == (None, "vep_error")
    assert canonical_consequence({"seq_region_name": "8", "transcripts": []}, GENE) == (None, "wrong_chromosome")


def test_coding_regions_and_coverage():
    model = {"exons": [[100, 200], [300, 400], [410, 500], [900, 1000]], "translation": {"start": 150, "end": 950}}
    # coding parts 150-200, 300-400, 410-500, 900-950, +-20 bp; 380-420 and 390-520 overlap and are merged
    assert coding_regions(model) == [[130, 220], [280, 520], [880, 970]]
    regions = Regions({"7": coding_regions(model), "Y": [[1, 10]]})
    assert regions.covers("7", 130) and regions.covers("7", 520) and regions.covers("7", 970)
    assert not regions.covers("7", 129) and not regions.covers("7", 600) and not regions.covers("7", 971)
    assert not regions.covers("8", 150)
    assert not regions.covers("Y", 5)  # the panel has no chrY


def v(n, pos, resolved=True, chrom="7"):
    return {"variant_id": f"X_v{n}", "chrom": chrom, "pos": pos, "ref": "A", "alt": "G", "resolved": resolved}


def test_olida_status():
    regions = Regions({"7": [[100, 200]]})
    carriers = {"7:110:A:G": {"S1", "S2"}, "7:120:A:G": {"S2", "S3"}, "7:130:A:G": {"S4"}}
    assert olida_status({"variants": [v(1, 110), v(2, 120)]}, carriers, regions) == ("carried", {"S2"}, [])
    assert olida_status({"variants": [v(1, 110), v(2, 130)]}, carriers, regions)[0] == "not_carried"
    assert olida_status({"variants": [v(1, 110), v(2, 150)]}, carriers, regions)[0] == "not_carried"  # 150: in no one
    status, samples, unchecked = olida_status({"variants": [v(1, 110), v(2, 500)]}, carriers, regions)
    assert (status, samples, unchecked) == ("unverifiable", {"S1", "S2"}, ["X_v2 outside the regions read"])
    status, samples, _ = olida_status({"variants": [v(1, 150), v(2, 500)]}, carriers, regions)
    assert (status, samples) == ("not_carried", set())  # the checkable variant is carried by no one
    status, samples, unchecked = olida_status({"variants": [v(1, 0, resolved=False), v(2, 500)]}, carriers, regions)
    assert (status, samples, unchecked) == ("unverifiable", None, ["X_v1 unresolved", "X_v2 outside the regions read"])


def test_split_is_disjoint_stratified_and_seeded():
    people = {f"S{i:04d}": {"superpopulation": ("AFR", "EUR", "EAS")[i % 3], "sex": "MF"[i % 2]} for i in range(301)}
    parts = split_individuals(people)
    assert set(parts) == set(people) and set(parts.values()) == {"Test", "F1", "F2", "F3", "F4", "F5"}
    sizes = Counter(parts.values()).values()
    assert max(sizes) - min(sizes) <= 1
    by_stratum = defaultdict(Counter)
    for s, part in parts.items():
        by_stratum[(people[s]["superpopulation"], people[s]["sex"])][part] += 1
    for counts in by_stratum.values():
        assert max(counts.values()) - min(counts.get(p, 0) for p in ("Test", "F1", "F2", "F3", "F4", "F5")) <= 1
    assert split_individuals(dict(reversed(list(people.items())))) == parts  # input order does not matter
    assert split_individuals(people, seed=7) != parts
