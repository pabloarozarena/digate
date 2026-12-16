import pytest

pytest.importorskip("openpyxl")
pytest.importorskip("requests")

from common import Cache
from positives import PUBMED_NS, earliest_year, fetch_pubmed, inclusion_reasons, parse_pmids, publication_year, \
    pubmed_dates


def variant(gene, pos, consequence="missense_variant", chrom="1"):
    return {"gene": gene, "chrom": chrom, "pos": pos, "ref": "A", "alt": "G", "consequence": consequence}


def entry(*variants):
    return {"genes": list(dict.fromkeys(v["gene"] for v in variants)), "variants": list(variants)}


def test_inclusion_reasons():
    assert inclusion_reasons(entry(variant("A", 1), variant("B", 2)), set()) == []
    assert inclusion_reasons(entry(variant("A", 1), variant("A", 2), variant("A", 3), variant("B", 4)), set()) == \
        ["over_2_variants_in_a_gene"]
    assert inclusion_reasons(entry(variant("A", 1), variant("B", 2)), {"1:2:A:G"}) == ["common_in_1000g"]
    assert inclusion_reasons(entry(variant("A", 1, "synonymous_variant"), variant("B", 2)), set()) == \
        ["consequence_not_eligible"]
    assert inclusion_reasons(entry(variant("SHOX", 1, "intron_variant"), variant("B", 2)), {"1:2:A:G"}) == \
        ["common_in_1000g", "consequence_not_eligible", "SHOX"]


def test_parse_pmids():
    assert parse_pmids(16398658) == ["16398658"]
    assert parse_pmids("23643382; 21209029; 19820032") == ["23643382", "21209029", "19820032"]
    assert parse_pmids(None) == []


def test_publication_year_and_earliest():
    assert publication_year({"pubdate": "2006 Jan 15", "epubdate": "2005 Dec 1", "sortpubdate": ""}) == 2006
    assert publication_year({"pubdate": "", "epubdate": "2005 Dec 1", "sortpubdate": "2006/01/15 00:00"}) == 2005
    assert publication_year({"pubdate": "", "epubdate": "", "sortpubdate": "2006/01/15 00:00"}) == 2006
    assert publication_year(None) is None
    dates = {"1": {"pubdate": "2010"}, "2": {"pubdate": "2004 Mar"}, "3": None}
    assert earliest_year(["1", "2", "3"], dates) == 2004
    assert earliest_year(["3"], dates) is None


class FakeResponse:
    def __init__(self, status, payload):
        self.status_code, self.payload = status, payload

    def json(self):
        return self.payload


class FakeSession:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def post(self, url, data, timeout):
        self.calls.append(data)
        return self.responses.pop(0)


def test_fetch_pubmed_sends_no_personal_data_and_marks_unknown_pmids(monkeypatch):
    monkeypatch.setattr("positives.time.sleep", lambda s: None)
    payload = {"result": {"uids": ["1", "2"], "1": {"pubdate": "2001 May", "epubdate": "", "sortpubdate": "x"},
                          "2": {"error": "cannot get document summary"}}}
    session = FakeSession([FakeResponse(503, {}), FakeResponse(200, payload)])
    got = fetch_pubmed(["1", "2"], session)
    assert got == {"1": {"pubdate": "2001 May", "epubdate": "", "sortpubdate": "x"}, "2": None}
    assert set(session.calls[-1]) == {"db", "id", "retmode"}


def test_pubmed_dates_uses_the_cache_and_offline_stops(tmp_path, monkeypatch):
    monkeypatch.setattr("positives.time.sleep", lambda s: None)
    cache = Cache(tmp_path / "ncbi.sqlite")
    cache.put(PUBMED_NS, {"5": {"pubdate": "1999", "epubdate": "", "sortpubdate": ""}})
    assert pubmed_dates(["5"], cache, offline=True)["5"]["pubdate"] == "1999"
    with pytest.raises(SystemExit):
        pubmed_dates(["5", "6"], cache, offline=True)
    payload = {"result": {"6": {"pubdate": "2020", "epubdate": "", "sortpubdate": ""}}}
    session = FakeSession([FakeResponse(200, payload)])
    assert pubmed_dates(["5", "6"], cache, session=session)["6"]["pubdate"] == "2020"
    assert session.calls[0]["id"] == "6"
    assert pubmed_dates(["6"], cache, offline=True)["6"]["pubdate"] == "2020"
