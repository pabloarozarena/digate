import pytest

pytest.importorskip("openpyxl")
pytest.importorskip("requests")

from check_dataset import distribution, is_indel, split_fingerprint, variant_profile


def test_is_indel():
    assert is_indel("1:5:CA:C") and is_indel("1:5:C:CAT")
    assert not is_indel("1:5:C:T") and not is_indel("1:5:CA:TG")


def test_distribution_and_profile():
    d = distribution([1, 2, 3, 4, 100])
    assert d["p50"] == 3 and d["max"] == 100 and d["total"] == 110
    assert distribution([]) == {}
    profile = variant_profile(["1:5:CA:C", "1:6:C:T"],
                              {"1:5:CA:C": "frameshift_variant", "1:6:C:T": "missense_variant"})
    assert profile["indel_share"] == 0.5 and profile["consequences"] == {"frameshift_variant": 0.5,
                                                                         "missense_variant": 0.5}


def test_split_fingerprint_ignores_order_uses_and_excluded():
    a = [{"sample": "S1", "part": "F1", "n_uses": "2"}, {"sample": "S2", "part": "Test", "n_uses": "0"},
         {"sample": "S3", "part": "", "n_uses": "0"}]
    b = [{"sample": "S2", "part": "Test"}, {"sample": "S1", "part": "F1"}]
    assert split_fingerprint(a) == split_fingerprint(b)
    assert split_fingerprint(a) != split_fingerprint([{"sample": "S1", "part": "F2"}, {"sample": "S2", "part": "Test"}])
