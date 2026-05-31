"""Tests for the pure data-shaping helpers."""

import pytest

from freelance_analytics.analysis.transform import content_hash, flatten


def test_flatten_nested():
    assert flatten({"a": {"b": 1}}) == {"aB": 1}


def test_flatten_deep_and_mixed():
    out = flatten({"identity": {"uid": "x", "rec": {"no": 5}}, "name": "n"})
    assert out == {"identityUid": "x", "identityRecNo": 5, "name": "n"}


def test_flatten_preserves_top_level_case():
    # Top-level keys keep their original casing; only nested keys are capitalised.
    assert flatten({"firstName": 1}) == {"firstName": 1}


def test_flatten_raises_on_collision():
    with pytest.raises(ValueError):
        flatten({"aB": 1, "a": {"b": 2}})


def test_content_hash_is_stable_and_dedupes():
    assert content_hash("same") == content_hash("same")
    assert content_hash("a") != content_hash("b")
    # Known-answer check (md5 of "same").
    assert content_hash("same") == "51037a4a37730f52c8732586d3aaa316"
