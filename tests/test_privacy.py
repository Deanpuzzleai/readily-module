"""Keep document coordinates intact while masking URL credentials."""

import json

import pytest

from readily import embeddings
from readily.privacy import has_credentials, mask_credentials
from readily.sources import encode

BASE = "https://test.invalid/?"


@pytest.mark.parametrize(
    "key",
    [
        "access_token",
        "auth_token",
        "API_KEY",
        "apikey",
        "X-Amz-Signature",
        "X-Goog-Signature",
        "X-Goog-Credential",
        "X-Amz-Security-Token",
        "sig",
        "token",
        "key",
        "password",
        "client_secret",
    ],
)
def test_preserves_offsets_and_unrelated_query_parameters(key):
    before = "A • " + BASE + key + "="
    after = "&page=2  Ordinary terms."
    source = before + "synthetic" + after
    masked = mask_credentials(source)
    assert has_credentials(source) and not has_credentials(masked)
    assert masked == before + "*********" + after
    assert mask_credentials(masked) == masked


@pytest.mark.parametrize(
    "before",
    [
        "access_\nToken=\n",
        "AuTH_\r\ntoken  =  ",
        "redirect=https%3A%2F%2Fother.invalid%3Fapi%5Fkey%3D",
        "redirect=https%253A%252F%252Fother.invalid%253F%2561pi%255Fkey%253D",
    ],
)
def test_wrapped_or_nested_credentials_are_masked_in_page_and_serialized_input(before):
    prefix, suffix = BASE + before, "&page=2 Other text."
    original = prefix + "synthetic-\r\n    credential" + suffix
    expected = prefix + "**********\r\n    **********" + suffix
    assert has_credentials(original)
    assert mask_credentials(original) == expected
    encoded = encode({"text": original, "next": "another line"})
    masked = mask_credentials(encoded)
    assert len(masked) == len(encoded)
    assert json.loads(masked) == {"text": expected, "next": "another line"}
    assert not has_credentials(masked)


def test_public_link_and_ordinary_text_are_unchanged():
    clean = "Signature on file.\nAccess tokens are confidential. " + BASE + "page=18&section=1"
    assert not has_credentials(clean)
    assert mask_credentials(clean) == clean


def test_embedding_masks_before_canonicalizing_line_breaks():
    text = BASE + "api_\nkey=synthetic\nsuffix&x=1"
    payload = embeddings.passage_input({"code": "ZZ.9999", "title": text}, {"text": text})
    for formatted in (payload, embeddings.query_input(text)):
        assert "synthetic" not in formatted and "suffix" not in formatted
        assert "&x=1" in formatted
