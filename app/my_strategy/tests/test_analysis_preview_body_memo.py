"""Analysis preview rendered-body memo and _analysis_response semantics."""
import gzip
import json

import pytest
from fastapi.responses import JSONResponse
from starlette.responses import Response

from my_strategy.web_dashboard import api


@pytest.fixture(autouse=True)
def _clear_memo():
    api._PREVIEW_BODY_MEMO.clear()
    yield
    api._PREVIEW_BODY_MEMO.clear()


def test_analysis_response_plain_dict_uses_jsonresponse():
    response = api._analysis_response({"ok": True})
    assert isinstance(response, JSONResponse)
    assert json.loads(response.body) == {"ok": True}


def test_fresh_preview_is_served_but_not_memoized():
    viewed = {"preview_id": "p1", "reused": False, "x": 1}
    response = api._analysis_response(viewed)
    assert isinstance(response, Response)
    assert json.loads(response.body)["reused"] is False
    assert "p1" not in api._PREVIEW_BODY_MEMO


def test_store_hit_is_memoized_and_repeat_views_serve_same_bytes():
    viewed = {"preview_id": "p2", "reused": True, "x": 2}
    first = api._analysis_response(viewed)
    second = api._analysis_response(viewed)
    assert first.body == second.body == JSONResponse(viewed).body
    assert json.loads(second.body)["reused"] is True


def test_preview_body_capacity_evicts_oldest(monkeypatch):
    monkeypatch.setenv("KHQUANT_ANALYSIS_PREVIEW_BODY_ENTRIES", "1")
    api._preview_body_put("a", b"1")
    api._preview_body_put("b", b"2")
    assert api._preview_body_get("a") is None
    assert api._preview_body_get("b") == b"2"


def test_preview_body_layer_disabled(monkeypatch):
    monkeypatch.setenv("KHQUANT_ANALYSIS_PREVIEW_BODY_ENTRIES", "0")
    api._preview_body_put("a", b"1")
    assert not api._PREVIEW_BODY_MEMO
    viewed = {"preview_id": "p3", "reused": True}
    first = api._analysis_response(viewed)
    assert not api._PREVIEW_BODY_MEMO
    assert json.loads(first.body) == viewed


def test_preview_body_roundtrip_is_gzipped():
    api._preview_body_put("k", b'{"a":1}')
    assert api._PREVIEW_BODY_MEMO["k"] == gzip.compress(b'{"a":1}', compresslevel=1)
    assert api._preview_body_get("k") == b'{"a":1}'
