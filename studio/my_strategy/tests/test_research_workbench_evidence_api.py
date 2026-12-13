from contextlib import closing, contextmanager
import json
import sqlite3
from urllib.parse import urlsplit

import numpy as np
import pytest

from my_strategy.research_workbench import evidence_api
from my_strategy.research_workbench.evidence_text import encode_text


@pytest.fixture
def index(tmp_path, monkeypatch):
    path = tmp_path / "test.sqlite"
    with closing(sqlite3.connect(path)) as connection:
        connection.executescript("""
            CREATE TABLE cases (
                symbol TEXT, window INTEGER, start TEXT, end TEXT, vector BLOB, text_vector BLOB,
                tags TEXT, summary TEXT, structure TEXT, outcomes TEXT, industry TEXT
            );
            CREATE TABLE symbol_meta (symbol TEXT, name TEXT, industry TEXT);
        """)
        fixtures = [
            ("000001.SZ", "2026-01-01", "2026-02-02", "银行", ["wyckoff:spring"], [1, 0]),
            ("000001.SZ", "2026-01-02", "2026-02-03", "银行", ["wyckoff:spring"], [0.9, 0.1]),
            ("000002.SZ", "2026-02-01", "2026-03-01", "地产", ["wyckoff:upthrust"], [0.9, 0.3]),
            ("000003.SZ", "2026-02-01", "2026-03-02", "地产", ["wyckoff:spring"], [1, 0]),
        ]
        for code, start, end, industry, tags, vector in fixtures:
            outcomes = {"5": {"date": "2026-03-02", "return": -0.09, "relative_return": -0.1, "max_drawdown": -0.11},
                        "10": {"date": "2026-03-10", "return": 0.3, "relative_return": None, "max_drawdown": -0.12}}
            connection.execute("INSERT INTO cases VALUES (?,?,?,?,?,?,?,?,?,?,?)", (
                code, 60, start, end, np.asarray(vector, dtype="<f4").tobytes(), encode_text("", tags).tobytes(),
                json.dumps(tags), "evidence", "{}", json.dumps(outcomes), industry,
            ))
            connection.execute("INSERT INTO symbol_meta VALUES (?,?,?)", (code, code, "current industry"))
        connection.commit()

    @contextmanager
    def open_index(path_override=None):
        with closing(sqlite3.connect(path_override or path)) as connection:
            connection.row_factory = sqlite3.Row
            yield connection

    def load_anchored_case(symbol, as_of, window, **_):
        return {"symbol": symbol, "window": window, "start": "2026-01-20", "end": as_of,
                "vector": [1.0, 0.0], "tags": ["wyckoff:spring"], "summary": "test", "structure": {}}

    monkeypatch.setattr(evidence_api.evidence_store, "open_index", open_index)
    monkeypatch.setattr(evidence_api.evidence_store, "status", lambda *_: {"status": "ready", "latest_date": "2026-03-12", "revision": "fixture-v1"})
    monkeypatch.setattr(evidence_api.evidence_store, "read_manifest", lambda _: {"status": "ready", "latest_date": "2026-03-12", "revision": "fixture-v1"})
    monkeypatch.setattr(evidence_api.evidence_store, "load_query_case", load_anchored_case)
    return path


def test_search_limits_candidates_and_maturity_and_deduplicates(index):
    result = evidence_api.search("000004.SZ", as_of="2026-03-02", limit=8, path=index, words="威科夫 Spring")
    assert result["status"] == "ready"
    assert len(result["cases"]) == 2
    assert result["cases"][0]["symbol"] == "000001.SZ"
    assert len({item["symbol"] for item in result["cases"]}) == 2
    assert result["statistics"]["5"]["n"] == 2
    assert result["statistics"]["5"]["relative_n"] == 2
    assert result["statistics"]["10"]["n"] == 0
    assert result["assessment"] == "limited_sample"
    assert result["counterexamples"][0]["outcomes"]["5"]["return"] == -0.09
    assert all(case["end"] < result["query"]["anchor"] for case in result["cases"])
    for case in result["cases"]:
        assert "as_of=2026-03-02" in case["evidence_url"]
        assert "10" not in case["outcomes"]


def test_search_uses_historical_industry_and_excludes_own_overlap(index):
    same = evidence_api.search("000001.SZ", as_of="2026-03-03", scope="stock", path=index)
    assert same["status"] == "insufficient"
    filtered = evidence_api.search("000004.SZ", as_of="2026-03-03", industry="银行", mode="numeric", path=index)
    assert [case["symbol"] for case in filtered["cases"]] == ["000001.SZ"]
    assert filtered["cases"][0]["industry"] == "银行"


class _Handler:
    def _json(self, status, body):
        self.status, self.body = status, body


def test_case_endpoint_redacts_future_and_validates_input(index):
    handler = _Handler()
    case = evidence_api.search("000004.SZ", as_of="2026-03-02", path=index)["cases"][0]
    url = urlsplit(case["evidence_url"])
    assert evidence_api.handle_get(handler, url.path, url.query)
    assert handler.status == 200
    assert "10" not in handler.body["case"]["outcomes"]

    assert evidence_api.handle_get(handler, url.path, url.query.replace("as_of=2026-03-02", "as_of=2026-01-01"))
    assert handler.status == 404
    assert evidence_api.handle_get(handler, url.path, url.query + "&as_of=2026-03-12")
    assert handler.status == 400

    assert evidence_api.handle_get(handler, url.path, url.query.replace("fixture-v1", "fixture-older"))
    assert handler.status == 409


def test_search_reports_not_indexed_when_the_request_is_newer(index):
    payload = evidence_api.search("000004.SZ", as_of="2026-03-13", path=index)
    assert payload["status"] == "insufficient"
    assert payload["index"]["latest_date"] == "2026-03-12"
    assert "anchor" not in payload["query"]


def test_text_vector_matches_event_aliases():
    query = encode_text("找一下威科夫 Spring 和缠论向上笔")
    yes = encode_text("Spring、向上笔", ["wyckoff:spring", "chan:pen_up"])
    no = encode_text("放量跌破、空头缺口", ["wyckoff:breakdown", "ict:fvg_bearish"])
    assert np.linalg.norm(query) == pytest.approx(1.0)
    assert np.dot(yes, query) > np.dot(no, query) + 0.2
    assert np.array_equal(query, encode_text("找一下威科夫 Spring 和缠论向上笔"))


@pytest.mark.parametrize(("coverage_passed", "expected"), [(True, ["2026-03-12"]), (False, [])])
def test_verified_market_workflow_refreshes_configured_index(monkeypatch, tmp_path, coverage_passed, expected):
    from contextlib import nullcontext

    from my_strategy.research_workbench import expert_joint_evolution, market_update

    result = {"job_id": "fixture", "status": "completed", "coverage": {"passed": coverage_passed},
              "target_date": "2026-03-12"}
    index = tmp_path / "index.sqlite"
    index.touch()
    refresh_calls = []
    monkeypatch.setattr(market_update, "pipeline_lock", nullcontext)
    monkeypatch.setattr(market_update, "update_lock", nullcontext)
    monkeypatch.setattr(market_update, "result_directory", lambda config=None: tmp_path / "receipts")
    monkeypatch.setattr(market_update, "input_revision", lambda: {})
    monkeypatch.setattr(market_update, "_notify_evolution", lambda result: {})
    monkeypatch.setattr(market_update, "_notify_fusion", lambda result: {})
    monkeypatch.setattr(market_update, "_refresh_shadow", lambda result: {})
    monkeypatch.setattr(expert_joint_evolution, "refresh_replay", lambda day: {"status": "skipped"})
    monkeypatch.setattr(market_update, "_run_locked", lambda *_args, **_keywords: result)
    monkeypatch.setattr(expert_joint_evolution, "notify_update", lambda _: None)
    monkeypatch.setattr(evidence_api.evidence_store, "index_path", lambda: index)
    monkeypatch.setattr(evidence_api.evidence_store, "refresh", lambda day:
                        refresh_calls.append(day) or {"status": "ready", "latest_date": day})

    assert market_update.run_market_update("fixture", "2026-03-12") == result
    assert refresh_calls == expected


def test_covering_index_preserves_search_results(index):
    plain = evidence_api.search("000004.SZ", as_of="2026-03-02", path=index)
    with closing(sqlite3.connect(index)) as connection:
        connection.execute("CREATE INDEX cases_retrieval_cover ON cases(window,end,symbol,start,industry,vector,text_vector,tags)")
    covered = evidence_api.search("000004.SZ", as_of="2026-03-02", path=index)
    assert plain == covered
