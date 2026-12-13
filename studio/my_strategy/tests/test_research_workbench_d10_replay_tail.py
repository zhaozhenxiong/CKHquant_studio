from types import SimpleNamespace

import pandas as pd
import pytest

from my_strategy.core.run_context import stable_hash
from my_strategy.research_workbench import d10_replay_tail as tail
from my_strategy.research_workbench.runner import write_json


@pytest.fixture
def verified_tail(tmp_path, monkeypatch):
    days = pd.bdate_range("2026-07-28", periods=5)
    stocks = ["600000.SH", "600001.SH"]
    archive = SimpleNamespace(metadata={"end": "2026-07-28", "model_id": "abc", "run_id": "development"},
                              report={"scope": stocks})
    monkeypatch.setattr(tail.live, "root_path", lambda: tmp_path)
    monkeypatch.setattr(tail, "trading_sessions", lambda: days)
    monkeypatch.setattr(tail, "_market_end", lambda: "2026-07-31")
    monkeypatch.setattr(tail, "_last_archived_close", lambda archive: 100.0)
    monkeypatch.setattr(tail, "_roster", lambda: pd.DataFrame(index=pd.Index(stocks, name="stock")))
    folder = tail.history_folder(archive)
    folder.mkdir(parents=True)
    market = pd.MultiIndex.from_product([days[1:3], stocks], names=["date", "stock"]).to_frame(index=False)
    market = market.assign(market_status="tradable", source="verified", signal_eligible=True)
    scores = market[tail.KEYS].assign(base_score=.5, rag_rank=.6, absolute_q50=.02)
    benchmark = pd.DataFrame({"date": days[1:3], "close": [101.0, 103.0],
                              "daily_return": [101.0 / 100.0 - 1.0, 103.0 / 101.0 - 1.0]})
    for name, frame in (("market", market), ("scores", scores), ("benchmark", benchmark)):
        frame.to_parquet(folder / f"{name}.parquet", index=False)
    manifest = {"schema": tail.HISTORY_SCHEMA, "model_id": archive.metadata["model_id"],
                "study_run_id": archive.metadata["run_id"], "study_report": stable_hash(archive.report),
                "sessions": days[1:3].strftime("%Y-%m-%d").tolist(),
                "source": {"daily_coverage": {"2026-07-29": {"mode": "degraded_68_32"}}},
                "files": {name: tail._sha(folder / name) for name in tail.HISTORY_FILES}}
    write_json(folder / "manifest.json", tail.live._with_hash(manifest))
    return archive, folder, market, scores


def test_contiguous_history_and_daily_capture_automatically_advance(verified_tail, monkeypatch):
    archive, _, market, scores = verified_tail
    assert tail.coverage(archive)["next_required_session"] == "2026-07-31"
    old_pin = tail.pin(archive, "2026-07-30")
    day = "2026-07-31"
    later = tail.live._directory(tail.live.root_path(), day)
    later.mkdir(parents=True)
    market.iloc[:2].assign(date=pd.Timestamp(day)).to_parquet(later / "market.parquet", index=False)
    scores.iloc[:2].assign(date=pd.Timestamp(day)).to_parquet(later / "scores.parquet", index=False)
    write_json(later / "manifest.json", {"benchmark_close": 102.0})
    monkeypatch.setattr(tail, "_forward", lambda archive, calendar, through=None:
                        [{"session": day, "sha256": "a" * 64, "mode": "fusion"}] if through is None or day <= through else [])
    coverage = tail.coverage(archive)
    assert coverage["end"] == day
    assert [block["kind"] for block in coverage["provenance"]] == ["historical", "forward"]
    assert coverage["provenance"][0]["degraded_sessions"] == 1
    assert tail.pin(archive, "2026-07-30") == old_pin
    pin = tail.pin(archive, day)
    data, scored, blocks = tail.load(archive, pin, "2026-07-30", day)
    assert data.frame[tail.KEYS].equals(scored[tail.KEYS])
    assert data.benchmark_returns.tolist() == pytest.approx([103 / 101 - 1, 102 / 103 - 1])
    assert blocks[1]["start"] == day


def test_gap_and_unauthenticated_history_do_not_extend_dates(verified_tail, monkeypatch):
    archive, folder, _, _ = verified_tail
    monkeypatch.setattr(tail, "_forward", lambda archive, calendar, through=None:
                        [{"session": "2026-08-03", "sha256": "a" * 64, "mode": "fusion"}])
    assert tail.coverage(archive)["end"] == "2026-07-30"
    with pytest.raises(ValueError, match="连续"):
        tail.pin(archive, "2026-08-03")
    (folder / "market.parquet").write_bytes(b"corrupted")
    coverage = tail.coverage(archive)
    assert coverage["end"] == "2026-07-28"
    assert "摘要" in coverage["message"]
