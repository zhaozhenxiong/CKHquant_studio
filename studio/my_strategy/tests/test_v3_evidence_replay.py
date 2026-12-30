"""Retrospective only, with a temporary isolated broker and synthetic proof clocks."""

import json

import pandas as pd
import pytest

from my_strategy.research_workbench import v3_evidence_replay as er
from my_strategy.tests.test_v3_history_replay import HISTORY
from my_strategy.tests.test_v3_history_replay import tape as broker_tape

tape = broker_tape


def _warnings(frame):
    return frame[er.KEYS].assign(
        warning_open="normal",
        warning_close="normal",
        warning_url="https://www.sse.com.cn/notice",
        warning_sha256="a" * 64,
        available_at=frame.date + pd.Timedelta(hours=8),
    )


def test_effective_clocks_and_evidence():
    d = pd.Timestamp("2026-07-01")
    w = _warnings(pd.DataFrame({"date": d, "stock": [f"60000{i}.SH" for i in range(6)]}))
    w.loc[:3, "available_at"] = [
        d + pd.Timedelta(x) for x in ("09:30:00", "09:30:01", "15:00:00", "15:00:01")
    ]
    w.loc[4, "warning_sha256"] = "a" * 63
    w.loc[5, "warning_url"] = "https://www.sse.com.cn.fake.com/advisory"
    result = er._effective(w)
    assert result.warning_open.tolist() == ["normal"] + ["unknown"] * 5
    assert result.warning_close.tolist() == ["normal"] * 3 + ["unknown"] * 3
    with pytest.raises(ValueError):
        er._effective(pd.concat([w, w]))
    with pytest.raises(ValueError):
        er._effective(w.assign(warning_close="unexpected"))
    with pytest.raises(ValueError):
        er._effective(w.assign(available_at=w.available_at.dt.tz_localize("Asia/Shanghai")))


def test_catalogue_warning_expires_before_removal():
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-05-29", "2026-06-01"]),
            "stock": "000691.SZ",
            "board": "sz_main",
            "signal_eligible": True,
        }
    )
    original = {"frame": frame, "evidence": er.engine.ex.load_market_evidence()}
    out, witness, stats = er._prepare(original, _warnings(frame), True)
    assert stats["native_conflicts"] == 1
    assert witness.warning_open.tolist() == witness.warning_close.tolist() == ["conflict", "normal"]
    assert out["frame"].signal_eligible.tolist() == [False, True]


def test_dated_band_and_open_only_entry_veto():
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-07-03", "2026-07-06", "2026-07-06", "2026-07-06", "2026-07-06"]),
            "stock": ["600000.SH", "600000.SH", "688001.SH", "600001.SH", "600002.SH"],
            "board": ["sh_main", "sh_main", "star", "sh_main", "sh_main"],
            "signal_eligible": True,
        }
    )
    original = {"frame": frame, "evidence": er.engine.ex.load_market_evidence()}
    w = _warnings(frame).iloc[:4].copy()
    w["warning_open"] = ["ST", "*ST", "ST", "normal"]
    w["warning_close"] = ["normal", "conflict", "ST", "normal"]
    out, witness, stats = er._prepare(original, w, True)
    assert "limit_pct" not in frame and frame.signal_eligible.all()
    assert stats["filtered_close_rows"] == 3
    assert out["frame"].limit_pct[:4].tolist() == [0.05, 0.10, 0.20, 0.10]
    assert pd.isna(out["frame"].limit_pct[4]) and pd.isna(out["frame"].limit_up[3])
    assert out["frame"].signal_eligible.tolist() == [True, False, False, True, False]
    assert witness.entry_block.tolist() == [True, True, True, False, True]
    orders = pd.DataFrame(
        [
            {
                "stock": "600002.SH",
                "date": "2026-07-06",
                "signal_date": "2026-07-03",
                "side": "SELL",
                "filled_shares": 100,
                "limit_basis": "approximate_board_limit",
                "reason": "filled",
            }
        ]
    )
    checked, counts = er._orders(orders, witness, True)
    assert checked.filled_shares.iloc[0] == 100
    assert counts["unknown_fills"] == counts["unknown_exit_fills"] == counts["approximate_fills"] == 1
    with pytest.raises(ValueError):
        er._orders(orders.assign(side="BUY"), witness, True)
    with pytest.raises(ValueError):
        er._prepare(dict(original, frame=frame.assign(limit_up=False)), w, True)


@pytest.mark.parametrize("strict", [True, False])
def test_evidence_broker_and_seal(tape, tmp_path, strict):
    paths, doc = tape
    doc["run_id"] = HISTORY
    warnings = _warnings(pd.read_parquet(paths["market"]))
    scores = pd.read_parquet(paths["scores"])
    scores.loc[[3, 4], list(er.engine.ARMS)] = [0.98, 0.97]
    scores.to_parquet(paths["scores"], index=False)
    doc["files"]["scores"] = er.engine._sha(paths["scores"])
    er.write_json(tmp_path / HISTORY / "reports/history.json", doc)
    warnings.loc[28, "warning_open"] = "ST"
    warnings.loc[29, "available_at"] = warnings.date.iloc[29] + pd.Timedelta(hours=12)
    warnings.loc[5, "warning_close"] = "conflict"
    file = tmp_path / "warnings.parquet"
    warnings.to_parquet(file, index=False)
    identity = er.engine.strategy_id()
    result = er.build(doc, paths, file, strict=strict)
    assert er.engine.strategy_id() == identity
    assert all(er.engine._sha(path) == doc["files"][k] for k, path in paths.items())
    assert not result["verified"] and not result["promotion_allowed"] and not result["on_time"]
    assert result["research_only"] and result["sessions"] == 32 and result["cost_multiplier"] == 2
    assert result["provider_preclose_fills"] == 0 and result["proxy_preclose_fills"] > 0
    run = result["run_id"]
    assert er.summary(run, HISTORY) == result
    data = er.detail(run, HISTORY, "V3-04")
    json.dumps(data, allow_nan=False)
    orders = data["orders"]
    first = {o["stock"]: o for o in orders if o["signal_date"] == er.replay.FIRST}
    assert first["600000.SH"]["reason"] == "suspended" and first["600001.SH"]["reason"] == "no_open"
    if strict:
        assert result["variant"] == "E" and result["filtered_close_rows"] == 1
        assert first["600003.SH"]["reason"] == "warning_open_ST"
        assert first["600004.SH"]["reason"] == "warning_open_unknown"
        assert first["600004.SH"]["entry_veto"] and first["600004.SH"]["limit_basis"] == "entry_veto"
        assert "600005.SH" not in first and result["blocked_open"] >= 2
        assert all(
            o["warning_open"] == o["warning_close"] == "normal"
            for o in orders
            if o["side"] == "BUY" and o["filled_shares"]
        )
    else:
        assert result["variant"] == "D" and result["filtered_close_rows"] == result["blocked_open"] == 0
        assert first["600003.SH"]["filled_shares"] > 0 and first["600003.SH"]["limit_pct_used"] == 0.05
        assert first["600004.SH"]["filled_shares"] > 0 and first["600004.SH"]["open_warning_url"] is None
        assert result["unknown_fills"] >= 1 and not data["metrics"]["verified"]
    (tmp_path / run / er.INPUTS["warnings"]).write_bytes(b"tampered")
    with pytest.raises(ValueError):
        er.summary(run, HISTORY)


def test_no_evidence_never_inherits_or_validates_an_empty_strategy(tape, tmp_path):
    paths, doc = tape
    doc["run_id"] = HISTORY
    er.write_json(tmp_path / HISTORY / "reports/history.json", doc)
    file = tmp_path / "empty.parquet"
    _warnings(pd.read_parquet(paths["market"]).iloc[:0]).to_parquet(file, index=False)
    result = er.build(doc, paths, file, strict=True)
    assert result["filtered_close_rows"] == 798
    for arm in result["arms"]:
        assert not arm["verified"] and arm["trades"] == 0
        data = er.detail(result["run_id"], HISTORY, arm["id"])
        assert not data["orders"] and not data["trades"]
