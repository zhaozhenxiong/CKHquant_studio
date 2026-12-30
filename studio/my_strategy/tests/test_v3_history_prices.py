"""Isolated unadjusted Tencent/KLC agreement, precision and receipt checks."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench import v3_history_prices as hp

STOCK = "002371.SZ"
DAY = "2026-06-01"
BAR = [DAY, "9.8", "10", "10.5", "9.7", "50.00", {}, "1.03", "5.00"]


def _ref():
    return pd.DataFrame(
        [
            {
                "stock": STOCK,
                "date": pd.Timestamp(DAY),
                "reason": "price",
                "ref_open": 9.8,
                "ref_close": 10.0,
                "ref_high": 10.5,
                "ref_low": 9.7,
                "ref_volume": 4950,
                "ref_amount": 50050,
            }
        ]
    )


def _raw(day_key="day"):
    return json.dumps({"code": 0, "data": {"sz002371": {day_key: [BAR]}}}).encode()


def test_pending_order_prefers_pure_recent_conflicts_and_excludes_received_tickers():
    rows = pd.DataFrame(
        {
            "stock": [STOCK, "001002.SZ", "001002.SZ", "600111.SH", "600222.SH"],
            "date": pd.to_datetime([DAY, DAY, "2026-05-20", "2025-06-01", DAY]),
            "reason": ["price", "price", "no_raw", "price", "price"],
        }
    )
    queue = hp._queue(rows, {"600222.SH"})
    assert list(queue.index) == [STOCK, "600111.SH", "001002.SZ"]
    assert queue.loc["001002.SZ", "rows"] == 1
    with pytest.raises(ValueError):
        hp._queue(pd.concat([rows, rows]), set())


def test_provider_identity_unadjusted_key_and_payload_digest_required():
    def doc(key):
        raw = _raw(key)
        return {
            "stock": STOCK,
            "params": hp._params(STOCK, DAY, DAY),
            "status": 200,
            "url": hp.URL,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "text": raw.decode(),
        }

    assert hp._bars(doc("day"), STOCK, DAY, DAY) == [BAR]
    for modified in [
        doc("qfqday"),
        dict(doc("day"), stock="000001.SZ"),
        dict(doc("day"), sha256=""),
        dict(doc("day"), params={"param": "adjusted"}),
    ]:
        with pytest.raises(ValueError):
            hp._bars(modified, STOCK, DAY, DAY)
    with pytest.raises(RuntimeError):
        hp._bars(dict(doc("day"), status=403), STOCK, DAY, DAY)


def test_unrounded_reference_remains_separate_from_hand_and_amount_units():
    found = hp._extract(STOCK, [BAR, ["2026-06-02"]], {DAY}, "digest")
    assert len(found) == 1 and found[0]["volume"] == 5000 and found[0]["amount"] == 50000
    row = hp._compare(found, _ref()).iloc[0]
    assert row.precision_match and not row.volume_exact and not row.amount_exact
    assert not hp._compare(found, _ref().assign(ref_volume=4949)).precision_match.any()
    assert not hp._compare(found, _ref().assign(ref_amount=50051)).precision_match.any()
    assert not hp._compare(found, _ref().assign(ref_open=9.81)).precision_match.any()
    missing = hp._extract(STOCK, [BAR[:6]], {DAY}, "digest")
    assert np.isnan(missing[0]["amount"]) and not hp._compare(missing, _ref()).precision_match.any()
    for stock in ("688008.SH", "689009.SH"):
        bar = hp._extract(stock, [BAR], {DAY}, "digest")[0]
        assert bar["volume"] == 50 and bar["volume_step"] == 1
    with pytest.raises(ValueError):
        hp._extract(STOCK, [BAR, BAR], {DAY}, "digest")
    with pytest.raises(ValueError):
        hp._compare(found, _ref().assign(reason="no_raw"))


def test_reuse_combined_ticker_freeze_and_content_verification(tmp_path, monkeypatch):
    capture, quotes, dest = tmp_path / "capture", tmp_path / "quotes", tmp_path / "prices"
    earlier = "2026-05-29"
    ref = pd.concat([_ref(), _ref().assign(reason="invalid", date=pd.Timestamp(earlier))], ignore_index=True)
    hp._write(capture / "disputes.parquet", ref)
    hp._write(
        capture / "capture.json", {"files": {"disputes.parquet": hp._sha(capture / "disputes.parquet")}}
    )
    hp._write(quotes / "missing.parquet", ref[[*hp.KEYS, "reason"]])
    hp._write(quotes / "manifest.json", {"sha256": {"missing.parquet": hp._sha(quotes / "missing.parquet")}})
    calls = []

    def get(self, url, *, params, **kwargs):
        assert not self.trust_env and url == hp.URL and params["param"].endswith(",640,")
        calls.append(url)
        data = json.loads(_raw())
        data["data"]["sz002371"]["day"].append([earlier, *BAR[1:]])
        return SimpleNamespace(content=json.dumps(data).encode(), status_code=200)

    monkeypatch.setattr(hp.requests.Session, "get", get)
    monkeypatch.setattr(hp, "INTERVAL", 0)
    hp.fetch(tmp_path)
    hp.fetch(tmp_path, invalid=True)
    result = hp.assemble(tmp_path)
    assert result["complete"] and result["by_reason"] == {"price": 1, "invalid": 1}
    hp.fetch(tmp_path)
    assert hp.assemble(tmp_path) == result and len(calls) == 1
    next((dest / "raw").glob("*.json.gz")).write_bytes(b"altered")
    with pytest.raises(ValueError):
        hp.assemble(tmp_path)
