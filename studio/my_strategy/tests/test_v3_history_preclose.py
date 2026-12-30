"""No network, no account or production archive. Check ex-date reference provenance and scope."""

import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench import v3_history_preclose as pc


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(pc.dd, "ARCHIVE", tmp_path / "archive")
    monkeypatch.setattr(pc.dd, "UPDATE", tmp_path / "update")
    base = pc.dd.ARCHIVE / "hfq-market/sina_klc_market_reference.parquet"
    tail = pc.dd.UPDATE / "hfq-tail/versions/original/tail_execution_reference.parquet"
    base.parent.mkdir(parents=True)
    tail.parent.mkdir(parents=True)
    meta = tail.parent / "manifest.json"
    meta.write_text('{"record":"original"}', encoding="utf8")
    later = tail.parent.parent / "updated"
    later.mkdir()
    (later / meta.name).write_text('{"record":"updated"}', encoding="utf8")
    reference = pd.DataFrame(
        {
            "stock": "600352.SH",
            "date": pd.to_datetime(["2026-06-18", "2026-11-20", "2026-11-23", "2026-11-24"]),
            "open": 11.8,
            "high": 12.05,
            "low": 10.91,
            "close": 10.96,
            "volume": 102751448,
            "amount": 1163177223.0,
            "preclose": [11.86, 12.0, 13.0, 14.0],
            "source": "sina_klc_reported",
        }
    )
    reference.iloc[:2].to_parquet(base, index=False)
    recent = reference.iloc[2:].assign(
        available_at=["2026-11-23T15:59:59+00:00", "2026-11-24T16:00:00+00:00"]
    )
    recent.to_parquet(tail, index=False)
    recent.assign(preclose=99.0).to_parquet(later / tail.name, index=False)
    bars = reference.drop(columns=["preclose", "source"]).rename(
        columns={k: "trade_" + k for k in pc.dd.PRICES}
    )
    bars = bars.assign(
        history_repaired=True,
        has_trade_price=True,
        reference_verified=True,
        market_status=None,
        suspended=False,
        provider_preclose=np.nan,
    )
    bars.index = [8, 19, 6, 25]
    manifest = {
        "first": "2026-05-25",
        "last": "2026-12-28",
        "identity": {
            "files": {
                "reference": pc.dd.sha(base),
                "reference_tail": pc.dd.sha(tail),
                "manifest": pc.dd.sha(meta),
            }
        },
    }
    return bars, manifest, base


def test_exact_capture_and_shanghai_cutoff_without_backdating(fixture):
    bars, manifest, _ = fixture
    result = pc.apply(bars, manifest)
    assert result.provider_preclose.iloc[:3].tolist() == [11.86, 12.0, 13.0]
    assert pd.isna(result.provider_preclose.iloc[3])
    assert bars.provider_preclose.isna().all()
    pd.testing.assert_frame_equal(
        bars.drop(columns="provider_preclose"), result.drop(columns="provider_preclose")
    )
    pd.testing.assert_frame_equal(result, pc.apply(result, manifest))


@pytest.mark.parametrize(
    "field,bad",
    [
        ("history_repaired", False),
        ("reference_verified", False),
        ("has_trade_price", False),
        ("market_status", "delisted"),
        ("suspended", True),
        ("trade_open", 11.81),
        ("volume", 102751449),
        ("amount", 1163177224.0),
        ("stock", "600353.SH"),
        ("date", pd.Timestamp("2026-06-17")),
    ],
)
def test_unrelated_rows_and_existing_values_never_change(fixture, field, bad):
    bars, manifest, _ = fixture
    bars.at[8, field] = bad
    bars.at[19, "provider_preclose"] = 9.0
    result = pc.apply(bars, manifest)
    assert pd.isna(result.at[8, "provider_preclose"])
    assert result.at[19, "provider_preclose"] == 9.0


@pytest.mark.parametrize("key", ["reference", "reference_tail", "manifest"])
def test_wrong_archive_hash_rejected(fixture, key):
    bars, manifest, _ = fixture
    manifest["identity"]["files"][key] = "0" * 64
    with pytest.raises(ValueError):
        pc.apply(bars, manifest)


def test_mismatched_provider_and_duplicate_rows(fixture):
    bars, manifest, base = fixture
    frame = pd.read_parquet(base)
    frame.assign(source="other").to_parquet(base, index=False)
    manifest["identity"]["files"]["reference"] = pc.dd.sha(base)
    assert pc.apply(bars, manifest).provider_preclose.iloc[:2].isna().all()
    pd.concat([frame, frame]).to_parquet(base, index=False)
    manifest["identity"]["files"]["reference"] = pc.dd.sha(base)
    with pytest.raises(ValueError):
        pc.apply(bars, manifest)
