"""Synthetic issuer records isolate decision checks from the trading and market stores."""

import json

import pandas as pd
import pytest

from my_strategy.research_workbench import v3_evidence_status as ev

STOCK = "000001.SZ"


def frames():
    clock = pd.date_range("2025-03-03", periods=5)
    target = pd.DataFrame({"stock": STOCK, "date": clock})
    roster = pd.DataFrame({"stock": [STOCK], "list_date": [clock[0]], "delist_date": [clock[-1]]})
    interval = pd.DataFrame(
        {"stock": [STOCK], "start": [clock[1]], "until": [clock[-1]], "rule": ["mandatory_no_exit"]}
    )
    return target, interval, roster, target.iloc[:0]


def test_anchor_excludes_pre_halt_and_delisting_date():
    cases = frames()
    evidence = ev.match(*cases)
    assert evidence.date.tolist() == cases[0].date.tolist()[1:4]


def test_no_inference_from_delisting_alone(tmp_path):
    with pytest.raises(ValueError, match="不完整"):
        ev._interval({"stock": STOCK, "rule": "mandatory_no_exit", "documents": {"delist": {}}}, tmp_path, {})


@pytest.mark.parametrize("issue", ["duplicate", "price", "early", "later", "overlap"])
def test_invalid_intervals(issue):
    target, interval, roster, positive = frames()
    if issue == "duplicate":
        target = pd.concat([target, target])
    elif issue == "price":
        positive = target.iloc[[2]]
    elif issue == "early":
        interval["until"] -= pd.Timedelta(days=1)
    elif issue == "later":
        interval["until"] += pd.Timedelta(days=1)
    else:
        interval = pd.concat([interval, interval])
    with pytest.raises(ValueError):
        ev.match(target, interval, roster, positive)


def notice(dest):
    folder = dest / "raw/notices"
    folder.mkdir(parents=True)
    f = folder / "000001_20250303_9f0aa121.pdf"
    f.write_bytes(b"%PDF synthetic")
    info = {
        "stock": STOCK,
        "source_url": "https://disc.static.szse.cn/disc/sample/9f0aa121.PDF",
        "date": "2025-03-03",
        "sha256": ev._sha(f),
        "annId": 101,
        "status": 200,
    }
    m = f.with_suffix(".json")
    m.write_text(json.dumps(info))
    doc = {"annId": 101, "sha256": info["sha256"], "metadata_sha256": ev._sha(m), "file": f.name}
    return {
        "stock": STOCK,
        "rule": "one_session",
        "documents": {"halt": doc},
        "start": "2025-03-03",
        "until": "2025-03-04",
    }, f


def test_original_changes_or_unconfirmed_extension_rejected(tmp_path):
    item, path = notice(tmp_path)
    hashes = {}
    assert ev._interval(item, tmp_path, hashes)["source_sha256"] == ev._sha(path)
    assert len(hashes) == 2
    with pytest.raises(ValueError, match="停牌边界"):
        ev._interval(item | {"until": "2025-03-05"}, tmp_path, {})
    path.write_bytes(b"replaced")
    with pytest.raises(ValueError, match="原件"):
        ev._interval(item, tmp_path, {})


def test_publish_counts_unresolved_and_does_not_claim_point_in_time(tmp_path, monkeypatch):
    target, _, roster, positive = frames()
    item, _ = notice(tmp_path)
    (tmp_path / "review.json").write_text(json.dumps([item]))
    monkeypatch.setattr(ev, "_inputs", lambda history: (target, roster, positive, {}))
    result = ev.build(tmp_path, tmp_path)
    assert result["confirmed"] == 1 and result["missing"] == 4
    assert result["research_only"] and not result["execution_allowed"] and not result["point_in_time"]
    assert result["files"]["status.parquet"] == ev._sha(tmp_path / "status.parquet")
    assert pd.read_parquet(tmp_path / "status.parquet").columns.tolist() == ev.STATUS
