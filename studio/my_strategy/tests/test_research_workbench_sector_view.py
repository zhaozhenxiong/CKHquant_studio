import pandas as pd
import pytest

from my_strategy.core.run_context import stable_hash
from my_strategy.research_workbench import expert_replay, expert_sector_view, expert_tail_replay, latent_api
from my_strategy.research_workbench.runner import write_json


@pytest.fixture
def replay_archive(tmp_path, monkeypatch):
    monkeypatch.setattr(latent_api, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(expert_sector_view, "ARTIFACT_ROOT", tmp_path)
    parent = latent_api._run_folder("verified-run")
    prefix = "full_pool_normal"
    report = {
        "run": {"run_id": parent.name, "task": expert_replay.TASK},
        "mode": "expert_watchlist",
        "source": {"cost": "normal"},
        "accounts": {"full_pool": {"ledger_run_id": parent.name, "downloads": {
            name: f"/api/expert/replays/{parent.name}/downloads/custom--{prefix}_{name}.parquet"
            for name in ("daily", "selection_candidates", "sector_candidate_daily")
        }}},
    }
    write_json(parent / "status.json", {"status": "completed"})
    write_json(parent / "reports" / expert_replay.REPORT, report)
    write_json(parent / "data_snapshots" / "source_references.json", {"source_run_id": "frozen"})
    ledgers = parent / "backtests" / "custom"
    ledgers.mkdir(parents=True)
    for name in report["accounts"]["full_pool"]["downloads"]:
        pd.DataFrame({"date": ["2026-12-02"], "run_id": [parent.name]}).to_parquet(ledgers / f"{prefix}_{name}.parquet")
    return parent, report, prefix


def _publish(replay_archive, *, view="capco"):
    parent, report, prefix = replay_archive
    files, ledger = expert_sector_view._parent_paths(parent, report, prefix)
    binding = {"run_id": parent.name, "account": "full_pool", "ledger_run_id": ledger, "cost": "normal",
               "view": view, "parent_files": expert_sector_view._file_hashes(files)}
    view_id = stable_hash(binding)
    root = expert_sector_view._view_root(parent, "normal", view)
    published = root / view_id
    outputs = {}
    for name in expert_sector_view._output_names(view):
        path = published / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"published artifact")
        outputs[name] = path
    manifest = published / "manifest.json"
    write_json(manifest, {"schema": expert_sector_view._SCHEMA, "view_id": view_id, "binding": binding,
                          "files": expert_sector_view._file_hashes(outputs)})
    write_json(root / "current.json", {"view_id": view_id, "manifest_sha256": expert_replay._sha(manifest)})
    return published


def test_unpublished_view_remains_absent(replay_archive):
    parent, report, prefix = replay_archive
    assert expert_sector_view.resolve_sector_view(parent, report, prefix, view="capco") is None
    assert not expert_sector_view._view_root(parent, "normal", "capco").exists()


@pytest.mark.parametrize(("view", "tampered", "reason"), [
    ("capco", "parent_report", "原回测或账户账本不一致"),
    ("capco", "parent_status", "已完成且带封存身份"),
    ("capco", "parent_ledger", "原回测或账户账本不一致"),
    ("capco", "manifest", "清单哈希不一致"),
    ("ths_verified", "native_candidates", "工件哈希不一致"),
])
def test_published_view_rejects_changed_evidence(replay_archive, view, tampered, reason):
    parent, report, prefix = replay_archive
    published = _publish(replay_archive, view=view)
    assert expert_sector_view.resolve_sector_view(parent, report, prefix, view=view) == published
    if tampered == "parent_status":
        write_json(parent / "status.json", {"status": "failed"})
    else:
        changed = {
            "parent_report": parent / "reports" / expert_replay.REPORT,
            "parent_ledger": parent / "backtests" / "custom" / f"{prefix}_selection_candidates.parquet",
            "manifest": published / "manifest.json",
            "native_candidates": published / "features" / "sector_selection_candidates.parquet",
        }[tampered]
        changed.write_bytes(changed.read_bytes() + b"changed")
    with pytest.raises(ValueError, match=reason):
        expert_sector_view.resolve_sector_view(parent, report, prefix, view=view)


def test_pinned_market_uses_the_parent_revision(tmp_path, monkeypatch):
    monkeypatch.setattr(expert_tail_replay, "DATA_ROOT", tmp_path)
    names = ("raw_db", "benchmark", "calendar", "hfq", "execution_reference", "tail_manifest", "roster", "classification")
    revision = {}
    for name in names:
        path = tmp_path / name
        path.write_bytes(name.encode())
        revision[name] = {"path": str(path), "sha256": expert_replay._sha(path)}

    paths = expert_tail_replay._pinned_market_paths(revision)
    assert paths["hfq"] == tmp_path / "hfq"
    paths["hfq"].write_bytes(b"latest content at the pinned path")
    with pytest.raises(ValueError, match="封存哈希不符：hfq"):
        expert_tail_replay._pinned_market_paths(revision)


def test_rebuilt_benchmark_supplies_frozen_warmup_without_future_rows(tmp_path):
    files = {name: tmp_path / name for name in ("panel.parquet", "benchmark.parquet", "roster.parquet")}
    dates = pd.to_datetime(["2026-11-30", "2026-12-01", "2026-12-02", "2026-12-03"])
    pd.DataFrame({"date": dates, "close": [100, 101, 102, 103]}).to_parquet(files["benchmark.parquet"])
    pd.DataFrame({"stock": ["600000.SH"]}).to_parquet(files["roster.parquet"])
    pd.DataFrame({
        "date": dates, "stock": "600000.SH", "industry": "J66",
        "open": 10, "high": 11, "low": 9, "close": 10, "amount": 100, "turnover": 0.01,
    }).to_parquet(files["panel.parquet"])

    market, benchmark = expert_tail_replay.rebuild_market_panel(files, ("2026-12-01", "2026-12-02"), None)

    assert market["date"].tolist() == dates[1:3].tolist()
    assert benchmark.index.tolist() == dates[:3].tolist()
    assert benchmark.tolist() == [100, 101, 102]
