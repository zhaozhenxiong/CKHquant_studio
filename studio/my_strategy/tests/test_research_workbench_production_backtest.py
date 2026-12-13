"""The backtest view follows the verified registry and replays pinned ledgers."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
import pytest

from my_strategy.model_registry.schema import ModelEntry
from my_strategy.research_workbench import expert_api, production_backtest as backtest


class Registry:
    def __init__(self, entries=()):
        self.models = list(entries)

    def champion(self, kind):
        return next((row for row in self.entries(kind) if row.stage == "champion"), None)

    def entries(self, kind):
        return [row for row in self.models if row.kind == kind]


@pytest.fixture(autouse=True)
def legacy_registry_without_lifecycle_aliases(monkeypatch):
    """These archive fixtures predate the independently tested SQLite aliases."""
    from my_strategy.research_workbench import expert_lifecycle
    from my_strategy.model_registry import strategy_lifecycle

    monkeypatch.setattr(expert_lifecycle, "resolve_backtest", lambda *args, **kwargs: None)
    monkeypatch.setattr(strategy_lifecycle, "resolve", lambda *args, **kwargs: None)


def test_pinned_archive_links_the_shared_production_identity(monkeypatch):
    from my_strategy.model_registry import strategy_lifecycle

    monkeypatch.setattr(strategy_lifecycle, "resolve", lambda *args: {"package_id": "f" * 64, "label": "shared"})
    assert backtest._production_link(Registry()) == {"production_model": {"model_id": "f" * 64, "label": "shared"}}


@pytest.fixture
def archive(tmp_path, monkeypatch):
    run_id = "verified-rag-fusion"
    folder = tmp_path / run_id
    path = folder / "reports" / backtest.fusion_study.REPORT
    path.parent.mkdir(parents=True)
    report = {"sessions": 4, "scope": [f"stock{i}" for i in range(120)], "artifacts": [],
              "input_evidence": {"folds": []}, "baseline": {}, "development": {"D10": {"costs": {}}}}
    folds = {"oos_1": ["2026-01-09", "2026-01-12"], "oos_2": ["2026-03-02", "2026-03-03"]}
    for number, (fold, days) in enumerate(folds.items()):
        report["input_evidence"]["folds"].append({"fold": fold, "start": days[0], "end": days[-1], "sessions": 2})
        for cost in ("normal", "double"):
            for policy, value in {"A": -.05, "D10": .03}.items():
                relative = f"backtests/{fold}/{policy}-{cost}-daily.parquet"
                target = folder / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                delta = value if cost == "double" else value + .01
                move = [0., delta if number else delta / 2.]
                equity = 1000. * np.cumprod([1. + change for change in move])
                pd.DataFrame({"run_id": run_id, "date": days, "equity": equity, "net_return": move,
                              "benchmark": [1000., 1010.], "fees": [0., 2.], "modeled_slippage_paid": [0., 4.],
                              "turnover": [0., .1], "market_value": [0., 0.]}).to_parquet(target)
                report["artifacts"].append({"path": relative, "sha256": sha256(target.read_bytes()).hexdigest()})
    for cost in ("normal", "double"):
        for value, target in [(-.05, report["baseline"]), (.03, report["development"]["D10"]["costs"])]:
            delta = value if cost == "double" else value + .01
            net = (1. + delta / 2.) * (1. + delta) - 1.
            target[cost] = {"sessions": 4, "net_return": net, "max_drawdown": min(0., net)}
    path.write_text(json.dumps(report), encoding="utf-8")
    entry = ModelEntry("ac0b000000000000", "test D10", backtest.fusion_release.KIND, "champion", run_id, str(folder),
                       str(path), params={"development_report_sha256": sha256(path.read_bytes()).hexdigest()})
    monkeypatch.setattr(backtest.fusion_study, "study_folder", lambda run: tmp_path / run)
    monkeypatch.setattr(backtest.fusion_study, "load_development_report", lambda run, verify_artifacts: report)
    monkeypatch.setattr(backtest.fusion_release, "verify_release", lambda entry: {"sessions": 4, "winner": "D10"})
    monkeypatch.setattr(backtest.expert_joint_evolution, "_state", lambda: {
        "enabled": False, "rag_round_enabled": False, "promotion_enabled": True,
    })
    return entry, folder


def test_current_and_pinned_different_registry_states(monkeypatch, archive):
    entry, _ = archive
    registry = Registry((entry,))
    monkeypatch.setattr(backtest, "current_strategy", lambda registry: {"label": "Expert baseline"})
    assert backtest.current_model(registry)["model_id"] == entry.model_id
    entry.stage = "retired"
    assert backtest.current_model(registry)["kind"] == "expert"
    result = backtest.view(entry.model_id, "double", registry)
    assert result["status"] == "archived"
    entry.stage = "candidate"
    with pytest.raises(backtest.latent_api.RouteError, match="没有此已发布"):
        backtest.view(entry.model_id, "double", registry)


def test_frozen_equity_and_benchmark_compound_across_folds(archive):
    entry, _ = archive
    report = backtest.view(entry.model_id, "double", Registry((entry,)))
    assert report["sessions"] == 4
    assert report["policy_id"] == "D10"
    assert report["metrics"]["candidate"]["net_return"] == pytest.approx(1.015 * 1.03 - 1.)
    assert report["metrics"]["baseline"]["max_drawdown"] == pytest.approx(.975 * .95 - 1.)
    assert report["metrics"]["benchmark"]["net_return"] == pytest.approx(1.01 ** 2 - 1.)
    assert report["metrics"]["candidate"]["fees"] == 4.
    assert report["metrics"]["candidate"]["slippage"] == 8.
    assert report["metrics"]["candidate"]["turnover"] == pytest.approx(.2)
    assert report["performance"]["series"][0]["points"][-1]["date"] == "2026-03-03"
    assert len(report["downloads"]) == 16


def test_corrupt_registered_artifact_does_not_load(archive):
    entry, folder = archive
    daily = folder / "backtests/oos_1/D10-double-daily.parquet"
    daily.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="摘要"):
        backtest.view(entry.model_id, "double", Registry((entry,)))


def test_unverified_champion_is_explicitly_unavailable(monkeypatch, archive):
    entry, _ = archive
    entry.params = {}
    monkeypatch.setattr(backtest, "default_registry", lambda: Registry((entry,)))
    result = []

    class Handler:
        def _json(self, code, payload):
            result.append((code, payload))

    assert expert_api.handle_get(Handler(), "/api/expert/backtest-model")
    assert result[0][0] == 503
    assert result[0][1]["code"] == "backtest_production_unverified"


def test_unknown_and_duplicate_query_values_are_rejected():
    result = []

    class Handler:
        def _json(self, code, payload):
            result.append(code)

    assert expert_api.handle_get(Handler(), "/api/expert/backtest-archive", "model_id=a&cost=double&cost=normal")
    assert expert_api.handle_get(Handler(), "/api/expert/backtest-archive/download", "model_id=a&cost=normal&path=../")
    assert result == [400, 400]


def test_explicit_lifecycle_lane_is_resolved_before_legacy_priority(monkeypatch, archive):
    from my_strategy.research_workbench import expert_lifecycle

    entry, _ = archive
    registry = Registry((entry,))
    production = {"kind": "expert", "model_id": "native-production", "source_run_id": "frozen-expert"}
    selected = {"kind": "archived_rag", "model_id": "1234567890abcdef", "status": "candidate"}
    calls = []

    def resolve(selection, *, registry):
        calls.append(selection)
        return production if selection == "production" else selected

    monkeypatch.setattr(expert_lifecycle, "resolve_backtest", resolve)
    assert backtest.current_model(registry, selection="production")["model_id"] == production["model_id"]
    assert backtest.current_model(registry)["model_id"] == selected["model_id"]
    assert calls == ["production", "research_best"]


def test_legacy_production_selection_uses_actual_expert_lane(monkeypatch, archive):
    from my_strategy.research_workbench import expert_lifecycle

    entry, _ = archive
    monkeypatch.setattr(expert_lifecycle, "resolve_backtest", lambda *args, **kwargs: None)
    monkeypatch.setattr(backtest, "current_strategy", lambda registry: {"model_id": "native", "label": "线上专家"})
    assert backtest.current_model(Registry((entry,)), selection="production")["model_id"] == "native"


def test_pinned_replay_does_not_follow_a_later_alias(monkeypatch, archive):
    from my_strategy.research_workbench import expert_lifecycle

    entry, _ = archive
    entry.stage = "retired"

    def unexpected(*args, **kwargs):
        raise AssertionError("固定版本不得重新解析生产别名")

    monkeypatch.setattr(expert_lifecycle, "resolve_backtest", unexpected)
    selected = backtest.current_model(Registry((entry,)), model_id=entry.model_id)
    assert selected["selection"] == "pinned"
    assert selected["model_id"] == entry.model_id
    assert selected["status"] == "archived"
    with pytest.raises(backtest.latent_api.RouteError, match="请选择"):
        backtest.current_model(Registry(), selection="latest-file")



@pytest.mark.parametrize("rotation", [None, {"rotation_batches": 4, "locked_band": .02}])
def test_full_prospective_champion_takes_priority_and_pins_its_real_comparator(tmp_path, monkeypatch, archive, rotation):
    old, _ = archive
    days = ["2026-12-10", "2026-12-11"]
    run_id = "prospective-full-rag"
    folder = tmp_path / run_id
    label = "已验收的上一版全量 RAG"
    report = {"schema": backtest.full_release.CONFIRMATION_SCHEMA, "scope_count": 3984,
              "incumbent": {"label": label}, "artifacts": [], "selected": {}, "baseline": {}}
    if rotation:
        report["candidate"] = {"rotation": rotation, "rotation_expert": {"sha256": "a" * 64}}
    for arm, value in (("selected", .02), ("baseline", -.03)):
        daily_path = f"backtests/confirmation/{arm}/double/daily.parquet"
        full_path = folder / daily_path
        full_path.parent.mkdir(parents=True)
        pd.DataFrame({"run_id": run_id, "date": days, "equity": [1000., 1000. * (1 + value)],
                      "net_return": [0., value], "benchmark": [1000., 1010.], **dict.fromkeys(
                          ["fees", "modeled_slippage_paid", "turnover", "market_value"], 0.)}).to_parquet(full_path)
        report["artifacts"].append({"path": daily_path, "sha256": sha256(full_path.read_bytes()).hexdigest()})
        report[arm]["double"] = {"total_return": value, "max_drawdown": min(0, value)}
    report_path = folder / backtest.full_release.CONFIRMATION_REPORT
    report_path.parent.mkdir()
    report_path.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    entry = ModelEntry("abc0000000000000", "full", backtest.full_release.KIND, "champion", run_id, str(folder),
                       str(report_path), params={"confirmation_schema": report["schema"], "model_version": "a" * 64,
                       "selection": {"rag_weight_pct": 5 if rotation else 10},
                       "comparison_sha256": sha256(report_path.read_bytes()).hexdigest()})
    monkeypatch.setattr(backtest.latent_api, "_run_folder", lambda run: tmp_path / run)
    monkeypatch.setattr(backtest.full_release, "verify_release", lambda entry: {
        "start": days[0], "end": days[-1], "sessions": len(days)})
    registry = Registry((old, entry))
    assert backtest.current_model(registry)["model_id"] == entry.model_id
    result = backtest.view(entry.model_id, "double", registry)
    assert result["scope_count"] == 3984
    assert result.get("rotation") == rotation
    assert result["label"] == ("P7 四批容差 2 点 · RAG 5%" if rotation else "RAG · 全量融合（10%）")
    assert result["replay_basis"] == "prospective_frozen_ledgers"
    assert result["performance"]["series"][1]["label"] == label
    assert result["metrics"]["candidate"]["net_return"] == pytest.approx(.02)
    entry.stage = "retired"
    assert backtest.current_model(registry)["model_id"] == old.model_id
    assert backtest.view(entry.model_id, "double", registry)["status"] == "archived"



@pytest.fixture
def rehearsal(tmp_path, monkeypatch):
    sessions = ["2026-11-23", "2026-11-24"]
    identifiers = ["latest-unrelated", "active-rehearsal"]
    reports = {}
    for run_id, round_id in zip(identifiers, ("different-round", "active-round"), strict=True):
        report = {
            "schema": backtest.confirmation.SCHEMA, "mode": "historical_rehearsal",
            "run_id": run_id, "round_id": round_id, "scope_count": 3902,
            "start": sessions[0], "end": sessions[-1], "sessions": 2,
            "candidate": {"params": {"rag_weight_pct": 5}}, "incumbent": {"label": "实际线上 68/32"},
            "frozen_selection_sha256": "a" * 64, "artifacts": [], "selected": {}, "baseline": {},
        }
        folder = tmp_path / run_id
        for arm, value in (("selected", -.002), ("baseline", -.004)):
            for cost in ("double", "normal"):
                delta = value if cost == "double" else value + .001
                relative = f"backtests/confirmation/{arm}/{cost}/daily.parquet"
                file = folder / relative
                file.parent.mkdir(parents=True)
                pd.DataFrame({"run_id": run_id, "date": sessions, "equity": [1000., 1000. * (1 + delta)],
                              "net_return": [0., delta], "benchmark": [1000., 1010.], **dict.fromkeys(
                                  ["fees", "modeled_slippage_paid", "turnover", "market_value"], 0.)}).to_parquet(file)
                report["artifacts"].append({"path": relative, "sha256": sha256(file.read_bytes()).hexdigest()})
                report[arm][cost] = {"total_return": delta, "max_drawdown": min(0, delta)}
        file = folder / backtest.confirmation.REPORT
        file.parent.mkdir()
        file.write_text(json.dumps(report), encoding="utf-8")
        reports[run_id] = report
    monkeypatch.setattr(backtest.latent_api, "_run_folder", lambda run: tmp_path / run)
    monkeypatch.setattr(backtest.confirmation, "rehearsal_ids", lambda: identifiers)
    monkeypatch.setattr(backtest.confirmation, "verified_rehearsal", lambda run: reports[run])
    return reports["active-rehearsal"]


def test_p7_rehearsal_discloses_the_verified_rotation_and_rejects_missing_expert(rehearsal):
    options = {"rotation_batches": 4, "locked_band": .02}
    rehearsal["candidate"].update(rotation=options, rotation_expert={"sha256": "a" * 64})
    info = backtest._rehearsal_archive(rehearsal, Registry()).metadata
    assert info["rotation"] == options
    assert "P7 四批容差 2 点" in info["label"] and "RAG 5%" in info["label"]
    del rehearsal["candidate"]["rotation_expert"]
    with pytest.raises(ValueError):
        backtest._rehearsal_archive(rehearsal, Registry())


def test_active_round_supersedes_d10_and_its_replay_stays_pinned(monkeypatch, archive, rehearsal):
    old, _ = archive
    registry = Registry((old,))
    state = {"enabled": True, "rag_round_enabled": True, "promotion_enabled": True,
             "rag_round": {"round_id": rehearsal["round_id"], "status": "waiting"}}
    monkeypatch.setattr(backtest.expert_joint_evolution, "_state", lambda: state)
    selected = backtest.current_model(registry)
    assert selected["run_id"] == rehearsal["run_id"]
    assert selected["status"] == "candidate"
    assert selected["default_cost"] == "double"
    assert selected["confirmation_status"] == "waiting"
    assert selected["production_model"] == {"model_id": old.model_id, "label": "RAG · D10"}
    pinned = selected["model_id"]
    assert backtest.view(pinned, "double", registry)["metrics"]["candidate"]["net_return"] == pytest.approx(-.002)
    assert backtest.view(pinned, "normal", registry)["metrics"]["baseline"]["net_return"] == pytest.approx(-.003)

    state["replay_round_id"] = state["rag_round"]["round_id"]
    state["rag_round"]["round_id"] = "next-round-without-replay"
    assert backtest.current_model(registry)["model_id"] == pinned
    state["rag_round_enabled"] = False
    state["enabled"] = False
    assert backtest.current_model(registry)["model_id"] == pinned
    assert backtest.view(pinned, "double", registry)["replay_basis"] == "historical_training_replay"
    assert backtest.view(old.model_id, "normal", registry)["status"] == "approved"
    monkeypatch.setattr(backtest, "default_registry", lambda: registry)
    assert backtest.download(pinned, "double", "confirmation", "candidate", "daily").is_file()


def test_broadest_verified_active_rehearsal_wins_and_short_archive_stays_pinned(monkeypatch, archive, rehearsal):
    old, _ = archive
    registry = Registry((old,))
    segments = [
        {"kind": "archived_oof", "start": "2025-03-03", "end": "2026-07-28", "sessions": 343},
        {"kind": "reconstructed_history", "start": "2026-07-29", "end": "2026-11-20", "sessions": 77},
        {"kind": "frozen_rehearsal", "start": "2026-11-23", "end": "2026-12-08", "sessions": 12},
    ]
    broad = {**rehearsal, "run_id": "extended", "start": "2025-03-03", "end": "2026-12-08",
             "sessions": 432, "segments": segments}
    newer_short = {**rehearsal, "run_id": "newer-short", "end": "2026-12-09"}
    broken = {**broad, "run_id": "broken", "sessions": 433}
    checked = []

    def verify(run_id):
        checked.append(run_id)
        if run_id == "broken":
            raise ValueError("账本验证失败")
        return {row["run_id"]: row for row in (broad, newer_short, rehearsal)}[run_id]

    monkeypatch.setattr(backtest.expert_joint_evolution, "_state", lambda: {
        "enabled": True, "rag_round_enabled": True, "promotion_enabled": True,
        "rag_round": {"round_id": rehearsal["round_id"], "status": "waiting"},
    })
    monkeypatch.setattr(backtest, "_rehearsals", lambda: iter([newer_short, broad, broken, rehearsal]))
    monkeypatch.setattr(backtest.confirmation, "verified_rehearsal", verify)

    current = backtest.current_model(registry)
    assert checked == ["broken", "extended"]
    assert current["run_id"] == "extended" and current["sessions"] == 432
    assert current["segments"] == segments
    pinned = backtest.view(backtest._rehearsal_id(rehearsal), "double", registry)
    assert pinned["run_id"] == rehearsal["run_id"] and pinned["sessions"] == 2


def test_active_rehearsal_requires_verified_artifacts(monkeypatch, archive, rehearsal):
    old, _ = archive
    monkeypatch.setattr(backtest.expert_joint_evolution, "_state", lambda: {
        "enabled": True, "rag_round_enabled": True, "promotion_enabled": True,
        "rag_round": {"round_id": rehearsal["round_id"]},
    })

    def invalid(run_id):
        raise ValueError("历史复验行情或评分文件摘要不一致。")

    monkeypatch.setattr(backtest.confirmation, "verified_rehearsal", invalid)
    registry = Registry((old,))
    assert backtest.current_model(registry)["model_id"] == old.model_id
    with pytest.raises(ValueError, match="摘要不一致"):
        backtest.view(backtest._rehearsal_id(rehearsal), "double", registry)


def test_historical_report_api_needs_verified_rehearsal(tmp_path, monkeypatch, rehearsal):
    monkeypatch.setattr(expert_api, "_folder", lambda run: tmp_path / run)
    results = []

    class Handler:
        def _json(self, code, payload):
            results.append((code, payload))

    api = "/api/expert/rag-rounds"
    assert expert_api.handle_get(Handler(), f"{api}/{rehearsal['run_id']}/rehearsal.json")
    assert expert_api.handle_get(Handler(), f"{api}/missing/rehearsal.json")
    assert results == [(200, rehearsal), (404, {
        "code": "rag_rehearsal_missing", "message": "没有此轮历史复验报告。",
    })]

def test_new_round_short_rehearsal_preserves_previous_complete_model(monkeypatch, archive, rehearsal):
    old, _ = archive
    broad = {**rehearsal, "run_id": "broad", "start": "2025-03-03", "sessions": 432}
    short = {**rehearsal, "run_id": "short", "round_id": "next-round", "sessions": 12}
    state = {"enabled": False, "rag_round_enabled": False, "promotion_enabled": True,
             "replay_round_id": rehearsal["round_id"], "rag_round": {"round_id": "next-round", "status": "waiting"}}
    monkeypatch.setattr(backtest.expert_joint_evolution, "_state", lambda: state)
    monkeypatch.setattr(backtest, "_rehearsals", lambda: iter([short,broad]))
    def resolved(saved, registry):
        return backtest.Archive(archive[1], saved | {"model_id":saved["run_id"]}, saved, True)
    monkeypatch.setattr(backtest, "_rehearsal_archive", resolved)
    registry=Registry((old,))
    assert backtest.current_model(registry)["model_id"]=="broad"
    short["start"],short["sessions"]="2025-03-03",435
    assert backtest.current_model(registry)["model_id"]=="short"
