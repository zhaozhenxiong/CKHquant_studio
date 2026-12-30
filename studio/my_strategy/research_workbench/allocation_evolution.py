"""Versioned allocation research selections and read-only workbench projection."""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd

from my_strategy.core.run_context import create_run_context, stable_hash
from . import allocation_study as study, latent_api, stock_score_v2 as frozen
from . import stock_score_v2_tail as daily, v2_center
from .allocation_inputs import DEV, completed, sha
from .data_update import SHANGHAI
from .evidence_build import _lock
from .runner import write_json

HOME = v2_center.CURRENT.parent / "allocation"
CURRENT = HOME / "current.json"
QUEUE = HOME / "queue.json"
MIN_SESSIONS, MIN_CYCLES = 60, 5


def _proof(root: Path, report: dict) -> dict:
    proof = report["proof"]
    path = v2_center._verified(root, "reports/" + proof["name"] + ".json", proof["sha256"])
    row = latent_api._read(path)
    if (row["plan"] != report["selected"]["params"] or row["cost"] != "double" or row["offset"] != 0
            or row["input_sha256"] != report["input_sha256"]
            or row["net_return"] != report["selected"]["net_return"]):
        raise ValueError("逐日持仓未对应入选组合。")
    return row


def validate(root: Path, report: dict) -> None:
    """Check both costs, the complete offset grid, pinned inputs, and all archived account proofs."""
    _, inputs, digest = completed(report["input_id"], "allocation-inputs")
    if (digest != report["input_sha256"] or inputs["development_sha256"] != report["development_sha256"]
            or inputs["development_id"] != report["development_id"] or report["code"] != study.implementation()
            or report["weights"] != study.grid.WEIGHTS or report["research_only"] is not True):
        raise ValueError("组合输入、代码或评分版本不匹配。")
    plans = {p["id"]: p for p in report["policies"]}
    expected = {(k, i, "double") for k, p in plans.items() for i in range(p["period"] // p["batches"])}
    expected.update((k, 0, "normal") for k in plans)
    rows = report["experiments"]
    if (len(plans) != report["trials"] or not expected.issubset({(r["id"], r["offset"], r["cost"]) for r in rows})
            or len({r["name"] for r in rows}) != len(rows)):
        raise ValueError("调仓起点或费用档没有完整覆盖。")
    for item in [*rows, report["proof"]]:
        path = v2_center._verified(root, f"reports/{item['name']}.json", item["sha256"])
        row = latent_api._read(path)
        if (any(row[k] != v for k, v in item.items() if k != "sha256")
                or row["input_sha256"] != digest or set(row["folds"]) != set(DEV)
                or (item["id"] in plans and row["plan"] != plans[item["id"]])):
            raise ValueError("回放指标与账户记录不一致。")
        for fold in DEV:
            if not all(row["folds"][fold]["checks"].values()):
                raise ValueError("回放账户校验未通过。")
            for key in ("daily", "positions", "orders", "trades", "selection_daily", *study.evidence.TABLES):
                if f"backtests/{fold}/{item['name']}/{key}.parquet" not in row["files"]:
                    raise ValueError("回放证据文件不完整。")
        for name, checksum in row["files"].items():
            v2_center._verified(root, name, checksum)
    _proof(root, report)
    ranking = report["leaderboard"]
    if (report["selected"] != next((r for r in ranking if r["eligible"]), None)
            or report["baseline"] != next((r for r in ranking if r["id"] == "B"), None)
            or study.grid.rank(ranking, final=True) != ranking):
        raise ValueError("入选组合与评分证据不一致。")


def _entry(item: dict) -> tuple[Path, dict]:
    root, report, digest = completed(item["run_id"], "allocation-study")
    seal = latent_api._run_folder(item["seal"])
    snap = latent_api._read(v2_center._verified(seal, "reports/selection.json", item["seal_sha256"]))
    if (digest != item["sha256"] or snap != {k: v for k, v in item.items() if k != "seal_sha256"}
            or report["development_id"] != item["development_id"]):
        raise ValueError("组合封存版本不一致。")
    return root, report


def check_projection(mode: str, source: str, *, paired: bool = False) -> None:
    # The reference portfolio requires the original, independently calibrated multi scores.
    if paired and mode == "continuous" and source in {"multi", "off", "adaptive", "rerank", "continuous"}:
        return
    if mode != "multi" or source not in {"multi", "off", "adaptive", "rerank"}:
        raise ValueError("缺少同版趋势多模态与候选的配对前向评分，保留原组合，不切换来源。")


def seal(run_id: str) -> str:
    """Start one independent forward account after today's close, with its own pinned V2 receipts."""
    root, report, digest = completed(run_id, "allocation-study")
    validate(root, report)
    HOME.mkdir(exist_ok=True, parents=True)
    with _lock(HOME / "seal.lock"):
        previous = latent_api._read(CURRENT)
        if previous.get("active", {}).get("run_id") == run_id:
            _entry(previous["active"])
            return previous["active"]["seal"]
        data, center = frozen._published()
        manifest = frozen.load(data)[2]
        tail = daily.load(data, manifest)
        trend = data.get("trend_policy") or {}
        if (report["round_id"] != data["round_id"] or trend.get("run_id") != report["development_id"]
                or trend.get("report_sha256") != report["development_sha256"]):
            raise ValueError("组合开发记录与当前研究中心不匹配。")
        pair = {}
        if trend.get("mode") == "continuous":
            from . import allocation_pair
            pair["pair_sha256"] = allocation_pair.verify(data, center, report)
        check_projection(trend.get("mode"), report["selected"]["params"]["source"], paired=bool(pair))
        today = datetime.now(SHANGHAI).date().isoformat()
        boundary = max(today, (tail[2] if tail else manifest)["end"])
        config = {**pair, "run_id": run_id, "sha256": digest, "development_id": trend["run_id"],
                  "frozen_through": boundary, "model_id": data["model_id"], "research_only": True,
                  "required_sessions": MIN_SESSIONS, "required_cycles": MIN_CYCLES,
                  "center_sha256": stable_hash(center), "extension_sha256": stable_hash(manifest)}
        ctx = create_run_context(task="allocation-seal", as_of_date=today, config=config, data_version=digest)
        item = dict(config, seal=ctx.run_id)
        stage = ctx.subdir("signals")
        for path, payload in [(v2_center.CURRENT, center), (frozen.CURRENT, manifest), (daily.CURRENT, tail and tail[2])]:
            if payload:
                write_json(stage / path.name, payload)
        path = ctx.subdir("reports") / "selection.json"
        write_json(path, item)
        item["seal_sha256"] = sha(path)
        if frozen._published()[1] != center:
            raise ValueError("封存期间研究中心切换，取消激活。")
        write_json(ctx.run_dir() / "status.json", {"status": "completed", **item})
        write_json(CURRENT, {"active": item, "history": [*previous.get("history", []), item]})
        return ctx.run_id


def decisions(root: Path, report: dict) -> tuple[list, list]:
    proof = _proof(root, report)
    folder = f"backtests/{DEV[-1]}/{proof['name']}/allocation_events.parquet"
    raw = pd.read_parquet(v2_center._verified(root, folder, proof["files"][folder]))
    daily = f"backtests/{DEV[-1]}/{proof['name']}/daily.parquet"
    dates = pd.read_parquet(v2_center._verified(root, daily, proof["files"][daily]), columns=["date"]).date
    events = raw.loc[raw.signal_date.isin(dates.tail(30))].copy()
    indexes = events.signal_date.map({d: i for i, d in enumerate(dates)}) - events.holding_days + 1
    if not indexes.between(0, len(dates) - 1).all():
        raise ValueError("持仓交易日不在同一开发折。")
    events["entry_date"] = indexes.map(dates.to_dict())
    events["reason"] = events.exit_reason.map({"rank": "排名连续下降", "score": "评分持续偏低",
        "trend": "趋势转弱且评分下降", "risk": "高波动普跌", "volatility": "波动率超过上限",
        "time": "达到持有期限", "trailing": "触发移动回撤"}).fillna(
            events.action.map({"BUY": "调仓增持", "SELL": "调仓卖出", "HOLD": "继续持有"}))
    events = events.rename(columns={"signal_date": "date", "holding_days": "days", "actual_weight": "weight",
                                    "score_rank": "rank"})
    rows = events.astype(object).where(events.notna(), None).to_dict("records")
    return rows, [r for r in rows if r["date"] == report["end"]]


def observation(item: dict) -> dict:
    home = latent_api._run_folder(item["seal"])
    status = latent_api._read(home / "observation.json")
    if status:
        root = latent_api._run_folder(status["run_id"])
        receipt = latent_api._read(root / "status.json")
        detail = latent_api._read(v2_center._verified(root, "reports/summary.json", status["report_sha256"]))
        dates = detail["dates"]
        if (status["seal"] != item["seal"] or detail["selection"] != item or detail["rehearsal"] is not False
                or receipt != {"status": "completed", "run_id": status["run_id"], "report_sha256": status["report_sha256"]}
                or status != dict(detail["result"], run_id=status["run_id"], report_sha256=status["report_sha256"])
                or not dates or dates != sorted(set(dates)) or len(dates) != status["sessions"]
                or dates[0] <= item["frozen_through"] or dates[0] != status["start"] or dates[-1] != status["end"]
                or status["status"] not in {"observing", "completed", "blocked"}
                or status["status"] != "observing" and
                   (len(dates) < item["required_sessions"] or status["cycles"] < item["required_cycles"])):
            raise ValueError("前向观察游标与同一封存版本的正式账本不一致。")
    return {"status": "pending", "start": None, "end": None, "sessions": 0, "cycles": 0,
            "required_sessions": item["required_sessions"], "required_cycles": item["required_cycles"],
            "message": f"封存至 {item['frozen_through']}，仅计后续交易日。", **status}


def dashboard() -> dict:
    if not CURRENT.is_file():
        return {}
    state = latent_api._read(CURRENT)
    item = state["active"]
    root, report = _entry(item)
    events, holdings = decisions(root, report)
    info = {k: report[k] for k in ("run_id", "development_id", "development_sha256", "start", "end",
            "development_only", "trials", "phase_count", "baseline", "selected", "leaderboard", "weights", "proof")}
    folds = _proof(root, report)["folds"].values()
    info["execution_checks"] = {key: sum(row["metrics"][key] for row in folds) for key in (
        "trade_count", "fills_at_possible_risk_warning_boundary", "fills_with_unknown_risk_warning_status",
        "stale_positions_at_end")}
    history = []
    for old in reversed(state["history"][-10:]):
        _, prior = _entry(old)
        history.append({"run_id": old["run_id"], "name": prior["selected"]["name"], "end": prior["end"],
                        "net_return": prior["selected"]["net_return"]})
    obs = observation(item)
    period = max(report[key]["params"]["period"] for key in ("selected", "baseline"))
    obs["first_possible_session"] = max(obs["required_sessions"], obs["required_cycles"] * period + 1)
    from . import research_queue
    return dict(info, decisions=events, holdings=holdings, observation=obs, history=history,
                queue=research_queue.status(QUEUE))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-id", required=True)
    args = parser.parse_args()
    from my_strategy.cli import require_legacy_command

    require_legacy_command()
    print(seal(args.study_id))
