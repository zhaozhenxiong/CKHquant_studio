"""After a model handover finish the old paired observation off the publication path.

Only a ledger pinned to the former model and strategy package can advance the pair.
These records have no path to model selection or live promotion.
"""
from __future__ import annotations

from datetime import datetime
import logging
from threading import Thread
import time

from my_strategy.core.paths import artifact_run_dir
from my_strategy.core.run_context import create_run_context, stable_hash
from . import close_portfolio as cp, daily_report as dr, data_update
from . import flexible_evolution as ev, flexible_study, latent_api, market_update, rotation_control
from .evidence_build import _lock
from .runner import write_json

LOG = logging.getLogger(__name__)
_thread = None
_checked = None


def _index() -> dict:
    return latent_api._read(ev.HOME / "observations.json")


def public() -> list:
    """Latest independent vintages, without the sealed orders or internal paths."""
    return [{k: v for k, v in row.items() if k not in ("digest", "source", "code")}
            for row in sorted(_index().values(), key=lambda r: r["date"], reverse=True)[:12]]


def _key(account: dict) -> str:
    return stable_hash([account["package_id"], account["lifecycle_revision"], account["flexible"]["version"]])


def _seed(index: dict, report: dict, entries: list) -> None:
    source, active = report["source"], report["accounts"]["production"]
    origin = source.get("handover_run_id") or source.get("prior_run_id")
    parent = next((r for r in entries if r["run_id"] == origin), None)
    if not parent:
        return
    old = dr._load_core(parent)["accounts"]["production"]
    f = old.get("flexible") or {}
    if (f.get("mode") != "shadow" or not old.get("_flexible") or old.get("arm") != "candidate"
            or all(old.get(k) == active.get(k) for k in ("model_id", "package_id", "lifecycle_revision"))):
        return
    key = _key(old)
    index.setdefault(key, dict(model_id=old["model_id"], version=f["version"], date=old["as_of"],
                               source=origin, state="observing", progress=f["progress"],
                               code=old["_flexible"].get("code")))


def _extend_observation(model: dict, prior: str, day: str) -> None:
    """Extend just the sealed pair's next diagnostic session, with no alias change."""
    from . import full_rag_replay_tail, production_backtest, production_backtest_run, production_preflight

    production_backtest_run.validate_package(model["package_id"], model["model_id"])
    archive = production_backtest._pinned(model["model_id"], None)
    coverage = full_rag_replay_tail.coverage(archive)
    if coverage["end"] != prior or coverage["next_session"] != day:
        raise ValueError("原模型评分与观察日期不连续，保留缺口。")
    production_preflight.ensure_coverage(archive, day)


def _advance(item: dict, day: str, calendar: list, entries: list) -> dict:
    """Reprice and settle the sealed pair using only the previous session's envelope."""
    if item["code"] != stable_hash(flexible_study._implementation()):
        raise ValueError("原版调仓代码无法复验。")
    if item.get("run_id"):
        previous = latent_api._read(artifact_run_dir(item["run_id"], create=False) / "reports" / "pair.json")
        if stable_hash(previous) != item["digest"]:
            raise ValueError("并行账本校验失败。")
    else:
        parent = next(r for r in entries if r["run_id"] == item["source"])
        previous = dr._load_core(parent)["accounts"]["production"]
    if (previous["as_of"] != item["date"] or previous["plan"]["execution_date"] != day
            or previous["model_id"] != item["model_id"] or previous["flexible"]["version"] != item["version"]):
        raise ValueError("原版本账本日期或规则不符。")
    model = {k: previous[k] for k in ("model_id", "package_id", "start", "lifecycle_revision", "label")}
    spec = dict(model, default_cost=previous["cost"])
    try:
        ledger = market_update._model_ledger(day, spec)
    except latent_api.RouteError as exc:
        if exc.code != "rag_backtest_coverage":
            raise
        # Daily scoring now follows another winner. Continue only this exact old package.
        _extend_observation(model, previous["as_of"], day)
        ledger = market_update._model_ledger(day, spec)
    source, archive = cp._open_ledger(ledger["run_id"], day, None)
    if source.report["settings"].get("package_id") != model["package_id"] or source.model_id != model["model_id"]:
        raise ValueError("缺少同版评分。")
    next_day = calendar[calendar.index(day) + 1]
    account = cp._account(source, archive, "production", day, next_day, previous, calendar,
                          cp.stock_chart_api._roster_names(), active=model, frozen=True)
    view = account["flexible"]
    if (view["mode"] != "shadow" or view["version"] != item["version"]
            or view["progress"]["days"] != item["progress"]["days"] + 1):
        raise ValueError("原版本独立验证未能连续结算。")
    ctx = create_run_context(task="fixed-model-observation", as_of_date=day, data_version=ledger["run_id"],
                             config=dict(model=model, prior=item.get("run_id") or item["source"],
                                         policy=view["policy"], version=item["version"], research_only=True))
    write_json(ctx.subdir("reports") / "pair.json", account)
    p = view["progress"]
    done = p["days"] >= p["required_days"] and p["events"] >= p["required_events"]
    return {**item, "date": day, "state": "completed" if done else "observing", "attempts": 0,
            "message": "仅用于原版本复盘。", "progress": p, "run_id": ctx.run_id, "digest": stable_hash(account),
            "excess_return": view["performance"]["excess_return"]}


def _expired(next_day: str) -> bool:
    return datetime.now(data_update.SHANGHAI).strftime("%Y-%m-%dT%H:%M") >= next_day + "T09:30"


def _update(entries: list) -> None:
    ev.HOME.mkdir(parents=True, exist_ok=True)
    with _lock(ev.HOME / "observations.lock"):
        index = _index()
        report = dr._load_core(entries[0])
        _seed(index, report, entries)
        day = report["date"]
        calendar = data_update.trading_sessions().strftime("%Y-%m-%d").tolist()
        before = calendar[calendar.index(day)-1]
        for key, item in index.items():
            if item["date"] >= day or item["state"] in ("completed", "paused"):
                continue
            if item["date"] != before or not report["next_day"] or _expired(report["next_day"]):
                item.update(state="paused", message="已错过连续观察窗口，未补造委托。")
                continue
            if item.get("retry_at", 0) > time.time():
                continue
            try:
                new = _advance(item, day, calendar, entries)
                if _expired(report["next_day"]):
                    item.update(state="paused", message="已过次日开盘，未接续观察。")
                else:
                    index[key] = new
            except (OSError, ValueError, KeyError, TypeError, IndexError, RuntimeError,
                    ArithmeticError, StopIteration, latent_api.RouteError):
                LOG.warning("No same-version observation for %s on %s", item["version"], day, exc_info=True)
                attempts = item.get("attempts", 0) + 1
                item.update(state="waiting" if attempts < 3 else "paused", attempts=attempts,
                            retry_at=time.time() + 300 * attempts, message="同版评分或账本未通过核验，停止累计。")
            write_json(ev.HOME / "observations.json", index)
        if index:
            write_json(ev.HOME / "observations.json", index)


def _run(entries: list) -> None:
    global _checked
    try:
        _update(entries)
        if not any(row["state"] == "waiting" for row in _index().values()):
            _checked = entries[0]["run_id"]
    except (OSError, ValueError, KeyError, RuntimeError, TypeError, latent_api.RouteError):
        LOG.exception("Previous rotation observation paused")


def recover() -> None:
    """Schedule once per verified close, independently from the production account lock."""
    global _thread
    if _thread and _thread.is_alive():
        return
    entries = dr._catalog()
    if not entries or entries[0]["run_id"] == _checked or entries[0]["status"] != "ready":
        return
    flags = rotation_control.settings()["values"]
    if (not flags["research"] or flags["mode"] == "fixed"
            or data_update.latest_complete_session() != entries[0]["date"]):
        return
    _thread = Thread(target=_run, args=(entries,), name="fixed-model-observation", daemon=True)
    _thread.start()
