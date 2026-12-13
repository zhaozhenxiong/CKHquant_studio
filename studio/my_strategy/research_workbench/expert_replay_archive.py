"""Read CLI full-pool results from their completed replay archive."""

from __future__ import annotations

from math import isclose, isfinite
from pathlib import Path
import re

import pandas as pd

from . import expert_replay as replay, expert_replay_window, latent_api


CLI_MODE = "expert_portfolio"
_VERIFICATION = ("cash_verified", "equity_verified", "next_session_verified")


def completed(root: Path, report: dict) -> bool:
    try:
        status = latent_api._read(replay._file(root, "status.json"))
        run = report["run"]
        return status.get("status") == "completed" and run["run_id"] == root.name and run["task"] == replay.TASK
    except (KeyError, OSError, TypeError, ValueError, latent_api.RouteError):
        return False


def _prefix(report: dict) -> str:
    arm, cost = (report["source"][key] for key in ("arm", "cost"))
    if not isinstance(arm, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", arm) or cost not in ("normal", "double"):
        raise ValueError("回放的策略或费用档无法核验。")
    return f"{arm}_{cost}"


def ledger_file(root: Path, report: dict, account: str, kind: str) -> Path:
    """Use the caller's completed replay and its existing account authorization."""
    if report.get("mode") != CLI_MODE:
        from .expert_personal_replay import authorized_download

        cost = report["source"]["cost"]
        file_id = f"custom--{account}_{cost}_{kind}.parquet"
        return replay._file(root, authorized_download(report, file_id))
    if account != "full_pool" or kind not in latent_api.LEDGERS:
        raise KeyError("此 CLI 回放仅有全池账户账本。")
    return replay._file(root, f"backtests/custom/{_prefix(report)}_{kind}.parquet")


def read_ledger(root: Path, report: dict, account: str, kind: str) -> pd.DataFrame:
    path = ledger_file(root, report, account, kind)
    table = pd.read_parquet(path)
    if report.get("mode") == CLI_MODE:
        run_ids = table.get("run_id")
        if run_ids is None or run_ids.isna().any() or not run_ids.eq(root.name).all():
            raise ValueError("账本运行编号与归档不一致。")
    table["date"] = pd.to_datetime(table["date"], errors="raise").dt.strftime("%Y-%m-%d")
    return table


def full_pool(root: Path, report: dict) -> dict:
    # Ledger paths are bound to the report's arm and cost, just as their download route is.
    downloads = {}
    for kind in latent_api.LEDGERS:
        try:
            path = ledger_file(root, report, "full_pool", kind)
        except (KeyError, OSError, TypeError, ValueError, latent_api.RouteError):
            continue
        downloads[kind] = f"/api/expert/replays/{root.name}/downloads/custom--{path.name}"
    return {
        "label": "全池归档", "metrics": report.get("ledger_metrics"),
        "verification": report.get("verification"), "decision_verification": report.get("decision_verification"),
        "downloads": downloads, "ledger_run_id": root.name,
    }


def _scope(value: dict) -> dict:
    start, end = (replay._day(value[key]) for key in ("start", "end"))
    sessions = value["sessions"]
    if end < start or type(sessions) is not int or sessions < 1:
        raise ValueError("归档交易区间无法核验。")
    return {"start": start, "end": end, "sessions": sessions}


def _series(key: str, label: str, frame: pd.DataFrame, column: str, base: float) -> dict:
    values = pd.to_numeric(frame[column], errors="raise") / base
    if not isfinite(base) or base <= 0 or not (values.map(isfinite) & values.gt(0)).all():
        raise ValueError("缺少可用的封存净值或基准数值。")
    drawdown = values / values.cummax().clip(lower=1.0) - 1
    return {"id": key, "label": label, "points": [
        {"date": day, "nav": value, "cumulative_return": value - 1, "drawdown": loss}
        for day, value, loss in zip(frame["date"], values, drawdown, strict=True)
    ]}


def present(root: Path, report: dict) -> dict:
    """Adapt a legacy CLI report in memory without rewriting its frozen artifacts."""
    if not completed(root, report):
        raise latent_api.RouteError(404, "unknown_result", "没有此已完成的组合回测。")
    archive = {"origin": "cli", "window": None, "ledger_scope": None}
    provenance = {"status": "unavailable", "basis": "sealed_daily_ledger"}
    series = []
    benchmark = None
    try:
        window = archive["window"] = _scope(report["window"])
        ledger_scope = archive["ledger_scope"] = _scope(report["ledger_scope"])
        verification = report.get("verification")
        if not isinstance(verification, dict) or not all(verification.get(key) is True for key in _VERIFICATION):
            raise ValueError("封存账本没有通过现金、权益和成交时点核验。")
        daily = read_ledger(root, report, "full_pool", "daily").sort_values("date")
        dates = daily["date"]
        if (len(daily) != ledger_scope["sessions"] or dates.isna().any() or dates.duplicated().any()
                or dates.iloc[0] != ledger_scope["start"] or dates.iloc[-1] != ledger_scope["end"]):
            raise ValueError("封存逐日账本与记录的起止日期或交易日数不一致。")
        resolved = expert_replay_window.from_daily(report, dates)
        shown = daily.loc[dates.isin(resolved.sessions)]
        if len(shown) != window["sessions"]:
            raise ValueError("封存逐日账本无法覆盖归档窗口。")
        before = daily.loc[dates.lt(shown["date"].iloc[0])]
        base = before.iloc[-1] if not before.empty else shown.iloc[0]
        equity_base = float(report["window"]["opening_equity"])
        if not isclose(equity_base, float(base["equity"]), rel_tol=0, abs_tol=1e-6):
            raise ValueError("归档窗口期初权益与封存账本不一致。")
        account = _series("full_pool", "全池", shown, "equity", equity_base)
        expected = report["window"].get("window_return")
        if expected is not None and not isclose(account["points"][-1]["cumulative_return"], float(expected),
                                                rel_tol=0, abs_tol=1e-10):
            raise ValueError("窗口累计收益与封存账本不一致。")
        series.append(account)
        provenance.update(base_date=base["date"], equity_base=equity_base,
                          base_kind="prior_ledger_session" if not before.empty else "first_ledger_session")
        try:
            benchmark_base = float(base["benchmark"])
            series.append(_series("benchmark", "沪深 300", shown, "benchmark", benchmark_base))
            benchmark = "000300.SH"
            provenance.update(status="available", benchmark_base=benchmark_base)
        except (KeyError, TypeError, ValueError, OverflowError):
            provenance.update(status="partial", reason="缺少可核验的封存基准账本数值。")
    except (KeyError, OSError, TypeError, ValueError, OverflowError, latent_api.RouteError) as error:
        provenance["reason"] = f"归档窗口的净值无法核验。{error}"
    archive["performance"] = provenance
    return {**report, "archive": archive, "accounts": {"full_pool": full_pool(root, report)},
            "performance": {"benchmark": benchmark, "series": series}}
