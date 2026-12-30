"""Read only the signed development-fold ledgers for a single V3 research run."""

from __future__ import annotations

import json
import logging
import math
import re
from urllib.parse import parse_qs

import numpy as np
import pandas as pd

from my_strategy.latent_quant.runner import _verify_ledger

from . import adaptive_study, latent_api, v2_center

_LOG = logging.getLogger(__name__)
_FOLD = adaptive_study.VALID
_TABLES = ("daily", "positions", "orders", "trades")
_DEFAULT = ("A17", "A18", "A19")


def _parse(query: str) -> dict:
    try:
        params = parse_qs(query, keep_blank_values=True, strict_parsing=True, max_num_fields=5)
        if set(params) - {"run", "arm", "cost", "offset", "compare"} or any(
            len(v) != 1 or not v[0] for v in params.values()
        ):
            raise ValueError
        run = params.get("run", [None])[0]
        arm = params.get("arm", ["A18"])[0]
        cost = params.get("cost", ["double"])[0]
        offset = params.get("offset", ["0"])[0]
        peers = params.get("compare", [",".join(_DEFAULT)])[0]
        compare = [] if peers == "none" else peers.split(",")
        if (
            run is not None
            and (not latent_api.ID.fullmatch(run) or "-adaptive-evolution-" not in run)
            or arm not in adaptive_study.LABELS
            or cost not in adaptive_study.COSTS
            or not re.fullmatch(r"0|[1-9][0-9]?", offset)
            or cost != "double"
            and offset != "0"
            or len(compare) > 3
            or len(compare) != len(set(compare))
            or any(k not in adaptive_study.LABELS for k in compare)
        ):
            raise ValueError
        return {"run_id": run, "arm": arm, "cost": cost, "offset": int(offset), "compare": compare}
    except ValueError as exc:
        raise latent_api.RouteError(400, "invalid_replay", "请检查 V3 研究编号、方案、成本和调仓起点。") from exc


def _study(report: dict):
    root = latent_api._run_folder(report["study_run"])
    digest = report["study_digest"]
    receipt = latent_api._read(latent_api._safe(root, root / "status.json"))
    study = latent_api._read(v2_center._verified(root, "reports/summary.json", digest))
    if (
        root.name != report["study_run"]
        or "-adaptive-study-" not in root.name
        or receipt["status"] != "completed"
        or receipt["run_id"] != study["run_id"]
        or receipt["report_sha256"] != digest
        or study["run_id"] != root.name
        or study["research_only"] is not True
        or study["development_only"] is not True
        or any(study[k] != report[k] for k in ("policy", "period", "start", "end", "profiles"))
        or [p["id"] for p in study["profiles"]] != list(adaptive_study.LABELS)
    ):
        raise ValueError("复验记录与开发轮次不一致。")
    return root, study


def _rows(root, study: dict, key: str) -> dict:
    name = f"arm_{key}.json"
    record = latent_api._read(v2_center._verified(root, f"reports/{name}", study["files"][name]))
    grid = [("double", i) for i in range(study["period"])] + [("normal", 0), ("stress", 0)]
    rows = record["rows"]
    if (
        record["run_id"] != study["run_id"]
        or any(r["id"] != key or r["fold"] != _FOLD for r in rows)
        or [(r["cost"], r["offset"]) for r in rows] != grid
    ):
        raise ValueError("方案、成本或起点与第二开发折不匹配。")
    return dict(zip(grid, rows, strict=True))


def _table(root, row: dict, name: str) -> pd.DataFrame:
    base = f"backtests/{_FOLD}/{row['id']}_{row['offset']:02d}_{row['cost']}"
    filename = f"{base}/{name}.parquet"
    if set(row["files"]) != {f"{base}/{k}.parquet" for k in _TABLES}:
        raise ValueError("账本清单不完整。")
    path = v2_center._verified(root, filename, row["files"][filename])
    frame = pd.read_parquet(path)
    if frame.run_id.isna().any() or not frame.run_id.eq(root.name).all():
        raise ValueError("账本混入其他研究运行。")
    return frame


def _curve(days, anchor, row):
    # The original comparison keeps each delayed sleeve in cash until its first signal.
    capital = float(anchor.equity.iloc[0])
    offset = row["offset"]
    if (
        not days.date.reset_index(drop=True).equals(anchor.date.iloc[offset:].reset_index(drop=True))
        or not math.isclose(days.equity.iloc[0], capital)
        or not np.isfinite(days.equity).all()
        or not days.equity.gt(0).all()
    ):
        raise ValueError("回放日历或初始资金不一致。")
    nav = np.r_[np.ones(offset), days.equity.to_numpy() / capital]
    drawdown = nav / np.maximum.accumulate(nav) - 1
    if not math.isclose(nav[-1] - 1, row["net_return"], abs_tol=1e-9) or not math.isclose(
        drawdown.min(), row["drawdown"], abs_tol=1e-9
    ):
        raise ValueError("净值或回撤与研究指标不一致。")
    return {
        **{k: v for k, v in row.items() if k not in ("files", "signature", "sizing")},
        "label": adaptive_study.LABELS[row["id"]],
        "nav": nav.tolist(),
        "dd": drawdown.tolist(),
    }


def _records(frame: pd.DataFrame, columns: str) -> list:
    """Serialize nullable execution fields as real JSON nulls."""
    return json.loads(frame[columns.split()].to_json(orient="records", double_precision=12))


def _ledger(frames: dict, capital: float) -> dict:
    """Reconcile signed daily contributions, including exited stocks and all charges."""
    daily, holdings, orders, trades = (frames[k] for k in _TABLES)
    _verify_ledger(frames, pd.DatetimeIndex(daily.date), initial_cash=capital)
    if (
        holdings.duplicated(["date", "stock"]).any()
        or orders.duplicated(["date", "stock"]).any()
        or trades.duplicated(["date", "symbol"]).any()
        or not trades.signal_date.lt(trades.date).all()
        or not set(holdings.date).union(trades.date).issubset(daily.date)
    ):
        raise ValueError("持仓、委托或成交日期不一致。")
    links = ["date", "stock", "signal_date"]
    fills = trades.rename(columns={"symbol": "stock"})[[*links, "fee", "cash_flow", "price", "shares"]]
    events = orders.merge(fills, on=links, how="outer", validate="1:1", indicator=True)
    if (
        events._merge.eq("right_only").any()
        or not events.filled_shares.eq(events.shares.fillna(0)).all()
        or not daily.fill_count.sum() == len(trades)
    ):
        raise ValueError("委托与成交账本无法逐笔对齐。")
    # Carry the previous mark for a sale even when the stock has left the book.
    cols = ["date", "stock", "industry", "market_value"]
    positions = holdings[cols].copy()
    before = positions.copy()
    before["date"] = before.date.map(dict(zip(daily.date.iloc[:-1], daily.date.iloc[1:], strict=True)))
    before = before.dropna(subset=["date"])
    before["market_value"] *= -1
    cash = events[["date", "stock", "industry", "cash_flow"]].rename(columns={"cash_flow": "market_value"})
    change = pd.concat([positions, before, cash], ignore_index=True)
    change["industry"] = change.industry.fillna("未分类")
    pnl = change.groupby(["date", "stock", "industry"], as_index=False).market_value.sum()
    actual = daily.date.map(pnl.groupby("date").market_value.sum()).fillna(0)
    np.testing.assert_allclose(actual, daily.equity.diff().fillna(0), rtol=0, atol=1e-6)
    return {
        "days": _records(
            daily,
            "date equity market_value cash turnover fees modeled_slippage_paid "
            "stale_positions delisted_positions fill_count order_records net_return target_exposure",
        ),
        "positions": _records(
            holdings, "date stock shares mark_price mark_date market_value industry mark_is_stale"
        ),
        "orders": _records(
            events,
            "date signal_date stock industry side status reason requested_shares filled_shares "
            "target_weight price open fee modeled_slippage_paid cash_flow possible_risk_warning_boundary",
        ),
        "pnl": _records(pnl.rename(columns={"market_value": "pnl"}), "date stock industry pnl"),
    }


def replay(query: str) -> dict:
    """Read a selected V3 arm plus matched peers. Never resolve a production backtest alias."""
    from . import adaptive_portal

    options = _parse(query)
    run, key = options["run_id"], options["arm"]
    cost, offset = options["cost"], options["offset"]
    report = adaptive_portal.report(run)
    if run is not None and report["run_id"] != run:
        raise ValueError("固定研究运行不匹配。")
    root, study = _study(report)
    if offset >= study["period"]:
        raise latent_api.RouteError(400, "invalid_offset", "调仓起点超出所选研究周期。")
    keys = list(dict.fromkeys(["A0", key, *options["compare"]]))
    arms = {k: _rows(root, study, k) for k in keys}
    anchor = _table(root, arms["A0"]["double", 0], "daily")
    if (
        anchor.empty
        or not anchor.date.is_monotonic_increasing
        or not anchor.date.is_unique
        or anchor.date.iloc[0] != study["start"]
        or anchor.date.iloc[-1] != study["end"]
    ):
        raise ValueError("统一交易日历无效。")
    capital = float(anchor.equity.iloc[0])
    curves = []
    for k, choices in arms.items():
        row = choices[cost, offset]
        days = anchor if row is arms["A0"]["double", 0] else _table(root, row, "daily")
        curves.append(_curve(days, anchor, row))
        if k == key:
            frames = {name: _table(root, row, name) for name in _TABLES if name != "daily"}
            ledger = _ledger(dict(frames, daily=days), capital)
    benchmark = anchor.benchmark.to_numpy() / capital
    if not all(math.isclose(c["net_return"] - c["excess"], benchmark[-1] - 1, abs_tol=1e-9) for c in curves):
        raise ValueError("同期市场基准不一致。")
    return {
        **{
            k: report[k]
            for k in (
                "run_id",
                "study_run",
                "as_of",
                "start",
                "end",
                "model_id",
                "package_id",
                "period",
                "top_n",
                "params",
                "winner",
            )
        },
        "arm": key,
        "cost": cost,
        "offset": offset,
        "compare": options["compare"],
        "research_only": True,
        "development_only": True,
        "fold": _FOLD,
        "capital": capital,
        "arms": [
            {k: p[k] for k in ("id", "label", "passed", "reasons", "wins", "affected_paths")}
            for p in study["profiles"]
        ],
        "dates": anchor.date.tolist(),
        "benchmark": benchmark.tolist(),
        "curves": curves,
        "ledger": ledger,
    }


def handle_get(handler, query: str) -> None:
    """Reject invalid requests or unverifiable archives rather than falling back to a different run."""
    try:
        data = replay(query)
        json.dumps(data, allow_nan=False)
    except latent_api.RouteError as exc:
        handler._json(exc.status, {"message": str(exc)})
    except (AssertionError, KeyError, IndexError, OSError, RuntimeError, TypeError, ValueError):
        _LOG.warning("V3 replay not available", exc_info=True)
        handler._json(409, {"message": "V3 研究或账本核验未通过，已停止回放。请检查研究版本和证据。"})
    else:
        handler._json(200, data)
