"""Build uninterrupted, independently funded V3 paths over every verified session."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd

from my_strategy.core.run_context import stable_hash

from . import v3_engine as engine
from . import v3_evidence_replay as warnings
from . import v3_history as history
from . import v3_recap_data as data
from . import v3_runtime as rt
from .runner import _write_table, write_json


def tape(paths):
    states = pd.read_parquet(paths["states"])
    days = pd.DatetimeIndex(states.date)
    prices = pd.read_parquet(paths["market"], filters=[("date", ">=", days[0])])
    raw = pd.read_parquet(paths["scores"], columns=engine.KEYS + list(engine.ARMS))
    names = pd.MultiIndex.from_frame(prices[engine.KEYS])
    panel = raw.set_index(engine.KEYS).reindex(names).set_axis(prices.index)
    if (
        not prices.index.equals(pd.RangeIndex(len(prices)))
        or not panel.count().eq(raw[list(engine.ARMS)].count()).all()
    ):
        raise ValueError("连续策略评分与行情无法对齐。")
    info = {
        "frame": prices,
        "scores": panel,
        "sessions": days,
        "benchmark": engine._series(paths, days),
        "status": pd.read_parquet(paths["status"]),
        "roster": pd.read_parquet(paths["roster"]).set_index("stock"),
        "returns": engine._returns(paths, days[-1]),
        "state": states.set_index("date").state,
        "cache": {},
        "evidence": engine.ex.load_market_evidence(),
    }
    return warnings._prepare(info, pd.read_parquet(paths["warnings"]), False)


def _crosscheck(daily, sessions, benchmark):
    nav = daily.equity
    if (
        not pd.DatetimeIndex(daily.date).equals(sessions)
        or nav.iloc[0] != engine.CASH
        or not np.isfinite(nav).all()
        or not nav.gt(0).all()
        or daily.cash.lt(-1e-6).any()
        or not np.allclose(nav.pct_change().fillna(0), daily.net_return, rtol=0, atol=1e-9)
        or not np.allclose(
            daily.benchmark,
            engine.CASH * (1 + benchmark.where(benchmark.index != sessions[0], 0)).cumprod(),
            atol=1e-6,
            rtol=1e-10,
        )
    ):
        raise ValueError("回放首日、账本或基准不连续。")


def checkpoint(root, arm, cost, key):
    folder = root / "backtests" / cost / arm
    meta = history._json(folder / "receipt.json")
    if (
        meta["identity"] != key
        or meta["arm"] != arm
        or meta["cost"] != cost
        or set(meta["files"]) != set(engine.TABLES)
        or meta["run_id"] != root.name
    ):
        raise ValueError("复盘账本与策略版本不一致。")
    for name, digest in meta["files"].items():
        data._verify(folder / (name + ".parquet"), digest)
    return meta


def _one(root, inputs, witness, arm, cost, key):
    dest = root / "backtests" / cost / arm
    if dest.exists():
        return checkpoint(root, arm, cost, key)
    dest.parent.mkdir(parents=True, exist_ok=True)
    ctx = SimpleNamespace(run_id=root.name)
    with TemporaryDirectory(dir=dest.parent) as temp:
        scratch = Path(temp)
        stats, _, _ = engine._scenario(inputs, ctx, scratch, engine.VALID, arm, cost, 0)
        folder = scratch / engine._prefix(engine.VALID, arm, cost, 0)
        tables = {k: pd.read_parquet(folder / (k + ".parquet")) for k in engine.TABLES}
        daily = tables["daily"]
        _crosscheck(daily, inputs["sessions"], inputs["benchmark"])
        orders, quality = warnings._orders(tables["orders"], witness, False)
        tables["orders"] = orders
        _write_table(folder / "orders.parquet", orders)
        checks = engine._verify_ledger(tables, inputs["sessions"], initial_cash=engine.CASH)
        if not all(checks[k] for k in ("cash_verified", "equity_verified", "next_session_verified")):
            raise ValueError("资金或次日成交核验失败。")
        filled = orders.filled_shares.gt(0)
        receipt = {
            "run_id": root.name,
            "identity": key,
            "arm": arm,
            "cost": cost,
            "metrics": {
                **stats,
                **quality,
                "fold": "continuous",
                "checks": checks,
                "proxy_preclose_fills": int(
                    (filled & ~orders.preclose_source.eq("provider_preclose").fillna(False)).sum()
                ),
                "ending_equity": float(daily.equity.iloc[-1]),
                "days": len(daily),
            },
            "files": {k: rt.checksum(folder / (k + ".parquet")) for k in tables},
        }
        write_json(folder / "receipt.json", receipt)
        folder.rename(dest)
    return checkpoint(root, arm, cost, key)


def build(run, progress=print):
    receipt, paths = data.load(run)
    root = rt.folder(run)
    code = {
        p.name: rt.checksum(p)
        for p in (
            Path(__file__),
            Path(engine.__file__),
            Path(warnings.__file__),
            Path(engine.ex.__file__),
            Path(engine.sizing.__file__),
        )
    }
    identity = stable_hash({"input": receipt, "code": code})
    progress("校验连续交易日与离线风险证据")
    inputs, witness, counts = tape(paths)
    rows = {}
    for cost in ("double", "normal", "stress"):
        for arm in reversed(engine.ARMS):
            point = _one(root, inputs, witness, arm, cost, identity)
            rows[cost + "/" + arm] = rt.checksum(root / "backtests" / cost / arm / "receipt.json")
            progress(f"{cost} {arm} 账本 {len(rows)}/42 权益 {point['metrics']['ending_equity']:.2f}")
    data.load(run)
    summary = {
        "identity": identity,
        "run_id": run,
        "code": code,
        "warning_coverage": counts,
        "receipts": rows,
        **data.FLAGS,
    }
    write_json(root / "reports/replays.json", summary)
    return summary
