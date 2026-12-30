"""Apply sealed research amendments. Never update a native tape or the account."""

import re
from pathlib import Path

import pandas as pd

from . import v3_history as hist
from . import v3_history_data as base
from . import v3_native as native
from . import v3_runtime as rt
from .runner import _write_table, write_json

KEYS = base.KEYS
HOME = rt.ARTIFACT_ROOT / "v3_evidence"


def folder(batch):
    if not re.fullmatch(r"[0-9]{8}-[0-9]{6}-[a-z0-9]{8}", batch):
        raise ValueError("无效的证据批次号。")
    return HOME / batch


def identity(batch, phase):
    root = folder(batch)
    if phase not in ("B", "C"):
        raise ValueError("未知的复算阶段。")
    names = ["status", "factors"] + (["industry"] if phase == "C" else [])
    return {
        "batch": batch,
        "phase": phase,
        "baseline": rt.checksum(root / "baseline/state.json"),
        "receipts": {k: rt.checksum(root / k / "receipt.json") for k in names},
        "implementation": rt.checksum(Path(__file__)),
    }


def _apply(bars, factors, industry):
    idx = pd.MultiIndex.from_frame(bars[KEYS])
    if not idx.is_unique:
        raise ValueError("行情键不唯一。")
    mask = idx.isin(pd.MultiIndex.from_frame(factors[KEYS]))
    if not factors.published.le(factors.factor_effective_date).all():
        raise ValueError("复权因子披露晚于生效日。")
    proof = bars.loc[mask, KEYS + base.RAW + ["volume", "amount"]].merge(
        factors, on=KEYS, how="right", validate="one_to_one"
    )
    proof[base.dd.PRICES] = proof[base.RAW].mul(proof.hfq_factor, axis=0).to_numpy()
    base.apply_factors(bars, proof)
    if industry is None:
        return
    points = industry.set_index(KEYS)
    mask = idx.isin(points.index)
    before = bars.loc[mask]
    if (
        not points.index.is_unique
        or mask.sum() != len(points)
        or not industry.industry.str.fullmatch(r"[A-S][0-9]{2}", na=False).all()
        or not industry.available_at.le(industry.date + pd.Timedelta(hours=15)).all()
        or not industry.source_url.str.startswith("https://", na=False).all()
        or not industry.source_sha256.str.fullmatch("[a-f0-9]{64}", na=False).all()
        or not (before.industry.isna() | before.industry.eq("unknown")).all()
        or not before.has_trade_price.all()
    ):
        raise ValueError("行业证据时点、范围、来源或分类无效。")
    bars.loc[mask, "industry"] = points.industry.reindex(idx[mask]).to_numpy()
    bars.loc[mask, "signal_eligible"] = (
        before.adjusted_verified
        & before.market_status.isna()
        & before.amount.gt(0)
        & (before.date - before.list_date).dt.days.ge(60)
    ).to_numpy()


def assemble(config, dest):
    root = folder(config["batch"])
    if config != identity(config["batch"], config["phase"]):
        raise ValueError("证据集与基线不一致。")
    state = hist._json(root / "baseline/state.json")
    old, files = hist.load(state["history"])
    n, paths = native._verify(state["account"]["native_run"])
    if old["roster"] != n["market"]["files"]["roster"] or old["policy"] != n["policy"]:
        raise ValueError("行情尾部和历史版本不兼容。")
    tail = pd.Timestamp(n["as_of"])

    def extend(k):
        first = pd.read_parquet(files[k])
        last = pd.read_parquet(paths[k], filters=[("date", "=", tail)])
        if not first.date.lt(tail).all():
            raise ValueError("原生尾部日期重叠。")
        if k == "market":
            last["history_repaired"] = False
        return pd.concat([first, last], ignore_index=True)

    bars, benchmark, status = map(extend, ("market", "benchmark", "status"))
    proof = {}
    sources = {k: base._extra(root, k, k + ".parquet", proof) for k in config["receipts"]}
    if any(not v.get("research_only") for v in proof.values()):
        raise ValueError("缺少研究隔离标记。")
    patch = sources["status"]
    ledger = base.attach_status(pd.read_parquet(files["ledger"]), patch)
    status = pd.concat([status, patch[status.columns]], ignore_index=True)
    _apply(bars, sources["factors"], sources.get("industry"))
    roster = pd.read_parquet(paths["roster"]).set_index("stock")
    days = pd.DatetimeIndex(benchmark.date)
    daily, unknown = base._coverage(bars, status, roster, days)
    if not days.is_unique or not days.is_monotonic_increasing or not days[-2] == pd.Timestamp(old["as_of"]):
        raise ValueError("非连续历史快照。")
    if daily.missing.sum() or daily.no_factor.sum() or (config["phase"] == "C" and daily.no_industry.sum()):
        raise ValueError("补齐后仍有缺口 " + str(daily.drop(columns="date").sum().to_dict()))
    dest.mkdir(exist_ok=True, parents=True)
    if (dest / "market.json").exists():
        raise FileExistsError("不能覆盖已封存版本。")
    digests = {}

    def save(k, frame):
        path = dest / (k + ".parquet")
        _write_table(path, frame.reset_index(drop=True))
        digests[path.name] = rt.checksum(path)

    for k, tab in {
        "ledger": ledger,
        "market": bars,
        "status": status,
        "benchmark": benchmark,
        "coverage": daily,
        "unresolved": unknown,
    }.items():
        save(k, tab[tab.date.lt(tail)])
        if k not in ("unresolved", "ledger"):
            save("tail_" + k, tab[tab.date.eq(tail)])
    for k, tab in sources.items():
        save("proof_" + k, tab)
    for k in ("acquisition.json", "supplemental.json"):
        payload = hist._json(files["market"].parent / k)
        if k == "supplemental.json":
            payload["evidence"] = proof
        write_json(dest / k, payload)
        digests[k] = rt.checksum(dest / k)
    totals = lambda df: df.drop(columns="date").sum().to_dict()
    resolution = {
        k: ledger.loc[ledger.date.ge(first), "resolution"].value_counts().to_dict()
        for k, first in (
            ("all", base.dd.WARM_START),
            ("history", pd.Timestamp(base.dd.DEV_END) + pd.Timedelta(days=1)),
        )
    }
    result = {
        **old["data"],
        "files": digests,
        "resolution": resolution,
        "enrichment": {
            **config,
            "inputs": state["history"],
            "native_tail": n["run_id"],
            "repairs": {k: len(v) for k, v in sources.items()},
            "sessions": len(days),
            "from": str(days[0].date()),
            "through": str(tail.date()),
            "totals": totals(daily),
        },
        "totals": totals(daily.iloc[:-1]),
        "after_validation": totals(daily[daily.date.gt(base.dd.DEV_END) & daily.date.lt(base.dd.LIVE_START)]),
    }
    write_json(dest / "market.json", result)
    return result
