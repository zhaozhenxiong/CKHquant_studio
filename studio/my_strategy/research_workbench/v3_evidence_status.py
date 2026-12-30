"""Reconcile reviewed SZSE disclosures against unresolved historical keys, for research only."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd

from my_strategy.core.paths import ARTIFACT_ROOT

from .v3_history_collect import KEYS, _now, _sha, _write

STATUS = [*KEYS, "market_status", "source", "source_url", "source_sha256"]
RULES = {
    "one_session": ("halt",),
    "resumption": ("halt", "resume"),
    "exit_trading": ("halt", "decision", "resume"),
    "mandatory_no_exit": ("halt", "decision", "delist"),
}


def _date(value: str) -> pd.Timestamp:
    day = pd.Timestamp(value)
    if pd.isna(day) or day.tz is not None or str(day.date()) != value:
        raise ValueError("非本地交易日期。")
    return day


def _original(dest: Path, stock: str, doc: dict, hashes: dict) -> dict:
    """A reviewed document must match its issuer, the raw PDF and its first-party receipt."""
    name = doc["file"]
    if not re.fullmatch(r"[0-9]{6}_[0-9]{8}_[a-f0-9]{8}\.pdf", name) or not name.startswith(stock[:6] + "_"):
        raise ValueError("公告文件与证券代码不符。")
    path = dest / "raw" / "notices" / name
    meta = path.with_suffix(".json")
    info = json.loads(meta.read_bytes())
    url = urlsplit(info["source_url"])
    if (
        url.scheme != "https"
        or url.netloc != "disc.static.szse.cn"
        or not url.path.startswith("/disc/")
        or not Path(url.path).name.startswith(path.stem[-8:])
        or info["stock"] != stock
        or info["status"] != 200
        or info["date"].replace("-", "") != name[7:15]
        or info["sha256"] != doc["sha256"]
        or _sha(path) != doc["sha256"]
        or info["annId"] != doc["annId"]
        or _sha(meta) != doc["metadata_sha256"]
    ):
        raise ValueError(f"交易所原件、证券代码或校验和不符 {name}")
    with path.open("rb") as stream:
        if stream.read(4) != b"%PDF":
            raise ValueError("交易所原件不是 PDF。")
    for f in (path, meta):
        hashes[f.relative_to(dest).as_posix()] = _sha(f)
    return info


def _interval(item: dict, dest: Path, hashes: dict) -> dict:
    stock = item["stock"]
    if not re.fullmatch(r"[0-9]{6}\.SZ", stock):
        raise ValueError("证券代码无效。")
    rule = item["rule"]
    if rule not in RULES or set(item["documents"]) != set(RULES[rule]):
        raise ValueError("停牌证据链不完整。")
    docs = {role: _original(dest, stock, d, hashes) for role, d in item["documents"].items()}
    start = _date(item["start"])
    until = _date(item["until"])
    if until <= start or (rule == "one_session" and (until - start).days != 1):
        raise ValueError("停牌边界不符。")
    if rule in ("exit_trading", "mandatory_no_exit") and (
        "终止上市决定" not in docs["decision"]["title"]
        or not item.get("decision_no")
        or "停牌" not in docs["halt"]["title"]
        or _date(docs["decision"]["date"]) < start
    ):
        raise ValueError("必须有股票停牌起点及交易所终止决定。")
    if rule == "mandatory_no_exit" and (
        "终止上市" not in docs["delist"]["title"]
        or "摘牌" not in docs["delist"]["title"]
        or not item.get("no_exit_trading")
        or _date(docs["delist"]["date"]) > until
    ):
        raise ValueError("缺少不进入退市整理期的正式公告。")
    primary = docs["halt"]
    return {
        "stock": stock,
        "start": start,
        "until": until,
        "rule": rule,
        "available_date": max(_date(d["date"]) for d in docs.values()),
        "market_status": "suspended",
        "source": "SZSE.issuer_notice." + rule,
        "source_url": primary["source_url"],
        "source_sha256": primary["sha256"],
        "announcement_ids": ",".join(str(docs[k]["annId"]) for k in RULES[rule]),
    }


def match(
    target: pd.DataFrame, intervals: pd.DataFrame, roster: pd.DataFrame, positive: pd.DataFrame
) -> pd.DataFrame:
    """Only [explicit suspension start, confirmed reopening / delisting) may cover a target."""
    if target.duplicated(KEYS).any() or target[KEYS].isna().any(axis=None):
        raise ValueError("待核对日期重复或缺失。")
    i = intervals.merge(
        roster[["stock", "list_date", "delist_date"]], on="stock", validate="many_to_one", how="left"
    )
    if (
        i.list_date.isna().any()
        or (i.start < i.list_date).any()
        or (i["until"] <= i.start).any()
        or (i["until"] > i.delist_date).any()
        or (i.rule.eq("mandatory_no_exit") & ~i["until"].eq(i.delist_date)).any()
    ):
        raise ValueError("公告区间与上市、退市日期不符。")
    for table, key in ((positive, "成交"), (target, "目标")):
        joined = table[KEYS].merge(i, on="stock")
        covered = joined[joined.date.ge(joined.start) & joined.date.lt(joined["until"])]
        if key == "成交" and len(covered):
            hit = covered.iloc[0]
            raise ValueError(f"停牌与成交证据冲突 {hit.stock} {hit.date.date()}")
        if covered.duplicated(KEYS).any():
            raise ValueError("停牌证据区间重叠。")
    return covered.sort_values(KEYS, ignore_index=True)


def _inputs(history: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    names = [
        "nontrading/missing.parquet",
        "capture/disputes.parquet",
        "capture/roster.parquet",
        "capture/market.parquet",
        "prices/quotes.parquet",
        "quotes/quotes.parquet",
        "capture/benchmark.parquet",
    ]
    hashes = {name: _sha(history / name) for name in names}
    checked = json.loads((history / "nontrading/receipt.json").read_bytes())
    if checked["files"]["missing.parquet"] != hashes[names[0]]:
        raise ValueError("上一轮待核清单校验失败。")
    target = pd.read_parquet(history / names[0], columns=KEYS)
    issues = pd.read_parquet(
        history / names[1],
        columns=[*KEYS, "reason", "ref_close", "has_trade_price", "volume", "market_status"],
    )
    t = target.merge(issues, on=KEYS, how="left", validate="one_to_one")
    if (
        not t.reason.eq("no_raw").all()
        or t.market_status.notna().any()
        or t.ref_close.gt(0).any()
        or t.volume.gt(0).any()
        or t.has_trade_price.eq(True).any()
    ):
        raise ValueError("已有成交或状态，不能按待核无行情处理。")
    days = pd.read_parquet(history / names[6], columns=["date"]).date
    if not target.date.isin(days).all():
        raise ValueError("日期不在历史交易日历中。")
    roster = pd.read_parquet(history / names[2])
    market = pd.read_parquet(history / names[3], columns=[*KEYS, "volume", "has_trade_price"])
    prices = [
        market.loc[market.volume.gt(0) | market.has_trade_price.eq(True), KEYS],
        issues.loc[issues.ref_close.gt(0) | issues.has_trade_price.eq(True), KEYS],
    ]
    prices.extend(pd.read_parquet(history / name, columns=KEYS) for name in names[4:6])
    return (
        target,
        roster,
        pd.concat([x[x.stock.isin(target.stock)] for x in prices], ignore_index=True).drop_duplicates(),
        hashes,
    )


def build(history: Path, dest: Path) -> dict:
    """Materialize staged, retrospective evidence only. No account or production writes."""
    target, roster, positive, inputs = _inputs(history)
    path = dest / "review.json"
    hashes = {"review.json": _sha(path)}
    reviewed = json.loads(path.read_bytes())
    intervals = pd.DataFrame([_interval(item, dest, hashes) for item in reviewed])
    audit = match(target, intervals, roster, positive)
    remaining = target.merge(audit[KEYS], on=KEYS, how="left", indicator=True, validate="one_to_one")
    missing = remaining.loc[remaining._merge.eq("left_only"), KEYS]
    files = {}
    for name, table in (
        ("status", audit[STATUS]),
        ("audit", audit),
        ("missing", missing),
        ("intervals", intervals),
    ):
        output = dest / (name + ".parquet")
        _write(output, table)
        files[output.name] = _sha(output)
    receipt = {
        "created_at": _now(),
        "research_only": True,
        "point_in_time": False,
        "execution_allowed": False,
        "scope": "逐股核对历史停牌，复牌或摘牌当日不计入。公告披露前不可用于交易、前向观察和训练。",
        "target": len(target),
        "confirmed": len(audit),
        "missing": len(missing),
        "stocks": audit.stock.nunique(),
        "by_rule": audit.rule.value_counts().to_dict(),
        "inputs": inputs,
        "files": files,
        "originals": hashes,
    }
    _write(dest / "receipt.json", receipt)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("session")
    args = parser.parse_args()
    if not all(re.fullmatch(r"[0-9]{8}-[0-9]{6}-[0-9a-f]{8}", key) for key in (args.archive, args.session)):
        parser.error("invalid session")
    history = ARTIFACT_ROOT / "v3_history/staging" / args.archive
    dest = ARTIFACT_ROOT / "v3_evidence" / args.session / "status"
    if dest.resolve() != dest:
        raise ValueError("不支持重定向的临时目录。")
    result = build(history, dest)
    print({k: v for k, v in result.items() if k not in ("files", "inputs", "originals")})


if __name__ == "__main__":
    main()
