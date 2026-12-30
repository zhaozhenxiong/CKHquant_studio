"""Retrospective risk classifications. No backdating of a newly published observation."""

from __future__ import annotations

import argparse

import pandas as pd

from . import v3_evidence_data as evidence
from . import v3_history as history
from . import v3_history_data as base
from . import v3_runtime as rt
from . import v3_warning_archive as archive
from .runner import _write_table, write_json

CLOCK = pd.Timedelta(hours=9, minutes=30)
FIELDS = ["stock", "effective", "state", "source", "url", "sha", "available_at"]


def events(pool, days, table, changes, rec, dec):
    """Start with historical names only. Explicit dated changes supersede filing headers."""
    cutoff = table.stock.map(pool.list_date).clip(lower=days[0])
    old = table[table.published.lt(cutoff)].sort_values(["published", "stock", "url"])
    if old.groupby(["stock", "published"]).state.nunique().gt(1).any():
        raise ValueError("期初存在冲突的证券简称。")
    seed = old.drop_duplicates("stock", keep="last").copy()
    seed["available_at"] = seed.published + archive.CLOSE
    seed["effective"] = seed.published
    seed["source"] = "交易所历史公告简称"
    sz = changes.rename(columns={"after": "state"}).copy()
    # The register has a trading date, no intraday publication timestamp.
    # Use the opening name as observed in retrospect, never as a prior-close signal.
    sz["available_at"] = sz.effective + CLOCK
    sz["source"] = "深交所简称变更表（按生效日开盘复原）"
    sz["url"], sz["sha"] = rec["url"], rec["sha256"]
    sh = dec[dec.effective.notna()].sort_values(["published", "url"]).copy()
    sh["source"] = "上交所公告（核对镜像原文）"
    sh["available_at"] = sh.published + archive.CLOSE
    transitions = pd.concat([sz[FIELDS], sh[FIELDS]], ignore_index=True)
    if transitions.groupby(["stock", "effective"]).state.nunique().gt(1).any():
        raise ValueError("同一证券的状态相互冲突。")
    transitions = transitions.drop_duplicates(["stock", "effective"], keep="first")
    # Filing headers sometimes still carry the pre-change name on the effective date.
    prior = seed.set_index("stock").published
    transitions = transitions[
        transitions.effective.ge(transitions.stock.map(prior)) & transitions.effective.le(days[-1])
    ]
    if not transitions.available_at.le(transitions.effective + CLOCK).all():
        raise ValueError("不能提前使用尚未披露的变更。")
    changeset = (
        pd.concat([seed[FIELDS], transitions], ignore_index=True)
        .drop_duplicates(["stock", "effective"], keep="last")
        .sort_values(["effective", "stock"])
    )
    if not pool.index.difference(changeset.stock).empty or changeset[FIELDS].isna().any(axis=None):
        raise ValueError("缺少期初警示依据。")
    observed = table[table.published.ge(days[0]) & table.published.le(days[-1])].sort_values("published")
    audit = pd.merge_asof(observed, changeset, left_on="published", right_on="effective", by="stock")
    diff = audit[audit.state_y.notna() & audit.state_x.ne(audit.state_y)]
    if diff.published.ne(diff.effective).any():
        raise ValueError(
            "后续公告简称与生效证据冲突 "
            + str(diff.loc[diff.published.ne(diff.effective), "stock"].unique()[:10])
        )
    return changeset.reset_index(drop=True), diff


def panel(slots, changeset):
    if slots.duplicated(["date", "stock"]).any() or changeset.duplicated(["stock", "effective"]).any():
        raise ValueError("警示证券日或事件重复。")
    out = pd.merge_asof(
        slots.sort_values("date", kind="stable"),
        changeset.sort_values("effective"),
        left_on="date",
        right_on="effective",
        by="stock",
    )
    for clock, limit in (("open", CLOCK), ("close", pd.Timedelta(hours=15))):
        out["warning_" + clock] = out.state.where(out.available_at.le(out.date + limit), "unknown").fillna(
            "unknown"
        )
    return out.drop(columns="state").rename(columns={"url": "warning_url", "sha": "warning_sha256"})


def build(batch):
    root = evidence.folder(batch)
    folder = root / "warnings"
    if (folder / "receipt.json").exists():
        raise FileExistsError("警示证据已封存。")
    state = history._json(root / "baseline/state.json")
    old, files = history.load(state["history"])
    paths = history.native.load(state["account"]["native_run"])
    roster = pd.read_parquet(paths["roster"]).set_index("stock")
    days = pd.DatetimeIndex(
        [*pd.read_parquet(files["benchmark"]).date, pd.Timestamp(state["account"]["date"])]
    )
    slots = base.slots(roster, days)
    pool = roster.loc[slots.stock.unique()]
    table, manifest = archive.archive(folder, pool.index)
    sz, rec = archive.register(folder, pool.index, manifest)
    dec = archive.decisions(folder, table)
    changeset, conflicts = events(pool, days, table, sz, rec, dec)
    out = panel(slots, changeset)
    counts = out.warning_close.value_counts().to_dict()
    if (
        not out.warning_open.equals(out.warning_close)
        or counts.get("unknown", 0)
        or counts.get("conflict", 0)
    ):
        raise ValueError("警示状态未闭合。")
    latest = out[out.date.eq(days[-1])].set_index("stock")
    manifest["riskS.json"] = archive.checked(folder / "riskS.json", folder / "riskS.json.meta.json")
    current = {
        a["INSTRUMENT_ID"] + ".SH": archive.state(a["INSTRUMENT_SHORT"])
        for a in history._json(folder / "riskS.json")["result"]
        if a["INSTRUMENT_ID"] + ".SH" in latest.index
    }
    check = latest.loc[
        pool.board.reindex(latest.index).eq("sh_main") & latest.warning_close.ne("normal"), "warning_close"
    ]
    if current != check.to_dict():
        raise ValueError("上交所主板警示名单与复原末态不符。")
    hashes = {}
    for name, frame in {
        "warnings": out,
        "events": changeset,
        "disclosures": table,
        "parsed": dec,
        "prior_headers": conflicts,
    }.items():
        path = folder / (name + ".parquet")
        _write_table(path, frame.reset_index(drop=True))
        hashes[path.name] = rt.checksum(path)
    write_json(folder / "sources.json", manifest)
    hashes["sources.json"] = rt.checksum(folder / "sources.json")
    within = changeset[
        changeset.effective.between(days[0], days[-1]) & changeset.source.ne("交易所历史公告简称")
    ]
    summary = {
        "batch": batch,
        "history": old["run_id"],
        "sessions": len(days),
        "stocks": len(pool),
        "rows": len(out),
        "counts": counts,
        "events": within.stock.str[-2:].value_counts().to_dict(),
        "notices": len(table),
        "indexed": len(manifest),
        "pdf": len(dec),
        "explicit_dates": int(dec.effective.notna().sum()),
        "same_day_prior_headers": len(conflicts),
        "sh_main_check": len(current),
        "research_only": True,
        "point_in_time_certified": False,
        "automatic_approval": False,
        "publication_allowed": False,
        "files": hashes,
        "method": "历史公告简称起点，按上交所实施公告和深交所生效日变更复原。开盘时点为研究假设，未知不视为普通。",
    }
    write_json(folder / "receipt.json", summary)
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("batch")
    print(build(cli.parse_args().batch))
