"""Seal six comparable research variants and expose an integrity-checked read-only view."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from . import v3_evidence_data as data
from . import v3_history as history
from . import v3_runtime as rt
from .runner import write_json

LABELS = {
    "A": "补齐前的历史基线",
    "B": "补非交易状态与复权",
    "C": "补齐行业，沿用原执行规则",
    "D": "单列风险警示，保留原选股",
    "E": "按收盘和次日开盘限制买入",
    "F": "同一行情独立重训，沿用原执行规则",
}


def _row(phase, run, report, source, sessions, risk):
    if (
        report["run_id"] != run
        or report["source_history"] != source
        or report["sessions"] != sessions
        or report["status"] != "completed"
        or report["cost"] != "double"
        or not report["research_only"]
        or report["publication_allowed"]
        or len(report["arms"]) != 14
        or {a["id"] for a in report["arms"]} != {f"V3-{i:02}" for i in range(1, 15)}
        or not all(
            all(
                a["checks"].get(key) is True
                for key in ("cash_verified", "equity_verified", "next_session_verified")
            )
            for a in report["arms"]
        )
    ):
        raise ValueError("回放不可比较或账本核验失败 " + phase)
    if phase in ("D", "E") and (
        report["variant"] != phase
        or not report["verified"]
        or report["warning_hash"] != risk["files"]["warnings.parquet"]
        or report["unknown_fills"]
    ):
        raise ValueError("警示证据与回放不一致。")
    arm = next(a for a in report["arms"] if a["id"] == "V3-14")
    return {
        "phase": phase,
        "label": LABELS[phase],
        "run": run,
        "return_pct": arm["net_return"] * 100,
        "drawdown_pct": arm["drawdown"] * 100,
        "orders": arm["trades"] + arm["blocked"],
        "warning_fills": arm["warning_fills"] if phase in ("D", "E") else None,
        "proxy_preclose_fills": arm.get("proxy_preclose_fills"),
    }


def seal(pointer, interim, d, e, f):
    from . import v3_evidence_replay as diagnostic
    from . import v3_evidence_train as experiment
    from . import v3_history_replay as replay

    doc, _ = history.load(pointer)
    prev, _ = history.load(interim)
    ext = doc["data"]["enrichment"]
    root = data.folder(ext["batch"])
    if (root / "release.json").exists():
        raise FileExistsError("不可覆盖研究版本。")
    if (
        ext["phase"] != "C"
        or prev["extension"]["phase"] != "B"
        or prev["extension"]["baseline"] != ext["baseline"]
        or any(prev["extension"]["receipts"][k] != ext["receipts"][k] for k in ("factors", "status"))
    ):
        raise ValueError("对照版本使用了不同的输入。")
    risk = history._json(root / "warnings/receipt.json")
    if (
        risk["history"] != ext["inputs"]["run_id"]
        or risk["rows"] != ext["totals"]["expected"]
        or risk["sessions"] != ext["sessions"]
        or not risk["research_only"]
        or risk["publication_allowed"]
    ):
        raise ValueError("风险警示和行情覆盖不一致。")
    runs = [ext["inputs"]["replay_run"], interim["replay_run"], pointer["replay_run"], d, e, f]
    sources = [ext["inputs"]["run_id"], prev["run_id"]] + [doc["run_id"]] * 4
    rows = []
    summaries = {}
    for phase, run, source in zip(LABELS, runs, sources, strict=True):
        path = rt.folder(run) / "reports/summary.json"
        if phase in ("A", "B", "C"):
            report = replay.summary(run, source)
        elif phase in ("D", "E"):
            report = diagnostic.summary(run, source)
        else:
            report = history._json(path)
            trained, _, origin = experiment._load(report["training"])
            if origin["run_id"] != source or trained["model_id"] != report["model_id"]:
                raise ValueError("重训来源不一致。")
        rows.append(_row(phase, run, report, source, doc["scoring"]["sessions"], risk))
        summaries[run] = rt.checksum(path)
    publication = {
        "history": pointer,
        "interim": interim,
        "comparison": rows,
        "summaries": summaries,
        "warning_hash": rt.checksum(root / "warnings/receipt.json"),
        "research_only": True,
    }
    target = root / "release.json"
    write_json(target, publication)
    out = {**pointer, "evidence_sha256": rt.checksum(target)}
    load({**doc, **out})
    write_json(root / "preview.json", out)
    return out


def _verify(path, digest):
    stat = path.stat()
    history._verified(path, digest, stat.st_mtime_ns, stat.st_size, stat.st_ino)


def load(doc):
    extension = doc["data"].get("enrichment")
    if not extension:
        return None
    root = data.folder(extension["batch"])
    target = root / "release.json"
    _verify(target, doc.get("evidence_sha256"))
    release = history._json(target)
    if (
        not release["research_only"]
        or release["history"]["run_id"] != doc["run_id"]
        or release["history"]["replay_run"] != doc.get("replay_run")
    ):
        raise ValueError("历史版本与研究比较不一致。")
    for name, digest in extension["receipts"].items():
        _verify(root / name / "receipt.json", digest)
    for run, digest in release["summaries"].items():
        _verify(rt.folder(run) / "reports/summary.json", digest)
    _verify(root / "warnings/receipt.json", release["warning_hash"])
    risk = history._json(root / "warnings/receipt.json")
    for name, digest in risk["files"].items():
        _verify(root / "warnings" / name, digest)
    if sum(risk["counts"].values()) != risk["rows"] or risk["rows"] != extension["totals"]["expected"]:
        raise ValueError("警示证券日总数不一致。")
    for state in ("normal", "ST", "*ST", "delisting", "unknown", "conflict"):
        risk["counts"].setdefault(state, 0)
    return {
        **{k: extension[k] for k in ("from", "through", "sessions", "totals", "repairs")},
        "comparison": release["comparison"],
        "risk": {k: v for k, v in risk.items() if k != "files"},
    }


def annotate(doc, rows, *, symbol=None, day=None):
    """Only append a provenance field. Never change scored, eligible, orders, ranks or returns."""
    if not rows or not doc.get("extension"):
        return
    load(doc)
    root = data.folder(doc["extension"]["batch"])
    filt = [("stock", "=", symbol)] if symbol else [("date", "=", pd.Timestamp(day))]
    table = pd.read_parquet(root / "warnings/warnings.parquet", filters=filt)
    lookup = {
        str(v.date.date()) if symbol else v.stock: {
            "open": v.warning_open,
            "close": v.warning_close,
            "source": v.source,
            "available_at": v.available_at.isoformat() + "+08:00",
            "url": v.warning_url,
            "effective": str(v.effective.date()),
            "sha256": v.warning_sha256,
            "research_only": True,
        }
        for v in table.itertuples(index=False)
    }
    for row in rows:
        key = row["date" if symbol else "stock"]
        if key in lookup:
            row["warning"] = lookup[key]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest", type=Path)
    print(seal(**json.loads(cli.parse_args().manifest.read_text(encoding="utf8"))))
