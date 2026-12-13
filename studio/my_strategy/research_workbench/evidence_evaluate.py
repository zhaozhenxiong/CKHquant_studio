"""Chronological comparison of evidence retrieval modes on stored historical cases."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from my_strategy.core.run_context import create_run_context
from . import evidence_api, evidence_store


def _reference_rows(connection, start: str, end: str, window: int, cap: int) -> list:
    positions = connection.execute(
        'SELECT symbol,"end",outcomes FROM cases WHERE window=? AND "end" BETWEEN ? AND ? '
        'AND json_type(outcomes, \'$."20"\') IS NOT NULL ORDER BY "end",symbol',
        (window, start, end),
    ).fetchall()
    # Fixed positions across the date-ordered set. The outcome values play no part in selection.
    indices = np.linspace(0, len(positions) - 1, min(cap, len(positions)), dtype=int)
    return [positions[position] for position in indices]


def _metrics(records: list[dict]) -> dict:
    output = {"queries": len(records), "latency_p95_ms": None, "top_case_tag_overlap": None, "horizons": {}}
    if not records:
        return output
    output["latency_p95_ms"] = round(float(np.quantile([row["latency_ms"] for row in records], 0.95)), 1)
    overlap = [row["tag_overlap"] for row in records if row["tag_overlap"] is not None]
    output["top_case_tag_overlap"] = float(np.mean(overlap)) if overlap else None
    for horizon in evidence_api.HORIZONS:
        values = [(row["actual"][horizon]["return"], row["statistics"][horizon]) for row in records
                  if horizon in row["actual"] and row["statistics"][horizon]["sufficient"]]
        count = len(values)
        output["horizons"][horizon] = {
            "evaluated": count, "coverage": count / len(records),
            "direction_brier": float(np.mean([(stats["positive_fraction"] - (actual > 0)) ** 2
                                              for actual, stats in values])) if count else None,
            "median_return_mae": float(np.mean([abs(stats["median_return"] - actual)
                                                for actual, stats in values])) if count else None,
            "interquartile_coverage": (sum(stats["p25_return"] <= actual <= stats["p75_return"]
                                          for actual, stats in values) / count) if count else None,
        }
    return output


def evaluate(path: Path | None, start: str, end: str, window: int, cap: int) -> dict:
    index = evidence_store.status(path)
    if index["status"] != "ready":
        raise ValueError("索引待构建。")
    records = {mode: [] for mode in evidence_api.MODES}
    with evidence_store.open_index(path) as connection:
        references = _reference_rows(connection, start, end, window, cap)
    for reference in references:
        symbol, anchor = reference["symbol"], reference["end"]
        actual = json.loads(reference["outcomes"])
        for mode, rows in records.items():
            began = perf_counter()
            result = evidence_api.search(symbol, as_of=anchor, window=window, mode=mode, path=path)
            elapsed = (perf_counter() - began) * 1000
            tags = set(result.get("query", {}).get("tags", []))
            overlaps = [len(tags & set(case["tags"])) / max(len(tags | set(case["tags"])), 1)
                        for case in result["cases"]]
            rows.append({
                "symbol": symbol, "anchor": anchor, "actual": actual, "statistics": result["statistics"],
                "latency_ms": elapsed, "tag_overlap": float(np.mean(overlaps)) if overlaps else None,
            })
    return {
        "index": index, "range": {"start": start, "end": end}, "window": window,
        "metrics": {mode: _metrics(rows) for mode, rows in records.items()}, "queries": records,
        "method": "按日期分布抽样。每个查询只检索早期案例与当日已经成熟的结果。各模式共用查询。",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path)
    parser.add_argument("--start", required=True, type=evidence_api._day)
    parser.add_argument("--end", required=True, type=evidence_api._day)
    parser.add_argument("--window", default=60, choices=evidence_api.WINDOWS, type=int)
    parser.add_argument("--queries", default=36, type=int)
    args = parser.parse_args()
    if not 1 <= args.queries <= 100 or args.start > args.end:
        parser.error("日期范围或抽样数无效。")
    report = evaluate(args.index, args.start, args.end, args.window, args.queries)
    index = report["index"]
    context = create_run_context(
        task="research-evidence-eval", as_of_date=args.end,
        config={"start": args.start, "end": args.end, "window": args.window, "queries": args.queries},
        data_version=str(index.get("data_version") or index["run_id"]),
    )
    destination = context.subdir("reports") / "evidence-evaluation.json"
    staging = destination.with_suffix(".tmp")
    staging.write_text(json.dumps({"run": context.to_dict(), **report}, ensure_ascii=False, indent=2), encoding="utf-8")
    staging.replace(destination)
    print(json.dumps({"run_id": context.run_id, "report": str(destination), "metrics": report["metrics"]},
                     ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
