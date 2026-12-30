"""Rolling, descriptive D+5 forecasts. No orders, performance claims or registry changes."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import numpy as np

from my_strategy.core.run_context import create_run_context, stable_hash
from . import stock_chart_api as chart
from . import stock_chart_forecast as model
from .runner import write_json


def collect(symbols: list[str], start: str, end: str) -> Path:
    """Sample non-overlapping five-session windows, without passing labels to Kronos."""
    sessions = [day for day in chart._calendar() if start <= day <= end]
    dates = sessions[::-5][1:][::-1]
    if not dates:
        raise ValueError("研究区间不足五个未来交易日。")
    settings = {"symbols": symbols, "dates": dates, "parameters": model.PARAMETERS}
    ctx = create_run_context(task="stock-path-study", as_of_date=end, config=settings,
                             data_version=stable_hash(sessions), seed=model.PARAMETERS["seed"])
    root = ctx.run_dir()
    print(root, flush=True)
    index = {"config": settings, "run": ctx.to_dict(), "rows": [], "failures": []}
    for symbol in symbols:
        bars = {bar["time"]: bar for bar in chart.view(symbol, start=start, end=end)["bars"]
                if bar.get("close") is not None}
        for offset in range(0, len(dates), 8):
            inputs, proofs = [], []
            for day in dates[offset:offset + 8]:
                try:
                    request, proof = model._input({"symbol": symbol, "bars": [bars[day]]}, None)
                    inputs.append(request)
                    proofs.append(proof)
                except (KeyError, OSError, ValueError) as exc:
                    index["failures"].append({"symbol": symbol, "day": day, "error": str(exc)})
            if not inputs:
                continue
            started = monotonic()
            results = model._worker(inputs)
            seconds = (monotonic() - started) / len(inputs)
            for request, proof, result in zip(inputs, proofs, results, strict=True):
                day = request["as_of"]
                last = request["future_dates"][-1]
                try:
                    model._validate_result(request, result)
                    prediction = model.stock_chart_research._prediction(result, symbol, [bars[day]])
                    path = root / "data_snapshots" / f"{symbol}_{day}.json"
                    write_json(path, {"request": request, "references": proof, "result": result})
                    index["rows"].append({"symbol": symbol, "day": day, "end": last, "seconds": seconds,
                                          "anchor": bars[day]["close"], "status": prediction["status"],
                                          "target": bars[last]["close"], "sha256": model._sha(path)})
                except (KeyError, ValueError) as exc:
                    index["failures"].append({"symbol": symbol, "day": day, "error": str(exc)})
            write_json(root / "reports" / "collection.json", index)
            print(symbol, offset, len(index["rows"]), len(index["failures"]), flush=True)
    write_json(root / "reports" / "collection.json", index)
    return root


ARMS = {"A": (), "B": ("rag",), "C": ("knn",), "D": ("multimodal",),
        "E": ("knn", "multimodal"), "F": ("rag", "knn", "multimodal")}


def _metrics(rows: list[dict], arm: str) -> dict:
    if not rows:
        return {"n": 0}
    actual = np.array([row["actual"] for row in rows])
    estimates = np.array([row["predictions"][arm] for row in rows])
    errors = actual[:, None] - estimates
    q = np.array([.1, .5, .9])
    return {"n": len(rows), "direction": float(np.mean(np.sign(actual) == np.sign(estimates[:, 1]))),
            "mae": float(np.mean(abs(errors[:, 1]))), "rmse": float(np.sqrt(np.mean(errors[:, 1] ** 2))),
            "pinball": float(np.mean(np.maximum(q * errors, (q - 1) * errors))),
            "coverage": float(np.mean((errors[:, 0] >= 0) & (errors[:, 2] <= 0))),
            "seconds": float(np.mean([row["seconds"] + row["incremental_seconds"][arm] for row in rows]))}


def evaluate(root: Path, *, export_calibration: bool = False) -> dict:
    """Compare on exactly matched origins. Only quality-approved cases enter calibration."""
    from . import stock_forecast_fusion as fusion
    from .stock_forecast_scores import scores

    source = root / "reports/collection.json"
    index = json.loads(source.read_bytes())
    config = index["config"]
    if (len(index["rows"]) + len(index["failures"]) != len(config["dates"]) * len(config["symbols"])
            or index["run"]["run_id"] != root.name or index["run"]["task"] != "stock-path-study"):
        raise ValueError("采样尚未完成或来源不匹配。")
    ctx = create_run_context(task="stock-path-comparison", as_of_date=index["run"]["as_of_date"],
                             config={"source": root.name, "arms": ARMS}, data_version=model._sha(source))
    observations, results, excluded = [], [], list(index["failures"])
    for row in sorted(index["rows"], key=lambda item: item["day"]):
        symbol, day = row["symbol"], row["day"]
        if row["status"] != "pass":
            excluded.append({"symbol": symbol, "day": day, "error": "quality_fail"})
            continue
        path = root / "data_snapshots" / f"{symbol}_{day}.json"
        raw = path.read_bytes()
        model._check_sha(sha256(raw).hexdigest(), row["sha256"], path.name)
        bundle = json.loads(raw)
        prediction = model.stock_chart_research._prediction(
            model._validate_result(bundle["request"], bundle["result"]), symbol, [{"time": day, "close": row["anchor"]}])
        if prediction["dates"][-1] != row["end"] or prediction["status"] != "pass":
            raise ValueError("预测窗口或质量不一致。")
        started = monotonic()
        experts = scores(symbol, day)
        current = fusion.ranks(experts, day)
        retrieval_time = monotonic() - started
        estimates, times, missing = {}, {}, {}
        for arm, names in ARMS.items():
            if any(k not in current for k in names):
                missing[arm] = "缺少同日评分"
                continue
            start = monotonic()
            if names:
                try:
                    forecast = fusion.reweight(prediction, {k: current[k] for k in names}, observations, day)
                except ValueError as exc:
                    missing[arm] = str(exc)
                    continue
            else:
                forecast = prediction
            last = forecast["forecast"][-1]
            estimates[arm] = [last[k] / row["anchor"] - 1 for k in ("close_p10", "close", "close_p90")]
            times[arm] = (retrieval_time if names else 0) + monotonic() - start
        results.append({**row, "actual": row["target"] / row["anchor"] - 1, "predictions": estimates,
                        "incremental_seconds": times, "missing": missing, "experts": experts})
        terminal = np.asarray(prediction["samples"])[:, -1, 3]
        position = float(np.mean(np.sign(row["target"] - terminal)))
        observations.append({"symbol": symbol, "day": day, "end": row["end"], "ranks": current,
                             "position": position})
    paired = [row for row in results if len(row["predictions"]) == len(ARMS)]
    report = {"run": ctx.to_dict(), "source": root.name, "arms": ARMS, "config": config,
              "scope": "retrospective_research_only", "matched": {key: _metrics(paired, key) for key in ARMS},
              "available": {key: sum(key in row["predictions"] for row in results) for key in ARMS},
              "excluded": excluded, "results": results}
    output = ctx.subdir("reports") / "comparison.json"
    write_json(output, report)
    if paired:
        calibration = ctx.subdir("reports") / "calibration.json"
        data = {"schema": "khquant_stock_path_calibration_v1", "run_id": ctx.run_id, "collection": root.name,
                "parameters": config["parameters"], "comparison_sha256": model._sha(output), "observations": observations}
        write_json(calibration, data)
        if export_calibration:
            write_json(fusion.CALIBRATIONS / f"{ctx.run_id}_{model._sha(calibration)}.json", data)
    print(output, report["matched"], report["available"], len(excluded), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", nargs="+")
    parser.add_argument("--start")
    parser.add_argument("--end")
    parser.add_argument("--collection", type=Path)
    parser.add_argument("--export-calibration", action="store_true", help="将本次校准单独留给个股研究图使用")
    args = parser.parse_args()
    if args.collection:
        folder = args.collection
    elif args.symbols and args.start and args.end:
        folder = collect([chart._symbol(item) for item in args.symbols], chart._date(args.start), chart._date(args.end))
    else:
        parser.error("指定 --symbols --start --end 或已有的 --collection")
    evaluate(folder.resolve(strict=True), export_calibration=args.export_calibration)
