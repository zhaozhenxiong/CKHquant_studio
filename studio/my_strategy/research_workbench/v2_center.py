"""Publish a verified development-only research view, separate from all strategy aliases."""
from __future__ import annotations

import argparse
from functools import lru_cache
import logging
from pathlib import Path
import re
import sqlite3
from urllib.parse import parse_qs

import numpy as np
import pandas as pd

from my_strategy.core.paths import ARTIFACT_ROOT
from my_strategy.core.run_context import create_run_context, stable_hash
from . import expert_full_rag_round as rounds, expert_replay, latent_api
from .evidence_build import _lock
from .runner import write_json

LOG = logging.getLogger(__name__)
CURRENT = ARTIFACT_ROOT / "research_v2" / "current.json"
SCHEMA = "khquant_research_v2_1"
KEYS = ["date", "stock"]
HEALTH_NAMES = {"knn_v1": "原在线 KNN", "knn_v2": "连续 KNN", "multi_v1": "原多模态",
                "multi_v2": "滚动多模态", "base_v1": "原 68/32", "base_v2": "滚动 68/32"}
VARIANTS = {"knn_120d": "KNN · 120 日", "knn_v2": "KNN · 250 日", "knn_500d": "KNN · 500 日",
            "knn_expanding": "KNN · 扩展窗", "knn_decay": "KNN · 时间衰减", "knn_core": "KNN · 3 个特征",
            "knn_k12": "KNN · 12 个近邻", "knn_k48": "KNN · 48 个近邻", "knn_k96": "KNN · 96 个近邻",
            "multi_120d": "多模态 · 120 日", "multi_v2": "多模态 · 250 日", "multi_500d": "多模态 · 500 日",
            "multi_expanding": "多模态 · 扩展窗", "multi_domestic": "多模态 · 仅境内"}
REPORT = "reports/summary.json"


def _completed(task: str, run: str, record: dict) -> tuple[dict, str]:
    root = latent_api._run_folder(run)
    meta = latent_api._read(expert_replay._file(root, "metadata.json"))
    config = meta["config"]
    status = latent_api._read(expert_replay._file(root, "status.json"))
    if (meta["task"] != f"v2-{task}" or meta["run_id"] != run or config["round_id"] != record["run_id"]
            or (config.get("frozen_selection") or config.get("selection")) != record["selection_sha256"]
            or status["status"] != "completed" or stable_hash(config) != meta["config_hash"]):
        raise ValueError(f"{task} 运行尚未完成或冻结轮次、配置摘要不一致。")
    path = expert_replay._file(root, "reports/v2_stability.json" if task == "stability" else REPORT)
    report = latent_api._read(path)
    sha = expert_replay._sha(path)
    if (status.get("report_sha256", sha) != sha or report.get("run_id", report.get("run", {}).get("run_id")) != run
            or report.get("status", "completed") != "completed"):
        raise ValueError(f"{task} 报告与任务不匹配。")
    return report, sha


def _stability(report: dict) -> dict:
    rows = []
    root = latent_api._run_folder(report["run_id"])
    for cost in ("normal", "double"):
        entry = report["costs"][cost]
        offsets = entry["offsets"]
        if sorted(r["offset"] for r in offsets) != list(range(report["period"])):
            raise ValueError("调仓偏移未完整复验。")
        cases = [("同窗现任", None, entry["baseline"])]
        cases.extend((f"偏移 {r['offset']}", r["offset"], r) for r in offsets)
        cases += [("排名缓冲", None, entry["buffered"]), ("分批轮动", None, entry["staggered"])]
        for account in [*(r[2] for r in cases), *entry["staggered"]["sleeves"]]:
            if not {"trades", "orders", "positions", "daily"} <= set(account["files"]):
                raise ValueError("调仓复验账本不完整。")
            for name, sha in account["files"].items():
                _verified(root, f"backtests/{account['account']}/{name}.parquet", sha)
        for label, offset, row in cases:
            rows.append({"label": label, "offset": offset, "cost": cost, "baseline_return": entry["baseline"]["net_return"],
                         "drawdown": row["max_drawdown"],
                         **{k: row[k] for k in ("fees", "slippage", "turnover", "trades", "net_return")}})
    return {**{key: report[key] for key in ("start", "end", "period", "anchor")}, "rows": rows}


def _experiments(runs: dict, reports: dict) -> list[dict]:
    from . import v2_ablation, expert_decision_evidence
    from .v2_fusion import POLICIES

    output = []
    dates = None
    identities = set()
    modes = {"ablation": [f"fixed_{w}" for w in rounds.AUTO_WEIGHTS], "fusion": list(POLICIES),
             "grid": ["control_0", *(f"grid_{i+1:02}" for i in range(reports["grid"]["settings"]["budget"]))]}
    if "joint" in reports:
        from .v2_joint_review import verified_modes
        modes["joint"] = verified_modes(runs, reports["joint"])
    for source in modes:
        root = latent_api._run_folder(runs[source])
        expected = {(cost, mode) for mode in modes[source]
                    for cost in (("double",) if source == "grid" else ("double", "normal"))}
        if {(r["cost"], r["mode"]) for r in reports[source]["experiments"]} != expected:
            raise ValueError("缺少预设实验或对照成本。")
        for row in reports[source]["experiments"]:
            key = (row["cost"], row["mode"])
            window = [point["date"] for point in row["curve"]]
            if not window or key in identities or (dates is not None and window != dates):
                raise ValueError("实验成本或日期口径不一致。")
            identities.add(key)
            dates = window
            artifacts = {item["path"]: item["sha256"] for item in row["report"]["artifacts"]}
            folders = [f"backtests/{fold}/{row['mode']}/{row['cost']}" for fold in rounds.study.DEVELOPMENT]
            tables = ("daily", "orders", "trades", "positions", "selection_daily", *expert_decision_evidence.TABLES)
            if set(artifacts) != {f"{folder}/{table}.parquet" for folder in folders for table in tables}:
                raise ValueError("开发账本缺失或实验参数不一致。")
            paths = {name: _verified(root, name, sha) for name, sha in artifacts.items()}
            daily = pd.concat([pd.read_parquet(paths[f"{folder}/daily.parquet"]) for folder in folders])
            if any(row[k] != value for k, value in v2_ablation.curve_stats(daily).items()):
                raise ValueError("开发报告与真实账户逐日账本不一致。")
            ledgers = {path: sha for path, sha in artifacts.items() if path.endswith("/trades.parquet")}
            portfolio = (row["report"]["portfolio"] if source in {"grid", "joint"}
                         else reports["stability"]["portfolios"]["candidate"])
            if any(row["params"][k] != portfolio[k] for k in ("top_n", "max_weight", "max_industry_weight", "rebalance_days")):
                raise ValueError("组合参数和实验记录不一致。")
            output.append({k: v for k, v in row.items() if k != "report"} |
                          {"run_id": runs[source], "portfolio": portfolio, "ledgers": ledgers})
    return output


def _project(folder: Path, runs: dict, reports: dict, record: dict) -> tuple[dict, dict]:
    fusion = latent_api._run_folder(runs["fusion"])
    scores = expert_replay._file(fusion, "signals/fusion.parquet")
    if expert_replay._sha(scores) != reports["fusion"]["fusion_sha256"]:
        raise ValueError("融合评分摘要变动。")
    signals = pd.read_parquet(scores)
    if len(signals) != reports["experts"]["rows"] or signals.duplicated(KEYS).any():
        raise ValueError("研究评分数量不符或重复。")
    from .expert_full_rag_panel import load
    rag, _ = load(record["standard"]["rag_panel_run_id"])
    signals = signals.merge(rag[KEYS + ["rag_case_ids"]], how="left", on=KEYS, validate="one_to_one")
    targets = []
    for name in ("oos_1", "oos_2"):
        f = expert_replay._file(fusion, f"backtests/{name}/regime/double/decision_candidates.parquet")
        candidates = pd.read_parquet(f, columns=["signal_date", "stock", "target_weight"])
        candidates["date"] = pd.to_datetime(candidates.signal_date)
        targets.append(candidates[KEYS + ["target_weight"]])
    signals = signals.merge(pd.concat(targets), on=KEYS, how="left", validate="one_to_one")
    cutoff = signals.date.max()
    if cutoff.date().isoformat() != reports["cases"]["end"]:
        raise ValueError("研究评分与案例截止不匹配。")
    last = signals.loc[signals.date.eq(cutoff)]
    market = {"date": cutoff.date().isoformat(), "regime": last.state.iloc[0],
              "coverage": float(last.rag_rank.notna().mean()),
              "top": [{"stock": row.stock, "score": float(row.regime), "rank": int(row["rank"])}
                      for _, row in last.nlargest(20, "regime").iterrows()]}
    for key in ("knn", "multi", "rag", "trend"):
        market[key + "_weight"] = float(last["regime_" + key + "_weight"].mean())
    path = folder / "signals/stocks.parquet"
    signals.sort_values(["stock", "date"]).to_parquet(path, index=False, row_group_size=8192)
    del signals
    labels = expert_replay._file(latent_api._run_folder(runs["cases"]), "signals/outcomes.parquet")
    if expert_replay._sha(labels) != reports["cases"]["sha256"]["outcomes"]:
        raise ValueError("历史案例收益摘要变动。")
    table = pd.read_parquet(labels, columns=["case_id", "end_5", "ret_5", "excess_5"])
    evidence = folder / "signals/labels.parquet"
    table.sort_values("case_id").to_parquet(evidence, index=False, row_group_size=4096)
    return market, {p.name: expert_replay._sha(p) for p in (path, evidence)}


def publish(round_id: str, **runs: str) -> str:
    """Project complete, compatible runs only. Never select a production or confirmation model."""
    record = rounds.load(round_id)
    reports, hashes = {}, {}
    required = ("experts", "cases", "ablation", "fusion", "stability", "grid")
    if "joint" in runs:
        required += ("joint",)
    for task in required:
        reports[task], hashes[task] = _completed(task, runs[task], record)
    if (reports["fusion"]["expert_id"] != runs["experts"] or reports["fusion"]["case_id"] != runs["cases"]
            or reports["stability"]["round_id"] != round_id):
        raise ValueError("融合和研究报告引用了不同输入。")
    config = {"schema": SCHEMA, "runs": runs, "round_id": round_id, "report_hashes": hashes,
              "selection": record["selection_sha256"], "projection": expert_replay._sha(Path(__file__))}
    ctx = create_run_context(task="v2-center", as_of_date=record["request"]["as_of_date"],
                             config=config, data_version=stable_hash(config))
    print(ctx.run_id, flush=True)
    try:
        experiments = _experiments(runs, reports)
        stability = _stability(reports["stability"])
        market, files = _project(ctx.run_dir(), runs, reports, record)
        data = {"status": "ready", "schema": SCHEMA, "run_id": ctx.run_id, "round_id": round_id,
                "as_of": ctx.as_of_date, "start": experiments[0]["start"], "end": experiments[0]["end"],
                "source_run_id": record["standard"]["source_run_id"], "model_id": reports["stability"]["model_id"],
                "top_n": record["selected"]["params"]["top_n"], "sources": runs,
                "health": [{"name": label, **reports["experts"]["health"][key]} for key, label in HEALTH_NAMES.items()],
                "variants": [{"name": label, **reports["experts"]["health"][key]} for key, label in VARIANTS.items()],
                "experiments": experiments, "stability": stability, "market": market,
                "rag": {k: reports["cases"][k] for k in ("coverage", "neighbors", "win_rate", "median_return", "horizons")},
                "notes": ["固定融合与组合网格沿用原专家。连续专家、置信度和市场状态使用滚动训练分数。",
                          "市场为开发窗末日研究截面，平均权重按当日可评分股票计算，和正式选股分开展示。"]}
        if "joint" in reports:
            data["notes"].insert(0, "新多模态保留原 KNN，按 68/32 融合滚动多模态，再叠加标示的 RAG 比例。P0 为原组合，P1 至 P8 对应同编号组合。")
        if market["date"] != data["end"]:
            raise ValueError("研究行情和开发收益截止不一致。")
        write_json(ctx.run_dir() / REPORT, data)
        pointer = {"schema": SCHEMA, "run_id": ctx.run_id, "status": "completed", "files": files,
                   "round_id": round_id, "end": data["end"], "report_sha256": expert_replay._sha(ctx.run_dir() / REPORT)}
        CURRENT.parent.mkdir(parents=True, exist_ok=True)
        with _lock(CURRENT.with_suffix(".lock")):
            previous = latent_api._read(CURRENT)
            if "joint" in reports and previous.get("run_id") != reports["joint"]["settings"]["center_id"]:
                raise ValueError("研究中心已切换版本，请重新核验联合对照。")
            if (previous.get("end", "") > data["end"]
                    or (previous.get("end") == data["end"] and previous.get("round_id", "") > round_id)):
                raise ValueError("拒绝用旧窗口替换更新的研究结果。")
            write_json(ctx.run_dir() / "status.json", pointer)
            write_json(CURRENT, pointer)
    except Exception as exc:
        write_json(ctx.run_dir() / "status.json", {"status": "failed", "message": str(exc)})
        raise
    return ctx.run_id


@lru_cache(maxsize=12)
def _digest(path: Path, size: int, modified: int, created: int) -> str:
    return expert_replay._sha(path)


def _verified(root: Path, name: str, digest: str) -> Path:
    path = expert_replay._file(root, name)
    stat = path.stat()
    if _digest(path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns) != digest:
        raise ValueError("研究工件校验失败。")
    return path


def _examples(path: Path, raw: str, date: str) -> list[dict]:
    if pd.isna(raw) or not raw:
        return []
    ids = raw.split("|")[:10]
    table = pd.read_parquet(path, filters=[("case_id", "in", ids)]).set_index("case_id").loc[ids]
    if not table.end_5.lt(pd.Timestamp(date)).all() or len(table) != len(ids):
        raise ValueError("案例标签尚未成熟或编号重复。")
    result = []
    for key, row in table.iterrows():
        symbol, _, day = key.split(":")
        if day >= date or not np.isfinite([row.ret_5, row.excess_5]).all():
            raise ValueError("案例日期或收益无效。")
        result.append({"stock": symbol, "date": day, "similarity": None,
                       "net_return": float(row.ret_5), "excess_return": float(row.excess_5)})
    return result


def _structure(symbol: str, date: str) -> list[dict]:
    from .evidence_store import load_query_case

    try:
        case = load_query_case(symbol, date, 60)
    except (OSError, ValueError, sqlite3.Error):
        LOG.warning("结构索引暂时不可用 %s %s", symbol, date, exc_info=True)
        case = None
    return [{"label": "当日结构复算（当前索引，仅作解释）", "value": case["summary"] if case else "暂无对应证据"}]


def _stock(root: Path, data: dict, files: dict, symbol: str, date: str) -> dict:
    path = _verified(root, "signals/stocks.parquet", files["stocks.parquet"])
    frame = pd.read_parquet(path, filters=[("stock", "=", symbol)]).sort_values("date")
    frame = frame.loc[frame.date.dt.strftime("%Y-%m-%d").le(min(date, data["end"]))]
    if frame.empty:
        return {"status": "unavailable", "message": "所选日期之前没有这只股票的研究评分。"}
    last = frame.iloc[-1]
    day = last.date.date().isoformat()
    labels = _verified(root, "signals/labels.parquet", files["labels.parquet"])
    examples = _examples(labels, last.rag_case_ids, day)
    reason = "双倍成本下当日有调仓决策记录。" if pd.notna(last.target_weight) else "当日无该股的调仓目标记录。"
    if pd.isna(last.rag_rank):
        reason += "当日无合格案例，RAG 权重为零。"
    fields = {"score": "regime", "knn_rank": "knn_v2", "multimodal_rank": "multi_v2",
              "mean_similarity": "rag_mean_similarity"}
    for key in ("knn_neighbors", "knn_distance", "knn_confidence", "multi_confidence", "trend", "rag_rank", "rag_q50"):
        fields[key] = key
    for key in ("knn_weight", "multi_weight", "rag_weight", "trend_weight"):
        fields[key] = "regime_" + key
    stock = {key: float(last[col]) if np.isfinite(last[col]) else None for key, col in fields.items()}
    stock.update(stock=symbol, date=day, regime=last.state, rank=int(last["rank"]), top_n=data["top_n"],
                 selected=bool(last["rank"] <= data["top_n"]), target=bool(last.target_weight > 0), reason=reason,
                 history=[{"date": r.date.date().isoformat(), "score": float(r.regime)}
                          for r in frame.tail(60).itertuples()], cases=examples, structure=_structure(symbol, day))
    return {"status": "ready", "stock": stock, **{k: data[k] for k in ("run_id", "source_run_id", "model_id")}}


def _ledger(data: dict, params: dict) -> dict:
    if data["run_id"] != params["run"][0]:
        return {"status": "unavailable", "message": "研究版本已更新，请刷新后再查看成交。"}
    row = next((r for r in data["experiments"] if r["mode"] == params["mode"][0] and r["cost"] == params["cost"][0]), None)
    if not row:
        return {"status": "unavailable", "message": "该模式没有对应成本的研究账本。"}
    root = latent_api._run_folder(row["run_id"])
    fields = ["date", "signal_date", "symbol", "action", "price", "shares", "fee", "modeled_slippage_paid", "cash_after"]
    trades = []
    for path, sha in sorted(row["ledgers"].items()):
        table = pd.read_parquet(_verified(root, path, sha), columns=fields)
        if not table.signal_date.lt(table.date).all():
            raise ValueError("研究成交日期与信号不一致。")
        trades.extend(table.assign(fold=path.split("/")[1]).to_dict("records"))
    if len(trades) != row["trades"]:
        raise ValueError("研究账本成交笔数不符。")
    return {"status": "ready", "run_id": data["run_id"], "trades": trades}


def read_view(query: str = "") -> dict:
    """Only expose complete, verified research. Dates cap the requested symbol's visible history."""
    params = parse_qs(query, keep_blank_values=True)
    try:
        ledger = set(params) == {"run", "mode", "cost"}
        if (any(len(v) != 1 or not v[0] for v in params.values()) or
                (not ledger and params and (set(params) - {"symbol", "date"}
                 or not re.fullmatch(r"[0-9]{6}\.(?:SH|SZ|BJ)", params.get("symbol", [""])[0])))):
            raise ValueError("研究查询需要有效的股票代码。")
        day = expert_replay._day(params["date"][0]) if "date" in params else None
    except ValueError as exc:
        raise latent_api.RouteError(400, "invalid_research_request", "请核对股票代码和日期。") from exc
    try:
        pointer = latent_api._read(CURRENT)
        if not pointer:
            return {"status": "unavailable", "message": "尚无完整研究归档。"}
        root = latent_api._run_folder(pointer["run_id"])
        if pointer != latent_api._read(expert_replay._file(root, "status.json")) or pointer["status"] != "completed":
            raise ValueError("发布记录与研究任务不符。")
        data = latent_api._read(_verified(root, REPORT, pointer["report_sha256"]))
        if (data["schema"] != SCHEMA or data["status"] != "ready"
                or any(data[k] != pointer[k] for k in ("run_id", "round_id", "schema", "end"))):
            raise ValueError("研究报告身份不一致。")
        if ledger:
            return _ledger(data, params)
        if params:
            return _stock(root, data, pointer["files"], params["symbol"][0], day or data["end"])
        queue = latent_api._read(CURRENT.with_name("queue.json"))
        if queue.get("request", {}).get("round_id") not in (None, data["round_id"]):
            data["refresh"] = {"state": queue.get("state"), "stage": queue.get("stage")}
        return data
    except (ValueError, OSError, TypeError, KeyError, latent_api.RouteError):
        LOG.warning("研究归档核验失败", exc_info=True)
        return {"status": "unavailable", "message": "研究归档暂不可核验，请检查数据和版本。"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("round-id", "experts", "cases", "ablation", "fusion", "stability", "grid"):
        parser.add_argument("--" + option, required=True)
    publish(**vars(parser.parse_args()))
