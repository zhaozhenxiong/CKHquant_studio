"""Replay the frozen V2 rule on an already disclosed historical window, without policy selection."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from my_strategy.core.run_context import create_run_context, stable_hash
from . import expert_full_rag_panel as rag_panel, expert_full_rag_round as rounds, expert_replay, latent_api
from . import production_backtest, trend_policy, trend_release, v2_cases, v2_center, v2_experts, v2_fusion, v2_rotation_expert
from .runner import write_json

KEYS = v2_experts.KEYS
FOLD = "oos_3"
SCHEMA = "khquant_stock_score_v2_frozen_1"
CURRENT = v2_center.CURRENT.parent / "stock_extension.json"


def _published(stage: Path | None = None) -> tuple[dict, dict]:
    receipt = latent_api._read(v2_center.CURRENT if stage is None else stage / v2_center.CURRENT.name)
    folder = latent_api._run_folder(receipt["run_id"])
    data = latent_api._read(v2_center._verified(folder, v2_center.REPORT, receipt["report_sha256"]))
    if (receipt != latent_api._read(expert_replay._file(folder, "status.json"))
            or receipt["status"] != "completed" or data["status"] != "ready"
            or data["schema"] != v2_center.SCHEMA
            or any(data[k] != receipt[k] for k in ("run_id", "round_id", "end", "schema"))):
        raise ValueError("当前研究归档身份不匹配。")
    return data, receipt


def _frozen_end(data: dict) -> str:
    """The signed center carries the replay boundary separately from the research request."""
    history = expert_replay._day(data["stability"]["end"])
    end = expert_replay._day(data.get("frozen_end", history))
    if not data["end"] < history <= end <= data["as_of"] or (end > history) != bool(data.get("frozen_replay")):
        raise ValueError("冻结回放截止日必须晚于开发期且不晚于研究申请日。")
    return end


def _inputs(data: dict, record: dict) -> tuple[dict, dict, pd.DataFrame, pd.DataFrame, dict]:
    # Require a pre-existing full-window historical rehearsal, never unlock a sealed test fold here.
    proof, _ = v2_center._completed("stability", data["sources"]["stability"], record)
    end = _frozen_end(data)
    history = data["stability"]["end"]
    if (proof["selection"] != record["selection_sha256"] or proof["model_id"] != data["model_id"]
            or proof["round_id"] != data["round_id"] or record["request"]["as_of_date"] != data["as_of"]
            or proof["end"] != history or proof["start"] > data["end"]
            or data["source_run_id"] != record["standard"]["source_run_id"]
            or data["end"] != record["development"]["windows"]["oos_2"]["end"]):
        raise ValueError("历史回放的冻结轮次、模型、选版或研究窗口与研究中心不一致。")
    archive = production_backtest._pinned(data["model_id"], None)
    if (archive.metadata["round_id"] != data["round_id"] or archive.report["round_id"] != data["round_id"]
            or archive.metadata["end"] != history or archive.report["end"] != history
            or archive.report["frozen_selection_sha256"] != proof["selection"]):
        raise ValueError("封存 RAG 回放与冻结研究轮次、选版或截止日不一致。")
    if end > history and v2_center._archived_oof(archive, record, end) != data["frozen_replay"]:
        raise ValueError("冻结样本外续接分段已变更。")
    training, _ = v2_center._completed("experts", data["sources"]["experts"], record)
    config = training["config"]
    if (config["code"]["v2_experts.py"] != expert_replay._sha(Path(v2_experts.__file__))
            or config["code"]["v2_experts.py:checks"] != expert_replay._sha(Path(v2_experts.checks.__file__))
            or config["source"] != record["standard"]):
        raise ValueError("V2 专家实现或输入版本不同。")
    identities, frames = {}, {}
    for mode in ("standard", "trend"):
        source = record[mode]
        identity, folder, report, _ = rounds._source(
            source["source_run_id"], source["rag_panel_run_id"], source["mode"])
        window = identity["windows"][FOLD]
        if (rounds._source_receipt(identity, folder, report) != source or window["fit_end"] >= window["start"]
                or window["start"] <= data["end"] or window["end"] != end):
            raise ValueError(f"冻结专家 {mode} 日期或归档与研究轮次不符。")
        identities[mode] = identity
        path = v2_center._verified(folder, window["path"], window["sha256"])
        frame = (trend_policy.inputs(path) if mode == "trend" and "trend_policy" in data
                 else pd.read_parquet(path, columns=[*KEYS, "knn_rank", "multimodal_rank"]))
        if (frame.duplicated(KEYS).any() or not frame.date.between(window["start"], window["end"]).all()
                or frame.date.nunique() != window["sessions"]):
            raise ValueError("冻结的第三折专家评分日期或股票日异常。")
        frames[mode] = frame
    rounds._bounds(identities["standard"], identities["trend"])
    if end > history:
        extra = frames["standard"].date
        dates = sorted(extra[extra.gt(history)].dt.strftime("%Y-%m-%d").unique())
        if dates != [day for item in data["frozen_replay"] for day in item["dates"]]:
            raise ValueError("冻结专家与已核验的样本外续接日期不同。")
    if not pd.MultiIndex.from_frame(frames["standard"][KEYS]).sort_values().equals(
            pd.MultiIndex.from_frame(frames["trend"][KEYS]).sort_values()):
        raise ValueError("主专家和趋势专家股票日不同。")
    return identities["standard"]["windows"][FOLD], config, frames["standard"], frames["trend"], proof


def _frozen(panel: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Remove all third-fold labels before the single first-day fit and the entire subsequent prediction."""
    block = panel.loc[panel.date.le(days[-1])].copy()
    block["target"] = block.target.where(block.label_end.lt(days[0]))
    return block


def _predict(data: dict, receipt: dict, device: str) -> tuple[str, dict]:
    record = rounds.load(data["round_id"])
    window, training, baseline, _, proof = _inputs(data, record)
    config = {"base_run_id": data["run_id"], "center_sha256": receipt["report_sha256"],
              "source_run_id": data["source_run_id"], "round_id": data["round_id"],
              "selection": record["selection_sha256"], "window": window, "expert_id": data["sources"]["experts"],
              "seed": training["seed"], "device": device, "research_only": True,
              "historical_replay": proof["source_run_id"], "historical_sha256": proof["replay_sha256"],
              "training_rule": "fit_once_before_oos_3", "module_sha256": expert_replay._sha(Path(__file__))}
    context = create_run_context(task="stock-v2-frozen-experts", as_of_date=window["end"], config=config,
                                 data_version=stable_hash(record["standard"]), seed=config["seed"])
    root = context.run_dir()
    print(context.run_id, flush=True)
    try:
        panel, sessions = v2_rotation_expert.load_panel(record["standard"])
        days = sessions[sessions > data["end"]]
        if (len(days) != window["sessions"] or days[0] != pd.Timestamp(window["start"])
                or days[-1] != pd.Timestamp(window["end"])):
            raise ValueError("第三折与开发期日历无法连续衔接。")
        print("Frozen fit", len(days), device, flush=True)
        block = _frozen(panel, days)
        del panel
        raw, fit = v2_experts._block(block, sessions, days, root / "models", device, config["seed"])
        if fit["max_label_end"] >= window["start"] or raw.target.notna().any():
            raise ValueError("冻结预测包含评估标签或拟合时点不合格。")
        scores, _ = v2_experts._publish(root, [raw], baseline.assign(fold=FOLD))
        report = {**config, "run_id": context.run_id, "fit": fit, "rows": len(scores),
                  "scores_sha256": expert_replay._sha(root / "signals/scores.parquet")}
        write_json(root / "reports/summary.json", report)
        write_json(root / "status.json", {"status": "completed",
                   "report_sha256": expert_replay._sha(root / "reports/summary.json")})
        return context.run_id, report
    except Exception as exc:
        write_json(root / "status.json", {"status": "failed", "message": str(exc)})
        raise


def _base(data: dict, receipt: dict) -> dict:
    return {"schema": SCHEMA, "base_run_id": data["run_id"], "round_id": data["round_id"],
            "source_run_id": data["source_run_id"], "model_id": data["model_id"], "as_of": data["as_of"],
            "development_end": data["end"], "center_sha256": receipt["report_sha256"], "base_files": receipt["files"]}


def _frozen_files(run: str, report: dict) -> dict:
    folder = latent_api._run_folder(run)
    paths = {"reports/summary.json", "signals/scores.parquet"}
    for key in ("120d", "250d", "expanding"):
        tree = report["fit"]["windows"][key]["tree"]
        if tree not in v2_experts.HISTORY:
            raise ValueError("冻结树名称无效。")
        paths.add(f"models/{tree}.json")
    return {file: expert_replay._sha(expert_replay._file(folder, file)) for file in sorted(paths)}


def _check_sources(data: dict, receipt: dict) -> Path:
    folder = latent_api._run_folder(data["run_id"])
    for name in ("stocks.parquet", "labels.parquet"):
        v2_center._verified(folder, "signals/" + name, receipt["files"][name])
    return folder


def _fuse(development: pd.DataFrame, future: pd.DataFrame) -> pd.DataFrame:
    """Only past matured IC adjusts daily weights. The same transformation must reproduce the base scores."""
    if (development.date.max() >= future.date.min() or future.duplicated(KEYS).any()
            or future.empty or development.empty):
        raise ValueError("开发与冻结推理区间重叠、重复或为空。")
    features = [*KEYS, "target", "label_end", "knn_v1", "multi_v1", "knn_v2", "multi_v2", "knn_confidence",
                "multi_confidence", "trend", "state", "rag_rank", "rag_mean_similarity", "rag_neighbors",
                "rag_q10", "rag_q90", "win_5"]
    full = pd.concat([development[features], future[features]], ignore_index=True)
    result = v2_fusion.blend(full)
    if not np.allclose(result.regime.iloc[:len(development)], development.regime, rtol=0, atol=1e-11):
        raise ValueError("市场状态融合未复现原开发分数。")
    out = result.iloc[len(development):].copy()
    weights = out[["regime_" + k + "_weight" for k in ("knn", "multi", "rag", "trend")]]
    if (not out.regime.between(0, 1).all() or not np.isfinite(weights).all(axis=None)
            or not np.allclose(weights.sum(axis=1), 1, rtol=0, atol=1e-12)):
        raise ValueError("冻结融合权重或综合分无效。")
    out = out.drop(columns=["target", "label_end"])
    for col in ("fold", "knn_neighbors", "knn_distance", "rag_q50", "rag_case_ids",
                *(key for key in future if key.startswith("trend_"))):
        out[col] = future[col].to_numpy()
    out["target_weight"] = np.nan
    return out


def _project(data: dict, receipt: dict, run: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    record = rounds.load(data["round_id"])
    window, config, _, trend, proof = _inputs(data, record)
    start, end = pd.Timestamp(window["start"]), pd.Timestamp(window["end"])
    folder = latent_api._run_folder(run)
    status = latent_api._read(expert_replay._file(folder, "status.json"))
    report = latent_api._read(v2_center._verified(folder, "reports/summary.json", status["report_sha256"]))
    if (status["status"] != "completed" or report["run_id"] != run or report["window"] != window
            or report["center_sha256"] != receipt["report_sha256"] or report["base_run_id"] != data["run_id"]
            or report["fit"]["max_label_end"] >= window["start"] or report["seed"] != config["seed"]
            or report["historical_sha256"] != proof["replay_sha256"] or report["selection"] != record["selection_sha256"]):
        raise ValueError("冻结专家任务与开发归档或时间口径不一致。")
    raw = v2_center._verified(folder, "signals/scores.parquet", report["scores_sha256"])
    columns = [*KEYS, "fold", "knn_v1", "multi_v1", "knn_v2", "multi_v2", "knn_confidence", "multi_confidence",
               "knn_neighbors", "knn_distance"]
    future = pd.read_parquet(raw, columns=columns)
    if (not future.date.between(start, end).all() or future.date.nunique() != window["sessions"]
            or len(future) != len(trend) or len(future) != report["rows"] or not future.fold.eq(FOLD).all()):
        raise ValueError("冻结专家样本或窗口不完整。")
    future["date"] = future.date.astype("datetime64[us]")
    base = _check_sources(data, receipt)
    parts = trend_release.project(data, record, trend, [base / "signals/stocks.parquet"], start)
    future = trend_release.attach(future, parts)
    origin = data["sources"]
    prior, _, _ = v2_fusion._source(origin["experts"], "scores")
    previous = pd.read_parquet(prior, columns=[*KEYS, "target", "label_end"])
    previous["date"] = previous.date.astype("datetime64[us]")
    development = pd.read_parquet(base / "signals/stocks.parquet", columns=[
        *KEYS, "regime", "knn_v1", "multi_v1", "knn_v2", "multi_v2", "knn_confidence", "multi_confidence",
        "trend", "state", "rag_rank", "rag_mean_similarity", "rag_neighbors", "rag_q10", "rag_q90", "win_5"])
    development = development.merge(previous, on=KEYS, validate="one_to_one")
    if len(development) != len(previous) or development.date.max() != pd.Timestamp(data["end"]):
        raise ValueError("开发期股票日证据不完整。")
    for name, module, field in (("fusion", v2_fusion, "fusion_sha256"), ("cases", v2_cases, "case_code")):
        meta = latent_api._read(latent_api._run_folder(origin[name]) / "metadata.json")
        if meta["config"][field] != expert_replay._sha(Path(module.__file__)):
            raise ValueError("历史融合或案例算法实现与开发版本不一致。")

    source = record["standard"]
    source_root, _, settings = expert_replay._source(source["source_run_id"])
    files, digests = expert_replay._data_files(source_root, settings)
    if digests != source["market_sources"]:
        raise ValueError("冻结行情证据变动。")
    cols = [*KEYS, "signal_eligible", "open", "trade_open", "low", "volume", "has_trade_price", "target",
            "label_end", "return_1d"]
    prices = pd.read_parquet(files["panel.parquet"], columns=cols, filters=[("date", "<=", end)])
    benchmark = pd.read_parquet(files["benchmark.parquet"], filters=[("date", "<=", end)])
    prices["target"] = prices.target.where(prices.label_end.lt(end))
    labels = v2_cases.outcomes(prices, benchmark)
    breadth = prices.return_1d.dropna().gt(0).groupby(prices.date).mean()
    future["state"] = future.date.map(v2_fusion.regimes(benchmark.set_index("date"), breadth))
    future = future.merge(prices[[*KEYS, "target", "label_end"]], on=KEYS, validate="one_to_one")
    del prices
    path = v2_center._verified(latent_api._run_folder(source["rag_panel_run_id"]), rag_panel.SCORES,
                               source["scores_sha256"])
    queries = rag_panel._validated_scores(pd.read_parquet(path, filters=[("date", ">=", start), ("date", "<=", end)]))
    if len(queries) != len(future) or len(future) != report["rows"] or future.state.isna().any():
        raise ValueError("RAG、行情、趋势和冻结专家的第三折股票日覆盖不一致。")
    cases = v2_cases.features(queries, labels)
    future = future.merge(queries[KEYS + ["rag_case_ids"]], on=KEYS, validate="one_to_one")
    if len(future) != report["rows"]:
        raise ValueError("RAG 评分键不一致。")
    future = future.merge(cases[KEYS + ["rag_neighbors", "rag_mean_similarity", "rag_q10", "rag_q50",
                                        "rag_q90", "win_5"]], on=KEYS, how="left", validate="one_to_one")
    future["rag_rank"] = future.groupby("date").rag_q50.rank(pct=True)
    result = _fuse(development, future)
    return result, labels[["end_5", "ret_5", "excess_5"]].reset_index(), report


def load(data: dict, *, stage: Path | None = None) -> tuple[Path, Path, dict]:
    """Verify the extension against the current development release, its data, and both frozen outputs."""
    try:
        published, receipt = _published() if stage is None else _published(stage)
        _check_sources(published, receipt)
        meta = latent_api._read(CURRENT if stage is None else stage / CURRENT.name)
        if (_base(published, receipt) != _base(data, receipt) or data["sources"] != published["sources"]
                or data.get("trend_policy") != published.get("trend_policy")
                or meta.get("trend_policy") != published.get("trend_policy")
                or any(meta.get(k) != v for k, v in _base(published, receipt).items()) or meta["status"] != "completed"
                or meta["start"] <= data["end"] or meta["end"] != _frozen_end(published)):
            raise ValueError("冻结评分与当前研究版本不匹配。")
        folder = latent_api._run_folder(meta["run_id"])
        if meta != latent_api._read(expert_replay._file(folder, "status.json")):
            raise ValueError("冻结评分任务状态不匹配。")
        stocks = v2_center._verified(folder, "signals/stocks.parquet", meta["files"]["stocks.parquet"])
        labels = v2_center._verified(folder, "signals/labels.parquet", meta["files"]["labels.parquet"])
        return stocks, labels, meta
    except (KeyError, OSError, TypeError, latent_api.RouteError) as error:
        raise ValueError("冻结评分文件或来源暂不可核验。") from error


def run(*, device: str = "auto", frozen_run: str | None = None, stage: Path | None = None) -> dict:
    """Publish only a complete, separate reconstruction. Repeated calls reuse the verified archive."""
    data, receipt = _published() if stage is None else _published(stage)
    dest = CURRENT if stage is None else stage / CURRENT.name
    if device not in ("cpu", "cuda", "auto"):
        raise ValueError("未知的计算设备。")
    if (dest.exists() and latent_api._read(dest).get("base_run_id") == data["run_id"]
            and "frozen_files" in latent_api._read(dest)):
        return (load(data) if stage is None else load(data, stage=stage))[2]
    if not frozen_run:
        if device == "auto":
            try:
                import torch
            except ImportError:
                device = "cpu"
            else:
                device = "cuda" if torch.cuda.is_available() else "cpu"
        frozen_run, _ = _predict(data, receipt, device)
    config = {**_base(data, receipt), "frozen_run_id": frozen_run, "research_only": True,
              "trend_policy": data.get("trend_policy"), "trend_release_sha256": expert_replay._sha(Path(trend_release.__file__)),
              "code_sha256": expert_replay._sha(Path(__file__))}
    ctx = create_run_context(task="stock-v2-frozen", as_of_date=_frozen_end(data), config=config,
                             data_version=stable_hash(config))
    root = ctx.run_dir()
    print(ctx.run_id, flush=True)
    try:
        scores, labels, report = _project(data, receipt, frozen_run)
        hashes = {}
        for name, frame, keys in (("stocks", scores, ["stock", "date"]), ("labels", labels, ["case_id"])):
            path = root / f"signals/{name}.parquet"
            frame.sort_values(keys).to_parquet(path, index=False, row_group_size=8192)
            hashes[path.name] = expert_replay._sha(path)
        meta = {**config, "run_id": ctx.run_id, "status": "completed", "files": hashes, "rows": len(scores),
                "frozen_files": _frozen_files(frozen_run, report),
                "stocks": scores.stock.nunique(), "start": report["window"]["start"], "end": report["window"]["end"],
                "days": scores.date.nunique(), "fit_end": report["fit"]["max_label_end"], "device": report["device"],
                "ranking": "market_regime_frozen", "historical_reconstruction": True,
                "has_rebalance_targets": False, "rag_available": int(scores.rag_rank.notna().sum())}
        if receipt != latent_api._read(v2_center.CURRENT if stage is None else stage / v2_center.CURRENT.name):
            raise ValueError("研究归档已更新，停止发布旧版扩展。")
        write_json(root / "status.json", meta)
        write_json(dest, meta)
        return meta
    except Exception as exc:
        write_json(root / "status.json", {"status": "failed", "message": str(exc)})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--frozen-run")
    print(run(**vars(parser.parse_args())), flush=True)
