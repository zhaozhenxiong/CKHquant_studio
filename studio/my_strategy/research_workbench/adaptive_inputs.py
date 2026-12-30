"""Immutable V3 inputs. Keep development and new close prices in separate panels."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from my_strategy.core.paths import ARTIFACT_ROOT
from my_strategy.core.run_context import create_run_context, stable_hash
from my_strategy.model_registry.registry import read_only_registry

from . import (
    expert_full_rag_confirmation as confirmation,
)
from . import (
    expert_replay,
    flexible_study,
    latent_api,
    ml_evolution,
    ml_rank,
    rotation_control,
    rotation_lab,
    v2_center,
)
from . import (
    stock_score_v2 as frozen,
)
from . import (
    stock_score_v2_tail as tail,
)
from .runner import _write_table, write_json

HOME = ARTIFACT_ROOT / "adaptive_evolution"
KEYS = ["date", "stock"]
PRICES = KEYS + ["open", "high", "low", "close", "feature_volume", "amount", "industry"]
LIVE_PRICES = PRICES + ["volume", "trade_open", "has_trade_price"]
EXPERTS = [
    "knn_v2",
    "multi_v2",
    "knn_confidence",
    "multi_confidence",
    "knn_neighbors",
    "knn_distance",
    "rag_rank",
    "rag_neighbors",
    "rag_mean_similarity",
    "rag_q10",
    "rag_q90",
    "win_5",
    "regime",
]
sha = expert_replay._sha


def binding() -> dict:
    """Require the same close, production revision, V2 release and official ledger."""
    active = ml_evolution._active()
    with read_only_registry():
        account = rotation_control._latest()
    data, receipt = frozen._published()
    if (
        not active
        or any(active[k] != account.get(k) for k in active)
        or data["model_id"] != active["model_id"]
        or account.get("status") != "ready"
    ):
        raise ValueError("等待同版本收盘账户、V2 研究中心和正式策略包。")
    extension = latent_api._read(frozen.CURRENT)
    suffix = latent_api._read(tail.CURRENT)
    day = account["as_of"]
    current = extension if extension.get("end") == day else suffix
    if (
        not current
        or current["end"] != day
        or current["base_run_id"] != data["run_id"]
        or extension["base_run_id"] != data["run_id"]
    ):
        raise ValueError("等待当日同版本 V2 评分。")
    return dict(
        **active,
        round_id=data["round_id"],
        as_of=day,
        ledger=account["ledger_run_id"],
        arm=account["arm"],
        revision=account["lifecycle_revision"],
        center=stable_hash(receipt),
        frozen=stable_hash(extension),
        current=stable_hash(current),
        start=data["start"],
        end=data["end"],
    )


def worker_for(run_id: str, source: dict):
    with read_only_registry():
        record, model = flexible_study._model(None)
    if any(source[k] != v for k, v in model.items()):
        raise ValueError("研究来源与当前正式配方不一致。")
    private = rotation_lab._private(flexible_study)
    private._init(run_id, record, flexible_study._implementation())
    return private._worker


def join_exact(frame: pd.DataFrame, extra: pd.DataFrame) -> pd.DataFrame:
    out = frame.merge(extra, on=KEYS, how="left", validate="one_to_one", indicator=True)
    if not out._merge.eq("both").all():
        raise ValueError("自适应评分缺少对应股票日。")
    return out.drop(columns="_merge")


def development(worker, source: dict, data: dict, receipt: dict):
    replay, inputs, _record, _ = worker
    frame = ml_rank.panel(worker)
    start, end = pd.Timestamp(source["start"]), pd.Timestamp(source["end"])
    if frame.date.min() != start or frame.date.max() != end:
        raise ValueError("开发窗口与研究中心日期不一致。")
    root = latent_api._run_folder(data["run_id"])
    stock_path = v2_center._verified(root, "signals/stocks.parquet", receipt["files"]["stocks.parquet"])
    v2 = pd.read_parquet(
        stock_path, columns=KEYS + EXPERTS + ["fold"], filters=[("date", ">=", start), ("date", "<=", end)]
    )
    if len(v2) != len(frame) or set(v2.fold) != set(inputs):
        raise ValueError("V2 评分与正式开发股票池不一致。")
    frame = join_exact(frame, v2.rename(columns={"fold": "v2_fold"}))
    if not frame.fold.eq(frame.pop("v2_fold")).all():
        raise ValueError("开发评分所属折错位。")
    dates = replay.benchmark.loc[:end].index
    first = dates[max(0, dates.get_loc(start) - 135)]
    market = pd.read_parquet(
        replay.files["panel.parquet"], columns=PRICES, filters=[("date", ">=", first), ("date", "<=", end)]
    )
    return frame, market, replay.benchmark.loc[first:end, ["open", "close"]].reset_index()


def _market_history(record: dict, day: pd.Timestamp):
    """Read only market columns through the signal close, including the entire observation period."""
    standard = record["standard"]
    stamp = day.date().isoformat()
    requested = pd.Timestamp(record["request"]["as_of_date"])
    if pd.isna(requested) or requested > day:
        raise ValueError("收盘日早于本轮研究申请。")
    folder, _, config, scope = confirmation.panel.source_scope(standard["source_run_id"])
    if stamp <= scope["end"]:
        # The last evaluation close may also be the release day. The forward
        # inference path explicitly forbids such a date. Never load its labels.
        files, hashes = expert_replay._data_files(folder, config)
        if (
            hashes != standard["market_sources"]
            or scope["source_sha256"] != standard["source_sha256"]
            or sha(expert_replay._file(folder, "config/study.json")) != standard["source_config_sha256"]
            or standard["max_fit_end"] >= stamp
        ):
            raise ValueError("封存日行情或模型来源不符。")
        benchmark = pd.read_parquet(
            files["benchmark.parquet"], columns=["date", "open", "close"], filters=[("date", "<=", day)]
        ).set_index("date")
        proof = {
            "origin": "archived_market",
            "source": standard["source_run_id"],
            "files": hashes,
            "through": stamp,
        }
    else:
        spec, _ = confirmation._inputs(standard, stamp, stamp)
        timeline, history, _, _, proof = confirmation._forecast(spec, pd.DatetimeIndex([day]))
        benchmark = timeline.benchmark.loc[:day, ["open", "close"]]
    if (
        benchmark.empty
        or not benchmark.index.is_unique
        or not benchmark.index.is_monotonic_increasing
        or benchmark.index[-1] != day
        or benchmark.index[0] > requested
    ):
        raise ValueError("基准缺少本轮观察日历或封存日。")
    first = min(benchmark.index[max(0, len(benchmark) - 136)], requested)
    benchmark = benchmark.loc[first:day]
    if stamp <= scope["end"]:
        market = pd.read_parquet(
            files["panel.parquet"], columns=LIVE_PRICES, filters=[("date", ">=", first), ("date", "<=", day)]
        )
    else:
        market = history.loc[history.date.between(first, day), LIVE_PRICES].copy()
    if (
        market.duplicated(KEYS).any()
        or not benchmark.index.equals(pd.DatetimeIndex(sorted(market.date.unique())))
        or not np.isfinite(benchmark).all(axis=None)
        or not benchmark.gt(0).all(axis=None)
    ):
        raise ValueError("收盘行情、基准价格或交易日历不一致。")
    return market, benchmark.rename_axis("date").reset_index(), proof


def _components(record: dict, source: dict, day: pd.Timestamp):
    """Verify the original ledger and the exact component file before filtering the eligible universe."""
    folder = latent_api._run_folder(source["ledger"])
    report = latent_api._read(expert_replay._file(folder, "reports/production_rag_replay.json"))
    status = latent_api._read(expert_replay._file(folder, "status.json"))
    if (
        status.get("status") != "completed"
        or status["run_id"] != source["ledger"]
        or report["run_id"] != source["ledger"]
        or report["model_id"] != source["model_id"]
        or report["round_id"] != source["round_id"]
        or report["round_id"] != record["run_id"]
        or report["model_version"] != record["selection_sha256"]
        or report["package_id"] != source["package_id"]
        or report["end"] != source["as_of"]
        or source["arm"] not in ("candidate", "baseline")
    ):
        raise ValueError("收盘账户评分与正式包不一致。")
    folds = [f["id"] for f in report["folds"] if f["start"] <= source["as_of"] <= f["end"]]
    entries = [
        item
        for item in report["market_decisions"]["files"]
        if item["fold"] in folds and item["account"] == source["arm"] and item["table"] == "score_components"
    ]
    if len(folds) != 1 or len(entries) != 1:
        raise ValueError("收盘日缺少唯一的评分证据。")
    relative = f"market_decisions/{folds[0]}/{source['arm']}/score_components.parquet"
    if entries[0]["path"] != relative:
        raise ValueError("收盘评分文件路径与账户不符。")
    digest = entries[0]["sha256"]
    components = v2_center._verified(folder, relative, digest)
    rows = pd.read_parquet(components, filters=[("date", "=", day)])
    if (
        rows.empty
        or rows[KEYS].isna().any(axis=None)
        or rows.duplicated(KEYS).any()
        or not rows.run_id.eq(source["ledger"]).fillna(False).all()
        or not rows.date.eq(day).all()
        or sha(components) != digest
    ):
        raise ValueError("收盘评分股票日、账本身份或摘要不符。")
    return rows.loc[rows.score.notna() & rows.signal_eligible].copy(), digest


def live(record: dict, source: dict, data: dict):
    """Rebuild point-in-time market features only. Never import historical evaluation labels."""
    day = pd.Timestamp(source["as_of"])
    path, _, manifest = frozen.load(data)
    if stable_hash(manifest) != source["frozen"]:
        raise ValueError("冻结专家来源已变化。")
    if manifest["end"] != source["as_of"]:
        current = tail.load(data, manifest)
        if not current:
            raise ValueError("没有可核验的收盘增量。")
        path, _, manifest = current
    if stable_hash(manifest) != source["current"]:
        raise ValueError("盘后评分绑定已变化。")
    scores = pd.read_parquet(path, columns=KEYS + EXPERTS + ["rag_case_ids"], filters=[("date", "=", day)])
    if data["model_id"] != source["model_id"] or data["round_id"] != source["round_id"]:
        raise ValueError("V2 模型与正式轮次不符。")
    base, digest = _components(record, source, day)
    valid = base.rag_rank.notna()
    if (
        len(scores) != len(base)
        or not len(base)
        or not base.date.eq(day).all()
        or not pd.to_datetime(base.loc[valid, "rag_latest_label_end"]).lt(day).all()
        or not np.allclose(
            base.score, base.knn_contribution + base.multimodal_contribution + base.rag_contribution
        )
    ):
        raise ValueError("收盘评分覆盖、分解或案例时点未通过。")
    cols = KEYS + ["score", "knn_rank", "multimodal_rank", "rag_rank"]
    frame = join_exact(
        scores,
        base[cols].rename(
            columns={"score": "base", "knn_rank": "knn", "multimodal_rank": "multi", "rag_rank": "rag"}
        ),
    )
    if not np.allclose(frame.rag, frame.rag_rank, equal_nan=True):
        raise ValueError("收盘案例排名与研究面板不一致。")
    frame["fold"] = "live"
    for h in (5, 14):
        frame[f"y{h}"] = np.nan
        frame[f"end{h}"] = pd.NaT
    market, benchmark, proof = _market_history(record, day)
    return frame, market, benchmark, {"components": digest, "forecast": stable_hash(proof)}


def builder_code() -> dict[str, str]:
    """Use repository LF semantics for Python sources only, never for evidence files."""
    return {
        path.name: sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for path in (Path(module.__file__) for module in (ml_rank, flexible_study, confirmation))
    }


def prepare(source: dict) -> dict:
    """Build once per verified input revision. Cache only complete and digest-checked snapshots."""
    code = builder_code()
    config = {"source": source, "code": code, "builder": sha(Path(__file__)), "research_only": True}
    index = HOME / "inputs" / (stable_hash(config) + ".json")
    index.parent.mkdir(exist_ok=True, parents=True)
    if index.exists():
        receipt = latent_api._read(index)
        if receipt.get("config") != config or binding() != source:
            raise ValueError("缓存的输入版本或收盘来源已变化。")
        load_paths(receipt, source)
        with read_only_registry():
            record, _ = flexible_study._model(None)
        _, digest = _components(record, source, pd.Timestamp(source["as_of"]))
        if receipt["proof"]["components"] != digest:
            raise ValueError("缓存输入与正式账户评分摘要不符。")
        return receipt
    ctx = create_run_context(
        task="adaptive-inputs", as_of_date=source["as_of"], config=config, data_version=stable_hash(source)
    )
    root = ctx.run_dir()
    status = root / "status.json"
    print(ctx.run_id, flush=True)
    try:
        data, published = frozen._published()
        if stable_hash(published) != source["center"] or binding() != source:
            raise ValueError("V2 版本或收盘来源变化。")
        worker = worker_for(ctx.run_id, source)
        frames, files = {}, {}
        dev, prices, bench = development(worker, source, data, published)
        frames.update(dev=dev, prices=prices, bench=bench)
        print("开发面板", len(dev), flush=True)
        close, px, bm, proof = live(worker[2], source, data)
        frames.update(close=close, close_prices=px, close_bench=bm)
        for name, table in frames.items():
            path = ctx.subdir("data_snapshots") / (name + ".parquet")
            _write_table(path, table)
            files[name] = sha(path)
        if binding() != source or code != builder_code():
            raise ValueError("收盘来源在输入构建期间变化。")
        receipt = {"config": config, "run_id": ctx.run_id, "status": "completed", "files": files, "proof": proof}
        write_json(status, receipt)
        write_json(index, receipt)
        return receipt
    except Exception as exc:
        write_json(status, {"run_id": ctx.run_id, "status": "failed", "reason": str(exc)})
        raise


def load_paths(receipt: dict, source: dict) -> dict[str, Path]:
    root = latent_api._run_folder(receipt["run_id"])
    if (
        receipt.get("status") != "completed"
        or set(receipt["files"]) != {"dev", "prices", "bench", "close", "close_prices", "close_bench"}
        or receipt["config"]["source"] != source
        or receipt != latent_api._read(root / "status.json")
        or receipt["config"]["builder"] != sha(Path(__file__))
        or receipt["config"]["code"] != builder_code()
    ):
        raise ValueError("研究输入清单不属于当前模型或日期。")
    return {
        key: v2_center._verified(root, f"data_snapshots/{key}.parquet", digest)
        for key, digest in receipt["files"].items()
    }


if __name__ == "__main__":
    print(prepare(binding())["run_id"])
