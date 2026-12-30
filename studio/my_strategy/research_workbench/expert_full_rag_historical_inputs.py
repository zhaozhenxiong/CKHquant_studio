"""Build the archived part of the full-pool RAG historical replay."""

from dataclasses import asdict, replace

import numpy as np
import pandas as pd

from my_strategy.core.run_context import stable_hash
from my_strategy.latent_quant import execution
from my_strategy.model_registry import expert_fallback, expert_tuned_fallback

from . import (
    expert_full_rag_panel as panel,
    expert_full_rag_round,
    expert_replay,
    expert_research,
    latent_api,
)


def _release(source, model):
    if model.get("kind") not in {"expert_hybrid_fallback", "expert_hybrid_tuned_fallback"}:
        return {"status": "candidate", "release_id": source.name,
                "source_run_id": source.name, "arm": expert_fallback.HYBRID_ARM}
    base = expert_fallback.load(source)
    release = (expert_tuned_fallback.resolve_version(base, model["model_version"])
               if model["kind"] == "expert_hybrid_tuned_fallback" else base)
    if not release or release["release_id"] != model["release_id"]:
        raise ValueError("找不到历史复算所绑定的专家现任版本。")
    version = release.get("model_version") or release.get("fallback_manifest_sha256")
    if (any(release.get(key) != model[key] for key in ("model_id", "portfolio") if key in model)
            or ("model_version" in model and model["model_version"] != version)):
        raise ValueError("原生现任身份或仓位已与封存选择不同。")
    blend = release.get("blend_policy") or {}
    if blend.get("knn_weight_pct", 60) != model["params"]["knn_weight_pct"]:
        raise ValueError("原生现任专家权重已与封存选择不同。")
    return release


def _prediction_evidence(source, report, config, inputs, timeline):
    manifest = latent_api._read(expert_replay._file(source, expert_research.PREDICTION_EVIDENCE))
    expected = manifest.get("files") or {}
    prediction_key = config.get("prediction_key")
    if (not prediction_key or prediction_key != report.get("prediction_key")
            or prediction_key != manifest.get("prediction_key")
            or stable_hash(expected) != report.get("prediction_evidence_sha256")):
        raise ValueError("历史复算的逐折专家分数与冻结训练清单不一致。")
    windows = []
    for version in dict.fromkeys(timeline.assignment.values()):
        dates = [day.strftime("%Y-%m-%d") for day in timeline.sessions if timeline.assignment[day] == version]
        relative = version.predictions.relative_to(source).as_posix()
        receipt = expected.get(relative) or {}
        pin = inputs.identity["source_files"][f"{source.name}/{version.fold}"]
        continued = [day for day in dates if day > version.end]
        if (not dates or version.last_fit_label >= dates[0]
                or (continued and version != inputs.versions[-1])
                or not receipt or receipt["size_bytes"] != version.predictions.stat().st_size
                or receipt["sha256"] != pin["predictions_sha256"]):
            raise ValueError(f"{version.fold} 的逐折专家分数摘要或拟合时点有误。")
        window = {"fold": version.fold, "start": dates[0], "end": dates[-1], "sessions": len(dates),
                  "fit_label_end": version.last_fit_label, **pin}
        if continued:
            window.update(continued_dates=continued, archived_model_through=version.end,
                          continuation_requires="archived_raw_quantile_reconciliation_on_selected_frozen_market")
        windows.append(window)
    return windows


def _archived_arm(model, sessions, *, market=None):
    source, report, config, scope = panel.source_scope(model["source_run_id"])
    if model.get("mode") not in (None, scope["mode"]):
        raise ValueError("历史专家原生模型与冻结候选的模式不同。")
    if ((model.get("source_sha256") and model["source_sha256"] != scope["source_sha256"])
            or (model.get("source_config_sha256") and model["source_config_sha256"] !=
                expert_replay._sha(expert_replay._file(source, "config/study.json")))):
        raise ValueError("历史专家原生训练与冻结候选的报告或配置不同。")
    folds = expert_replay._reported_folds(report)
    if model.get("max_fit_end") is not None and max(expert_replay._fit_end(fold) for fold in folds) != model["max_fit_end"]:
        raise ValueError("历史专家原生模型与冻结候选的拟合时点不同。")
    release = _release(source, model)
    first, last = sessions[[0, -1]].strftime("%Y-%m-%d")
    inputs = expert_replay._inputs({"symbol": "600000.SH", "start": first, "end": last,
                                    "release": release, "diagnostic": True, "arm": expert_fallback.HYBRID_ARM,
                                    "source_run_id": source.name, "release_id": release["release_id"], "cost": "normal"})
    coverage = report.get("input_coverage", {})
    if window := coverage.get("frozen_window"):
        if not coverage.get("stocks") or not coverage.get("first_session") or not window.get("end"):
            raise ValueError("冻结研究窗口缺少精确股票池身份证据。")
        inputs = replace(inputs, identity={**inputs.identity, "frozen_roster_window": {
            "start": expert_replay._day(coverage["first_session"]), "end": expert_replay._day(window["end"]),
            "stocks_sha256": stable_hash(sorted(coverage["stocks"])),
        }})
    clock_inputs = (replace(inputs, files={**inputs.files, "benchmark.parquet": market.files["benchmark.parquet"]})
                    if market is not None else inputs)
    timeline = expert_replay._timeline(clock_inputs)
    if not timeline.requested.equals(sessions):
        raise ValueError("封存日历与请求的历史交易日不一致。")
    timeline = replace(timeline, sessions=sessions, assignment={day: timeline.assignment[day] for day in sessions})
    windows = _prediction_evidence(source, report, config, inputs, timeline)
    if model.get("market_sources") is not None and model["market_sources"] != inputs.identity["datasets"]:
        raise ValueError("历史行情与冻结候选的行情来源不一致。")
    return inputs, timeline, scope["scope"], windows


def _market_tape(inputs, timeline, *, full_scores=False):
    frame, roster, status, days, returns, scores = expert_replay._tape(inputs, timeline)
    bench = timeline.benchmark.loc[days].rename_axis("date").reset_index()
    if (not days.equals(timeline.sessions) or not np.isfinite(returns).all()
            or not np.allclose(returns, bench["daily_return"], atol=1e-12, rtol=0)):
        raise ValueError("逐折专家回放的日历或基准不能对账。")
    columns = [name for name in execution._EXECUTION_COLUMNS if name in frame]
    ranks = [*panel.KEYS, "knn_rank", "multimodal_rank"]
    return {"market": frame[columns], "status": status, "roster": roster.reset_index(), "benchmark": bench,
            "scores": scores if full_scores else scores[ranks]}


def _equal(left, right, name, keys):
    if left.duplicated(keys).any() or right.duplicated(keys).any():
        raise ValueError(f"共同冻结{name}包含重复键。")
    left, right = (frame.sort_values(keys).reset_index(drop=True) for frame in (left, right))
    try:
        pd.testing.assert_frame_equal(left, right, check_dtype=False, check_categorical=False,
                                      check_exact=False, rtol=0, atol=1e-12)
    except AssertionError as error:
        raise ValueError(f"新旧冻结{name}逐列无法对账，不能拼接两套市场收益。") from error


def _same_values(left, right):
    if pd.api.types.is_numeric_dtype(left) and pd.api.types.is_numeric_dtype(right):
        return pd.Series(np.isclose(left.to_numpy(dtype=float, na_value=np.nan),
                                    right.to_numpy(dtype=float, na_value=np.nan), rtol=0, atol=1e-12, equal_nan=True), index=left.index)
    return left.eq(right).fillna(False) | (left.isna() & right.isna())


def _rows(frame, keys, columns):
    def value(item):
        if pd.isna(item):
            return None
        if isinstance(item, (bool, np.bool_)):
            return bool(item)
        return float(item) if isinstance(item, (float, int, np.number)) else str(item)

    return [{"date": day.date().isoformat(), "stock": stock,
             "values": {name: value(frame.loc[(day, stock), name]) for name in columns}}
            for day, stock in keys]


def _verified_reference_repairs(selected, newer, older, keys):
    """Accept only missing raw execution quotes backed by the frozen raw/KLC files."""
    from . import training_snapshot
    from my_strategy.latent_quant.data import _VOLUME_TOLERANCE

    snapshot_id = selected.config.get("model_spec", {}).get("snapshot_id")
    if not snapshot_id:
        raise ValueError("执行参考缺口修复缺少可核验的新训练快照。")
    snapshot = training_snapshot.load(snapshot_id)
    folder = training_snapshot.ROOT / snapshot_id
    pins = snapshot["identity"]["files"]
    evidence = {}
    for name in ("raw", "reference"):
        item = pins[name]
        path = folder / item["name"]
        frame = pd.read_parquet(path, filters=[("stock", "in", keys.get_level_values("stock").unique().tolist()),
                                              ("date", ">=", keys.get_level_values("date").min()),
                                              ("date", "<=", keys.get_level_values("date").max())])
        if frame.duplicated(panel.KEYS).any():
            raise ValueError("冻结执行参考修复证据包含重复股票日。")
        rows = frame.set_index(panel.KEYS).reindex(keys)
        evidence[name] = rows
    raw, reference = evidence["raw"], evidence["reference"]
    for name in ("open", "high", "low", "close"):
        actual = newer.loc[keys, f"trade_{name}"]
        if (not _same_values(actual, raw[f"trade_{name}"]).all()
                or not _same_values(actual, reference[name]).all() or not actual.gt(0).all()):
            raise ValueError("新增执行报价不能从冻结原始行情和独立参考逐值复算。")
    quotes = newer.loc[keys]
    if (quotes["trade_low"].gt(quotes[["trade_open", "trade_close"]].min(axis=1)).any()
            or quotes["trade_high"].lt(quotes[["trade_open", "trade_close"]].max(axis=1)).any()):
        raise ValueError("新增执行参考四价不满足合法 OHLC 关系。")
    if not raw["has_trade_price"].eq(1).all() or not newer.loc[keys, "reference_verified"].eq(True).all():
        raise ValueError("新增执行报价缺少原价或独立参考核验。")
    if not _same_values(newer.loc[keys, "volume"], raw["volume"]).all():
        raise ValueError("新增执行参考的原始成交量不一致。")
    ratio = reference["volume"].div(raw["volume"])
    matching_volume = ((ratio - 1).abs().le(_VOLUME_TOLERANCE)
                       | (ratio / 100 - 1).abs().le(_VOLUME_TOLERANCE)
                       | (ratio * 100 - 1).abs().le(_VOLUME_TOLERANCE))
    if (not matching_volume.all() or not _same_values(newer.loc[keys, "feature_volume"], reference["volume"]).all()
            or not _same_values(newer.loc[keys, "amount"], reference["amount"]).all()
            or not reference["amount"].gt(0).all()):
        raise ValueError("新增执行参考的量额无法复算。")
    return {"snapshot_id": snapshot_id, "manifest_sha256": expert_replay._sha(folder / "snapshot.json"),
            "raw": pins["raw"], "reference": pins["reference"], "independent_forward_evidence": False}


def _execution_alignment(selected, newer, older):
    """Keep valid frozen prices strict; disclose verified missing-reference repairs."""
    newer, older = (frame.set_index(panel.KEYS).sort_index() for frame in (newer, older))
    if not newer.index.equals(older.index):
        raise ValueError("新旧冻结行情股票日集合不同，不能删除不匹配记录。")
    prices = [f"trade_{name}" for name in ("open", "high", "low", "close") if f"trade_{name}" in newer]
    changed = pd.Series(False, index=newer.index)
    for name in prices:
        changed |= ~_same_values(newer[name], older[name])
    if not changed.any():
        _equal(newer.reset_index(), older.reset_index(), "行情", panel.KEYS)
        return None
    keys = newer.index[changed]
    if (not older.loc[keys, prices].isna().all().all() or not newer.loc[keys, prices].gt(0).all().all()
            or older.loc[keys, "has_trade_price"].eq(True).any()
            or not newer.loc[keys, "has_trade_price"].eq(True).all()):
        raise ValueError("已有有效执行价格发生冲突，不能以修复缺口放宽对账。")
    if len(prices) != 4:
        raise ValueError("执行参考缺口修复需要完整冻结四价。")
    evidence = _verified_reference_repairs(selected, newer, older, keys)
    normalized = older.copy()
    allowed = [*prices, "has_trade_price", "reference_verified", "amount", "feature_volume", "amount_from_reference", "suspended"]
    allowed = [name for name in allowed if name in normalized]
    for name in allowed:
        if name not in prices and name in ("amount", "feature_volume") and older.loc[keys, name].notna().any():
            raise ValueError("执行缺口修复不能改写原有有效量额。")
        normalized.loc[keys, name] = newer.loc[keys, name]
    previous_keys = []
    if "prev_trade_close" in newer:
        difference = ~_same_values(newer["prev_trade_close"], older["prev_trade_close"])
        for frame in (newer, older):
            ordered = frame.reset_index().sort_values(["stock", "date"])
            prior = ordered.groupby("stock")["trade_close"].ffill().groupby(ordered["stock"]).shift()
            expected = ordered.assign(previous=prior).set_index(panel.KEYS)["previous"].reindex(frame.index)
            if not _same_values(frame.loc[difference, "prev_trade_close"], expected.loc[difference]).all():
                raise ValueError("前收变化不是缺失执行报价补齐后的逐日滚动结果。")
        previous_keys = newer.index[difference]
        if not set(previous_keys.get_level_values("stock")).issubset(set(keys.get_level_values("stock"))):
            raise ValueError("前收变化超出已核验的执行参考修复股票。")
        normalized.loc[previous_keys, "prev_trade_close"] = newer.loc[previous_keys, "prev_trade_close"]
    feature_changes = {}
    for name in ("log_amount", "volume_change_5d"):
        if name not in newer:
            continue
        difference = ~_same_values(newer[name], older[name])
        if not difference.any():
            continue
        affected = newer.index[difference]
        if older.loc[affected, name].notna().any() or not newer.loc[affected, name].notna().all():
            raise ValueError("已有有效原生特征发生冲突，不能把修复参考当作相同模型输入。")
        if name == "log_amount":
            if not set(affected).issubset(set(keys)) or not np.allclose(newer.loc[affected, name], np.log(newer.loc[affected, "amount"]), rtol=0, atol=1e-12):
                raise ValueError("成交额特征变化没有对应已核验的参考缺口。")
        else:
            for stock in affected.get_level_values("stock").unique():
                rows = newer.xs(stock, level="stock").sort_index()
                expected = rows["feature_volume"].div(rows["feature_volume"].shift().rolling(5).median()).sub(1)
                days = affected[affected.get_level_values("stock") == stock].get_level_values("date")
                repaired = pd.Series(rows.index.isin(keys[keys.get_level_values("stock") == stock].get_level_values("date")), index=rows.index)
                linked = repaired | repaired.shift().rolling(5).max().fillna(0.0).astype(bool)
                if not linked.loc[days].all() or not np.allclose(rows.loc[days, name], expected.loc[days], rtol=0, atol=1e-12):
                    raise ValueError("成交量特征变化没有已核验的五日参考修复传播。")
        feature_changes[name] = {"rows": len(affected), "keys": [[day.date().isoformat(), stock] for day, stock in affected]}
        normalized.loc[affected, name] = newer.loc[affected, name]
    _equal(newer.reset_index(), normalized.reset_index(), "行情", panel.KEYS)
    return {"policy": "historical_canonical_execution_reference_gap_repair_v1", "evidence": evidence,
            "repaired_rows": len(keys), "original_rows": _rows(older, keys, allowed), "canonical_rows": _rows(newer, keys, allowed),
            "previous_close_rows": [[day.date().isoformat(), stock] for day, stock in previous_keys],
            "native_feature_revision_changes": feature_changes,
            "model_scores_basis": "original_frozen_feature_revision", "independent_forward_evidence": False}


def _reconcile_datasets(selected, incumbent, sessions):
    """Verify shared executable history before binding both experts to one market."""
    selected_roster, old_roster = (expert_replay._roster(item) for item in (selected, incumbent))
    common = selected_roster.index.intersection(old_roster.index)
    if common.empty:
        raise ValueError("新旧模型没有可核验的共同股票历史。")
    new_bench, old_bench = (pd.read_parquet(item.files["benchmark.parquet"]) for item in (selected, incumbent))
    bench_columns = [name for name in ("date", "open", "close", "daily_return") if name in new_bench and name in old_bench]
    shared = pd.DatetimeIndex(new_bench["date"]).intersection(pd.DatetimeIndex(old_bench["date"]))
    if shared.empty:
        raise ValueError("新旧冻结基准没有可核验的共同交易日。")
    _equal(new_bench.loc[new_bench["date"].isin(shared), bench_columns],
           old_bench.loc[old_bench["date"].isin(shared), bench_columns], "基准", ["date"])
    columns = list(dict.fromkeys([*execution._EXECUTION_COLUMNS, "open", "high", "low", "close",
                                  "trade_high", "trade_low", "reference_verified", "feature_volume", "amount_from_reference",
                                  "target", "label_end", "trade_date",
                                  *[name for group in incumbent.config.get("features", {}).values() for name in group]]))
    from pyarrow.parquet import read_schema

    names = [set(read_schema(item.files["panel.parquet"]).names) for item in (selected, incumbent)]
    if set(columns).intersection(names[0]) != set(columns).intersection(names[1]):
        raise ValueError("新旧冻结行情缺少相同的成交与复权字段。")
    columns = [name for name in columns if name in names[0]]
    filters = [("date", ">=", shared.min()), ("date", "<=", shared.max())]
    new_quotes, old_quotes = (pd.read_parquet(item.files["panel.parquet"], columns=columns, filters=filters)
                              for item in (selected, incumbent))
    new_quotes, old_quotes = (frame.loc[frame["stock"].isin(common)] for frame in (new_quotes, old_quotes))
    newer, older = (frame.set_index(panel.KEYS).sort_index() for frame in (new_quotes, old_quotes))
    if not newer.index.equals(older.index):
        raise ValueError("新旧冻结行情股票日集合不同，不能删除不匹配记录。")
    labels = [name for name in ("target", "label_end", "trade_date") if name in newer]
    for name in labels:
        known = older[name].notna()
        if not _same_values(newer.loc[known, name], older.loc[known, name]).all():
            raise ValueError("旧已成熟标签或已知成交日发生冲突，不能改写冻结模型输入。")
    if "target" in newer:
        newly_known = older["target"].isna() & newer["target"].notna()
        if newly_known.any() and not newer.loc[newly_known, "label_end"].gt(shared.max()).all():
            raise ValueError("新增已知目标不属于旧归档结束后的合法标签成熟。")
    repairs = _execution_alignment(selected, new_quotes.drop(columns=labels), old_quotes.drop(columns=labels))
    new_status, old_status = (pd.read_parquet(item.files["market_status.parquet"]) for item in (selected, incumbent))
    status_columns = [*panel.KEYS, "market_status"]
    new_status, old_status = (frame.loc[frame["date"].isin(shared) & frame["stock"].isin(common), status_columns]
                              for frame in (new_status, old_status))
    _equal(new_status, old_status, "交易状态", panel.KEYS)
    roster_columns = [name for name in ("list_date", "delist_date", "board") if name in selected_roster and name in old_roster]
    _equal(selected_roster.loc[common, roster_columns].reset_index(),
           old_roster.loc[common, roster_columns].reset_index(), "上市名录", ["stock"])
    return {"basis": "shared_quotes_status_benchmark_reconciled_then_selected_single_market",
            "market_owner": selected.identity["source_run_id"], "shared_quotes": len(new_quotes),
            "shared_sessions": len(shared), "shared_stocks": len(common), "quote_columns": columns,
            "selected_datasets": selected.identity["datasets"], "incumbent_datasets": incumbent.identity["datasets"],
            **({"execution_reference_gap_repair": repairs} if repairs else {})}


def _normalized_execution(previous, canonical, alignment):
    """Normalize comparison copies only for explicitly verified repair keys."""
    repairs = alignment.get("execution_reference_gap_repair")
    if not repairs:
        return previous
    previous, canonical = (frame.set_index(panel.KEYS).sort_index() for frame in (previous, canonical))
    for item in repairs["canonical_rows"]:
        key = (pd.Timestamp(item["date"]), item["stock"])
        if key in previous.index:
            for column in item["values"]:
                if column in previous:
                    previous.loc[key, column] = canonical.loc[key, column]
    for day, stock in repairs["previous_close_rows"]:
        key = (pd.Timestamp(day), stock)
        if key in previous.index and "prev_trade_close" in previous:
            previous.loc[key, "prev_trade_close"] = canonical.loc[key, "prev_trade_close"]
    return previous.reset_index()


def _continue_original_features(selected, incumbent, timeline, statuses, alignment):
    """Retain the old train/cal/evaluation feature revision while adding new days."""
    from . import expert_tail_replay

    archived = pd.read_parquet(incumbent.files["panel.parquet"]).sort_values(panel.KEYS).reset_index(drop=True)
    tail = pd.read_parquet(selected.files["panel.parquet"], filters=[("date", ">", archived["date"].max()),
                                                                   ("date", "<=", timeline.sessions[-1])])
    if tail.empty or not timeline.sessions.isin(pd.DatetimeIndex(tail["date"].unique())).all():
        raise ValueError("冻结新行情没有覆盖旧特征版本的全部续算日。")
    if missing := set(archived.columns) - set(tail.columns):
        raise ValueError(f"旧模型续算缺少原生特征或审计字段：{sorted(missing)}")
    labels = [name for name in ("trade_date", "label_end", "target") if name in archived]
    canonical = pd.read_parquet(selected.files["panel.parquet"], columns=[*panel.KEYS, *labels]).set_index(panel.KEYS)
    paired = canonical.reindex(pd.MultiIndex.from_frame(archived[panel.KEYS]))
    # Only terminal observations unavailable at the old cutoff can mature; the
    # frozen training/calibration labels and every originally known value stay.
    terminal = paired["label_end"].gt(archived["date"].max()).to_numpy()
    filled = {}
    for name in labels:
        eligible = archived[name].isna().to_numpy() & paired[name].notna().to_numpy()
        if name == "trade_date":
            eligible &= archived["date"].eq(archived["date"].max()).to_numpy()
        else:
            eligible &= terminal
        if name == "target":
            eligible &= archived["signal_eligible"].eq(True).to_numpy()
        archived.loc[eligible, name] = paired.loc[eligible, name].to_numpy()
        filled[name] = int(eligible.sum())
    combined = pd.concat([archived, tail[archived.columns]], ignore_index=True).sort_values(panel.KEYS).reset_index(drop=True)
    identity = {**incumbent.identity,
                "datasets": {"canonical_market": selected.identity["datasets"], "original_model": incumbent.identity["datasets"]},
                "local_tail_inputs": {"schema": "original_feature_revision_canonical_execution_v1", **alignment}}
    bound = replace(incumbent, identity=identity)
    scores, inference = expert_tail_replay._continue_scores(bound, timeline, combined)
    proof = {**inference, "generated_dates": timeline.sessions.strftime("%Y-%m-%d").tolist(),
             "feature_history_basis": "original_frozen_train_calibration_and_evaluation_then_canonical_new_days",
             "terminal_labels_matured": filled, "independent_forward_evidence": False}
    return tail.loc[tail["date"].isin(timeline.sessions)], statuses, scores, proof


def _baseline_on_selected_market(selected, incumbent, timeline, tape, alignment, *, rotation_tree=None):
    """Keep old OOF scores and infer its final frozen model on the new snapshot."""
    from . import expert_tail_replay

    latest = incumbent.versions[-1]
    archived_days = timeline.sessions[timeline.sessions <= pd.Timestamp(latest.end)]
    tail_days = timeline.sessions[timeline.sessions > pd.Timestamp(latest.end)]
    frames, proof = [], {"market_alignment": alignment}
    if len(archived_days):
        frozen = replace(timeline, requested=archived_days, sessions=archived_days,
                         assignment={day: timeline.assignment[day] for day in archived_days})
        older = _market_tape(incumbent, frozen, full_scores=True)
        frames.append(older.pop("scores"))
        # The executable tape always belongs to the selected snapshot.
        for name, keys in (("market", panel.KEYS), ("status", panel.KEYS), ("benchmark", ["date"])):
            canonical = tape[name].loc[tape[name]["date"].isin(archived_days)]
            previous = older[name]
            if name == "status":
                columns = [*panel.KEYS, "market_status"]
                canonical, previous = canonical[columns], previous[columns]
            canonical = canonical.loc[canonical["stock"].isin(previous["stock"])] if "stock" in canonical else canonical
            previous = previous.loc[previous["stock"].isin(expert_replay._roster(selected).index)] if "stock" in previous else previous
            if name == "market":
                previous = _normalized_execution(previous, canonical, alignment)
            _equal(canonical, previous, name, keys)
    if len(tail_days):
        identity = {**incumbent.identity,
                    "datasets": {"canonical_market": selected.identity["datasets"], "original_model": incumbent.identity["datasets"]},
                    "local_tail_inputs": {"schema": "aligned_frozen_snapshot_v1", **alignment}}
        bound = replace(incumbent, files=selected.files, identity=identity)
        continued = replace(timeline, requested=tail_days, sessions=tail_days,
                            assignment={day: latest for day in tail_days})
        statuses = tape["status"].loc[tape["status"]["date"].isin(tail_days)].copy()
        if alignment.get("execution_reference_gap_repair"):
            history, status, scores, forecast = _continue_original_features(selected, incumbent, continued, statuses, alignment)
        else:
            history, status, scores, forecast = expert_tail_replay.generate_tail(
                bound, continued, pd.DataFrame(), statuses, include_history=False)
        dates = tail_days.strftime("%Y-%m-%d").tolist()
        if (forecast.get("generated_dates") != dates or forecast.get("online_update_rule") != "label_end_strictly_before_signal_date"
                or not forecast.get("archived_raw_knn_verified_rows")
                or forecast.get("knn_backend_reconciliation") != "full_archived_evaluation_raw_quantiles_atol_1e-12"):
            raise ValueError("旧专家在新冻结行情的续算缺少原始分位数或标签成熟核验。")
        columns = [name for name in execution._EXECUTION_COLUMNS if name in history]
        _equal(history[columns], tape["market"].loc[tape["market"]["date"].isin(tail_days), columns], "续算行情", panel.KEYS)
        _equal(status, statuses, "续算交易状态", panel.KEYS)
        if rotation_tree:
            from . import v2_rotation_expert
            scores = v2_rotation_expert.apply(incumbent, history, scores, tail_days, rotation_tree)
            forecast["rotation_expert_sha256"] = rotation_tree["sha256"]
        frames.append(scores)
        proof["frozen_model_continuation"] = forecast
    scores = pd.concat(frames, ignore_index=True)
    if scores.duplicated(panel.KEYS).any():
        raise ValueError("旧专家重算存在重复股票日。")
    canonical = tape["market"][[*panel.KEYS, "signal_eligible"]]
    joined = canonical.merge(scores, on=panel.KEYS, how="left", validate="one_to_one", indicator=True)
    missing = joined["_merge"].ne("both") & joined["signal_eligible"].eq(True)
    if missing.any():
        sample = joined.loc[missing, panel.KEYS].head(3).to_dict("records")
        raise ValueError(f"新冻结股票池有 {int(missing.sum())} 个合格股票日缺少旧模型合法评分，不能删除：{sample}")
    unavailable = joined["signal_eligible"].eq(True) & joined["knn_rank"].isna()
    if unavailable.any():
        reasons = joined.get("fallback_reason", pd.Series("", index=joined.index)).fillna("")
        if (~reasons.loc[unavailable].isin(("knn_missing_or_invalid", "supertrend_excluded"))).any():
            raise ValueError("新冻结合格股票日没有旧模型评分，也没有明确的合法弃权证据。")
        proof["explicit_abstentions"] = {"rows": int(unavailable.sum()),
                                        "reasons": reasons.loc[unavailable].value_counts().to_dict()}
    # Native quantiles retain their meaning; rerank the exact canonical pool if
    # membership changed, instead of retaining percentiles of a different pool.
    if not expert_replay._roster(selected).index.equals(expert_replay._roster(incumbent).index):
        if rotation_tree:
            raise ValueError("新股票池与冻结的四批排名不同，不能重用另一股票池的多模态百分位。")
        from .expert_hybrid_study import _blend_predictions

        names = ("q10", "q50", "q90")
        if any(f"{side}_{name}" not in joined for side in ("knn", "multimodal") for name in names):
            raise ValueError("股票池变化时缺少旧模型原生分位数，不能沿用另一股池排名。")
        tables = []
        for side in ("knn", "multimodal"):
            table = joined[["date", *[f"{side}_{name}" for name in names]]].rename(columns={f"{side}_{name}": name for name in names})
            if "supertrend_eligible" in joined:
                table.loc[~joined["supertrend_eligible"].eq(True), list(names)] = np.nan
            tables.append(table)
        ranks = _blend_predictions(*tables)
        joined[["knn_rank", "multimodal_rank"]] = ranks[["knn_rank", "multimodal_rank"]]
    return joined[[*panel.KEYS, "knn_rank", "multimodal_rank"]], proof


def load(record: dict, sessions: pd.DatetimeIndex) -> tuple[dict[str, pd.DataFrame], dict]:
    """Use only verified archived predictions to cover the earlier trading sessions."""
    if not len(sessions) or not sessions.is_unique or not sessions.is_monotonic_increasing:
        raise ValueError("历史复算的交易日必须唯一且递增。")
    selected, timeline, scope, selected_proof = _archived_arm(expert_full_rag_round.selected_source(record), sessions)
    incumbent, other, other_scope, incumbent_proof = _archived_arm(record["incumbent"], sessions, market=selected)
    datasets = {arm: inputs.identity["datasets"] for arm, inputs in (("selected", selected), ("baseline", incumbent))}
    cash = float(selected.config["initial_cash"])
    expense = asdict(selected.cost_model)
    if (scope != other_scope or scope != record.get("scope", scope)
            or selected.cost_model != incumbent.cost_model
            or cash != incumbent.config["initial_cash"] or cash != record.get("initial_cash", cash)
            or expense != record.get("expense_model", expense)
            or record.get("execution_evidence") != execution.execution_evidence_identity()):
        raise ValueError("历史专家复算的股池、初始资金、费用或执行口径不同。")
    tape = _market_tape(selected, timeline)
    candidate = tape.pop("scores")
    alignment = None
    inference = {}
    if datasets["selected"] != datasets["baseline"]:
        alignment = _reconcile_datasets(selected, incumbent, sessions)
    if selected.versions == incumbent.versions and selected.config["features"] == incumbent.config["features"]:
        baseline = candidate
    elif alignment is not None:
        baseline, inference = _baseline_on_selected_market(
            selected, incumbent, other, tape, alignment, rotation_tree=record["incumbent"].get("rotation_expert"))
        incumbent_proof = {"archived_windows": incumbent_proof, **inference}
    else:
        comparable = _market_tape(incumbent, other)
        baseline = comparable.pop("scores")
        for name in tape:
            pd.testing.assert_frame_equal(tape[name], comparable[name])
    if expert_full_rag_round.rotation_options(record["selected"]):
        from .v2_rotation_candidate import historical_ranks
        candidate = historical_ranks(record["selected"], candidate)
    if expert_full_rag_round.rotation_options(record["incumbent"]):
        from .v2_rotation_candidate import historical_ranks
        cutoff = pd.Timestamp(record["incumbent"]["rotation_expert"]["through"])
        archived = baseline.date.le(cutoff)
        if not archived.all() and inference.get("frozen_model_continuation", {}).get(
                "rotation_expert_sha256") != record["incumbent"]["rotation_expert"]["sha256"]:
            raise ValueError("后续交易日缺少冻结四批模型的真实续算。")
        baseline = baseline.copy()
        baseline.loc[archived, "multimodal_rank"] = historical_ranks(
            record["incumbent"], baseline.loc[archived]).multimodal_rank
    roster = tape["roster"]
    roster_sha = stable_hash(sorted(roster["stock"]))
    if (len(roster) != record.get("scope_count", len(roster))
            or roster_sha != record.get("universe_sha256", roster_sha)):
        raise ValueError("历史复算名录与封存股票池不同。")
    proof = {"scope": scope, "scope_count": len(roster), "roster_sha256": roster_sha,
             "initial_cash": cash, "expense_model": expense, "expert_datasets": datasets,
             "experts": {"baseline": incumbent_proof, "selected": selected_proof}}
    for arm in ("selected", "incumbent"):
        if "rotation" in record[arm]:
            proof[arm + "_rotation_history_sha256"] = record[arm]["rotation_history"]["sha256"]
    return {**tape, "baseline": baseline, "selected": candidate}, proof
