"""Isolated V3 HTTP contract. All default reads resolve one signed close or fail closed."""

from __future__ import annotations

import json
from urllib.parse import parse_qsl

import numpy as np
import pandas as pd

from . import latent_api
from . import v3_runtime as rt


def _pick(data, keys):
    return {k: data.get(k) for k in keys.split()}


def _rows(frame):
    return json.loads(frame.to_json(orient="records", date_format="iso", double_precision=10))


def _current():
    report = rt.read_report()
    context = rt.channels()
    for role in ("production", "research_best"):
        item = report[role]
        channel = context[role]
        if channel["package_id"] != item["package_id"] or channel["revision"] != item.get(
            "lifecycle_revision", item.get("revision")
        ):
            raise ValueError("账户与注册表的版本不同步，已暂停使用。请核对交接日志。")
    return report, context


def _study(report):
    from . import v3_engine as engine

    root = rt.folder(report["engine_run"])
    path = root / engine.DIRECTORY / "summary.json"
    if rt.checksum(path) != report["engine_sha256"]:
        raise ValueError("复验摘要已改变。")
    _, data = engine._read(root)
    return data


def readiness():
    from . import data_api

    report, _ = _current()
    day = report["date"]
    target = data_api._target()
    return {
        "strategy_mode": "v3",
        "target_date": target,
        "calendar_end": rt.data_update.trading_sessions()[-1].date().isoformat(),
        "raw_latest_date": data_api._latest_raw_date(),
        "last_successful_date": day,
        "pending_target": report["next_day"] if target > day else None,
        "market_enabled": rt.settings()["market"],
        "protected": report["production"]["protected"],
        "verified": bool(rt._verified(report["next_day"])),
        "run_id": report["run_id"],
    }


def _evolved_weights(scores, model):
    """Reproduce V3-14's per-security weights from the sealed fit and check every displayed score."""
    from . import v3_native_fusion as fusion

    prior = np.asarray(model["evolution"][-1]["weights"], dtype=float)
    if (
        model["sources"] != fusion.SOURCES
        or prior.shape != (len(fusion.SOURCES),)
        or not np.isfinite(prior).all()
        or (prior < 0).any()
        or not np.isclose(prior.sum(), 1)
        or scores.empty
        or not scores["date"].ge(pd.Timestamp(model["date"])).all()
    ):
        raise ValueError("V3-14 进化参数与评分来源或时点不一致。")
    values = scores[fusion.SOURCES].to_numpy(dtype=float)
    quality = np.isfinite(values).astype(float)
    quality[:, :3] *= scores[fusion.CONFIDENCE].fillna(0).to_numpy(dtype=float)
    weights = fusion._normalize(quality * prior)
    displayed = (np.nan_to_num(values) * weights).sum(axis=1)
    if not np.allclose(weights.sum(axis=1), 1) or not np.allclose(
        displayed, scores["V3-14"], atol=1e-10, rtol=0
    ):
        raise ValueError("V3-14 分项贡献与已封存评分不符。")
    return pd.DataFrame(weights, columns=fusion.NAMES, index=scores.index)


def _evolved_view(paths, scores):
    model = latent_api._read(paths["training"])["fusion"]["models"][-1]
    return _evolved_weights(scores, model)


def state():
    from . import v3_history_monitor, v3_native, v3_rolling

    rpt, context = _current()
    n, paths = v3_native._verify(rpt["native_run"])
    if n["policy"] != rpt["native_policy"] or n["as_of"] != rpt["date"]:
        raise ValueError("收盘评分与日结日期不匹配。")
    frames = pd.read_parquet(paths["states"], filters=[("date", "=", pd.Timestamp(rpt["date"]))])
    if len(frames) != 1:
        raise ValueError("缺少 V3 市况记录。")
    study = _study(rpt)
    if rpt["production"]["arm"] == "V3-14":
        scores = pd.read_parquet(paths["scores"], filters=[("date", "=", pd.Timestamp(rpt["date"]))])
        n = {**n, "evolved_weights": _evolved_view(paths, scores).mean().to_dict()}
    events = [
        _pick(e, "action channel created_at revision package_id previous_package_id")
        for e in context["events"]
        if e["action"].startswith("v3_")
    ]
    return dict(
        strategy_mode="v3",
        production=rpt["production"],
        research_best=rpt["research_best"],
        **_pick(
            rpt,
            "run_id date next_day start native_run engine_run observation_message previous_run created_at",
        ),
        observation={k: v for k, v in (rpt.get("observation") or {}).items() if k != "accounts"},
        channels={r: rt._channel(context[r]) for r in ("production", "research_best")},
        settings=rt.settings(),
        queue=rt.queue_status(),
        rolling=v3_rolling.status(),
        continuity=v3_history_monitor.status(rpt),
        rollback=context["rollback"],
        events=events,
        native={k: v for k, v in n.items() if k != "market"},
        market=_rows(frames)[0],
        study=_pick(
            study,
            "run_id native_run control selected winning_candidate profiles development windows period costs portfolio scenarios initial_cash strategy_id",
        ),
    )


def _history(run):
    if not run or not latent_api.ID.fullmatch(run):
        raise ValueError("需要准确的日结编号。")
    receipt = latent_api._read(rt.HOME / "history" / (run + ".json"))
    if receipt.get("run_id") != run:
        raise ValueError("没有该 V3 历史回执。")
    return rt.read_report(receipt)


def _research_view(report, route, query):
    from . import stock_chart_api as stock
    from . import v3_engine as engine
    from . import v3_native

    arm = query.get("arm", report["production"]["arm"] or "V3-10")
    if arm not in engine.ARMS:
        raise ValueError("无效的 V3 研究策略。")
    if route == "replay":
        _study(report)
        fold = query.get("fold", engine.VALID)
        cost = query.get("cost", "double")
        offset = int(query.get("offset", 0))
        if fold not in (engine.DEV, engine.VALID) or (cost, offset) not in engine.GRID:
            raise ValueError("回放路径没有封存记录。")
        tables = engine.tables(rt.folder(report["engine_run"]), arm, fold=fold, cost=cost, offset=offset)
        return dict(
            arm=arm,
            cost=cost,
            offset=offset,
            fold=fold,
            engine_run=report["engine_run"],
            **{
                k: _rows(v.drop(columns=["run_id"], errors="ignore"))
                for k, v in tables.items()
                if k in {"daily", "trades", "orders", "decision_sessions", "selection_daily"}
            },
        )
    native = report["native_run"]
    if route == "targets":
        return engine.targets(native, arm)
    paths = v3_native.load(native)
    day = pd.Timestamp(report["date"])
    if route == "bars":
        symbol = stock._symbol(query.get("stock", ""))
        bars = pd.read_parquet(
            paths["market"],
            columns=["date", "stock", "trade_open", "trade_close", "trade_low", "trade_high", "amount"],
            filters=[("date", "<=", day), ("stock", "=", symbol)],
        )
        bars = bars.dropna(subset=["trade_close"]).sort_values("date").tail(120)
        return {"stock": symbol, "bars": _rows(bars)}
    filt = [("date", "=", day)]
    scores = pd.read_parquet(paths["scores"], filters=filt)
    if report["production"]["arm"] == "V3-14":
        scores = scores.join(_evolved_view(paths, scores).add_prefix("evolved_"))
    market = pd.read_parquet(
        paths["market"],
        filters=filt,
        columns=["stock", "trade_close", "industry", "signal_eligible", "reference_verified", "suspended"],
    )
    full = market.merge(
        scores.drop(columns=["trade_close", "industry"]), how="left", on="stock", validate="one_to_one"
    )
    names = {r["symbol"]: r["name"] for r in stock._securities()}
    full["name"] = full.stock.map(names)
    return {"run_id": report["run_id"], "stocks": _rows(full)}


def _parse(query):
    items = parse_qsl(query, strict_parsing=True, keep_blank_values=True, max_num_fields=8)
    if len(dict(items)) != len(items):
        raise ValueError("参数重复。")
    return dict(items)


def _get(path, p):
    if path in {
        "/api/v3/state",
        "/api/daily",
        "/api/daily/summary",
        "/api/expert/lifecycle",
        "/api/adaptive/summary",
    }:
        if p:
            raise ValueError("当前视图不接受其他版本编号。请使用历史版本页。")
        return state()
    if path in {"/api/v3/recap", "/api/v3/recap-day", "/api/v3/recap-outcomes"}:
        from . import v3_recap_api

        return v3_recap_api.read(path.rsplit("/", 1)[-1], p)
    if path == "/api/v3/jobs" and not p:
        return rt.queue_status()
    if path == "/api/v3/history-scores" and "run" in p and not p.keys() - {"run", "history", "day"}:
        from . import v3_history_view

        return v3_history_view.read(_history(p["run"]), p)
    if path == "/api/v3/history-replay" and set(p) == {"run", "history", "arm"}:
        from . import v3_history_view

        return v3_history_view.read(_history(p["run"]), p, replay=True)
    if path == "/api/v3/stock":
        from . import v3_stock

        if p.keys() - {"run", "stock", "start", "end", "arm", "cost", "offset"} or not p.get("stock"):
            raise ValueError("请指定证券及有效的个股研究参数。")
        report = _history(p["run"]) if "run" in p else _current()[0]
        return v3_stock.build(report, _study(report), p)
    if path == "/api/v3/stock-search" and set(p) == {"q", "run"}:
        from . import v3_stock

        return v3_stock.search(_history(p["run"]), p["q"])
    if path == "/api/v3/intent" and not p.keys() - {"id", "run"}:
        from . import v3_intent

        return v3_intent.payload(p.get("id", ""), run=p.get("run", ""))
    if path == "/api/v3/history" and not p.keys() - {"run"}:
        if "run" in p:
            old = _history(p["run"])
            return _pick(old, "run_id production date native_run engine_run research_best")
        rows = [latent_api._read(a) for a in sorted((rt.HOME / "history").glob("*.json"), reverse=True)]
        return {"history": rows}
    if path == "/api/v3/anchor" and not p:
        r = rt.read_report()
        a = latent_api._read(rt.HOME / "cutover.json")["anchor"]
        if r["start"]["legacy_report"] != a["run_id"] or r["start"]["legacy_sha256"] != a["report"]["sha256"]:
            raise ValueError("交接凭据已改变。")
        return {"archived": True, "production": rt._initial(a), "run_id": a["run_id"], "date": a["as_of"]}
    route = path.removeprefix("/api/v3/")
    if path.startswith("/api/v3/") and route in {"replay", "scores", "bars", "targets"}:
        allowed = {
            "bars": {"stock"},
            "replay": {"arm", "fold", "cost", "offset"},
            "targets": {"arm"},
            "scores": set(),
        }
        if p.keys() - allowed[route] - {"run"}:
            raise ValueError("请求包含未登记参数。")
        rpt = _history(p["run"]) if "run" in p else _current()[0]
        return _research_view(rpt, route, p)
    return None


def _post(path, body):
    if path == "/api/v3/stock-replay":
        from . import v3_stock_replay

        report = _current()[0]
        if body.get("run") != report["run_id"]:
            raise ValueError("日结版本已更新，请刷新后重试。")
        _study(report)
        return v3_stock_replay.run(report, body)
    if path == "/api/v3/lab":
        from . import v3_lab

        current, _ = _current()
        if body.get("native_run") != current["native_run"]:
            raise ValueError("日结版本已更新，请刷新。")
        return v3_lab.dispatch(body)
    if path == "/api/v3/settings":
        return rt.configure(body)
    if path == "/api/v3/run" and set(body) == {"action"}:
        return rt.submit(body["action"], manual=True)
    if path == "/api/v3/rollback" and set(body) == {"target", "account_run"}:
        return rt.rollback(**body)
    if path == "/api/v3/intent":
        from . import v3_intent

        with rt._lock(rt.HOME / "account.lock"):
            report = _current()[0]
            return v3_intent.save(body) | {"sync": v3_intent.update(report)}
    return None


def handle(handler, request, *, post=False):
    from . import data_api

    release = handler.server.release
    path = request.path
    try:
        if post:
            if release["read_only"]:
                handler._json(403, {"message": "预览仅供读取。"})
                return
            if request.query or handler.headers.get("X-KHQuant-Release") != release["release_id"]:
                handler._json(409, {"message": "请刷新当前工作台后再提交。"})
                return
            if path == "/api/data/updates" and data_api.handle_post(handler, path):
                return
            size = int(handler.headers.get("Content-Length", "0"))
            if not 0 < size <= 131072 or handler.headers.get_content_type() != "application/json":
                raise ValueError("请提交有效的 JSON 请求。")
            body = json.loads(handler.rfile.read(size))
            if not isinstance(body, dict):
                raise ValueError("请提交 JSON 对象。")
            data = _post(path, body)
        elif path in {"/api/health", "/api/health/ready"}:
            data = {
                **release,
                "port": handler.server.server_port,
                "schedulers": getattr(handler.server, "schedulers", {}),
            }
            if path.endswith("/ready"):
                data["readiness"] = readiness()
        elif path == "/api/v3/lab":
            from . import v3_lab

            p = _parse(request.query)
            if set(p) - {"run"} or ("run" in p and not p["run"]):
                raise ValueError("只支持明确的实验编号。")
            data = v3_lab.overview(p.get("run"), read_only=release["read_only"])
        elif (path == "/api/data/status" or path.startswith("/api/data/jobs/")) and data_api.handle_get(
            handler, path
        ):
            return
        else:
            data = _get(path, _parse(request.query))
        if data is None:
            handler._json(410, {"message": "此入口未在 V3 启用。", "code": "v3_only"})
        else:
            handler._send(
                200,
                json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode(),
                "application/json; charset=utf-8",
            )
    except rt.ERRORS as exc:
        handler._json(503 if path == "/api/health/ready" else 400, {"message": str(exc) or "数据核验失败。"})
