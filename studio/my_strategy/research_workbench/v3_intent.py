"""Personal portfolios after V3 migration. The legacy SQLite file is read-only, including on first use."""
from __future__ import annotations

from contextlib import closing, contextmanager
from dataclasses import asdict, replace
from hashlib import sha256
import json
from math import isclose
import re
import sqlite3

import pandas as pd

from my_strategy.core.run_context import create_run_context, stable_hash
from my_strategy.latent_quant import execution as ex
from . import intent_engine as personal, intent_prices, intent_store as legacy
from . import v3_engine, v3_native, v3_runtime
from .runner import write_json

ROOT = legacy.ROOT / "v3"
ACTIONS = {
    "create": {*legacy.DEFAULTS, "name", "note", "items"},
    "allocate": {"items", "confirm_cash"}, "flow": {"amount"}, "rename": {"name"},
    "archive": set(), "restore": set(),
}


@contextmanager
def _db(write=False):
    path = ROOT / "accounts.sqlite3"
    if not path.exists() and not write:
        old = legacy._db()
        try:
            yield old
        finally:
            if old is not None:
                old.close()
        return
    if write:
        ROOT.mkdir(exist_ok=True, parents=True)
    uri = path.resolve().as_uri() + ("?mode=rwc" if write else "?mode=ro")
    with closing(sqlite3.connect(uri, uri=True, timeout=20)) as db, db:
        db.row_factory = sqlite3.Row
        if write:
            db.executescript(legacy.SCHEMA)
            db.execute("BEGIN IMMEDIATE")
            if not db.execute("PRAGMA user_version").fetchone()[0]:
                old = legacy._db()
                if old is not None:
                    with closing(old):
                        for table, columns in (("instructions", "id,revision,saved,config,request_id,digest"),
                                               ("editions", "run,id,revision,day,signature,digest,created")):
                            slots = ",".join("?" for _ in columns.split(","))
                            rows = old.execute(f"SELECT {columns} FROM {table} ORDER BY rowid")
                            db.executemany(f"INSERT INTO {table}({columns}) VALUES({slots})", rows)
                db.execute("PRAGMA user_version=3")
        yield db


def _items(db):
    rows = legacy.portfolios(db)
    for item in rows:
        _, config = legacy._lookup(db, item["id"])
        item["archived"] = bool(config.get("archived")) or item["mode"] == "backtest"
    return rows


def _last(db, identity, run=""):
    row = db.execute("SELECT * FROM editions WHERE id=? AND (?='' OR run=?) ORDER BY rowid DESC LIMIT 1",
                     (identity, run, run)).fetchone()
    if not row:
        if run:
            raise FileNotFoundError("没有该版个人组合。")
        return None
    report = legacy._read_report(row)
    if report["id"] != identity or report["revision"] != row["revision"]:
        raise ValueError("个人账本身份异常。")
    return report


def payload(identity="", run="", revision=None):
    """Read a verified edition. Pinned and archived editions never resolve the current model."""
    result = dict(status="idle", portfolios=[], history=[], versions=[], report=None, config=None)
    with _db() as db:
        if db is None:
            if identity or run:
                raise FileNotFoundError("尚无个人组合。")
            return result
        rows = _items(db)
        result["portfolios"] = rows
        if not identity:
            if run:
                raise ValueError("请指定历史组合编号。")
            if not rows:
                return result
            identity = min(rows, key=lambda r: r["archived"])["id"]
        report = _last(db, identity, run)
        if run:
            revision = report["revision"]
        rev, config = legacy._lookup(db, identity, revision)
        archived = run or revision is not None or config.get("archived") or config["mode"] == "backtest"
        history = db.execute("SELECT run, day AS date, revision FROM editions WHERE id=? ORDER BY rowid DESC", (identity,))
        versions = db.execute("SELECT revision,saved FROM instructions WHERE id=? ORDER BY revision DESC", (identity,))
        ready = report and report.get("schema") == "v3-personal" and report["revision"] == rev
        result.update(history=list(map(dict, history)), versions=list(map(dict, versions)),
                      config=config, revision=rev, report=report,
                      status="archived" if archived else "ready" if ready else "pending")
        if revision is not None and report and report["revision"] != revision:
            entry = next((x for x in result["history"] if x["revision"] == revision), None)
            result["report"] = _last(db, identity, entry["run"]) if entry else None
        elif not archived and report and report.get("schema") != "v3-personal":
            # An old ledger is only a carry source. Its obsolete signal must not be served as today's plan.
            result["report"] = None
        if not archived:
            failure = db.execute("SELECT message,day FROM attempts WHERE id=? AND revision=?", (identity, rev)).fetchone()
            if failure:
                result.update(status="blocked", failure=dict(failure))
        return result


def save(obj):
    """Append an idempotent, revision-checked edit. Deletion is reversible archival."""
    if not isinstance(obj, dict) or not isinstance(obj.get("action"), str) or obj["action"] not in ACTIONS:
        raise ValueError("未知的 V3 个人组合操作。")
    action, request = obj["action"], obj.get("request_id")
    if (set(obj) - ACTIONS[action] - {"action", "request_id", "id", "revision"}
            or not isinstance(request, str) or not re.fullmatch("[a-zA-Z0-9-]{12,72}", request)):
        raise ValueError("请求标识无效或参数不受支持。")
    if obj.get("model", "production") != "production" or obj.get("mode", "track") not in ("manual", "track"):
        raise ValueError("仅支持 V3 当前账户的个人跟踪或手工持仓。")
    digest, now = stable_hash(obj), legacy.stamp()
    with _db(True) as db:
        known = db.execute("SELECT id,revision,digest FROM instructions WHERE request_id=?", (request,)).fetchone()
        if known:
            if digest != known["digest"]:
                raise legacy.Conflict("此请求编号已用于其他修改。")
            return dict(id=known["id"], revision=known["revision"])
        identity, rev, previous = obj.get("id"), 0, None
        if action == "create":
            if identity or obj.get("revision"):
                raise ValueError("新建不能指定已有组合。")
        else:
            if not isinstance(identity, str) or not legacy.ID.fullmatch(identity):
                raise ValueError("组合编号无效。")
            rev, previous = legacy._lookup(db, identity)
            if type(obj.get("revision")) is not int or rev != obj["revision"]:
                raise legacy.Conflict("组合已更新，请重新读取。")
            if previous["mode"] == "backtest" or bool(previous.get("archived")) != (action == "restore"):
                raise ValueError("历史试算只读。已归档组合须先恢复。")
        if action == "rename":
            name = legacy._text(obj.get("name"), 40, "名称")
            if not name:
                raise ValueError("组合名称不能为空。")
            cfg = previous | {"name": name}
        elif action in ("archive", "restore"):
            cfg = previous | {"archived": action == "archive"}
        else:
            day = v3_runtime.read_report()["date"]
            cfg = legacy._instruction(obj, previous, now[:10], day)
            if action == "flow" and obj["amount"] < 0:
                report = _last(db, identity)
                if (not report or report["date"] != day or report["revision"] != rev
                        or report.get("schema") != "v3-personal" or report["cash"] + obj["amount"] < 0):
                    raise ValueError("最新组合未核验或可用现金不足。")
        cfg.update(model="production", rotation=dict(legacy.ROTATION, mode="off"))
        db.execute("INSERT INTO instructions(id,revision,saved,config,request_id,digest) VALUES(?,?,?,?,?,?)",
                   (cfg["id"], rev+1, now, json.dumps(cfg, ensure_ascii=False, allow_nan=False), request, digest))
        return dict(id=cfg["id"], revision=rev+1)


def _market(report):
    day, arm = report["date"], report["production"]["arm"]
    native = report["native_run"]
    if arm is not None and arm not in v3_engine.ARMS:
        raise ValueError("意向组合不能绑定历史模型。")
    files = v3_native.load(native)
    stamp = pd.Timestamp(day)
    bench = pd.read_parquet(files["benchmark"], columns=["date", "benchmark"]).set_index("date").sort_index()
    if not bench.index.is_unique or len(bench) < 2 or bench.index[-1] != stamp:
        raise ValueError("个人组合缺少当日 V3 基准。")
    filters = [("date", ">=", bench.index[-2]), ("date", "<=", stamp)]
    frame = pd.read_parquet(files["market"], filters=filters)
    status = pd.read_parquet(files["status"], filters=filters)
    roster = pd.read_parquet(files["roster"]).set_index("stock")
    evidence, states, delisted, _ = ex._market_cache(None, frame, status, roster, None)
    bars = {}
    for row in frame[frame.has_trade_price & frame.adjusted_verified].itertuples():
        bars[str(row.date.date()), row.stock] = intent_prices.Bar(
            float(row.trade_open), float(row.trade_close), float(row.close / row.trade_close),
            row.board, row.industry, row.provider_preclose if ex._positive(row.provider_preclose) else None,
            float(row.volume) if ex._positive(row.volume) else None)
    reference = v3_engine.targets(native, arm or v3_engine.CONTROL, day)
    tape = intent_prices.Tape(bench.index[-2:].strftime("%Y-%m-%d").tolist(), report["next_day"], bars,
                              {day: float(bench.iloc[-1].benchmark)}, {}, evidence, states, delisted)
    tape.source["liquidity"] = frame[frame.date.eq(stamp)].set_index("stock").amount.to_dict()
    reference_rows = {(day, s): (x, reference["ranks"][s]) for s, x in reference["scores"].items()}
    tape.scores = reference_rows if arm else {}
    return tape, reference_rows


def _intents(previous):
    if not previous or previous.get("schema") != "v3-personal":
        return []
    pending = []
    for row in previous["instructions"]:
        mark = ex.Mark(**(row["mark"] | {"date": pd.Timestamp(row["mark"]["date"])}))
        pending.append(ex.Intent(**(row | {"mark": mark, "signal_date": pd.Timestamp(row["signal_date"])})))
    return pending


def _settle(cfg, day, prior, tape, reference, ctx, report):
    """Carry the actual sealed shares, never replay the old model or infer its pending trades."""
    same = bool(prior and prior["date"] == day)
    before = prior or {}
    if prior and not same and prior["date"] != tape.days[-2]:
        raise ValueError("个人组合缺少上一交易日账本，暂停续算。")
    allocations, flows, _ = personal._events(cfg, day)
    latest = max(allocations)
    items = allocations[latest]
    held = {r["stock"]: r for r in before.get("positions", [])}
    equity_before = before.get("equity", cfg["initial_cash"])
    cost = ex.StudyCostModel(commission=cfg["fee_bps"]/10000, slippage=cfg["slippage_bps"]/10000)
    broker = ex.BrokerSimulator(initial_cash=cfg["initial_cash"] or 1., cost_model=cost, run_id=ctx.run_id)
    broker.cash = before.get("cash", cfg["initial_cash"])
    if not isclose(broker.cash + sum(p["shares"] * p["mark_price"] for p in held.values()),
                   equity_before, rel_tol=0, abs_tol=.01):
        raise ValueError("个人组合前日权益无法核对。")
    names = {}
    for event in allocations.values():
        names.update({s: r["name"] for s, r in event.items()})
    tape.names = names
    pending = _intents(prior) if not same else []
    if pending and before["plan"]["execution_date"] != day:
        raise ValueError("个人组合委托日期不匹配。")
    marks = {}
    for s, row in held.items():
        broker.positions[s], broker.avg_cost[s] = row["shares"], row["cost_price"]
    for s in set(held) | {i.stock for i in pending}:
        p = held.get(s, {})
        bar = tape.bars.get((before["date"], s))
        if bar is None and p.get("factor"):
            bar = intent_prices.Bar(p["mark_price"], p["mark_price"], p["factor"], p["board"], p["industry"])
        if not bar:
            raise ValueError(f"{s} 缺少前日复权估值，暂不续算。")
        marks[s] = bar
    orders, adjustments = [], []
    if prior and not same:
        orders, _, adjustments = personal._open(tape, day, broker, marks, pending, cfg)
    for s in set(held) | set(items) | set(broker.positions):
        if tape.state(day, s) == "tradable":
            marks[s] = tape.bars[day, s]
        elif tape.state(day, s) == "missing" or s not in marks:
            raise ValueError(f"{day} {s} 缺少当日价格或停牌证据。")
    flows_today = flows.get(day, 0.)
    flow = flows_today - (before.get("applied_flow", 0.) if same else 0.)
    broker.cash += flow
    if broker.cash < 0:
        raise ValueError("个人组合现金不足，不能转出。")
    manual = cfg["mode"] == "manual"
    if manual and latest == day:
        for s in set(held) | set(items):
            row = items.get(s, {})
            shares = row.get("shares", 0)
            flow += (shares - broker.shares(s)) * marks[s].trade_close
            broker.positions[s], broker.avg_cost[s] = shares, row.get("cost", 0.)
    values = {s: q * marks[s].trade_close for s, q in broker.positions.items() if q}
    equity = broker.cash + sum(values.values())
    if equity <= 0:
        raise ValueError("个人组合净资产必须为正。")
    trades = broker.ledger.to_frame().to_dict("records")
    lookup = {o["stock"]: o for o in orders}
    for t in trades:
        order = lookup[t["symbol"]]
        t.update(stock=t["symbol"], signal_date=order["signal_date"], slippage=order["slippage"])
    history = list(before.get("history", []))
    today = history.pop() if same else {}
    base = history[-1]["equity"] if history else equity
    daily_flow = today.get("flow", 0.) + flow
    pnl = equity - base - daily_flow if history else 0.
    net = pnl / base
    nav = (1 + (history[-1]["total_return"] if history else 0.)) * (1 + net)
    peak = max([1., nav, *(1 + h["total_return"] for h in history)])
    benchmark = today.get("benchmark_return") if same else (
        (1 + history[-1]["benchmark_return"]) * (1 + tape.benchmark[day]) - 1 if history else 0.)
    history.append(dict(date=day, equity=equity, cash=broker.cash, market_value=sum(values.values()),
                        flow=daily_flow, pnl=pnl, net_return=net, total_return=nav-1, drawdown=nav/peak-1,
                        benchmark_return=benchmark, excess_return=nav-1-benchmark, exposure=sum(values.values())/equity,
                        fees=today.get("fees", 0.) + sum(t["fee"] for t in trades),
                        slippage=today.get("slippage", 0.) + sum(o["slippage"] for o in orders)))
    positions = []
    for s, value in sorted(values.items(), key=lambda kv: -kv[1]):
        bar, basis = marks[s], broker.avg_cost[s]
        score, rank = tape.scores.get((day, s), (None, None))
        check, check_rank = reference.get((day, s), (None, None))
        positions.append(dict(stock=s, name=names.get(s, s), industry=bar.industry, board=bar.board,
                              shares=broker.shares(s), cost_price=basis, mark_price=bar.trade_close,
                              factor=bar.factor, market_value=value, weight=value/equity,
                              pnl=value-broker.shares(s)*basis, return_pct=bar.trade_close/basis-1 if basis else None,
                              status=tape.state(day, s), score=score, rank=rank,
                              reference_score=check, reference_rank=check_rank))
    policy = cfg["policy"]
    arm = report["production"]["arm"]
    history_dates = [r["date"] for r in history]
    due = not manual and (latest == day or bool(cfg["rebalance"] and latest in history_dates and
                            (len(history_dates)-1-history_dates.index(latest)) % cfg["rebalance"] == 0))
    block = ""
    if not manual and policy == "model" and not arm:
        block = "V3 保护期，原生对照仅供观察，不生成交易。"
    elif due and policy == "model" and any((day, s) not in tape.scores for s in items):
        block = "组合内有证券未获 V3 评分，暂停调仓。"
    elif due and (not tape.next_day or legacy.stamp() >= tape.next_day + "T09:30:00"):
        block = "错过下一交易日开盘前封存，不补发指令。"
    intents, plan = personal._project(cfg, tape, day, broker, marks, items, equity, policy, due and not block)
    if "liquidity" in tape.source:
        amounts = tape.source["liquidity"]
        intents = [replace(order, prior_amount=float(amounts[order.stock])
                           if ex._positive(amounts.get(order.stock)) else 0.) for order in intents]
    if block:
        plan.update(status="blocked", message=block)
    if manual:
        plan["message"] = "手工持仓只按当日行情估值。"
    history_trades = before.get("trades", []) + trades
    return dict(history[-1], status="ready", id=cfg["id"], name=cfg["name"], run_id=ctx.run_id,
                mode=cfg["mode"], policy=policy, start=history[0]["date"], model="production",
                total_pnl=sum(r["pnl"] for r in history), max_drawdown=min(r["drawdown"] for r in history),
                fees=sum(t["fee"] for t in history_trades), slippage=sum(t["slippage"] for t in history_trades),
                history=history, trades=history_trades, orders=before.get("orders", []) + orders, positions=positions,
                adjustments=before.get("adjustments", []) + adjustments, plan=plan,
                instructions=[asdict(i) | {"signal_date": day, "mark": asdict(i.mark) | {"date": day}}
                              for i in intents], applied_flow=flows_today, periods=list(personal._periods(history)),
                schema="v3-personal", arm=arm, protected=arm is None, reference_arm=arm or v3_engine.CONTROL,
                source=dict(report_run=report["run_id"], native_run=report["native_run"],
                            previous_run=before.get("run_id"), package_id=report["production"].get("package_id")))


def update(report):
    """Refresh active accounts once per version and close. A failed account cannot replace a prior edition."""
    day = report["date"]
    result = {"updated": 0, "unchanged": 0, "blocked": 0, "waiting": 0}
    with _db(True) as db:
        market = None
        for row in _items(db):
            if row["archived"]:
                continue
            identity, rev = row["id"], row["revision"]
            _, cfg = legacy._lookup(db, identity)
            if cfg["events"][0]["date"] > day:
                result["waiting"] += 1
                continue
            signature = stable_hash(dict(schema="v3-personal", report=report["run_id"], revision=rev, config=cfg))
            try:
                prior = _last(db, identity)
                if prior and prior.get("signature") == signature:
                    result["unchanged"] += 1
                    continue
                if prior and prior["date"] == day and "applied_flow" not in prior:
                    _, carried = legacy._lookup(db, identity, prior["revision"])
                    prior["applied_flow"] = sum(e["amount"] for e in carried["events"]
                                                if e["type"] == "flow" and e["date"] == day)
                if market is None:
                    market = _market(report)
                ctx = create_run_context(task="v3-intent", as_of_date=day, data_version=report["native_run"],
                                         config=dict(id=identity, revision=rev, signature=signature, research_only=True))
                data = _settle(cfg, day, prior, *market, ctx, report)
                now = legacy.stamp()
                data.update(signature=signature, revision=rev, generated_at=now)
                path = ctx.run_dir() / "reports/intent.json"
                write_json(path, data)
                digest = sha256(path.read_bytes()).hexdigest()
                write_json(ctx.run_dir() / "status.json", dict(status="completed", run_id=ctx.run_id, sha256=digest))
                db.execute("INSERT INTO editions(run,id,revision,day,signature,digest,created) VALUES(?,?,?,?,?,?,?)",
                           (ctx.run_id, identity, rev, day, signature, digest, now))
                db.execute("DELETE FROM attempts WHERE id=? AND revision=?", (identity, rev))
                result["updated"] += 1
            except (KeyError, ValueError, FileNotFoundError, TypeError, OSError) as exc:
                db.execute("INSERT OR REPLACE INTO attempts(id,revision,day,signature,tried,retry,message) "
                           "VALUES(?,?,?,?,1,0,?)", (identity, rev, day, signature, str(exc)[:240]))
                result["blocked"] += 1
    return result
