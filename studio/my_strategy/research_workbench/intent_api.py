"""Read-only portfolio queries, explicit versioned edits, and a separate close scheduler."""
from __future__ import annotations

from contextlib import closing, contextmanager
import json
import logging
import sqlite3
import threading
from urllib.parse import parse_qs

from . import intent_store as store

LOG = logging.getLogger(__name__)
WAKE = threading.Event()


def handle_post(handler):
    if handler.headers.get("X-KHQuant-Release") != handler.server.release["release_id"]:
        return handler._json(409, {"message":"请刷新后使用当前工作台版本。"})
    try:
        n = int(handler.headers.get("Content-Length", 0))
        if not 0 < n <= 65536 or handler.headers.get_content_type() != "application/json":
            raise ValueError("请提交不超过 64 KB 的组合 JSON。")
        body = json.loads(handler.rfile.read(n).decode("utf-8"))
        if not isinstance(body, dict):
            raise ValueError("组合指令格式无效。")
        if body.get("action") == "retry":
            saved = store.request_retry(body.get("id"), body.get("revision"))
        else:
            saved = store.save(body)
        WAKE.set()
        handler._json(202, saved)
    except store.Conflict as error:
        handler._json(409, {"message":str(error)})
    except FileNotFoundError:
        handler._json(404, {"message":"未找到该组合或核验文件。"})
    except (ValueError, TypeError, OverflowError, RecursionError) as error:
        handler._json(400, {"message":str(error)[:240]})
    except (OSError, sqlite3.Error, RuntimeError) as error:
        LOG.exception("Cannot save intent portfolio")
        handler._json(503, {"message":f"保存失败（{type(error).__name__}），请核对组合历史。"})


def references(result: dict) -> dict:
    """Display the latest *completed* day for new instructions without implying a fill."""
    from . import daily_report, intent_prices
    cfg = result["config"]
    target, role = result["target"], cfg["model"]
    latest = next(e for e in reversed(cfg["events"]) if e["type"] == "allocation")
    codes = [i["stock"] for i in latest["items"]]
    inputs = store._inputs(target)
    if not codes or not inputs:
        return {}
    with closing(store.stock_chart_api._connection()) as db:
        quotes = {s: dict(close=price) for s, price in db.execute(
            "SELECT stock,close FROM stock_daily_normalized WHERE date=? AND has_trade_price=1 "
            "AND close>0 AND stock IN ("+",".join("?" for _ in codes)+")", (target, *codes))}
    catalog = daily_report._catalog()
    if catalog and inputs.get("report") == catalog[0]["run_id"] and catalog[0]["date"] == target:
        report = daily_report._load(catalog[0])
        account = report["accounts"][role]
        if (account["status"] == "ready" and account["as_of"] == target
                and account["ledger_run_id"] == daily_report.role_ledger(report["source"], role)):
            snapshot = intent_prices._snapshot(account, target, codes)
            snapshot.update(report_run=report["run_id"], report_date=target, account=role)
            result["score_snapshot"] = snapshot
            for stock, row in snapshot["rows"].items():
                quotes.setdefault(stock, {}).update(row)
    return quotes


def handle_get(handler, path: str, query: str):
    fields = parse_qs(query, keep_blank_values=True, strict_parsing=True, max_num_fields=5)
    if any(len(v)!=1 or not v[0] or len(v[0])>140 for v in fields.values()):
        raise ValueError("查询参数无效。")
    args = {k:v[0] for k,v in fields.items()}
    try:
        if path == "/api/quality":
            from . import score_health
            return handler._json(200, score_health.payload(args))
        if path == "/api/recap-periods":
            from . import daily_recap
            return handler._json(200, daily_recap.older(args))
        export = path.endswith("/export")
        if set(args)-({"id","run","format"} if export else {"id","run","revision"}) or (
                ("run" in args or "revision" in args) and "id" not in args) or (
                "id" in args and not store.ID.fullmatch(args["id"])) or ("revision" in args and "run" in args):
            raise ValueError("请核对组合、报告和版本参数。")
        revision = int(args["revision"]) if "revision" in args else None
        if revision is not None and not 1 <= revision <= 10**9:
            raise ValueError("组合版本无效。")
        result = store.payload(args.get("id",""),args.get("run",""),revision)
        if (result["report"] and result["config"]["mode"] == "backtest"
                and "score_snapshot" not in result["report"]):
            from . import score_snapshot
            result["score_snapshot"] = score_snapshot.archived_trial(result["report"])
        if export:
            fmt = args.get("format")
            if "run" not in args or fmt not in ("html","pdf","xlsx"):
                raise ValueError("导出需要指定核验后的报告和文件格式。")
            from . import daily_report
            return handler._send(200, render(result,fmt),daily_report.FORMATS[fmt],
                                 filename=f"KHQuant-portfolio-{args['run']}.{fmt}")
        if result["report"] and "rotation" not in result["report"]:
            from . import intent_rotation
            result["rotation_preview"] = intent_rotation.preview(result["config"], result["report"])
        if (result["config"] and not result["report"] and result["config"]["mode"] == "track"
                and revision is None and result["status"] == "pending"):
            try:
                result["quotes"] = references(result)
            except (OSError, ValueError, KeyError, RuntimeError, sqlite3.Error):
                LOG.warning("Pending portfolio reference unavailable", exc_info=True)
                result["quotes"] = {}
        result["read_only"] = handler.server.release["read_only"]
        handler._json(200, result)
    except FileNotFoundError:
        handler._json(404, {"message":"指定的组合、快照或数据文件不存在。"})
    except (OSError, RuntimeError, sqlite3.Error, KeyError, TypeError) as exc:
        LOG.exception("Portfolio or quality view unavailable")
        handler._json(503, {"message":f"未能核验记录（{type(exc).__name__}）。"})


def render(result: dict, fmt: str) -> bytes:
    from . import daily_exports as ex
    r, config = result["report"], result["config"]
    tables = []

    def section(name, headers, formats, fields, rows, note=""):
        if rows:
            tables.append(ex._Table(name,tuple(headers.split()),formats,
                                    [tuple(row.get(k) for k in fields.split()) for row in rows],note))

    section("组合概况","权益 现金 市值 今日损益 累计收益 最大回撤 沪深300 费用","$$$$%%%$",
            "equity cash market_value pnl total_return max_drawdown benchmark_return fees",[r],
            f"{r['start']} 至 {r['date']} · {r['run_id']} · 指令版本 {r['revision']}")
    section("组合对照","比较对象 收益 最大回撤 说明","t%%t","label total_return max_drawdown message",r["comparisons"])
    rotation = r.get("rotation") or {}
    section("持仓健康","证券 评分 全池序位 走弱日 严重日 依据","ts###t",
            "stock score rank weak_days severe_days reason",rotation.get("health", []),
            "个人持仓提醒。独立换仓模拟与原组合分账。")
    trial = rotation.get("simulation") or {}
    section("独立换仓模拟","信号日 成交日 证券 操作 计划 成交 原因","tttt##t",
            "signal_date date stock action shares filled_shares reason",trial.get("orders", []))
    section("模拟持仓","代码 名称 行业 股数 成本 估值价 市值 权重 浮动盈亏 评分 全池序位","ttt#ddd%$s#",
            "stock name industry shares cost_price mark_price market_value weight pnl score rank",r["positions"])
    supplement = config["mode"] == "backtest" and "score_snapshot" not in r
    snapshot = result.get("score_snapshot") if supplement else r.get("score_snapshot")
    snapshot = snapshot or {}
    if snapshot.get("rows"):
        basis = "同版本历史回放" if snapshot.get("comparison_basis") == "same_model_replay" else "同版本比较"
        section("收盘评分","证券 评分 全池序位 排名变化 分数变化 评分状态 变化说明","ts##stt",
                "stock score rank rank_change score_change score_label comparison_reason",
                [dict(row, stock=s) for s,row in snapshot["rows"].items()],
                ("历史试算补充核验 · 原报告未改写 · " if supplement else "")
                + f"{snapshot['date']} · 模型 {snapshot['model_id']} · 合格池 {snapshot['pool_size']} 只"
                + (f" · {basis} {snapshot['comparison_date']}" if snapshot.get("comparison_date") else "")
                + f" · 来源 {snapshot['report_run']}")
    elif supplement:
        section("收盘评分", "核验说明", "t", "message",
                [dict(message="未能核验原日报的评分明细，保留历史试算原值。")])
    section("风险与限制","级别 项目 说明","ttt","level title message",r["risks"])
    section("组合预案","代码 动作 当前权重 目标权重 调整股数 金额 说明","tt%%#$t",
            "stock action weight target_weight delta_shares amount reason",r["plan"]["items"],r["plan"]["message"])
    section("损益贡献","代码 名称 当日损益 贡献 累计损益","tt$%$","stock name pnl contribution total_pnl",r["attribution"])
    section("逐期收益","周期 开始 结束 损益 净收益 沪深300 超额","ttt$%%%",
            "period start end pnl net_return benchmark_return excess_return",r["periods"])
    section("每日权益","日期 权益 现金 出入金 损益 当日收益 累计收益 回撤","t$$$$%%%",
            "date equity cash flow pnl net_return total_return drawdown",r["history"])
    section("成交","日期 代码 操作 股数 价格 费用 滑点","ttt#d$$",
            "date stock action shares price fee slippage",r["trades"])
    section("委托","日期 代码 操作 股数 成交 状态 原因","ttt##tt",
            "date stock action shares filled_shares status reason",r["orders"])
    section("逐日信号来源","信号日 模型 评分数 日报","tt#t","date model_id count report_run",
            [dict(date=day,model_id=pin.get("model_id"),count=len(pin["scores"]),report_run=pin.get("report_run"))
             for day,pin in r["source"].get("signals",{}).items()])
    section("参数与证据","项目 内容","tt","key value",
            [dict(key=k,value=v) for k,v in {**config,**r["source"]}.items() if k not in {"events","signals"}]+
            ([dict(key="评分状态",value=r["score_message"])] if r.get("score_message") else [])+
            [dict(key="说明",value=v) for v in r.get("notes",[])])
    title = f"KHQuant  /  {config['name']}  ·  {r['date']}"
    return {"html":ex._html, "pdf":ex._pdf, "xlsx":ex._xlsx}[fmt](title,tables)


@contextmanager
def scheduler(health: dict):
    """Attempt each portfolio independently of expert availability. GET never triggers work."""
    stop = threading.Event()
    def loop():
        while not stop.is_set():
            WAKE.clear()
            try:
                health.update(status="running",checked_at=store.stamp())
                status = store.run_once()
                status.pop("states", None)
                health.update(status, checked_at=store.stamp(), message=status.get("message",""))
            except Exception as exc:
                LOG.exception("Personal portfolio scheduler")
                health.update(status="blocked",message=f"个人组合未更新（{type(exc).__name__}）。")
            WAKE.wait(45)
    thread = threading.Thread(target=loop, name="intent-close",daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        WAKE.set()
        thread.join(timeout=3)
