"""Static, account-scoped close report renderers. Consume only the supplied snapshot."""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
from io import BytesIO
import math
import os
from pathlib import Path
import re
from threading import Lock
from unicodedata import east_asian_width


_ACCOUNT = {"production": "生产策略", "research_best": "研究最优"}
_NOTICE = "仅供研究的模拟账户，不连接券商或提交订单。收盘信号最早在下一交易日开盘复核。金额单位为元。"
_FORMATS = {"%": (".2%", "0.00%"), "$": (",.2f", "#,##0.00"), "#": (",.0f", "#,##0"),
            "d": (".3f", "0.000"), "s": (".4f", "0.0000")}
_PDF_LOCK = Lock()


@dataclass
class _Table:
    title: str
    headers: tuple
    formats: str
    rows: list
    note: str = ""


def _text(value) -> str:
    return "—" if value is None else re.sub(r"[\x00-\x1f]+", " ", str(value))


def _format(value, spec: str) -> str:
    if spec in _FORMATS and value is not None:
        if not math.isfinite(value):
            raise ValueError("日报指标必须为有限值。")
        return format(value, _FORMATS[spec][0])
    return _text(value)


def _tables(report: dict, role: str) -> list[_Table]:
    account = report["accounts"][role]
    market = report["market"]
    ready = account["status"] == "ready"
    plan = account.get("plan") or {}
    review = (report.get("review") or {}).get(role) or {}
    tables = []

    def add(title, headers, formats, rows, note=""):
        tables.append(_Table(title, tuple(headers.split()), formats, list(rows), note))

    def extract(title, headers, formats, items, fields, note=""):
        add(title, headers, formats, (tuple(row.get(key) for key in fields.split()) for row in items), note)

    if ready:
        if account.get("as_of") != report["date"]:
            raise ValueError("模拟账户与日报日期不一致。")
        extract("收盘概况", "账户权益 现金 持仓市值 当日收益 当日超额 累计收益 最大回撤", "$$$%%%%", [account],
                "equity cash market_value net_return daily_excess_return total_return max_drawdown",
                f"{account.get('label', '')} · {account.get('message', '')}")
    else:
        add("收盘概况", "状态 说明", "tt", [("暂停发布", account.get("message"))])

    alerts = [a for a in report.get("alerts", []) if a.get("account") in (None, role)]
    risk = (report.get("risk_center") or {}).get(role) or {}
    totals = risk.get("totals")
    if totals:
        extract("仓位与预算", "账面仓位 在市仓位 可交易仓位 受限市值 预估买入 预估卖出 预估费用 预估滑点 预计现金",
                "%%%$$$$$$", [totals], "gross_exposure listed_exposure tradable_exposure restricted_value "
                "buy_amount sell_amount fees slippage estimated_cash", risk["summary"])
    alerts += risk.get("checks", account.get("risks", []))
    if alerts:
        extract("风险提示", "事项 说明", "tt", alerts, "title message")
    add("市场环境", "观察指标 当前值 观察口径", "ttt",
        ((s["label"], s["value"], s["detail"]) for s in market.get("signals", [])),
        f"{market.get('regime', '待核验')} · {market.get('advice', '')}")
    if ready:
        extract("收盘持仓", "证券代码 名称 股数 成本价 估值价 市值 权重 浮动损益 状态", "tt#$$$%$t",
                account.get("positions", []), "stock name shares cost_price mark_price market_value weight pnl status",
                "受限持仓按账本估值，沿用前值时须检查可交易性。" if account.get("positions") else "当前空仓。")
        next_day = report.get("next_day")
        if plan.get("status") in {"ready", "hold"} and (not next_day or plan.get("execution_date") != next_day
                                                        or plan.get("signal_date") != report["date"]):
            raise ValueError("预案与日报的信号日或执行日不一致。")
        extract("次日调仓", "证券代码 名称 动作 当前权重 目标权重 调整股数 估算金额 估算费用 原因", "ttt%%#$$t",
                plan.get("items", []), "stock name action weight target_weight delta_shares amount estimated_fee reason",
                f"{next_day or '执行日待核实'} · {plan.get('message', '')}")
        if account.get("trades"):
            extract("当日模拟成交", "证券代码 名称 操作 股数 成交价 费用 信号日", "ttt#$$t",
                    account["trades"], "stock name action shares price fee signal_date")
        recon = account.get("reconciliation") or {}
        if account.get("positions") and totals:
            extract("建仓与排名", "证券 信号日 成交日 建仓排名 当前排名 排名变化 评分变化 风险原因",
                    "ttt###dt", account["positions"],
                    "stock entry_signal_date entry_date entry_rank rank rank_change score_change risk_reason",
                    "排名变化为上一交易日名次减今日名次，正数为改善。")
        if recon.get("items"):
            extract("预案核对", "证券代码 预案股数 模拟成交 差异 说明", "t###t", recon["items"],
                    "stock planned_shares filled_shares difference reason", recon.get("message", ""))
        if account.get("attribution"):
            extract("当日损益归因", "证券代码 名称 损益 收益贡献", "tt$%", account["attribution"],
                    "stock name pnl contribution", "含已清仓证券，贡献按前一交易日账户权益计算。")
        if review.get("risk"):
            extract("持仓风险", "年化波动 平均相关性 压力损失 当前回撤 受限只数", "%d$%#", [review["risk"]],
                    "volatility correlation stress_loss drawdown illiquid", "假设在市持仓下跌 10%。")
        if review.get("rolling"):
            extract("滚动绩效", "交易日数 净收益 超额收益 累计换手 费用", "#%%%$", review["rolling"],
                    "days net_return excess_return turnover fees")
        if review.get("horizons"):
            extract("信号复盘", "天数 前十表现 样本数 缺失 买入后 样本数 缺失 卖出后 样本数 缺失", "#%##%##%##",
                    review["horizons"], "days pick_return observations missing buy_return buy_count buy_missing "
                    "sell_return sell_count sell_missing", review.get("note", ""))
            if "immature" in review["horizons"][0]:
                extract("样本核对", "天数 成熟信号截至 前十未到期 前十缺价 买入未到期 买入缺价 卖出未到期 卖出缺价",
                        "#t######", review["horizons"], "days mature_through immature price_missing "
                        "buy_immature buy_price_missing sell_immature sell_price_missing")
        if review.get("experts"):
            extract("专家复盘", "评分来源 平均秩相关 交易日数 样本数 同样本秩相关 共同样本数", "td##d#", review["experts"],
                    "label rank_ic count observations common_rank_ic common_observations",
                    "五日成熟收益与截面评分的平均秩相关系数。共同样本要求同股同日所有专家均有评分。")
        if review.get("calibration"):
            groups = [dict(group, days=horizon["days"]) for horizon in review["calibration"]
                      for group in horizon["groups"]]
            extract("分组滚动验证", "天数 分组 最新频率 拟合样本 验证样本 估计均值 实际上涨率 Brier",
                    "##%##%%d", groups, "days decile latest fitted samples estimated observed brier",
                    "仅用当时已到期的分组样本，回看最多 60 个交易日，至少 20 个有效日。历史频率不代表个股上涨概率。")
        recap = (report.get("recap") or {}).get(role) or {}
        if recap.get("periods"):
            periods = [dict(recap["periods"][key][0], period=name)
                       for key, name in (("day", "日"), ("week", "周"), ("month", "月"), ("quarter", "季"))]
            extract("多周期复盘", "周期 开始 截至 天数 净收益 超额收益 最大回撤 费用 买入 卖出",
                    "ttt#%%%$##", periods, "period start end sessions net_return excess_return max_drawdown fees buys sells",
                    recap["notes"])
            extract("分环境表现", "信号环境 观察日数 日均收益 日均超额 超额胜率 日均换手", "t#%%%%",
                    recap["regimes"], "regime count mean excess win_rate turnover",
                    "前一交易日收盘环境对应下一交易日表现，缺少环境信号的日期不分组。")
        shadow = report.get("shadow") or {}
        if role == "research_best" and shadow.get("status") == "ready" and shadow.get("model_id") == account.get("model_id"):
            extract("仓位对照", "研究方案 净收益 最大回撤 换手 费用", "t%%%$",
                    [dict(shadow["fixed"], label="固定仓位"), dict(shadow["dynamic"], label="动态仓位")],
                    "label net_return max_drawdown turnover fees", shadow.get("message", ""))
            if shadow.get("windows"):
                extract("仓位区间复核", "交易日数 固定仓位 动态仓位 收益差", "#%%%", shadow["windows"],
                        "days fixed dynamic excess", "同区间双倍成本模拟，未用于生产账户。")
    cost = {"double": "双倍成本", "normal": "标准成本"}.get(account.get("cost"), account.get("cost"))
    carry = account.get("continuation")
    origin = [
        ("模型版本", account.get("model_id")), ("策略包", account.get("package_id")),
        ("修订号", account.get("lifecycle_revision")), ("费用口径", cost), ("账本起点", account.get("start")),
        ("模型回测账本" if carry else "账本编号", account.get("ledger_run_id")), ("市场版本", market.get("revision")),
        ("日报编号", report["run_id"]), ("生成时间", report.get("created_at"))]
    if carry:
        base = carry["base"]
        origin.extend([("接续基准账本", base["ledger"]), ("原账户分支", base["arm"]),
                       ("基准账本截至", base["through"]), ("最近交接日", carry["anchor"]),
                       ("当日成交信号策略包", carry.get("execution_package_id"))])
        add("连续账户日结", "日期 信号策略包 委托数 成交数 持仓数", "tt###",
            ((s["date"], s["signal_package_id"], s["order_records"], len(s["trades"]), len(s["positions"]))
             for s in carry["settlements"]), "接续基准账本之后按实际模拟日结延续，接管模型的单独回测仅供参考。")
    add("版本与来源", "记录 标识", "tt", origin, _NOTICE)
    return tables


def _rows(table: _Table):
    for row in table.rows:
        yield [_format(value, spec) for value, spec in zip(row, table.formats, strict=True)]


def _html(title: str, tables: list[_Table]) -> bytes:
    css = """
    body{font:15px/1.65 "Microsoft YaHei",sans-serif;color:#16313c;margin:0;background:#f0f5f5}
    main{margin:auto;max-width:1120px;padding:3vw}header{background:#10333b;color:white;padding:24px;border-radius:10px}
    header p{color:#c4e6df;margin:6px 0 0}h1,h2{margin:0;font-size:22px}h2{font-size:17px;color:#086e66}
    section{background:white;margin:18px 0;padding:20px;border-radius:10px;overflow:auto;break-inside:avoid}
    table{width:100%;border-collapse:collapse;margin-top:12px;font-variant-numeric:tabular-nums}
    td,th{text-align:left;padding:8px 9px;border-bottom:1px solid #dce7e8;min-width:4em;overflow-wrap:anywhere}
    tr:nth-child(even),th{background:#f5f9f9}.num{text-align:right;white-space:nowrap}
    p{color:#43616a;margin:6px 0} @media print{body{font-size:9pt;background:white}main,section{padding:0}
    header,header p{color:#16313c;padding:0}td,th{padding:4px;min-width:auto}section{overflow:visible}}
    """
    out = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8">',
           '<meta name="viewport" content="width=device-width,initial-scale=1">',
           """<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">""",
           f"<title>{escape(title)}</title><style>{css}</style><main><header><h1>{escape(title)}</h1>",
           f"<p>{_NOTICE}</p></header>"]
    for table in tables:
        out.append(f"<section><h2>{escape(table.title)}</h2><p>{escape(table.note)}</p>")
        out.append("<table><thead><tr>")
        for h, spec in zip(table.headers, table.formats, strict=True):
            out.append(f'<th class="num">{h}</th>' if spec in _FORMATS else f"<th>{h}</th>")
        out.append("</tr></thead><tbody>")
        for row in _rows(table):
            out.append("<tr>")
            for value, spec in zip(row, table.formats, strict=True):
                cls = "num" if spec in _FORMATS else "txt"
                out.append(f'<td class="{cls}">{escape(value)}</td>')
            out.append("</tr>")
        out.append("</tbody></table></section>")
    return ("".join(out) + "</main></html>").encode("utf-8")


def _width(s: str) -> int:
    return sum(2 if east_asian_width(c) in {"W", "F"} else 1 for c in s)


def _xlsx(title: str, tables: list[_Table]) -> bytes:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    book = Workbook()
    book.remove(book.active)
    for table in tables:
        sheet = book.create_sheet(table.title)
        sheet.sheet_view.showGridLines = False
        sheet.freeze_panes = "A5"
        sheet.sheet_properties.pageSetUpPr.fitToPage = True
        sheet.page_setup.orientation, sheet.page_setup.fitToWidth, sheet.page_setup.fitToHeight = "landscape", 1, 0
        sheet.print_title_rows = "1:4"
        size = len(table.headers)
        display = list(_rows(table))
        widths = [min(78, max(16, _width(h) + 4, *(_width(row[i]) + 4 for row in display)))
                  for i, h in enumerate(table.headers)]
        widths[-1] += max(0, 105 - sum(widths))
        for i, width in enumerate(widths, 1):
            sheet.column_dimensions[get_column_letter(i)].width = width

        def put(r, c, value, spec="t"):
            cell = sheet.cell(r, c)
            numeric = value is not None and spec in _FORMATS
            if numeric:
                cell.value = value
                cell.number_format = _FORMATS[spec][1]
            else:
                cell.value = _text(value)
                cell.data_type = "s"  # Literal text, even when an external label starts with '='.
            cell.font = Font(name="Microsoft YaHei", size=14 if r == 1 else 10, bold=r in (1, 4),
                             color="FFFFFF" if r in (1, 4) else "193D46")
            bg = {1: "123840", 4: "08786D"}.get(r, "F1F7F7" if r % 2 == 0 else "FFFFFF")
            cell.fill = PatternFill("solid", fgColor=bg)
            right = numeric or (r == 4 and table.formats[c-1] in _FORMATS)
            cell.alignment = Alignment(horizontal="right" if right else "left", vertical="center", wrap_text=True)

        for r, text in enumerate((title + "  /  " + table.title, _NOTICE, table.note), 1):
            sheet.merge_cells(start_row=r, start_column=1, end_row=r, end_column=size)
            put(r, 1, text)
            sheet.row_dimensions[r].height = 32 if r == 1 else 20 * (1 + _width(text) // (sum(widths) - 5))
        for r, row in enumerate([table.headers, *table.rows], 4):
            lines = 1
            for c, value in enumerate(row, 1):
                put(r, c, value, "t" if r == 4 else table.formats[c-1])
                if r == 4 or table.formats[c-1] not in _FORMATS:
                    lines = max(lines, 1 + _width(_text(value)) // (widths[c-1] - 3))
            sheet.row_dimensions[r].height = 21 * lines
    buf = BytesIO()
    book.save(buf)
    return buf.getvalue()


def _wrap(text: str, width: float, size: float) -> list[str]:
    limit = max(2, int(width / (size * .62)))
    lines, current, n = [], "", 0
    for character in text:
        if n + _width(character) > limit and character not in "。，、%）":
            lines.append(current)
            current, n = "", 0
        current += character
        n += _width(character)
    return [*lines, current]


def _pdf(title: str, tables: list[_Table]) -> bytes:
    from matplotlib import rc_context
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.figure import Figure
    from matplotlib.font_manager import FontProperties, findfont
    from matplotlib.patches import Rectangle

    font = Path(os.environ.get("SystemRoot", "")) / "Fonts" / "msyh.ttc"
    if not font.is_file():
        font = findfont(FontProperties(family=["Noto Sans CJK SC", "Microsoft YaHei", "SimHei", "PingFang SC"]),
                        fallback_to_default=False)
    face = FontProperties(fname=font)
    width, height, left, body = 595, 842, 26, 543
    figure, y, page = None, 0, 0
    buf = BytesIO()

    def label(x, top, text, size=8, color="#17383F", align="left"):
        figure.text(x / width, 1 - top / height, text, fontsize=size, color=color, fontproperties=face,
                    ha=align, va="top", parse_math=False, usetex=False)

    def shade(top, h, color):
        figure.add_artist(Rectangle((left / width, 1 - (top + h) / height), body / width, h / height,
                                    transform=figure.transFigure, facecolor=color, linewidth=0, zorder=-1))

    with _PDF_LOCK, rc_context({"pdf.fonttype": 42, "text.usetex": False}), PdfPages(buf) as pdf:
        def new_page():
            nonlocal figure, page, y
            if figure:
                pdf.savefig(figure)
            figure = Figure(figsize=(width / 72, height / 72))
            page += 1
            shade(23, 38, "#123840")
            label(left + 12, 33, title, 14, "#FFFFFF")
            label(left, 67, _NOTICE, 8, "#49666E")
            label(left, 811, "KHQuant    /    收盘研究日报", 8, "#49666E")
            label(left + body, 811, f"{page:02}", 8, "#49666E", "right")
            y = 91

        new_page()
        for table in tables:
            rows = list(_rows(table))
            widths = [min(50, max(9, _width(header), *(_width(row[i]) for row in rows))) + 3
                      for i, header in enumerate(table.headers)]
            widths = [body * size / sum(widths) for size in widths]
            note = _wrap(table.note, body, 8) if table.note else []

            def heading(continued=False):
                nonlocal y
                label(left, y, table.title + ("（续）" if continued else ""), 11, "#00796D")
                y += 18
                if not continued:
                    for line in note:
                        label(left, y, line, 8, "#49666E")
                        y += 12
                shade(y, 18, "#DCEFEB")
                x = left
                for header, dx, spec in zip(table.headers, widths, table.formats, strict=True):
                    if spec in _FORMATS:
                        label(x + dx - 4, y + 4, header, align="right")
                    else:
                        label(x + 4, y + 4, header)
                    x += dx
                y += 18

            wrapped = [[_wrap(text, dx - 7, 8) for text, dx in zip(row, widths)] for row in rows]
            heights = [max(map(len, cells)) * 11 + 7 for cells in wrapped]
            # Keep small tables intact. Repeat column names whenever a longer table spans pages.
            if y + 36 + 12 * len(note) + min(sum(heights), 250) > 795:
                new_page()
            heading()
            for i, (cells, row_height) in enumerate(zip(wrapped, heights)):
                if y + row_height > 795:
                    new_page()
                    heading(True)
                if i % 2 == 0:
                    shade(y, row_height, "#F1F7F7")
                x = left
                for cell, dx, spec in zip(cells, widths, table.formats):
                    for j, line in enumerate(cell):
                        if spec in _FORMATS:
                            label(x + dx - 4, y + 3 + j * 11, line, align="right")
                        else:
                            label(x + 4, y + 3 + j * 11, line)
                    x += dx
                y += row_height
            y += 14
        pdf.savefig(figure)
    return buf.getvalue()


def generate(report: dict, account: str, fmt: str) -> bytes:
    """Render one sealed account as static HTML, XLSX or PDF. No file or registry writes."""
    renderers = {"html": _html, "xlsx": _xlsx, "pdf": _pdf}
    if account not in _ACCOUNT or account not in report["accounts"] or fmt not in renderers:
        raise ValueError("日报账户或导出格式无效。")
    title = f"KHQuant  /  收盘日报    {_text(report['date'])}    {_ACCOUNT[account]}"
    return renderers[fmt](title, _tables(report, account))
