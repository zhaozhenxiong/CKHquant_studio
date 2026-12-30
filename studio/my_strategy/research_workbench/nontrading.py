"""Stage dated suspension and delisting evidence for missing stock-days only."""

from __future__ import annotations

from datetime import datetime
from hashlib import sha256
from io import BytesIO
import logging
from pathlib import Path
from zipfile import BadZipFile

import pandas as pd
import requests

from .expert_tail_replay import _tail_status
from .tail_adjustment import STATUS_FILE, _timestamp
from .universe import members


def _valid_stamp(value: str) -> bool:
    if not isinstance(value, str) or len(value) != 8 or not value.isdigit():
        return False
    return not pd.isna(pd.to_datetime(value, format="%Y%m%d", errors="coerce"))


def _sh_suspended(row: dict, day: str) -> bool:
    """The exchange must return this stock for the exact queried session."""
    first, last = row["startStopDate"], row["endStopDate"]
    return (row["controlType"] == "TR" and _valid_stamp(first) and first <= day
            and (last == "" or _valid_stamp(last) and last >= day)
            and ((row["type"] == "LSTP" and row["stopTime"] == "WH" and first == day == last)
                 or (row["type"] == "LXTP" and row["stopTime"] in ("", "WH"))))


def _sz_time(value: object) -> datetime | None:
    """Require an explicit local date and time, including seconds."""
    if not isinstance(value, str) or len(value) != 19:
        return None
    try:
        return datetime.strptime(value, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None


def _sz_continuation(row: dict, day: str) -> bool:
    """A dated query can also return future events or earlier resumptions."""
    start = _sz_time(row.get("SUSPEND_START_TIME"))
    resume = row.get("PREDICT_RESUME_DATE")
    return (row.get("SUSPEND_EXPIRE") == "连续停牌" and start is not None and start.date().isoformat() < day
            and (resume is None or (_sz_time(resume) is not None and resume[:10] > day)))


def _sz_suspended(row: dict, day: str) -> bool:
    """A vendor event alone needs a full interval or the exact open-ended start day."""
    if "SUSPEND_END_TIME" not in row:
        return False
    starts_today = row.get("SUSPEND_START_TIME") == f"{day} 09:30:00"
    if row["SUSPEND_END_TIME"] is None:
        return starts_today
    end = _sz_time(row["SUSPEND_END_TIME"])
    return (end is not None and end >= datetime.fromisoformat(f"{day} 15:00:00")
            and (starts_today or _sz_continuation(row, day)))


def _sz_no_trade(stock: str, day: str, fetch) -> dict:
    """Corroborate an ongoing event against the exchange's same-session close."""
    code = stock.removesuffix(".SZ")
    response = fetch("https://www.szse.cn/api/market/ssjjhq/getTimeData", {"marketId": "1", "code": code})
    payload = response.json()
    quote = payload["data"]
    stamp = _sz_time(quote["marketTime"])
    empty = ("open", "now", "high", "low", "volume", "lastVolume")
    zeros = ("amount", "volumeAhT", "amountAhT")
    series = ("picupdata", "picdowndata", "picavgprice")
    if (payload["code"] != "0" or quote["code"] != code or stamp is None
            or payload["datetime"] != stamp.strftime("%Y-%m-%d %H:%M")
            or stamp.date().isoformat() != day or stamp.hour < 15
            or any(quote[key] is not None for key in empty)
            or any(type(quote[key]) not in (int, float) or quote[key] != 0 for key in zeros)
            or any(quote[key] != [] for key in series)):
        raise ValueError(f"{stock} {day} 深交所收盘快照未证实全天无成交。")
    # The endpoint rolls over at the next session. Keep the checked fields with the receipt.
    return {"exchange_url": response.url, "exchange_sha256": sha256(response.content).hexdigest(),
            "snapshot": {key: quote[key] for key in ("code", "marketTime", *empty, *zeros, *series)}}


def _delistings(exchange: str, fetch) -> dict[str, tuple[str, str, str]]:
    if exchange == "SH":
        response = fetch("https://query.sse.com.cn/commonQuery.do", {
            "sqlId": "COMMON_SSE_CP_GPJCTPZ_GPLB_GP_L", "isPagination": "true", "STOCK_TYPE": "1,2,8",
            "COMPANY_STATUS": "3", "type": "inParams", "pageHelp.pageSize": "500", "pageHelp.pageNo": "1",
        })
        return {row["A_STOCK_CODE"] + ".SH": (row["LIST_DATE"], row["DELIST_DATE"], response.url)
                for row in response.json()["result"] if row["STATE_CODE"] == "3"}
    response = fetch("https://www.szse.cn/api/report/ShowReport", {
        "SHOWTYPE": "xlsx", "CATALOGID": "1793_ssgs", "TABKEY": "tab2",
    })
    sheet = pd.read_excel(BytesIO(response.content), dtype=str, engine="openpyxl")
    return {code.zfill(6) + ".SZ": (first.replace("-", ""), last.replace("-", ""), response.url)
            for code, first, last in sheet[["证券代码", "上市日期", "终止上市日期"]].itertuples(index=False, name=None)}


def _suspensions(exchange: str, day: str, fetch) -> dict[str, tuple[str, bool]]:
    """Map each candidate to its source URL and whether an exchange close is still required."""
    if exchange == "SH":
        stamp = day.replace("-", "")
        response = fetch("https://query.sse.com.cn/commonSoaQuery.do", {
            "sqlId": "GW_PL_JYTS_TFPXX", "isPagination": "true", "startStopDate": stamp,
            "endStopDate": stamp, "pageHelp.pageSize": "100", "pageHelp.pageNo": "1",
        })
        return {row["productCode"] + ".SH": (response.url, False) for row in response.json()["result"]
                if _sh_suspended(row, stamp)}
    response = fetch("https://datacenter-web.eastmoney.com/api/data/v1/get", {
        "reportName": "RPT_CUSTOM_SUSPEND_DATA_INTERFACE", "columns": "ALL", "pageSize": "500",
        "pageNumber": "1", "source": "WEB", "client": "WEB",
        "filter": f"""(MARKET="全部")(DATETIME='{day}')""",
    })
    candidates = {}
    for row in response.json()["result"]["data"]:
        if not isinstance(row, dict) or not str(row.get("SECUCODE")).endswith(".SZ"):
            continue
        if _sz_suspended(row, day):
            candidates[row["SECUCODE"]] = (response.url, False)
        elif "SUSPEND_END_TIME" in row and row["SUSPEND_END_TIME"] is None and _sz_continuation(row, day):
            candidates[row["SECUCODE"]] = (response.url, True)
    return candidates


def checked_status(path: Path, roster: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Validate cached stock-day evidence without contacting providers."""
    staged = pd.read_csv(path, dtype=str, keep_default_na=False) if path.exists() else pd.DataFrame()
    if not staged.empty:
        if (staged.duplicated(["date", "stock"]).any()
                or not staged["market_status"].isin(["delisted", "suspended"]).all()
                or not staged["source_url"].str.startswith("https://").all()
                or not staged["source"].str.strip().ne("").all()
                or not staged["date"].isin(days.strftime("%Y-%m-%d")).all()
                or not staged["stock"].isin(roster.index).all()
                or pd.to_datetime(staged["published_date"].replace("", None), format="%Y-%m-%d").gt(
                    pd.to_datetime(staged["date"])).any()):
            raise ValueError("暂存的非交易证据无效。")
    return staged


def stage_status(staging: Path, roster: pd.DataFrame, days: pd.DatetimeIndex, raw: pd.DataFrame) -> dict:
    """Return a check receipt. Only corroborated rows are staged, never published here."""
    receipt = {"added": 0, "days": {}, "missing": {}, "warnings": [], "sources": []}
    path = staging / STATUS_FILE
    known = _tail_status(roster, days)
    staged = checked_status(path, roster, days)
    if not staged.empty:
        known = pd.concat([known, staged.assign(date=pd.to_datetime(staged.date))], ignore_index=True)

    def fetch(url, params):
        info = {"url": url, "params": params, "at": _timestamp(), "status": "failed"}
        receipt["sources"].append(info)
        response = requests.get(url, params=params, timeout=8, headers={"Referer": "https://www.sse.com.cn/"}
                                if "query.sse.com.cn" in url else {})
        response.raise_for_status()
        info.update(status="received", sha256=sha256(response.content).hexdigest())
        return response

    def query(func, *args):
        try:
            return func(*args, fetch)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, ImportError, BadZipFile) as error:
            message = f"{func.__name__} {args} 非交易核验失败（{type(error).__name__}）"
            logging.getLogger(__name__).warning(message)
            receipt["warnings"].append(message)
            receipt.setdefault("errors", []).append("error" if isinstance(error, OSError) else "invalid")
            return {}

    additions, delisted = [], {}
    for date in days:
        day, stamp = str(date.date()), date.strftime("%Y%m%d")
        traded = set(raw.loc[raw.date.eq(date) & raw.has_trade_price.eq(1), "stock"])
        confirmed = set(known.loc[known.date.eq(date), "stock"])
        if confirmed & traded:
            raise ValueError(f"{day} 非交易证据与有效成交行情冲突。")
        missing = set(members(roster, date, date).index) - traded - confirmed
        for exchange in ("SH", "SZ"):
            stocks = {code for code in missing if code.endswith("." + exchange)}
            if not stocks:
                continue
            if exchange not in delisted:
                delisted[exchange] = query(_delistings, exchange)
            suspended = None
            for code in sorted(stocks):
                first, last, url = delisted[exchange].get(code, ("", "", ""))
                if (first == roster.at[code, "list_date"].strftime("%Y%m%d")
                        and _valid_stamp(last) and first < last <= stamp):
                    status, source = "delisted", f"{exchange}_exchange_delist"
                else:
                    if suspended is None:
                        suspended = query(_suspensions, exchange, day)
                    if code not in suspended:
                        continue
                    status = "suspended"
                    url, needs_close = suspended[code]
                    source = "SSE_GW_PL_JYTS_TFPXX" if exchange == "SH" else "Eastmoney_RPT_CUSTOM_SUSPEND_DATA_INTERFACE"
                    if needs_close:
                        confirmation = query(_sz_no_trade, code, day)
                        if not confirmation:
                            continue
                        source += "+SZSE_getTimeData"
                        receipt.setdefault("corroborated", []).append(
                            dict(stock=code, date=day, source_url=url, **confirmation))
                additions.append(dict(stock=code, date=day, market_status=status, source=source,
                                      source_url=url, published_date=""))
                missing.remove(code)
                receipt["days"].setdefault(day, []).append(code)
        if missing:
            receipt["missing"][day] = sorted(missing)
    if additions:
        staging.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        pd.concat([staged, pd.DataFrame(additions)], ignore_index=True).to_csv(temporary, index=False)
        temporary.replace(path)
        receipt["added"] = len(additions)
    return receipt
