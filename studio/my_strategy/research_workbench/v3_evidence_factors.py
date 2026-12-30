"""Adjudicate three quarantined historical adjustment chains in a separate research directory."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from time import sleep
from urllib.parse import urlencode, urlsplit

import numpy as np
import pandas as pd
import requests

from . import v3_history_supplement as supplement
from . import v3_native_data as dd
from .runner import _write_table, write_json
from .v3_history_prices import URL as TENCENT

VANKE, STEEL, CDR = STOCKS = ("000002.SZ", "600010.SH", "689009.SH")
FIRST, LAST, SPLIT = "2024-06-03", "2026-12-29", "2026-11-20"
EM = "https://datacenter-web.eastmoney.com/api/data/v1/get"
KEYS = dd.KEYS
DISCLOSURES = {
    "vanke.pdf": "https://static.cninfo.com.cn/finalpage/2023-08-21/1217577962.PDF",
    "steel.pdf": "https://static.cninfo.com.cn/finalpage/2025-06-21/1223952145.PDF",
    "cdr_2024.pdf": "https://epaper.stcn.com/pic/202405/18/a0be52b494ba6908919579e19e32b687.pdf",
    "cdr_2025a.pdf": "https://static.cninfo.com.cn/finalpage/2025-06-07/1223803179.PDF",
    "cdr_2025b.pdf": "https://static.cninfo.com.cn/finalpage/2025-10-25/1224733723.PDF",
    "cdr_2026.pdf": "https://static.cninfo.com.cn/finalpage/2026-08-01/1225451083.PDF",
    "cdr_2025a.html": "https://paper.cnstock.com/html/2025-06/07/content_2078251.htm",
    "cdr_2025b_paper.pdf": "https://paper.cnstock.com/images_new/3/2025-10/25/189/20251025189_pdf.pdf",
    "cdr_2026.html": "https://paper.cnstock.com/html/2026-08/01/content_2250834.htm",
    "vanke.html": "https://epaper.cs.com.cn/zgzqb/html/2023-08/21/nw.D110000zgzqb_20230821_3-B001.htm",
    "steel_paper.pdf": "https://epaper.cs.com.cn/zgzqb/images/2025-06/21/B097/zqB09721.pdf",
    "vanke_notice.html": "https://paper.cnstock.com/html/2023-08/21/content_1808238.htm",
    "steel_notice.pdf": "https://stockmc.xueqiu.com/202506/600010_20250621_0MES.pdf",
    "steel_2022_index.json": "https://np-anotice-stock.eastmoney.com/api/security/ann?"
    "sr=-1&page_size=100&page_index=1&ann_type=A&client_source=web&f_node=0&s_node=0"
    "&stock_list=600010&begin_time=2022-06-20&end_time=2022-06-22",
    "vanke_dispute_index.json": "https://np-anotice-stock.eastmoney.com/api/security/ann?"
    "sr=-1&page_size=100&page_index=1&ann_type=A&client_source=web&f_node=0&s_node=0"
    "&stock_list=000002&begin_time=2024-12-01&end_time=2025-01-09",
    "steel_2022.pdf": "https://pdf.dfcfw.com/pdf/H2_AN202206201573499499_1.pdf",
}


def _read(path: Path) -> dict:
    return json.loads(path.read_bytes())


def _hash(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _catalog() -> dict[str, str]:
    urls = {}
    for stock in STOCKS:
        vendor = supplement._symbol(stock)
        urls[f"{stock}.earnings.json"] = (
            EM
            + "?"
            + urlencode(
                {
                    "sortColumns": "REPORT_DATE",
                    "sortTypes": "-1",
                    "pageSize": "500",
                    "pageNumber": "1",
                    "reportName": "RPT_SHAREBONUS_DET",
                    "columns": "ALL",
                    "source": "WEB",
                    "client": "WEB",
                    "filter": f'(SECURITY_CODE="{stock[:6]}")',
                }
            )
        )
        for adjust in ("hfq", ""):
            urls[f"{stock}.{adjust or 'raw'}.json"] = (
                TENCENT + "?" + urlencode({"param": f"{vendor},day,{FIRST},{LAST},640,{adjust}"})
            )
    urls.update(DISCLOSURES)
    for stock in STOCKS:
        windows = [("anchor", "2022-05-01", "2024-05-23")]
        if stock == CDR:
            windows.append(("listing", "2020-10-29", "2022-05-31"))
        for key, start, end in windows:
            for adjust in ("hfq", ""):
                urls[f"{stock}.{key}.{adjust or 'raw'}.json"] = (
                    TENCENT
                    + "?"
                    + urlencode({"param": f"{supplement._symbol(stock)},day,{start},{end},640,{adjust}"})
                )
    return urls


def collect(dest: Path) -> dict:
    """Fetch only public, fixed URLs. Persist original bytes and outcomes without credentials or retries."""
    folder = dest / "raw"
    folder.mkdir(parents=True, exist_ok=True)
    failed = set()
    records = {}
    with requests.Session() as session:
        session.trust_env = False
        for name, url in _catalog().items():
            host = urlsplit(url).netloc
            target, receipt = folder / name, folder / (name + ".meta.json")
            if receipt.exists():
                record = _read(receipt)
                if record["url"] != url or (record.get("sha256") and dd.sha(target) != record["sha256"]):
                    raise ValueError(f"{name} 原始回执或文件不一致")
            else:
                if (dest / "receipt.json").exists() or target.exists():
                    raise FileExistsError("不覆盖已有的原始资料或已封存版本")
                record = {"url": url, "status": None, "sha256": None}
                if host in failed:
                    record["error"] = "stopped_after_provider_failure"
                else:
                    sleep(0.65)
                    try:
                        r = session.get(url, timeout=(5, 15), allow_redirects=False)
                        raw = r.content
                        record.update(status=r.status_code, sha256=_hash(raw), bytes=len(raw))
                        tmp = target.with_name(f"{name}.{os.getpid()}.tmp")
                        tmp.write_bytes(raw)
                        tmp.replace(target)
                    except requests.RequestException as exc:
                        record["error"] = type(exc).__name__
                record["retrieved_utc"] = datetime.now(timezone.utc).isoformat()
                write_json(receipt, record)
            if record["status"] != 200:
                failed.add(host)
            records[name] = record
    return records


# Hand-read implementation notices, identified by content, in publication order within each stock.
# The cash per ten units paid and the actual per-unit EX-PRICE deduction are not interchangeable.
# For a CDR, use the depositary's per-receipt diluted deduction, not the ordinary-share dividend.
NOTICES = {
    VANKE: [
        (
            "2023-08-21",
            "2023-08-24",
            "2023-08-25",
            6.80,
            0.674898,
            "vanke_notice.html",
            "30554ee6ab2d8b35c746e19ea74778d164a27bd7d7e0669ce556dda2cba3276b",
        ),
    ],
    STEEL: [
        (
            "2022-06-21",
            "2022-06-28",
            "2022-06-29",
            0.19,
            0.0189,
            "steel_2022.pdf",
            "dc95b31b57666ee32c1a2ab626f0faefc37b95707eabf600868d3191cd11e287",
        ),
        (
            "2025-06-21",
            "2025-06-26",
            "2025-06-27",
            0.02,
            0.002,
            "steel_notice.pdf",
            "65d37a9be775e581b7529cafca871099b247e9734dbdcf5776bfba0d1ba462e5",
        ),
    ],
    CDR: [
        (
            "2024-05-18",
            "2024-05-23",
            "2024-05-24",
            2.835,
            0.2798,
            "cdr_2024.pdf",
            "ab3db2c4d6422bf4e95218f75255329419725d72b1f9d785b9b7ce5cfe6352c0",
        ),
        (
            "2025-06-07",
            "2025-06-12",
            "2025-06-13",
            11.31,
            1.116,
            "cdr_2025a.html",
            "8e20f20ed876dcfe851de8438c23c69574310cb7c0b7556958165153417608d5",
        ),
        (
            "2025-10-25",
            "2025-10-30",
            "2025-10-31",
            4.2073,
            0.41873,
            "cdr_2025b_paper.pdf",
            "f9947539acddcf2c2d3ba501118d748caa4b5d82edfe2f58c57182e9fcd55355",
        ),
        (
            "2026-08-01",
            "2026-08-06",
            "2026-08-07",
            12.3852,
            1.22317,
            "cdr_2026.html",
            "f291bf86cb36eb1ca52641604012ac4ac9cd240692391aeb74fc8b311cee3690",
        ),
    ],
}
PRICE = ["open", "close", "high", "low"]


def _check(test, message):
    if not test:
        raise ValueError(message)


def _verified(path: Path, digest: str) -> Path:
    _check(dd.sha(path) == digest, f"{path.name} 摘要不符")
    return path


def _inputs(history: Path, native: Path, history_sha: str):
    doc = _read(_verified(history / "reports/history.json", history_sha))
    receipt = _read(native / "status.json")
    latest = _read(_verified(native / "reports/summary.json", receipt["files"]["summary"]))
    _check(
        doc["run_id"] == history.name
        and latest["run_id"] == receipt["run_id"] == native.name
        and doc["as_of"] == "2026-12-28"
        and latest["as_of"] == LAST
        and doc["policy"] == latest["policy"]
        and doc["status"] == receipt["status"] == "completed",
        "历史与衔接日版本不一致",
    )
    prior = _verified(history / "data_snapshots/market.parquet", doc["files"]["market"])
    today = _verified(native / "data_snapshots/market.parquet", receipt["files"]["market"])
    filt = [("stock", "in", list(STOCKS))]
    bars = pd.concat(
        [
            pd.read_parquet(prior, filters=filt),
            pd.read_parquet(today, filters=filt + [("date", "=", pd.Timestamp(LAST))]),
        ],
        ignore_index=True,
    ).sort_values(KEYS)
    _check(
        not bars.duplicated(KEYS).any()
        and bars.date.nunique() == 627
        and len(bars) == 1881
        and bars.has_trade_price.all()
        and bars.reference_verified.all()
        and bars.market_status.isna().all()
        and not bars.suspended.any(),
        "原价或成交证据不完整",
    )
    meta = doc["data"]
    root = history.parent.parent
    summary = _read(
        _verified(history / "data_snapshots/supplemental.json", meta["files"]["supplemental.json"])
    )
    snapshot = root / "v3_history/staging" / doc["stage"] / "supplemental/sources.json"
    source_hash = summary["supplemental"]["files"]["sources.json"]
    docs = _read(_verified(snapshot, source_hash))
    archive = dd.ARCHIVE / "hfq-market"
    for file, digest in meta["factor_hashes"].items():
        _verified(archive / file, digest)
    original = pd.read_csv(archive / "sina_hfq_factor_records.csv", parse_dates=["effective_date"])
    anchors = {}
    for stock in STOCKS:
        text = docs[stock]["text"]
        _check(_hash(text.encode()) == docs[stock]["sha256"], "新浪因子原文不符")
        events = supplement._events(stock, text)
        old = original[original.stock.eq(stock)].set_index("effective_date").hfq_factor.to_dict()
        _check(
            old.keys() == events.keys() and all(abs(v - events[k]) < 1e-10 for k, v in old.items()),
            "历史及重新取得的新浪事件不一致",
        )
        anchors[stock] = events
    base = meta["capture"]["identity"]["files"]
    reference = _verified(archive / "sina_klc_market_reference.parquet", base["reference"])
    refs = [pd.read_parquet(reference, filters=filt)]
    for files, start, end in ((base, "2026-11-23", doc["as_of"]), (latest["market"]["files"], LAST, LAST)):
        folder = next(
            (
                p.parent
                for p in (dd.UPDATE / "hfq-tail/versions").glob("*/manifest.json")
                if dd.sha(p) == files["manifest"]
            ),
            None,
        )
        _check(folder is not None, "找不到对应收盘参考尾包")
        table = pd.read_parquet(
            _verified(folder / "tail_execution_reference.parquet", files["reference_tail"]), filters=filt
        )
        refs.append(table.loc[pd.to_datetime(table.date).between(start, end)])
    klc = pd.concat(refs, ignore_index=True)
    klc["date"] = pd.to_datetime(klc.date)
    _check(not klc.duplicated(KEYS).any() and klc.source.eq("sina_klc_reported").all(), "新浪成交参考冲突")
    if "available_at" in klc:
        has = klc.available_at.notna()
        stamp = dd.data._local_naive(klc.loc[has, "available_at"], day_end_for_date=True)
        _check(stamp.lt(klc.loc[has, "date"] + pd.Timedelta(days=1)).all(), "迟到行情参考")
    evidence = {
        "history_run": history.name,
        "native_run": native.name,
        "history_sha256": history_sha,
        "native_status": dd.sha(native / "status.json"),
        "history_market": doc["files"]["market"],
        "native_market": receipt["files"]["market"],
        "reference": base["reference"],
        "history_tail": base["reference_tail"],
        "native_tail": latest["market"]["files"]["reference_tail"],
        "factor_archive": meta["factor_hashes"],
        "factor_documents": source_hash,
    }
    return bars, anchors, klc, evidence


def _tencent(raw: Path, stock: str) -> pd.DataFrame:
    """Read only paired day and hfqday. Tencent uses an affine scale, not Sina's multiplicative one."""
    symbol = supplement._symbol(stock)
    rows = {}
    for window in (["listing."] if stock == CDR else []) + ["anchor.", ""]:
        pair = []
        for kind, field in (("raw", "day"), ("hfq", "hfqday")):
            obj = _read(raw / f"{stock}.{window}{kind}.json")
            _check(obj["code"] == 0 and set(obj["data"]) == {symbol}, "腾讯日线证券代码不符")
            data = obj["data"][symbol][field]
            _check(data and len({x[0] for x in data}) == len(data), "腾讯日线空缺或重复")
            pair.append(data)
        for a, b in zip(*pair, strict=True):
            _check(a[0] == b[0] and a[5:7] == b[5:7] and a[0] <= LAST, "腾讯原价和后复权未对齐")
            row = [
                *map(float, a[1:5]),
                *map(float, b[1:5]),
                float(a[5]) * (1 if stock == CDR else 100),
                round(float(a[8]) * 10000, 2),
                a[6],
            ]
            _check(rows.get(a[0], row) == row, "重叠日成交数据冲突")
            rows[a[0]] = row
    frame = pd.DataFrame.from_dict(
        rows,
        orient="index",
        columns=[*PRICE, *["adjusted_" + c for c in PRICE], "volume", "amount", "action"],
    )
    frame.index = pd.to_datetime(frame.index)
    return frame.sort_index()


def _events(raw: Path, stock: str, price, klc, anchor):
    """Trace each ex-date to an issuer notice, two dated datasets and the previous close."""
    source = _read(raw / f"{stock}.earnings.json")
    result = source["result"]
    _check(
        source["success"]
        and result["pages"] == 1
        and result["count"] == len(result["data"])
        and all(r["SECUCODE"] == stock for r in result["data"]),
        "权益分派清单不完整",
    )
    start = pd.Timestamp(NOTICES[stock][0][2])
    events = {
        pd.Timestamp(r["EX_DIVIDEND_DATE"]): r
        for r in result["data"]
        if r["EX_DIVIDEND_DATE"] and start <= pd.Timestamp(r["EX_DIVIDEND_DATE"]) <= pd.Timestamp(LAST)
    }
    announced = {pd.Timestamp(row[2]) for row in NOTICES[stock]}
    observed = price.index[price.action.astype(bool)]
    _check(announced == set(events) == set(observed[observed >= start]), "存在未核对的权益变动")
    if stock == CDR:
        _check(
            not anchor and price.index[0] == pd.Timestamp("2020-10-29") and not (observed < start).any(),
            "存托凭证首派前锚点不符",
        )
        prior = 1.0  # Verified below against every explicit pre-distribution raw and HFQ observation.
    else:
        _check(announced == {d for d in anchor if d >= start}, "新浪因子与已披露分派不一致")
        prior = anchor[max(d for d in anchor if d < start)]
    trace, offset = [], pd.Series(0.0, index=price.index)
    for notice, record, day, paid, deduction, file, digest in NOTICES[stock]:
        _verified(raw / file, digest)
        stamp = pd.Timestamp(day)
        dividend = events[stamp]
        action = price.at[stamp, "action"]
        _check(
            notice <= record < day
            and dividend["NOTICE_DATE"][:10] == notice
            and dividend["EQUITY_RECORD_DATE"][:10] == action["djr"] == record
            and day == action["cqr"]
            and float(action["fh_sh"]) == dividend["PRETAX_BONUS_RMB"] == paid
            and not dividend["BONUS_IT_RATIO"]
            and not dividend["BONUS_RATIO"]
            and price.index[price.index.get_loc(stamp) - 1] == pd.Timestamp(record),
            f"{stock} {day} 分派原件与生效时点不一致",
        )
        closing = float(price.at[pd.Timestamp(record), "close"])
        implied = closing - deduction
        _check(0 < implied < closing, "除息基准不是正值")
        if stamp in klc.index:
            _check(abs(klc.at[stamp, "preclose"] - implied) <= 0.0050001, "除息参考与公告不符")
        factor = prior * closing / implied
        if stock != CDR:
            _check(abs(anchor[stamp] - factor) < 1e-10, "按公告计算的因子与新浪事件不符")
            factor = anchor[stamp]
        offset.loc[stamp:] += deduction
        trace.append(
            {
                "stock": stock,
                "published": notice,
                "record": record,
                "effective": day,
                "paid_per_ten": paid,
                "deduction_per_unit": deduction,
                "previous_close": closing,
                "previous_factor": prior,
                "hfq_factor": factor,
                "document": file,
                "sha256": digest,
                "url": DISCLOSURES[file],
            }
        )
        prior = factor
    if stock == CDR:
        # Tencent adds accumulated ex-date cash to the raw prices. Check that independent series
        # to its cent precision, but never substitute an additive price into multiplicative fields.
        actual = price[["adjusted_" + p for p in PRICE]].to_numpy()
        expected = price[PRICE].to_numpy() + offset.to_numpy()[:, None]
        _check(np.allclose(actual, expected, rtol=0, atol=0.0050001), "存托凭证原价锚点或累计除息校验失败")
    return trace


def _crosscheck(stock, price, klc, market):
    ref = price.reindex(klc.index)
    cols = PRICE + ["volume", "amount"]
    _check(
        np.isfinite(ref[cols]).all(axis=None)
        and ref[cols].gt(0).all(axis=None)
        and ref[PRICE].eq(klc[PRICE]).all(axis=None)
        and (ref.volume - klc.volume).abs().le(0 if stock == CDR else 50).all()
        and (ref.amount - klc.amount).abs().le(50).all(),
        "多源成交价或量额不一致",
    )
    aligned = ref.reindex(market.index)
    _check(
        np.array_equal(aligned[PRICE].to_numpy(), market[["trade_" + p for p in PRICE]].to_numpy()),
        "历史快照原价与证据不一致",
    )
    if stock == VANKE:
        day = pd.Timestamp("2025-01-09")
        mapped = {}
        for record in price.loc["2023-08-25":].itertuples():
            for field in PRICE:
                key, value = getattr(record, field), getattr(record, "adjusted_" + field)
                if record.Index == day:
                    _check(mapped.get(key) == value, "万科争议日缺少历史同价对照")
                _check(mapped.setdefault(key, value) == value, "万科后复权映射存在未解释跳变")
        _check(day in klc.index and pd.isna(klc.at[day, "preclose"]), "万科争议日存在其他除息参考")


def _disputes(raw: Path, bars) -> dict:
    changes = _read(
        _verified(
            raw / "vanke_dispute_index.json",
            "9b59e2a5dc42ff380d45a0d16fff07f2ca230bb9c95541a927610b26ef566993",
        )
    )["data"]
    _check(changes["total_hits"] == len(changes["list"]) == 9, "万科争议日前公告记录不全")
    folder = dd.ROOT / "external_market/workbench/baostock-pilot-20261122T194149+0800"
    meta = _read(folder / "adjusted-source.json")
    data = []
    for name, flag in [("verified-pilot-hfq.csv", 1), ("verified-pilot-raw-reference.csv", 3)]:
        frame = pd.read_csv(_verified(folder / name, meta["files"][name]["sha256"]), parse_dates=["date"])
        frame = frame.loc[frame.stock.isin([VANKE, STEEL]) & frame.date.ge(FIRST)]
        _check(frame.adjustflag.eq(flag).all() and frame.tradestatus.eq(1).all(), "原交叉样本类型不符")
        data.append(frame[[*KEYS, *PRICE]])
    joined = data[0].merge(data[1], on=KEYS, suffixes=("_adj", "_raw"), validate="one_to_one")
    sample = joined.merge(bars, on=KEYS, validate="one_to_one").sort_values(["stock", "date"])
    _check(
        len(sample) == 1046 and all(sample[p + "_raw"].eq(sample["trade_" + p]).all() for p in PRICE),
        "原交叉样本缺失或原价变化",
    )
    sample["ratio"] = sample.close_adj / sample.close_raw
    ratio = sample.groupby("stock").ratio.shift() / sample.ratio
    evidence = {}
    for stock, day in [(VANKE, "2025-01-09"), (STEEL, "2025-06-27")]:
        event = sample.stock.eq(stock) & sample.date.eq(day)
        relative = ratio.loc[event].item()
        _check(
            np.isclose(relative, 135.886551 / 134.284605 if stock == VANKE else 1.0, atol=1e-9, rtol=0),
            "旧争议日变动无法复现",
        )
        evidence[stock] = {
            "date": day,
            "bao_prior_factor_over_current": relative,
            "resolution": "constant mapping, no ex-event"
            if stock == VANKE
            else "0.002 CNY distribution below one quoted cent",
        }
    return {
        "pilot": {k: v["sha256"] for k, v in meta["files"].items()},
        "retained_disputes": evidence,
        "pilot_sessions": len(sample),
    }


def _expand(market, chain):
    events = pd.DataFrame(chain)
    events["factor_effective_date"] = pd.to_datetime(events.effective)
    events["published"] = pd.to_datetime(events.published)
    _check(
        not events.duplicated(["stock", "effective"]).any()
        and events.published.lt(events.factor_effective_date).all(),
        "公告时点或事件唯一性不符",
    )
    x = pd.merge_asof(
        market.sort_values("date"),
        events.sort_values("factor_effective_date"),
        by="stock",
        left_on="date",
        right_on="factor_effective_date",
        direction="backward",
    )
    _check(
        x.factor_effective_date.le(x.date).all()
        and x.hfq_factor.gt(0).all()
        and np.isfinite(x.hfq_factor).all(),
        "缺少有证据的因子锚点",
    )
    known = x[x.adjusted_verified]
    _check(
        np.allclose(known.close, known.trade_close * known.hfq_factor, rtol=1e-10), "与已验证尾段因子衔接不符"
    )
    x["method"] = np.where(x.stock.eq(CDR), "cdr_diluted_cash_chain", "sina_hfq_adjudicated")
    return x.loc[
        ~x.adjusted_verified, [*KEYS, "hfq_factor", "factor_effective_date", "published", "method", "sha256"]
    ].rename(columns={"sha256": "source_sha256"})


def build(dest: Path, history: Path, native: Path, history_sha: str) -> dict:
    """Reproduce disputed factors only. No warehouse, account or current pointer is changed."""
    target = dest / "receipt.json"
    if target.exists():
        done = _read(target)
        _check(
            done["history_sha256"] == history_sha
            and done["history_run"] == history.name
            and done["native_run"] == native.name,
            "补证版本不一致",
        )
        for path, digest in done["files"].items():
            _verified(dest / path, digest)
        return done
    records = collect(dest)
    raw = dest / "raw"
    bars, anchors, klc, identity = _inputs(history, native, history_sha)
    adjudication = _disputes(raw, bars)
    chain = []
    for stock in STOCKS:
        series = _tencent(raw, stock)
        reference = klc.loc[klc.stock.eq(stock)].set_index("date").sort_index()
        _crosscheck(stock, series, reference, bars[bars.stock.eq(stock)].set_index("date"))
        chain.extend(_events(raw, stock, series, reference, anchors[stock]))
    resolved = _expand(bars, chain).sort_values(KEYS, ignore_index=True)
    counts = {k: int(v) for k, v in resolved.stock.value_counts().items()}
    _check(
        counts == {VANKE: 600, STEEL: 600, CDR: 627} and not resolved.duplicated(KEYS).any(),
        "与三股原缺口不符",
    )
    write_json(dest / "events.json", {"events": chain, **adjudication})
    _write_table(dest / "factors.parquet", resolved)
    files = {
        str(p.relative_to(dest).as_posix()): dd.sha(p)
        for p in [dest / "events.json", dest / "factors.parquet", *sorted(raw.glob("*"))]
        if p.is_file()
    }
    result = {
        **identity,
        "files": files,
        "sources": records,
        "research_only": True,
        "publication_allowed": False,
        "point_in_time_verified": False,
        "start": FIRST,
        "end": LAST,
        "stocks": counts,
        "rows": len(resolved),
        "missing": 0,
        "method": "Previous factor multiplied by prior close / (prior close - announced ex-price deduction). "
        "689009.SH is a reconstructed CDR chain from a verified pre-dividend raw/HFQ parity base. "
        "Other securities retain the Sina scale. Conflicting BaoStock observations remain quarantined.",
        "availability": "Retrospective source snapshots. Announcements apply only from their ex-date.",
    }
    write_json(target, result)
    return result
