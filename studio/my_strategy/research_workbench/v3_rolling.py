"""Prospective V3 reselection. Only verified live closes, never a reconstruction from labels or feedback."""

from __future__ import annotations

from dataclasses import asdict
from datetime import date, datetime
from itertools import pairwise

import pandas as pd

from my_strategy.core.run_context import create_run_context, stable_hash

from . import latent_api
from . import v3_engine as engine
from . import v3_native as native
from . import v3_runtime as rt
from .runner import _write_table, write_json

DEV_SIZE = 149
VALID_SIZE = 148
TABLES = ("scores", "market", "benchmark", "status")
ACTIVE = {"development", "validation", "await_release"}


def _now():
    return datetime.now(rt.CLOCK)


def _require(ok, reason):
    if not ok:
        raise ValueError("V3 滚动复验：" + reason)


def _empty(stage="idle", **extra):
    return dict(stage=stage, sessions=0, required=DEV_SIZE + VALID_SIZE, engine_run=None, **extra)


def status() -> dict:
    """Inspect the last checkpoint without creating directories or resuming research."""
    path = rt.HOME / "rolling.json"
    if not path.exists():
        return _empty()
    row = latent_api._read(path)
    _require(
        row.get("required") == DEV_SIZE + VALID_SIZE
        and row.get("stage") in ACTIVE | {"completed", "idle", "paused", "gap"}
        and type(row.get("sessions")) is int
        and 0 <= row["sessions"] <= row["required"],
        "进度记录损坏。",
    )
    return row


def _owner(report):
    account = report["production"]
    return {k: account[k] for k in ("package_id", "lifecycle_revision", "protected", "arm")}


def _eligible(report):
    owner = _owner(report)
    best = report["research_best"]
    if report.get("observation") is not None or not owner["package_id"]:
        return False
    if owner["protected"] is True:
        return owner["arm"] is None and best["protected"] is True and best["candidate"] is None
    vacant = best["protected"] is True and best["candidate"] is None
    same = (
        best["protected"] is False
        and owner["arm"] == best["candidate"]
        and owner["package_id"] == best["package_id"]
    )
    return (
        owner["protected"] is False
        and owner["arm"] in engine.ARMS
        and owner["arm"] != engine.CONTROL
        and (vacant or same)
    )


def _can_start(report):
    # A same-close handover clears observation from the new report. Check its predecessor too.
    run = report["previous_run"]
    rt.folder(run)
    receipt = latent_api._read(rt.HOME / "history" / (run + ".json"))
    previous = rt.read_report(receipt)
    _require(
        receipt["sha256"] == report["previous_sha256"]
        and previous["run_id"] == run
        and previous["next_day"] == report["date"],
        "首个样本与上次日结不连续。",
    )
    return (
        _owner(previous) == _owner(report)
        and previous.get("observation") is None
        and report["production"].get("execution_package_id") == report["production"]["package_id"]
    )


def _stamp(value):
    when = datetime.fromisoformat(value)
    _require(when.tzinfo is not None, "时间戳必须包含时区。")
    return when


def _validate(report, summary, stamp, policy):
    day, following = report["date"], report["next_day"]
    check = report.get("verification") or {}
    _require(
        _eligible(report)
        and day > report["start"]["date"]
        and check.get("verified") is True
        and check.get("date") == day
        and check.get("inputs")
        and check.get("job_id"),
        "交接日、未核验行情或独立观察不能参与选优。",
    )
    _require(
        summary["run_id"] == report["native_run"]
        and summary["as_of"] == day
        and summary["status"] == "completed"
        and summary["research_only"] is True
        and summary["policy"] == policy == report["native_policy"]
        and summary["on_time"] is True
        and pd.Timestamp(summary["gate_cutoff"]) < pd.Timestamp(day),
        "评分身份、日期或时效无效。",
    )
    captured = _stamp(summary["captured_at"])
    published = _stamp(report["created_at"])
    _require(
        all(rt.in_window(day, following, t) for t in (captured, published, stamp))
        and _stamp(check["checked_at"]) <= captured <= stamp
        and captured.replace(microsecond=0) <= published <= stamp,
        "收盘封存时间不合法。",
    )


def _snapshot(paths, day, index, dest):
    """Read one date from each original table. Only pre-sample prices may warm up covariance."""
    date = pd.Timestamp(day)
    filters = [("date", "==", date)]
    fold = engine.DEV if index <= DEV_SIZE else engine.VALID
    files = {}
    for key in TABLES:
        columns = engine.KEYS + ["state", "fold", *engine.ARMS] if key == "scores" else None
        frame = pd.read_parquet(paths[key], filters=filters, columns=columns)
        _require(frame.date.eq(date).all() and (not frame.empty or key == "status"), "收盘切片缺失。")
        if key == "benchmark":
            _require(len(frame) == 1 and frame.benchmark.notna().all(), "收盘基准缺失或重复。")
        else:
            _require(frame.stock.notna().all() and not frame.stock.duplicated().any(), "收盘证券缺失或重复。")
        if key in ("scores", "market"):
            _require(frame.fold.eq("live").all(), "仅接受本日原生 live 行。")
            frame["fold"] = fold
        if index == 1 and key == "market":
            warmup = pd.read_parquet(
                paths[key],
                filters=[("fold", "==", "warmup"), ("date", "<", date)],
                columns=engine.KEYS + ["close"],
            )
            warmup["fold"] = "warmup"
            frame = pd.concat([warmup, frame], ignore_index=True)
        path = dest / (key + ".parquet")
        _write_table(path, frame)
        files[key] = rt.checksum(path)
    return files


def _choose(rows):
    pool = [row for row in rows if row["valid"] and row["id"] != engine.CONTROL]
    return max(pool, key=lambda row: row["score"])["id"] if pool else None


def _paths(root):
    return {key: root / "data_snapshots" / (key + ".parquet") for key in (*TABLES, "roster")}


def _sample(root, index):
    return root / "samples" / f"{index:03d}"


def _seal(day):
    return rt.HOME / "rolling_seals" / (day + ".json")


def _calendar():
    days = rt.data_update.trading_sessions().strftime("%Y-%m-%d").tolist()
    return dict(pairwise(days))


def _proof(root, index, previous, record, calendar):
    """Check a persisted capture against both the account history and native completion receipt."""
    folder = _sample(root, index)
    path = folder / "proof.json"
    proof = latent_api._read(path)
    account, run = proof["account"], proof["native_run"]
    rt.folder(account)
    receipt = latent_api._read(rt.HOME / "history" / (account + ".json"))
    report = rt.read_report(receipt)
    src = rt.folder(run)
    ready = latent_api._read(src / "status.json")
    summary_path = src / native.FILES["summary"]
    summary = latent_api._read(summary_path)
    day = report["date"]
    _require(
        ready["run_id"] == run == report["native_run"]
        and ready["status"] == "completed"
        and ready["policy"] == proof["policy"]
        and ready["files"]["summary"] == rt.checksum(summary_path)
        and ready["files"]["roster"] == record["roster"]
        and rt.checksum(src / "status.json") == proof["receipt"]
        and proof["account_sha"] == receipt["sha256"]
        and receipt["run_id"] == account,
        "日结或原生回执发生变化。",
    )
    _validate(report, summary, _stamp(proof["at"]), record["policy"])
    _require(
        proof["date"] == day
        and proof["next_day"] == calendar[day] == report["next_day"]
        and proof["chain_run"] == root.name
        and proof["index"] == index
        and proof["owner"] == record["owner"] == _owner(report)
        and proof["strategy_id"] == record["strategy_id"]
        and proof["lock"] == (record["lock"] if index > DEV_SIZE else None)
        and proof["previous"] == (previous["head"] if previous else None),
        "封存链断裂或折身份不符。",
    )
    if previous:
        _require(
            previous["next_day"] == day
            and report["previous_run"] == previous["account"]
            and report["previous_sha256"] == previous["account_sha"]
            and summary["previous_run"] == previous["native_run"],
            "日结或收盘评分不连续。",
        )
    else:
        _require(_can_start(report), "禁止将接管日或观察收益用于选优。")
    required = set(TABLES) if index <= DEV_SIZE + VALID_SIZE else set()
    _require(
        set(proof["files"]) == required
        and all(rt.checksum(folder / (key + ".parquet")) == proof["files"][key] for key in required),
        "逐日收盘切片发生变化。",
    )
    head = rt.checksum(path)
    if index < record["index"] or record.get("sealed"):
        anchor = latent_api._read(_seal(day))
        _require(
            anchor.get("head") == head
            and anchor.get("chain_run") == root.name
            and anchor.get("lock") == (record["lock"] if index >= DEV_SIZE else None),
            "日封存锚点不符。",
        )
    return proof | {"head": head}


def _chain(record):
    root = rt.folder(record["chain_run"])
    previous, days, calendar = None, [], _calendar()
    for index in range(1, record["index"] + 1):
        previous = _proof(root, index, previous, record, calendar)
        days.append(previous["date"])
        if index == DEV_SIZE and record.get("lock"):
            lock = root / "reports" / "lock.json"
            value = latent_api._read(lock)
            at = _stamp(value["at"])
            _require(
                rt.checksum(lock) == record["lock"]
                and value["head"] == previous["head"]
                and value["selected"] == _choose(value["development"])
                and value["strategy_id"] == record["strategy_id"]
                and value["policy"] == record["policy"]
                and value["owner"] == record["owner"]
                and value["evidence"] == engine.ex.execution_evidence_identity()
                and value["source"] == engine._manifest(_paths(rt.folder(value["run_id"])))
                and _stamp(previous["at"]) <= at
                and rt.in_window(days[-1], previous["next_day"], at),
                "开发选择未在验证折前锁定，或开发证据发生变化。",
            )
    _require(
        previous["head"] == record["head"]
        and previous["account"] == record["account"]
        and previous["native_run"] == record["native_run"]
        and days[-1] == record["date"],
        "链尾与结果不匹配。",
    )
    return days


def _context(task, report, config, seed):
    config = dict(research_only=True, native_run=report["native_run"], **config)
    return create_run_context(
        task=task, as_of_date=report["date"], seed=seed, config=config, data_version=stable_hash(config)
    )


def _copy_roster(source, target):
    tmp = target.with_suffix(".tmp")
    tmp.write_bytes(source.read_bytes())
    tmp.replace(target)


def _same_execution(old, new):
    """Only sub-picoweight floating-point noise is permitted. All fills and cash must match exactly."""
    if not old.columns.equals(new.columns) or old.shape != new.shape:
        return False
    ignore = ["run_id", "target_weight"]
    if not old.drop(columns=ignore).equals(new.drop(columns=ignore)):
        return False
    l, r = old["target_weight"], new["target_weight"]
    return l.isna().equals(r.isna()) and (l - r).abs().dropna().le(1e-12).all()


def _confirm_development(expected, rows, folder):
    """Reconcile only the minimum-variance solver's last-bit differences between processes."""
    _require(len(rows) == len(expected["development"]), "开发候选数量变化。")
    for frozen, current in zip(expected["development"], rows, strict=True):
        if current == frozen:
            continue
        _require(
            current["id"] == "V3-12" and {**current, "signature": frozen["signature"]} == frozen,
            "开发复现与事前锁定不一致。",
        )
        previous = rt.folder(expected["run_id"]) / engine.DIRECTORY
        prefix = engine._prefix(engine.DEV, current["id"], "double", 0)
        for table in ("orders", "trades"):
            name = f"{prefix}/{table}.parquet"
            _require(
                rt.checksum(previous / name) == expected["ledgers"][name]
                and _same_execution(pd.read_parquet(previous / name), pd.read_parquet(folder / name)),
                "最小方差复验的委托或成交与锁定账本不一致。",
            )


def _evaluate(ctx, samples, dates, expected=None, rolling=None, **lock):
    """Replay the original grid. Validation is inaccessible until the first-fold result reproduces."""
    paths = _paths(ctx.run_dir())
    for key in TABLES:
        parts = [pd.read_parquet(_sample(samples, i) / (key + ".parquet")) for i in range(1, len(dates) + 1)]
        _write_table(paths[key], pd.concat(parts, ignore_index=True))
        del parts
    # The immutable day-one roster is common to every sample and never taken from the release day.
    roster = samples / "roster.parquet"
    _require(rt.checksum(roster) == lock.pop("roster"), "股票生命周期名册变化。")
    _copy_roster(roster, paths["roster"])
    lock.update(source=engine._manifest(paths), evidence=engine.ex.execution_evidence_identity())
    folder = ctx.run_dir() / engine.DIRECTORY
    folder.mkdir(exist_ok=False)
    dev, valid = pd.DatetimeIndex(dates[:DEV_SIZE]), pd.DatetimeIndex(dates[DEV_SIZE:])
    rows, files = engine._evaluate(ctx, paths, native.LABELS, dev, engine.DEV, folder, rt.LOG.info, 4)
    lock.update(selected=_choose(rows), development=rows)
    if expected is None:
        _require(not len(valid) and len(dev) == DEV_SIZE, "开发窗口不符。")
        ledgers = {k: v for k, v in files.items() if k.endswith(("/orders.parquet", "/trades.parquet"))}
        write_json(
            samples / "reports" / "lock.json",
            dict(run_id=ctx.run_id, at=_now().isoformat(), ledgers=ledgers, **lock),
        )
        return
    _require(
        len(valid) == VALID_SIZE and all(expected[k] == lock[k] for k in ("strategy_id", "evidence", "selected")),
        "开发复现与事前锁定不一致。",
    )
    _confirm_development(expected, rows, folder)
    lock.update(rolling=rolling, run_id=ctx.run_id, control=engine.CONTROL)
    write_json(folder / "selection.json", lock)
    files["selection.json"] = rt.checksum(folder / "selection.json")
    profiles, validation = engine._evaluate(ctx, paths, native.LABELS, valid, engine.VALID, folder, rt.LOG.info, 4)
    files.update(validation)
    winner = None
    for item in profiles:
        if item["id"] != lock["selected"]:
            item["reasons"].append("未在开发折预先选中")
            item["passed"] = False
        if item["passed"]:
            winner = item["id"]
    _require(
        engine._manifest(paths) == lock["source"]
        and engine.ex.execution_evidence_identity() == lock["evidence"]
        and engine.strategy_id() == lock["strategy_id"],
        "回放期间输入或执行规则改变。",
    )
    windows = _windows(dates)
    result = dict(
        **lock,
        run=ctx.to_dict(),
        profiles=profiles,
        winning_candidate=winner,
        windows=windows,
        **windows[engine.VALID],
        period=engine.PERIOD,
        initial_cash=engine.CASH,
        portfolio=asdict(engine.STRATEGY),
        costs=engine.COSTS,
        files=files,
        research_only=True,
        publication_allowed=False,
        scenarios=len(engine.ARMS) * len(engine.GRID) * 2,
    )
    write_json(folder / "summary.json", result)
    write_json(
        folder / "receipt.json",
        {
            "run_id": ctx.run_id,
            "native_run": lock["native_run"],
            "status": "completed",
            "summary_sha256": rt.checksum(folder / "summary.json"),
        },
    )
    return engine.load(ctx.run_dir())


def _windows(dates):
    return {
        fold: {"start": days[0], "end": days[-1], "sessions": len(days)}
        for fold, days in ((engine.DEV, dates[:DEV_SIZE]), (engine.VALID, dates[DEV_SIZE:]))
    }


def verify(data: dict) -> None:
    """After engine.load, require independent daily seals, first-fold lock and the full release receipt."""
    link = data["rolling"]
    _require(
        isinstance(link, dict)
        and set(link) == {"version", "chain_run", "head", "lock", "release_run", "release_date"}
        and link["version"] == 1
        and link["head"]
        and link["lock"],
        "封存字段不全。",
    )
    release = date.fromisoformat(link["release_date"]).isoformat()
    record = latent_api._read(_seal(release))
    root = rt.folder(data["run_id"])
    _require(
        record.get("stage") == "completed"
        and record.get("date") == release
        and record["account"] == link["release_run"]
        and record["engine_run"] == data["run_id"]
        and record["native_run"] == data["native_run"]
        and record["index"] == DEV_SIZE + VALID_SIZE + 1
        and record["sessions"] == record["required"] == DEV_SIZE + VALID_SIZE
        and record["strategy_id"] == data["strategy_id"] == engine.strategy_id()
        and all(record[k] == link[k] for k in ("chain_run", "head", "lock"))
        and rt.checksum(root / engine.DIRECTORY / "summary.json") == record["result_sha"]
        and data == latent_api._read(root / engine.DIRECTORY / "summary.json")
        and engine._manifest(_paths(root)) == data["source"],
        "发布证据与研究来源不一致。",
    )
    days = _chain(record | {"sealed": True})
    lock = latent_api._read(rt.folder(record["chain_run"]) / "reports" / "lock.json")
    windows = _windows(days[:-1])
    _confirm_development(lock, data["development"], root / engine.DIRECTORY)
    _require(
        data["windows"] == windows
        and all(data[k] == v for k, v in windows[engine.VALID].items())
        and all(lock[k] == data[k] for k in ("selected", "strategy_id", "evidence"))
        and data["run"]["as_of_date"] == release
        and release > data["end"]
        and rt.in_window(release, record["next_day"], _stamp(record["completed_at"])),
        "开发锁、验证区间或发布日期不符。",
    )


def _capture(report, summary, paths, prior, strategy):
    day = report["date"]
    if prior:
        chain = prior["chain_run"]
    else:
        ctx = _context(
            "v3-rolling",
            report,
            {
                "strategy_id": strategy,
                "policy": summary["policy"],
                "development": DEV_SIZE,
                "validation": VALID_SIZE,
            },
            summary["seed"],
        )
        chain = ctx.run_id
    root = rt.folder(chain)
    index = prior.get("index", 0) + 1
    count = DEV_SIZE + VALID_SIZE
    slot = _sample(root, index)
    slot.mkdir(parents=True, exist_ok=True)
    roster = rt.checksum(paths["roster"])
    if index == 1:
        _copy_roster(paths["roster"], root / "roster.parquet")
    _require(roster == prior.get("roster", roster), "名册版本发生变化。")
    receipt = latent_api._read(rt.HOME / "history" / (report["run_id"] + ".json"))
    _require(report == rt.read_report(receipt), "缺少已发布的日结历史。")
    files = _snapshot(paths, day, index, slot) if index <= count else {}
    now = _now()
    _validate(report, summary, now, summary["policy"])
    proof = {
        "chain_run": chain,
        "date": day,
        "next_day": report["next_day"],
        "at": now.isoformat(),
        "index": index,
        "account": report["run_id"],
        "account_sha": receipt["sha256"],
        "native_run": report["native_run"],
        "receipt": rt.checksum(rt.folder(report["native_run"]) / "status.json"),
        "policy": summary["policy"],
        "previous": prior.get("head"),
        "lock": prior.get("lock"),
        "strategy_id": strategy,
        "files": files,
        "owner": _owner(report),
    }
    write_json(slot / "proof.json", proof)
    stage = "development" if index < DEV_SIZE else ("validation" if index < count else "await_release")
    state = {
        **_empty(stage),
        **proof,
        "head": rt.checksum(slot / "proof.json"),
        "roster": roster,
        "sessions": min(index, count),
        "start": prior.get("start", day),
    }
    if index == DEV_SIZE:
        days = _chain(state)
        ctx = _context(
            "v3-rolling-lock", report, {"head": state["head"], "strategy_id": strategy}, summary["seed"]
        )
        _evaluate(
            ctx,
            root,
            days,
            head=state["head"],
            strategy_id=strategy,
            policy=state["policy"],
            owner=state["owner"],
            roster=roster,
        )
        state["lock"] = rt.checksum(root / "reports" / "lock.json")
    elif index > count:
        days = _chain(state)
        link = {
            "version": 1,
            "chain_run": chain,
            "head": state["head"],
            "lock": state["lock"],
            "release_run": report["run_id"],
            "release_date": day,
        }
        ctx = _context("v3-engine", report, {"rolling": link, "strategy_id": strategy}, summary["seed"])
        locked = latent_api._read(root / "reports" / "lock.json")
        result = _evaluate(
            ctx,
            root,
            days[:-1],
            expected=locked,
            rolling=link,
            native_run=report["native_run"],
            strategy_id=strategy,
            roster=roster,
        )
        state.update(
            stage="completed",
            engine_run=ctx.run_id,
            winning_candidate=result["winning_candidate"],
            result_sha=rt.checksum(ctx.run_dir() / engine.DIRECTORY / "summary.json"),
        )
    finished = _now()
    _require(
        rt.in_window(day, report["next_day"], finished) and rt.read_report() == report,
        "复验结束时已超过封存截止或已切换日结。",
    )
    return state | {"completed_at": finished.isoformat()}


def advance(report: dict) -> dict:
    """Accept the current published close once. A missed day invalidates the partial window."""
    with rt._lock(rt.HOME / "rolling.lock"):
        _require(report == rt.read_report(), "只接受当前已发布日结。")
        day = report["date"]
        prior = status()
        _require(prior.get("date", day) <= day and report["next_day"] == rt._next(day), "收盘日期逆序或日历不符。")
        marker = _seal(day)
        if marker.exists():
            state = latent_api._read(marker)
            _require(state.get("date") == day, "当日封存记录损坏。")
            if prior != state:
                write_json(rt.HOME / "rolling.json", state)
            return state
        if not _eligible(report):
            state = _empty("paused", date=day)
        elif day <= report["start"]["date"]:
            state = _empty("idle", date=day)
        elif not rt.in_window(day, report["next_day"], _now()):
            state = _empty("gap", date=day)
        else:
            summary, paths = native._verify(report["native_run"])
            identity = engine.strategy_id()
            _require(
                summary["policy"] == native._identity(summary["model_id"], summary["seed"]), "原生实现版本已改变。"
            )
            if not summary["on_time"]:
                state = _empty("gap", date=day)
            else:
                if prior["stage"] in ACTIVE:
                    _require(prior == latent_api._read(_seal(prior["date"])), "进度与逐日封存记录不一致。")
                    if (
                        prior["next_day"] != day
                        or prior["account"] != report["previous_run"]
                        or prior["account_sha"] != report["previous_sha256"]
                        or prior["native_run"] != summary["previous_run"]
                        or identity != prior["strategy_id"]
                        or prior["policy"] != summary["policy"]
                    ):
                        prior = {}
                else:
                    prior = {}
                if prior and prior["owner"] != _owner(report):
                    prior = {}
                if not prior and not _can_start(report):
                    state = _empty("paused", date=day)
                else:
                    state = _capture(report, summary, paths, prior, identity)
        write_json(marker, state)
        write_json(rt.HOME / "rolling.json", state)
        return state
