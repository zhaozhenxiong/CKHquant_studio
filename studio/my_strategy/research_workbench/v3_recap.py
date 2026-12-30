"""Sealed current-model research. Only the independent recap index can be published."""

from __future__ import annotations

import argparse
import logging
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread

from . import v3_engine as engine
from . import v3_history as history
from . import v3_recap_data as data
from . import v3_recap_replay as replay
from . import v3_runtime as rt
from .runner import write_json

INDEX = data.INDEX
STATUS = data.HOME / "progress.json"
LOG = logging.getLogger(__name__)


def _reports(pointer):
    root = rt.folder(pointer["run_id"])
    for key in ("input", "outcomes", "replays"):
        data._verify(root / "reports" / (key + ".json"), pointer[key + "_sha256"])
    info, files = data.load(pointer["run_id"])
    result = history._json(root / "reports/outcomes.json")
    scenarios = history._json(root / "reports/replays.json")
    if (
        info["account"] != pointer["account"]
        or result.get("run_id") != pointer["run_id"]
        or result.get("input_sha256") != pointer["input_sha256"]
        or scenarios["identity"] != data.stable_hash({"input": info, "code": scenarios["code"]})
        or any(scenarios.get(k) is not v for k, v in data.FLAGS.items())
        or scenarios["run_id"] != pointer["run_id"]
        or info["sessions"] != result["sessions"]
        or info["as_of"] != result["through"]
        or result["research_only"] is not True
        or result["publication_allowed"] is not False
        or set(result["files"]) != {"groups.parquet", "experts.parquet", "realized.parquet"}
        or set(scenarios["receipts"]) != {cost + "/" + arm for cost in engine.COSTS for arm in engine.ARMS}
    ):
        raise ValueError("选股验证或回放版本不完整。")
    for name, digest in result["files"].items():
        data._verify(root / "outcomes" / name, digest)
    return root, info, files, scenarios


def scenario(root, scenarios, arm, cost):
    if arm not in engine.ARMS or cost not in engine.COSTS:
        raise ValueError("不支持的复盘策略或成本。")
    folder = root / "backtests" / cost / arm
    data._verify(folder / "receipt.json", scenarios["receipts"][cost + "/" + arm])
    receipt = replay.checkpoint(root, arm, cost, scenarios["identity"])
    return folder, receipt["metrics"]


def check(pointer, report, *, complete=False):
    root, info, files, all_paths = _reports(pointer)
    if not data.linked(report, info):
        raise ValueError("日结或评分证据已更新，正在等待新版复盘。")
    if complete:
        for cost in engine.COSTS:
            for arm in engine.ARMS:
                _, metrics = scenario(root, all_paths, arm, cost)
                if (
                    metrics["days"] != info["sessions"]
                    or metrics["id"] != arm
                    or metrics["cost"] != cost
                    or not all(
                        metrics["checks"].get(k)
                        for k in ("cash_verified", "equity_verified", "next_session_verified")
                    )
                ):
                    raise ValueError("账本与交易日校验未通过。")
    return root, info, files, all_paths


def pin(run, report):
    root = rt.folder(run)
    pointer = {
        "run_id": run,
        "account": report["run_id"],
        **{
            key + "_sha256": rt.checksum(root / "reports" / (key + ".json"))
            for key in ("input", "outcomes", "replays")
        },
    }
    check(pointer, report, complete=True)
    return pointer


def activate(pointer):
    """Atomic research-only publication with retained version receipts."""
    data.HOME.mkdir(parents=True, exist_ok=True)
    with rt._lock(data.HOME / "publish.lock"):
        check(pointer, rt.read_report(), complete=True)
        if INDEX.exists():
            old = history._json(INDEX)
            if old == pointer:
                return
            rt.folder(old["run_id"])
            write_json(data.HOME / "versions" / (old["run_id"] + ".json"), old)
        if rt.read_report()["run_id"] != pointer["account"]:
            raise ValueError("切换期间发生新日结。")
        write_json(data.HOME / "versions" / (pointer["run_id"] + ".json"), pointer)
        write_json(INDEX, pointer)


def current(report):
    if INDEX.is_file():
        pointer = history._json(INDEX)
        if pointer["account"] == report["run_id"]:
            root = rt.folder(pointer["run_id"])
            data._verify(root / "reports/input.json", pointer["input_sha256"])
            if data.linked(report, history._json(root / "reports/input.json")):
                return pointer
    return None


def progress(report):
    if STATUS.is_file():
        info = history._json(STATUS)
        if info.get("account") == report["run_id"] and info.get("status") in ("running", "failed"):
            return {"status": info["status"], "message": info["message"]}
    return {"status": "pending", "message": "当前日结的独立复盘尚未完成，暂不显示历史权益。"}


def build_outcomes(root, run):
    """Publish the three outcome files as one immutable directory, restartable after interruption."""
    from . import v3_recap_outcomes as outcomes

    _, files = data.load(run)
    dest = root / "outcomes"
    if not dest.exists():
        with TemporaryDirectory(dir=root) as scratch:
            stage = Path(scratch)
            result = outcomes.build(files, stage)
            result.update(run_id=run, input_sha256=rt.checksum(root / "reports/input.json"))
            write_json(stage / "receipt.json", result)
            stage.rename(dest)
    result = history._json(dest / "receipt.json")
    write_json(root / "reports/outcomes.json", result)


def update(report):
    """Append the sealed close, replay from the original cash and publish after complete verification."""
    data.HOME.mkdir(parents=True, exist_ok=True)
    with rt._lock(data.HOME / "build.lock"):
        if current(report):
            return
        task = {
            "account": report["run_id"],
            "history": rt.checksum(history.INDEX),
            "implementation": data.implementation(),
        }

        def record(message, status="running"):
            write_json(
                STATUS,
                {
                    **task,
                    "status": status,
                    "message": message,
                    "checked_at": datetime.now(timezone.utc).isoformat(),
                },
            )

        try:
            if STATUS.exists():
                old = history._json(STATUS)
                if all(old.get(k) == v for k, v in task.items()) and old.get("run_id"):
                    frozen, _ = data.load(old["run_id"])
                    if data.linked(report, frozen):
                        task["run_id"] = old["run_id"]
            record("核对交易日与历史模型")
            if "run_id" not in task:
                task["run_id"] = data.prepare(report, record)["run_id"]
            root = rt.folder(task["run_id"])
            record("核对独立回放账本")
            if not (root / "reports/replays.json").exists():
                replay.build(task["run_id"], record)
            record("核对已成熟的推荐结果")
            if not (root / "reports/outcomes.json").exists():
                build_outcomes(root, task["run_id"])
            activate(pin(task["run_id"], report))
            record("连续复盘与每日选股已更新", "completed")
        except Exception as exc:
            record("连续复盘未完成，请检查独立复盘日志。" + type(exc).__name__, "failed")
            raise


@contextmanager
def scheduler(status):
    """Follow completed daily settlements only. No writes to account, strategy registry or forward state."""
    stop = Event()

    def loop():
        while not stop.is_set():
            try:
                report = rt.read_report()
                pointer = current(report)
                if pointer:
                    status.update(status="verified", as_of=report["date"], run_id=pointer["run_id"])
                elif not rt.settings()["research"]:
                    status.update(status="disabled")
                elif history.INDEX.is_file() and rt.queue_status()["state"] not in rt.BUSY:
                    status.update(status="running", as_of=report["date"])
                    update(report)
                    status.update(status="verified", run_id=history._json(INDEX)["run_id"])
            except Exception:
                LOG.exception("Independent V3 recap unavailable")
                status.update(status="failed")
            stop.wait(300 if status.get("status") == "failed" else 60)

    thread = Thread(target=loop, name="v3-recap", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "seal", "check", "activate"))
    parser.add_argument("--run")
    parser.add_argument("--sha256")
    args = parser.parse_args()
    report = rt.read_report()
    if args.action == "build":
        update(report)
    elif args.action == "check":
        _, info, _, _ = check(history._json(INDEX), report, complete=True)
        print(info["run_id"], info["sessions"])
    else:
        if not args.run:
            parser.error("需要复盘编号")
        path = rt.folder(args.run) / "reports/recap.json"
        if args.action == "seal":
            point = pin(args.run, report)
            if path.exists() and history._json(path) != point:
                raise ValueError("不能覆盖已封存报告。")
            write_json(path, point)
        else:
            if not args.sha256 or rt.checksum(path) != args.sha256:
                raise ValueError("复盘报告摘要不符。")
            point = history._json(path)
            if point["run_id"] != args.run:
                raise ValueError("复盘编号错误。")
            activate(point)
        print(args.run, rt.checksum(path))


if __name__ == "__main__":
    main()
