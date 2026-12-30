"""Build and activate an isolated history for the pre-cutover V3 gap. No account or model publication."""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import pandas as pd

from my_strategy.core.run_context import create_run_context, stable_hash

from . import v3_native as native
from . import v3_runtime as rt
from .runner import write_json

HOME = rt.ARTIFACT_ROOT / "v3_history"
TASK = "v3-history"
INDEX = HOME / "current.json"
SOURCE = "historical_backfill"
MARKET = ("market", "benchmark", "status", "coverage", "ledger", "unresolved")
OUTPUTS = ("scores", "states")
FLAGS = {"on_time": False, "research_only": True, "publication_allowed": False, "origin": SOURCE}


def _json(path):
    return json.loads(path.read_text(encoding="utf8"))


def _inputs(folder):
    return {
        k: folder / ("signals" if k in OUTPUTS else "data_snapshots") / (k + ".parquet")
        for k in MARKET + OUTPUTS
    }


def _folder(run):
    if not isinstance(run, str) or not re.fullmatch(r"[0-9-]+-v3-history-[a-z0-9]{7,16}", run):
        raise ValueError("无效的历史运行号。")
    return rt.folder(run)


def _source():
    return {
        k: stable_hash(Path(__file__).with_name("v3_history" + k + ".py").read_text(encoding="utf8"))
        for k in ("", "_data", "_scores", "_feedback", "_preclose")
    }


def _evidence(stage):
    receipts = [
        "quotes/manifest.json",
        "prices/receipt.json",
        "nontrading/receipt.json",
        "supplemental/receipt.json",
    ]
    return {name: rt.checksum(stage / name) for name in receipts if (stage / name).is_file()}


def build(stage: Path, anchor: str, *, resume=None, progress=print, enrichment=None, phase="C"):
    """Consume a sealed capture and independent feed, then verify the held-out original close."""
    from . import v3_history_data as inputs
    from . import v3_history_feedback as feedback
    from . import v3_history_scores as scores

    n, paths = native._verify(anchor)
    if n["as_of"] != native.data.LIVE_START or n["coverage"]["prior"] != 0:
        raise ValueError("必须使用交接日的原始模型。")
    capture = stage / "capture"
    quotes = stage / "quotes"
    config = {
        "native_run": anchor,
        "policy": n["policy"],
        "model": n["model_id"],
        "stage": stage.name,
        "code": _source(),
        "capture": rt.checksum(capture / "capture.json"),
        "receipts": _evidence(stage),
        **FLAGS,
    }
    if enrichment:
        from . import v3_evidence_data as evidence

        config["extension"] = evidence.identity(enrichment, phase)
    if resume:
        directory = _folder(resume)
        meta = _json(directory / "metadata.json")
        if meta["config"] != config or meta["task"] != TASK or meta["run_id"] != resume:
            raise ValueError("续算与原版代码或数据不符。")
        if (directory / "reports/history.json").exists():
            raise ValueError("已封存版本不可重写。")
        run = resume
    else:
        ctx = create_run_context(
            task=TASK, as_of_date=n["as_of"], config=config, seed=n["seed"], data_version=stable_hash(config)
        )
        directory = ctx.run_dir()
        run = ctx.run_id
    progress("独立历史运行 " + run)
    daily = directory / "data_snapshots"
    if (daily / "market.json").exists():
        summary = _json(daily / "market.json")
    elif enrichment:
        summary = evidence.assemble(config["extension"], daily)
    else:
        summary = inputs.assemble(capture, quotes, daily)
    if (
        summary["capture"]["identity"]["native"] != anchor
        or summary["capture"]["identity"]["files"] != n["market"]["files"]
        or any(rt.checksum(daily / k) != v for k, v in summary["files"].items())
    ):
        raise ValueError("复算前历史行情摘要不符。")
    progress("行情核验 " + str(summary["after_validation"]))
    parity = scores.compare(n, paths, progress)
    files = _inputs(directory)
    derived = {**paths, **{k: files[k] for k in ("market", "benchmark", "status")}}
    original = directory / "signals" / "frozen"
    original.mkdir(exist_ok=True)
    result = scores.build(n, derived, original, progress=progress)
    progress("按次日开盘和成熟截止日隔离释放历史反馈")
    result = feedback.simulate(n, derived, original, directory / "signals", result)
    calendar = scores._clock(n, result["start"], result["end"])[native.data.WARM - 1 :]
    sample = pd.read_parquet(
        files["scores"], columns=["date", "stock", "V3-14", "train_end", "rag_latest_label_end"]
    )
    if (
        sample.duplicated(["stock", "date"]).any()
        or not pd.DatetimeIndex(sample.date.unique()).equals(calendar)
        or not sample["V3-14"].between(0, 1).all()
        or sample.train_end.isna().any()
        or any(
            (pd.to_datetime(sample[k]) >= sample.date).any() for k in ("train_end", "rag_latest_label_end")
        )
    ):
        raise ValueError("个股评分不唯一、标签越界或缺少有效策略评分。")
    if enrichment and evidence.identity(enrichment, phase) != config["extension"]:
        raise ValueError("补充证据发生变化。")
    if _source() != config["code"] or _evidence(stage) != config["receipts"]:
        raise ValueError("构建期间复算程序或采集回执已变化。")
    snapshot = {k: rt.checksum(file) for k, file in files.items()}
    if any(snapshot[k] != result["files"][k] for k in OUTPUTS) or any(
        snapshot[k] != summary["files"][k + ".parquet"] for k in MARKET
    ):
        raise ValueError("计算期间历史数据发生变化。")
    report = {
        **config,
        "run_id": run,
        "calendar": n["market"]["files"]["calendar"],
        "roster": n["market"]["files"]["roster"],
        "status": "completed",
        "as_of": n["as_of"],
        "calculated_at": datetime.now(timezone.utc).isoformat(),
        "data": summary,
        "scoring": result,
        "parity": parity,
        "files": snapshot,
    }
    path = directory / "reports/history.json"
    write_json(path, report)
    return {"run_id": run, "sha256": rt.checksum(path)}


@lru_cache(maxsize=96)
def _verified(path, digest, mtime, size, ino):
    if rt.checksum(path) != digest:
        raise ValueError("历史文件摘要不符 " + path.name)


def load(pointer):
    root = _folder(pointer["run_id"])
    path = root / "reports/history.json"
    if rt.checksum(path) != pointer["sha256"]:
        raise ValueError("历史版本摘要不一致。")
    doc = _json(path)
    scores = doc["scoring"]
    if (
        doc["run_id"] != pointer["run_id"]
        or doc["status"] != "completed"
        or any(doc.get(k) != v for k, v in FLAGS.items())
        or not doc["parity"]["verified"]
        or doc["parity"]["rank_mismatches"]
        or doc["as_of"] != native.data.LIVE_START
        or not native.data.DEV_END < scores["start"] <= scores["end"] < doc["as_of"]
        or scores["prior"] != 0
        or scores.get("simulated") is not True
        or scores["simulated_releases"] <= 0
        or scores["policy"] != doc["policy"]
    ):
        raise ValueError("历史版本缺少隔离或对照证据。")
    paths = _inputs(root)
    proofs = [(file, doc["files"][key]) for key, file in paths.items()]
    if "extension" in doc:
        proofs.extend(
            (root / "data_snapshots" / name, digest) for name, digest in doc["data"]["files"].items()
        )
    proofs.extend(
        (root / "signals" / "frozen" / (k + ".parquet"), scores["frozen_files"][k]) for k in OUTPUTS
    )
    proofs.extend(
        (root / "data_snapshots" / k, doc["data"]["files"][k])
        for k in ("acquisition.json", "supplemental.json")
    )
    for file, digest in proofs:
        if not file.resolve().is_relative_to(root.resolve()):
            raise ValueError("历史文件越界。")
        st = file.stat()
        _verified(file, digest, st.st_mtime_ns, st.st_size, st.st_ino)
    return doc, paths


def active(native_report):
    if not INDEX.is_file():
        return None
    pointer = _json(INDEX)
    doc, files = load(pointer)
    doc = {**doc, "replay_run": pointer.get("replay_run"), "evidence_sha256": pointer.get("evidence_sha256")}
    if (
        native_report["as_of"] < doc["as_of"]
        or native_report["policy"] != doc["policy"]
        or native_report["model_id"] != doc["model"]
        or any(native_report["market"]["files"][k] != doc[k] for k in ("roster", "calendar"))
    ):
        return None
    return doc, files


def activate(pointer):
    """Switch only the retrospective read index. Retain every previous index for rollback."""
    doc, _ = load(pointer)
    digest = pointer.get("evidence_sha256")
    pointer = {"run_id": doc["run_id"], "sha256": pointer["sha256"], "replay_run": pointer.get("replay_run")}
    if doc.get("extension"):
        from . import v3_evidence_view

        if not digest or doc["extension"]["phase"] != "C":
            raise ValueError("仅允许展示有完整回放证据的行业补齐版。")
        pointer["evidence_sha256"] = digest
        v3_evidence_view.load({**doc, **pointer})
    if pointer["replay_run"]:
        from . import v3_history_replay

        v3_history_replay.summary(pointer["replay_run"], doc["run_id"])
    HOME.mkdir(exist_ok=True, parents=True)
    with rt._lock(HOME / "publish.lock"):
        if INDEX.exists():
            old = _json(INDEX)
            if pointer == old:
                return
            _folder(old["run_id"])
            write_json(HOME / "versions" / (old["run_id"] + ".json"), old)
        write_json(HOME / "versions" / (doc["run_id"] + ".json"), pointer)
        write_json(INDEX, pointer)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="mode", required=True)
    command = sub.add_parser("build")
    command.add_argument("--stage", required=True)
    command.add_argument("--anchor", required=True)
    command.add_argument("--resume")
    command.add_argument("--enrichment")
    command.add_argument("--phase", choices=["B", "C"], default="C")
    capture = sub.add_parser("capture")
    capture.add_argument("--stage", required=True)
    capture.add_argument("--anchor", required=True)
    capture.add_argument("--db", required=True, type=Path)
    for name in ("activate", "check", "replay"):
        cmd = sub.add_parser(name)
        cmd.add_argument("run")
        cmd.add_argument("hash")
        if name == "activate":
            cmd.add_argument("--replay-run")
            cmd.add_argument("--evidence-sha256")
        elif name == "replay":
            cmd.add_argument("--resume")
    args = cli.parse_args()
    if args.mode in ("capture", "build"):
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,110}", args.stage):
            raise ValueError("非法暂存目录。")
        stage = HOME / "staging" / args.stage
        if args.mode == "capture":
            from . import v3_history_data

            n, _ = native._verify(args.anchor)
            if n["as_of"] != native.data.LIVE_START:
                raise ValueError("只允许交接日行情。")
            print(json.dumps(v3_history_data.capture(n, args.db, stage / "capture")))
            return
        print(
            json.dumps(
                build(stage, args.anchor, resume=args.resume, enrichment=args.enrichment, phase=args.phase)
            )
        )
    else:
        pointer = {"run_id": args.run, "sha256": args.hash}
        doc, files = load(pointer)
        if args.mode == "replay":
            from . import v3_history_replay

            files["roster"] = native.load(doc["native_run"])["roster"]
            replay = v3_history_replay.build(doc["run_id"], files, resume=args.resume)
            print(replay["run_id"])
            return
        if args.mode == "activate":
            pointer["replay_run"] = args.replay_run
            pointer["evidence_sha256"] = args.evidence_sha256
            activate(pointer)
        print(doc["run_id"], doc["parity"], doc["scoring"]["sessions"])


if __name__ == "__main__":
    main()
