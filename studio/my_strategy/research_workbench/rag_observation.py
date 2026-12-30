"""Resume interrupted research in a new journal, without changing the registered release."""
from __future__ import annotations

from pathlib import Path

from . import rag_expert_fusion_live as live, rag_expert_fusion_study as study
from . import rag_shadow as shadow, rag_shadow_jobs as jobs
from .evidence_build import _lock
from .runner import write_json

SCHEMA = "khquant_rag_observation_v1"


def _pointer() -> Path:
    return live.root_path() / "research-observation.json"


def _roots(record: dict) -> tuple[Path, Path]:
    folder = study.study_folder(record["run_id"]) / "observation"
    return folder / "shadow", folder / "fusion"


def _current() -> dict | None:
    if not _pointer().is_file():
        return None
    record = live._checked(_pointer(), SCHEMA)
    original = live._checked(live.root_path() / "forward-lock.json", live.LOCK_SCHEMA)
    if original["sha256"] != record["original_lock_sha256"]:
        # A separately approved change to the official lock takes priority.
        return None
    left, right = _roots(record)
    candidate = shadow._active(left)
    lock = live._lock_record(right)
    if (not candidate or candidate["manifest_sha256"] != record["candidate_sha256"]
            or lock["sha256"] != record["lock_sha256"] or lock["development_run_id"] != record["run_id"]
            or lock["rag_candidate_id"] != candidate["candidate_id"] or lock["first_session"] != record["first_session"]):
        raise ValueError("独立观察的候选、首日或开发版本与冻结记录不符。")
    return record


def prepare(run_id: str) -> dict:
    """Opt in once to a verified development winner. Original pointers and the holdout stay sealed."""
    from my_strategy.model_registry.registry import default_registry

    _pointer().parent.mkdir(parents=True, exist_ok=True)
    with _lock(_pointer().with_suffix(".lock")):
        if current := _current():
            if current["run_id"] != run_id:
                raise ValueError("已绑定另一独立观察版本，不能覆盖。")
            return current
        if _pointer().exists():
            raise ValueError("原前瞻锁已变更，先归档旧观察绑定。")
        original = live._checked(live.root_path() / "forward-lock.json", live.LOCK_SCHEMA)
        if live.status()["status"] not in {"blocked", "missing_session"}:
            raise ValueError("仅允许在原前瞻观察已中断时重开研究。")
        report = study.load_development_report(run_id)
        if not report["capture_gate_eligible"] or report["prior_holdout_opened"] is not False:
            raise ValueError("独立观察要求通过开发期门槛且原持出区间保持封存。")
        candidate = shadow._active(shadow.root_path())
        if not candidate or candidate["candidate_id"] != report["rag_candidate_id"]:
            raise ValueError("原登记候选与开发版本不一致。")
        cid = candidate["candidate_id"]
        entry = default_registry().find_by_name(shadow.KIND, f"rag-shadow:{cid}", stage="candidate")
        if not entry or entry.model_id != candidate["registry_model_id"]:
            raise ValueError("无法核对原影子候选的注册记录。")
        jobs._scorer(candidate)
        left, right = _roots({"run_id": run_id})
        locked = live.lock(study.study_folder(run_id) / "reports" / study.REPORT, root=right)
        if locked["winner"] != report["decision"]["winner"] or locked["first_session"] <= live._now().date().isoformat():
            raise ValueError("胜出方案不一致或独立观察首日已到达。")
        path = shadow._path(left, cid)
        if not path.exists():
            write_json(path, candidate)
        if shadow._record(left, cid) != candidate:
            raise ValueError("独立观察目录的候选记录不一致。")
        shadow.activate(cid, root=left)
        provenance = report["input_evidence"]
        sources = {"feature_panel": provenance["market_source"]["sha256"]["panel.parquet"],
                   "retrieval": provenance["rag_feature_panel_sha256"]}
        record = live._with_hash(dict(schema=SCHEMA, run_id=run_id, first_session=locked["first_session"],
                                      original_lock_sha256=original["sha256"], frozen_sources=sources,
                                      candidate_sha256=candidate["manifest_sha256"], lock_sha256=locked["sha256"]))
        write_json(_pointer(), record)
        return record


def retire(run_id: str) -> dict:
    """Stop only the named research journal, leaving its original records in place."""
    with _lock(_pointer().with_suffix(".lock")):
        record = live._checked(_pointer(), SCHEMA)
        if record["run_id"] != run_id:
            raise ValueError("独立观察版本不匹配。")
        archived = _pointer().with_name(f"retired-{record['sha256']}.json")
        if archived.exists():
            raise ValueError("同一独立观察绑定已归档。")
        _pointer().rename(archived)
        return {"status": "retired", "run_id": run_id}


def status() -> dict | None:
    """Expose the isolated observation independently of release eligibility."""
    try:
        record = _current()
        if not record:
            return None
        left, right = _roots(record)
        progress = live.status(root=right)
        cid = shadow._active(left)["candidate_id"]
        days = shadow._days(left, cid, "shadow")
        if days:
            shadow._snapshot(left, cid, "shadow", days[-1])
        return {**progress, "run_id": record["run_id"], "first_session": record["first_session"],
                "shadow_through": days[-1] if days else None}
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        return {"status": "blocked", "reason": "独立观察记录未通过核验，暂停采集。"}


def shadow_root(day: str | None, mode: str) -> Path:
    """Keep dated snapshots from the old window and all engineering replays addressable."""
    if mode == "shadow" and (record := _current()):
        if (day or live._now().date().isoformat()) >= record["first_session"]:
            return _roots(record)[0]
    return shadow.root_path()


def notify(stage: str, update: dict) -> dict | None:
    """Handle the two independent market-update stages only if an observation is explicitly bound."""
    try:
        record = _current()
        if not record:
            return None
        day = shadow._day(update["target_date"])
        first = record["first_session"]
        if day < first:
            return {"status": "skipped", "message": f"新研究已锁定，等待 {first} 收盘。"}
        now = live._now()
        if day != now.date().isoformat() or now.hour < 15:
            raise ValueError("只允许采集当日收盘后的证据。")
        live._validated_market_update(update, day, now)
        left, right = _roots(record)
        sessions = live.trading_sessions().strftime("%Y-%m-%d").tolist()
        if day not in sessions[:-1] or first not in sessions:
            raise ValueError("缺少观察首日、当日或下一交易日的已核验日历。")
        cid = shadow._active(left)["candidate_id"]
        expected = [s for s in sessions if first <= s < day]
        if [s for s in shadow._days(left, cid, "shadow") if s < day] != expected:
            raise ValueError("独立影子观察有交易日缺口，禁止补记。")
        if stage == "shadow":
            outcome = jobs.capture(day, root=left, update=update, refresh_sources=False,
                                   frozen_sources=record["frozen_sources"])
            if outcome["status"] != "completed":
                raise ValueError(outcome["message"])
        elif stage == "fusion":
            outcome = live.capture(day, root=right, update=update, shadow_root=left)
            if outcome["status"] != "captured" or outcome["mode"] != "fusion":
                raise ValueError(outcome.get("reason") or "缺少当日完整融合证据。")
        else:
            raise ValueError("独立观察阶段无效。")
        return {"status": "completed", "message": f"独立观察已封存至 {day}，仅限研究。",
                "run_id": outcome["run_id"], "development_run_id": record["run_id"]}
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        return {"status": "skipped", "message": f"独立观察弃权。{exc}"}
