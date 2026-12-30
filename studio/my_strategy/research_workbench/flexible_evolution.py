"""Bind a verified development comparison to one production package without rewriting model aliases."""
from __future__ import annotations

import argparse
import time

from my_strategy.core.paths import ARTIFACT_ROOT
from my_strategy.core.run_context import stable_hash
from my_strategy.latent_quant.flexible import Flexible
from . import expert_joint_evolution as evolution, latent_api, research_queue
from .evidence_build import _lock
from .runner import write_json

HOME = ARTIFACT_ROOT / "flexible_rotation"
QUEUE = HOME / "queue.json"


def _key(model: dict) -> str:
    return stable_hash({k: model[k] for k in ("model_id", "package_id")})


def _comparison(record: dict) -> dict:
    """Small read-only UI snapshot, never used as activation evidence."""
    choice = (record.get("selected") or {}).get("id", "A8")
    arms = []
    for name in ("A0", choice):
        result = next(r for r in record["leaderboard"] if r["id"] == name)
        arms.append({k: result[k] for k in ("id", "phases", "net_return", "normal_return", "median_return",
                                           "drawdown", "default_drawdown", "turnover", "exits")})
    first = next(r for r in record["experiments"] if r["id"] == choice and r["offset"] == 0 and r["cost"] == "double")
    return dict(run_id=record["run_id"], eligible=record["eligible"], arms=arms, horizons=first["horizons"],
                trials=len(record["trials"]), experiments=len(record["experiments"]))


def comparison(account: dict) -> dict | None:
    from . import flexible_study as study
    receipt = latent_api._read(HOME / f"{_key(account)}.json")
    if receipt and receipt["implementation"] == stable_hash(study._implementation()) and _key(receipt) == _key(account):
        return receipt.get("comparison")
    return None


def bind(run_id: str, *, expected_key: str | None = None) -> dict:
    """Index only a complete, verified development run in the research directory."""
    from . import flexible_study as study
    record = study.report(run_id)
    if expected_key and (_key(record) != expected_key or _key(study._model(None)[1]) != expected_key):
        raise ValueError("调仓复验期间执行版本已切换，保留实验记录，未绑定。")
    receipt = {k: record[k] for k in ("run_id", "model_id", "package_id", "round_id", "eligible")}
    receipt["implementation"] = stable_hash(study._implementation())
    receipt["comparison"] = _comparison(record)
    HOME.mkdir(parents=True, exist_ok=True)
    with _lock(HOME / "receipt.lock"):
        write_json(HOME / f"{_key(receipt)}.json", receipt)
    return receipt


def proposal(account: dict, period: int) -> tuple[Flexible, str | None, str]:
    """Use only this model's selected same-period rule. Defaults are observational."""
    from . import flexible_study as study
    receipt = latent_api._read(HOME / f"{_key(account)}.json")
    if not receipt or receipt["implementation"] != stable_hash(study._implementation()):
        queue = latent_api._read(QUEUE)
        failed = queue.get("key") == _key(account) and research_queue.status(QUEUE, queue)["state"] == "failed"
        return Flexible(), None, "历史实验失败，保留默认规则观察。" if failed else "等待同版历史实验，默认规则仅作观察。"
    record = study.report(receipt["run_id"])
    if _key(record) != _key(account) or record["run_id"] != receipt["run_id"]:
        raise ValueError("灵活调仓开发证据与当前账户不符。")
    if not record["eligible"]:
        return Flexible(), None, "历史实验未通过，保留定期调仓。"
    policy = Flexible(**record["selected"]["policy"])
    if record["selected"]["period"] != period or policy.weak_days > 3 or policy.severe_days != 2:
        raise ValueError("灵活调仓方案、周期或开发证据未通过核验。")
    return policy, record["run_id"], f"开发方案 {record['selected']['id']} 已通过历史对照。"


def recover() -> None:
    """One background study per fresh winner. Never delay a verified trading account."""
    from . import rotation_control
    if not rotation_control.settings()["values"]["research"]:
        return
    settings = evolution._state()
    if not all(settings.get(k) for k in ("enabled", "training_enabled", "rag_round_enabled")) or evolution._alive(settings):
        return
    from . import daily_report, flexible_study as study
    day = evolution._ready_target(evolution._latest_update())
    entries = daily_report._catalog()
    if not day or not entries or entries[0]["date"] != day or entries[0]["status"] != "ready":
        return
    source = daily_report._load_core(entries[0])["accounts"]["production"]
    if source.get("status") != "ready" or not source.get("package_id"):
        return
    key = _key(source)
    receipt = latent_api._read(HOME / f"{key}.json")
    code = stable_hash(study._implementation())
    if receipt and receipt["implementation"] == code:
        return
    HOME.mkdir(parents=True, exist_ok=True)
    with research_queue.dispatch(QUEUE) as old:
        if old is None:
            return
        # A worker may have finished between reading the close and taking the lock.
        if latent_api._read(HOME / f"{key}.json").get("implementation") == code:
            return
        same = old.get("key") == key and old.get("code") == code
        attempt = old.get("attempt", 0) if same else 0
        if attempt >= research_queue.MAX_ATTEMPTS or same and old.get("retry_at", 0) > time.time():
            return
        research_queue.launch(QUEUE, dict(key=key, code=code, attempt=attempt), __name__, "--worker")


def worker(ticket: str) -> None:
    with research_queue.claim(QUEUE, ticket) as (job, _):
        from . import flexible_study as study
        if stable_hash(study._implementation()) != job["code"] or _key(study._model(None)[1]) != job["key"]:
            raise ValueError("研究开始前正式策略或研究代码已切换。")
        job["result"] = bind(study.run(workers=2), expected_key=job["key"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="核验并登记灵活调仓历史实验")
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--worker")
    choice.add_argument("--bind")
    args = parser.parse_args()
    from my_strategy.cli import require_legacy_command

    require_legacy_command()
    if args.worker:
        worker(args.worker)
    else:
        print(bind(args.bind))
