"""Small, read-only views of the bound study. Never used by execution or promotion."""
from __future__ import annotations

import logging

from my_strategy.core.run_context import stable_hash
from . import flexible_evolution as evolution, flexible_study as study, latent_api, v2_center

LOG = logging.getLogger(__name__)


def gate_counts(record: dict) -> dict:
    """Explain the sealed development decision, counting each check over the same input set."""
    base = record["baseline"]
    candidates = [r for r in record["leaderboard"] if r["policy"]]
    comparable = [r for r in candidates if r["period"] == base["period"] and r["valid"] and r["exits"]
                  and r["policy"]["weak_days"] <= 3 and r["policy"]["severe_days"] == 2]
    labels = {"score": "综合得分", "net_return": "双倍成本净收益", "normal_return": "常规成本净收益",
              "median_return": "净收益中位数", "worst_return": "最差起点净收益",
              "drawdown": "最大回撤中位数", "default_drawdown": "默认起点最大回撤"}
    metrics = []
    for key, label in labels.items():
        strict = key == "score"
        passed = sum(r[key] > base[key] if strict else r[key] >= base[key] for r in comparable)
        metrics.append(dict(key=key, label=label, baseline=base[key], strict=strict,
                            passed=passed, failed=len(comparable) - passed))
    return dict(comparable=len(comparable), diagnostic=len(candidates) - len(comparable),
                qualified=sum(bool(r["eligible"]) for r in comparable), metrics=metrics)


def _arm(row: dict, experiments: dict) -> dict:
    """Keep every tested entry point, while limiting action diagnostics to the default origin."""
    result = experiments[row["id"], 0, "double"]
    phases = [experiments[row["id"], offset, "double"]["net_return"] for offset in range(row["phases"])]
    return {**row, "returns": phases, "regimes": result.get("regimes", {}),
            **{k: result[k] for k in ("exit_requests", "replacement_requests", "horizons", "fees", "slippage")}}


def _view(receipt: dict, *, summary: bool) -> dict:
    run_id = receipt["run_id"]
    archived = receipt["implementation"] != stable_hash(study._implementation())
    record = study._summary(run_id, archive=archived)
    # Summary digest and reconstructed rankings were checked above. Full ledger
    # verification remains mandatory at binding and again before each promotion.
    if (any(receipt[k] != record[k] for k in ("model_id", "package_id", "round_id", "eligible"))
            or receipt["implementation"] != stable_hash(record["code"])
            or receipt["comparison"] != evolution._comparison(record)):
        raise ValueError("调仓归档与登记回执不一致。")
    focus = (record["selected"] or {}).get("id", "A8")
    rows = {(r["id"], r["offset"], r["cost"]): r for r in record["experiments"]}
    default = rows[focus, 0, "double"]
    proof = latent_api._read(v2_center._verified(study.latent_api._run_folder(run_id),
                                                f"reports/{focus}_00_double.json", default["sha256"]))
    if any(proof[k] != v for k, v in default.items() if k != "sha256"):
        raise ValueError("调仓事件与实验摘要不符。")
    if "events" in proof and len(proof["events"]) != default["exit_requests"]:
        raise ValueError("调仓事件数与换仓请求数不符。")
    result = dict(status="archived" if archived else "ready", run_id=run_id, model_id=record["model_id"],
                  package_id=record["package_id"], period=record["period"], trials=len(record["trials"]),
                  experiments=len(rows), start=default.get("start"), end=default.get("end"), focus=focus,
                  eligible=not archived and record["eligible"], selected=None if archived else
                  (record["selected"] or {}).get("id"), gates=gate_counts(record))
    if summary:
        result["comparison"] = receipt["comparison"]
    else:
        result.update(leaderboard=[_arm(row, rows) for row in record["leaderboard"]], events=proof.get("events", []))
    return result


def overview(model_id: str, package_id: str | None, *, summary: bool = False) -> dict:
    """A missing, corrupt or superseded study must never masquerade as current evidence."""
    if not model_id:
        return dict(status="pending", message="等待正式评分版本。")
    try:
        if not package_id:
            package_id = study._model(model_id)[1]["package_id"]
        key = evolution._key(dict(model_id=model_id, package_id=package_id))
        receipt = latent_api._read(evolution.HOME / f"{key}.json")
        if not receipt:
            return dict(status="pending", message="当前模型尚未登记灵活调仓实验，等待开发复验。")
        if evolution._key(receipt) != key:
            raise ValueError("调仓实验与账户版本不匹配。")
        return _view(receipt, summary=summary)
    except (ValueError, KeyError, TypeError, OSError, latent_api.RouteError):
        LOG.warning("Cannot display flexible development study for %s", model_id, exc_info=True)
        return dict(status="blocked", message="调仓研究与模型、归档或核验回执不一致。请核对研究任务。")
