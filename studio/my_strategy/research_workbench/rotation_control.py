"""Versioned operator controls for the execution overlay, independent of model selection."""
from __future__ import annotations

import json
from datetime import datetime, timezone

from my_strategy.latent_quant.flexible import Flexible
from . import flexible_evolution as ev, latent_api
from .evidence_build import _lock
from .runner import write_json

DEFAULT = {"research": True, "promotion": True, "mode": "auto"}
MODES = ("auto", "observe", "fixed")


def _validate(data: dict) -> None:
    if (not isinstance(data, dict) or data.keys() != DEFAULT.keys() or data["mode"] not in MODES
            or type(data["research"]) is not bool or type(data["promotion"]) is not bool):
        raise ValueError("请核对研究、接管开关及调仓模式。")


def settings() -> dict:
    """A missing document uses legacy behavior. A damaged document must not authorize changes."""
    path = ev.HOME / "controls.json"
    if not path.exists():
        return dict(revision=0, values=DEFAULT.copy(), log=[])
    data = latent_api._read(path)
    _validate(data.get("values"))
    if (type(data.get("revision")) is not int or not isinstance(data.get("log"), list)
            or data["revision"] != len(data["log"]) or not data["log"]
            or data["values"] != data["log"][-1]["values"]):
        raise ValueError("灵活调仓设置与变更记录不符。")
    return data


def change(body: dict) -> dict:
    """Compare-and-swap the settings. Sealed orders and past reports stay immutable."""
    if (not isinstance(body, dict) or set(body) != {"revision", "values"}
            or type(body["revision"]) is not int):
        raise ValueError("请先读取当前调仓设置。")
    _validate(body["values"])
    ev.HOME.mkdir(parents=True, exist_ok=True)
    with _lock(ev.HOME / "controls.lock"):
        current = settings()
        if body["revision"] != current["revision"]:
            raise RuntimeError("调仓设置已发生变化，刷新后再试。")
        if body["values"] != current["values"]:
            current["revision"] += 1
            current["log"].append(dict(revision=current["revision"], at=datetime.now(timezone.utc).isoformat(),
                                       before=current["values"], values=body["values"]))
            current["values"] = body["values"]
            write_json(ev.HOME / "controls.json", current)
    return current


def _latest() -> dict:
    from . import daily_report as dr
    entries = dr._catalog()
    if not entries or entries[0].get("status") != "ready":
        return {}
    account = dr._load_core(entries[0]).get("accounts", {}).get("production", {})
    if account.get("status") == "ready" and account.get("as_of") == entries[0]["date"]:
        return account
    return {}


def effective_policy(model_id: str, package_id: str | None = None) -> dict:
    """Freeze the currently authorized mix for a new simulation. Never promote on a GET."""
    if settings()["values"]["mode"] != "auto":
        return {}
    a = _latest()
    f = a.get("flexible") or {}
    if (not a or a.get("model_id") != model_id or package_id and a.get("package_id") != package_id
            or f.get("mode") != "active" or not f.get("study_run_id") or f.get("as_of") != a["as_of"]
            or not (f.get("progress") or {}).get("eligible")):
        return {}
    from my_strategy.model_registry import strategy_lifecycle
    current = strategy_lifecycle.resolve("production") or {}
    if (current.get("package_id") != a.get("package_id")
            or current.get("revision") != a.get("lifecycle_revision")):
        return {}
    comparison = ev.comparison(a) or {}
    if not comparison.get("eligible") or comparison["run_id"] != f["study_run_id"]:
        return {}
    Flexible(**f["policy"])
    return {"policy": f["policy"], "period": f["period"], "version": f["version"]}


def research_status(a: dict, *, summary: bool = True) -> dict:
    """Join a verified study to the matching close without changing its historical execution state."""
    from . import flexible_analysis, flexible_study
    f = a.get("flexible") or {}
    key = ev._key(a) if a.get("package_id") and a.get("model_id") else ""
    job = latent_api._read(ev.QUEUE)
    if not key or job.get("key") != key or job.get("code") != ev.stable_hash(flexible_study._implementation()):
        job = {}
    queue = ev.research_queue.status(ev.QUEUE, job) if job else {}
    study = (flexible_analysis.overview(a["model_id"], a["package_id"], summary=summary)
             if key else {"status": "pending"})
    if study["status"] == "ready" and (study["model_id"] != a["model_id"] or study["package_id"] != a["package_id"]
            or f.get("period") and f["period"] != study["period"]):
        study = dict(status="blocked", message="调仓研究的评分版本、策略包或周期与收盘账户不符。")
    mode = f.get("mode") if f.get("as_of") == a.get("as_of") else "blocked"
    execution = {"active": "hybrid", "fixed": "fixed", "shadow": "fixed"}.get(mode, "unknown")
    observation = "none"
    if mode == "shadow":
        matched = (study["status"] == "ready" and study["eligible"] and f.get("study_run_id") == study["run_id"])
        observation = "candidate" if matched else "diagnostic"
    if study["status"] == "ready":
        if study["eligible"]:
            message = f"历史实验已完成，开发入选 {study['selected']}。"
            if observation == "diagnostic":
                message += "收盘时观察的规则与入选方案尚未绑定，已有记录不计入接管。"
        else:
            message = f"历史实验已完成，{study['gates']['comparable']} 个可比较方案均未入选。"
    elif study["status"] == "archived":
        message = "历史实验仅供归档回看，需按当前规则重新验证。"
    elif study["status"] == "blocked":
        message = study["message"]
    else:
        message = {"starting": "历史实验正在启动。", "running": "历史实验正在复验。",
                   "failed": "历史实验失败。", "interrupted": "历史实验已中断。",
                   "stalled": "历史实验心跳超时。", "retrying": "历史实验等待重试。",
                   "completed": "历史实验回执待核验。"}.get(queue.get("state"), "等待同版历史实验。")
    return dict(model_id=a.get("model_id"), package_id=a.get("package_id"), date=a.get("as_of"),
                study=study, message=message, execution=execution, observation=observation, queue=queue)


def overview(*, summary: bool = False) -> dict:
    """Read-only status, with queue and evidence scoped to the same model package."""
    from . import rotation_observation
    cfg = settings()
    a = _latest()
    f = a.get("flexible") or {}
    state = ev.evolution._state()
    return dict(research_status(a, summary=summary), settings={**cfg, "log": cfg["log"][-12:]},
                mode=f.get("mode", "preview"), proposal=f.get("policy"), version=f.get("version"),
                progress=f.get("progress"), performance=f.get("performance"), frozen=rotation_observation.public(),
                master=ev.evolution.promotion_policy(state), training=state.get("training_enabled") is True)


def handle_post(handler) -> None:
    if handler.headers.get("X-KHQuant-Release") != handler.server.release["release_id"]:
        return handler._json(409, {"message": "请刷新后使用当前工作台版本。"})
    try:
        size = int(handler.headers.get("Content-Length", 0))
        if not 0 < size <= 4096 or handler.headers.get_content_type() != "application/json":
            raise ValueError("请提交不超过 4KB 的调仓设置 JSON。")
        current = change(json.loads(handler.rfile.read(size).decode("utf-8")))
        handler._json(200, {"revision": current["revision"], "values": current["values"]})
    except RuntimeError as exc:
        handler._json(409, {"message": str(exc)})
    except ValueError as exc:
        handler._json(400, {"message": str(exc)})
    except OSError:
        handler._json(503, {"message": "调仓设置暂时无法保存，请检查工作台存储。"})
