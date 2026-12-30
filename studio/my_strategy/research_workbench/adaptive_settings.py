"""Standalone automatic research switch. No production settings or publication rights."""

from __future__ import annotations

import json
import logging
import time

from . import adaptive_inputs, latent_api, ml_evolution
from . import expert_joint_evolution as evolution
from .evidence_build import _lock
from .runner import write_json

LOG = logging.getLogger(__name__)
FLAGS = {
    "enabled": "自动优化已暂停",
    "training_enabled": "自动重训已暂停",
    "rag_round_enabled": "全量 RAG 已暂停",
}


def _path():
    return ml_evolution.SETTINGS.with_name("adaptive_settings.json")


def automatic() -> bool:
    """Inherit the old value only until the first explicit change to either switch."""
    path = _path()
    if not path.exists():
        return ml_evolution._automatic()
    return latent_api._read(path).get("automatic") is True


def preserve_initial() -> None:
    """Called under the existing ML settings lock, immediately BEFORE an ML-only write."""
    if not _path().exists():
        write_json(_path(), {"automatic": ml_evolution._automatic(), "updated_at": time.time()})


def public(read_only=False) -> dict:
    """Project the current automatic gates without scheduling or writing defaults."""
    reasons = []
    enabled = False
    try:
        enabled = automatic()
        state = evolution._state()
        reasons.extend(label for key, label in FLAGS.items() if state.get(key) is not True)
        if evolution._alive(state):
            reasons.append("正式模型正在重训或切换")
        target = evolution._ready_target(evolution._latest_update())
        if not target:
            reasons.append("等待行情与收盘证据通过核验")
        elif adaptive_inputs.binding()["as_of"] != target:
            reasons.append("正式收盘与 V2 评分日期尚未同步")
    except (ValueError, KeyError, OSError, TypeError, RuntimeError, latent_api.RouteError):
        reasons.append("等待同版本正式账户、收盘日和 V2 评分")
    return {
        "automatic": enabled,
        "inherited": not _path().exists(),
        "can_configure": not read_only,
        "dependencies_ready": not reasons,
        "reasons": reasons,
        "effective": enabled and not reasons,
    }


def handle_post(handler):
    """Only toggle future automatic V3 jobs, leaving manual jobs and other queues intact."""
    if handler.server.release.get("read_only"):
        return handler._json(403, {"message": "只读预览无法修改研究设置。"})
    if handler.headers.get("X-KHQuant-Release") != handler.server.release["release_id"]:
        return handler._json(409, {"message": "工作台已换版，请刷新。"})
    try:
        size = int(handler.headers.get("Content-Length", 0))
        if not 0 < size <= 1024 or handler.headers.get_content_type() != "application/json":
            raise ValueError("请提交 1KB 以内的 JSON。")
        data = json.loads(handler.rfile.read(size).decode("utf-8"))
        if not isinstance(data, dict) or set(data) != {"automatic"} or type(data["automatic"]) is not bool:
            raise ValueError("仅接受 V3 自动研究的布尔开关。")
        path = _path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with _lock(path.parent / "settings.lock"):
            write_json(path, {"automatic": data["automatic"], "updated_at": time.time()})
        return handler._json(200, public())
    except ValueError as exc:
        return handler._json(400, {"message": str(exc)})
    except RuntimeError:
        return handler._json(409, {"message": "研究设置正被修改，请稍后重试。"})
    except (OSError, KeyError, TypeError, latent_api.RouteError):
        LOG.exception("Cannot set V3 automatic research")
        return handler._json(503, {"message": "V3 自动研究设置暂时不可用。"})
