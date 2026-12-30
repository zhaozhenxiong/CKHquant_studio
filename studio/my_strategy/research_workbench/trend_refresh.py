"""Stage and switch a same-round V2 research revision without changing any strategy alias or ledger."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path

from my_strategy.core.run_context import create_run_context, stable_hash
from . import latent_api, stock_score_v2 as frozen, stock_score_v2_tail as daily, trend_release, v2_center
from .evidence_build import _lock
from .runner import write_json


def _read(stage: Path | None = None) -> tuple[dict, list]:
    data, center = frozen._published(stage)
    base = frozen.load(data, stage=stage)[2]
    suffix = daily.load(data, base, stage=stage)
    if not suffix:
        raise ValueError("本次同轮替换需要已有完整的冻结和增量评分。")
    return data, [center, base, suffix[2]]


def _paths() -> list[Path]:
    return [v2_center.CURRENT, frozen.CURRENT, daily.CURRENT]


def prepare(fusion_id: str) -> str:
    """Rebuild a new research projection in a private directory; expose no partial results."""
    base, old = _read()
    sources = base["sources"] | {"fusion": fusion_id}
    config = {"round_id": base["round_id"], "sources": sources, "research_only": True, "old": old}
    target = old[-1]["end"]
    ctx = create_run_context(task="trend-verified-refresh", as_of_date=target, config=config,
                             data_version=stable_hash(config))
    home = ctx.subdir("signals")
    for receipt, path in zip(old, _paths(), strict=True):
        write_json(ctx.subdir("reports") / path.name, receipt)
    status = ctx.run_dir() / "status.json"
    write_json(status, {"status": "running", "run_id": ctx.run_id})
    try:
        v2_center.publish(base["round_id"], stage=home, **sources)
        data, _ = frozen._published(home)
        if not trend_release.verified(data, frozen.rounds.load(data["round_id"])):
            raise ValueError("新研究版本必须绑定趋势开发决策。")
        frozen.run(stage=home)
        daily.extend(data, target, stage=home)
        _, new = _read(home)
        if (new[-1]["end"] != target or new[-1]["rows"] != old[-1]["rows"] or new[1]["rows"] != old[1]["rows"]
                or daily.extend(data, target, stage=home)["added"] != 0):
            raise ValueError("新研究版本未完整复现冻结和新增股票日。")
        write_json(status, {"status": "completed", "run_id": ctx.run_id,
                            "before": stable_hash(old), "after": stable_hash(new)})
        return ctx.run_id
    except Exception as exc:
        write_json(status, {"status": "failed", "run_id": ctx.run_id, "error": str(exc)})
        raise


def _switch(expected: list, replacement: list) -> None:
    """Publish center last and restore the matching previous receipts after any failed write."""
    paths = _paths()
    if [latent_api._read(p) for p in paths] != expected:
        raise ValueError("研究中心或增量版本已经变化，拒绝覆盖。")
    written = []
    try:
        for i in (2, 1, 0):
            write_json(paths[i], replacement[i])
            written.append(i)
        if _read()[1] != replacement:
            raise ValueError("切换后研究评分核验失败。")
    except Exception:
        for i in written:
            write_json(paths[i], expected[i])
        raise


def switch(run_id: str, *, rollback: bool = False) -> str:
    """Allow only the exact verified before/after pair while the same closed session is current."""
    root = latent_api._run_folder(run_id)
    status = latent_api._read(root / "status.json")
    old_data, old = _read(root / "reports")
    new_data, new = _read(root / "signals")
    if (status != dict(status="completed", run_id=run_id, before=stable_hash(old), after=stable_hash(new))
            or old_data["model_id"] != new_data["model_id"] or old_data["round_id"] != new_data["round_id"]
            or old_data["sources"] | {"fusion": new_data["sources"]["fusion"]} != new_data["sources"]
            or any(old[i][key] != new[i][key] for i in (1, 2) for key in ("start", "end", "rows", "days"))):
        raise ValueError("研究切换前后不属于相同的封存模型、行情窗口和专家来源。")
    if not rollback and not trend_release.verified(new_data, frozen.rounds.load(new_data["round_id"])):
        raise ValueError("新研究版本缺少趋势质量记录。")
    expected, replacement = (new, old) if rollback else (old, new)
    home = v2_center.CURRENT.parent
    with ExitStack() as stack:
        for name in ("pipeline.lock", "stock_refresh.lock", "stock_extension_tail.lock", "current.lock"):
            stack.enter_context(_lock(home / name))
        _switch(expected, replacement)
    return replacement[0]["run_id"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", metavar="FUSION_RUN")
    action.add_argument("--activate", metavar="PREPARED_RUN")
    action.add_argument("--rollback", metavar="PREPARED_RUN")
    args = parser.parse_args()
    print(prepare(args.prepare) if args.prepare else switch(args.activate or args.rollback, rollback=bool(args.rollback)))
