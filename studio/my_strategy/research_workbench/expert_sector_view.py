"""Publish evidence-bound sector views alongside a completed full-pool replay."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import pandas as pd

from my_strategy.core.paths import ARTIFACT_ROOT
from my_strategy.core.run_context import stable_hash

from . import expert_replay as replay, expert_replay_archive as archive, expert_replay_window, latent_api
from .expert_tail_replay import rebuild_market_panel
from .runner import write_json


_SCHEMA = "khquant_sector_view_v1"
_FILES = ("reports/sector_resonance.json", "features/sector_daily.parquet",
          "features/sector_daily.csv", "features/sector_candidate_daily.parquet")
_KINDS = ("daily", "selection_candidates", "sector_candidate_daily")
_PROVIDERS = {"capco": "capco", "ths_verified": "ths_fuyao"}
_DIGEST = re.compile(r"[0-9a-f]{64}")


def _view_root(parent: Path, cost: str, view: str) -> Path:
    if not latent_api.ID.fullmatch(parent.name) or cost not in {"normal", "double"} or view not in _PROVIDERS:
        raise ValueError("行业派生视图的回放号、费用档或类型无效。")
    root = ARTIFACT_ROOT.resolve() / "expert_sector_views" / parent.name / "full_pool" / cost / view
    if root.resolve() != root:
        raise ValueError("行业派生视图路径超出发布位置。")
    return root


def _json(path: Path) -> dict:
    try:
        value = latent_api._read(path)
    except (OSError, ValueError) as error:
        raise ValueError(f"无法核验行业视图清单：{path.name}。") from error
    if not value:
        raise ValueError(f"缺少行业视图身份记录：{path.name}。")
    return value


def _parent_paths(parent: Path, report: dict, prefix: str) -> tuple[dict[str, Path], str]:
    if (report.get("mode") not in {"expert_watchlist", "expert_independent_stock"}
            or parent != latent_api._run_folder(parent.name) or not archive.completed(parent, report)):
        raise ValueError("行业派生视图需要已完成且带封存身份的工作台回测。")
    source = report["source"]
    cost = source["cost"]
    if prefix != f"full_pool_{cost}" or source.get("static_name_filter"):
        raise ValueError("行业派生视图只绑定原始全池账户，不使用静态名称筛选结果。")
    account = report["accounts"]["full_pool"]
    if not isinstance(account.get("ledger_run_id"), str):
        raise ValueError("原回测没有可核验的全池账本标识。")
    paths = {"report": replay._file(parent, f"reports/{replay.REPORT}"),
             "source_references": replay._file(parent, "data_snapshots/source_references.json")}
    for kind in _KINDS:
        expected = f"/api/expert/replays/{parent.name}/downloads/custom--{prefix}_{kind}.parquet"
        if account.get("downloads", {}).get(kind) != expected:
            raise ValueError(f"原回测没有授权的全池 {kind} 账本。")
        paths[kind] = archive.ledger_file(parent, report, "full_pool", kind)
    return paths, account["ledger_run_id"]


def _file_hashes(paths: dict[str, Path]) -> dict[str, str]:
    return {name: replay._sha(path) for name, path in paths.items()}


def _verify_ledger(parent: Path, report: dict, ledger_id: str, hashes: dict[str, str], dates: tuple[str, ...]) -> None:
    source = report["source"]
    terminal = report.get("terminal_evidence") or {}
    if terminal.get("daily") and terminal["daily"] != hashes["daily"]:
        raise ValueError("原回测全池日账本与封存哈希不一致。")
    if ledger_id == parent.name:
        return
    if not re.fullmatch(r"expert-full-[0-9a-f]{64}", ledger_id):
        raise ValueError("原回测全池共用账本标识不合法。")
    cache = ARTIFACT_ROOT.resolve() / "expert_account_cache" / ledger_id
    record = _json(replay._file(cache.parent, f"{ledger_id}/manifest.json"))
    identity = record.get("identity") or {}
    fields = ("source_run_id", "datasets", "source_files", "execution_costs", "execution_evidence", "local_tail_inputs")
    if (ledger_id != f"expert-full-{stable_hash(identity)}" or tuple(identity.get("sessions", ())) != dates
            or any(identity.get(key) != source.get(key) for key in fields)
            or any(record.get("hashes", {}).get(kind) != hashes[kind] for kind in _KINDS)):
        raise ValueError("原回测全池账本与共用账本的封存身份不一致。")


def _output_names(view: str) -> tuple[str, ...]:
    return (*_FILES, "features/sector_selection_candidates.parquet") if view == "ths_verified" else _FILES


def resolve_sector_view(parent: Path, report: dict, prefix: str, *, view: str) -> Path | None:
    """Resolve a published view without creating, repairing or relinking any artifact."""
    try:
        root = _view_root(parent, report["source"]["cost"], view)
        pointer_path = root / "current.json"
        if not pointer_path.exists() and not pointer_path.is_symlink():
            return None
        paths, ledger_id = _parent_paths(parent, report, prefix)
        pointer = _json(replay._file(root, "current.json"))
        view_id = pointer["view_id"]
        if not isinstance(view_id, str) or not _DIGEST.fullmatch(view_id):
            raise ValueError("派生行业视图版本号不合法。")
        manifest_path = replay._file(root, f"{view_id}/manifest.json")
        if replay._sha(manifest_path) != pointer.get("manifest_sha256"):
            raise ValueError("派生行业视图清单哈希不一致。")
        manifest = _json(manifest_path)
        binding = manifest["binding"]
        if (manifest.get("schema") != _SCHEMA or manifest.get("view_id") != view_id
                or stable_hash(binding) != view_id or binding.get("run_id") != parent.name
                or binding.get("account") != "full_pool" or binding.get("ledger_run_id") != ledger_id
                or binding.get("cost") != report["source"]["cost"] or binding.get("view") != view
                or binding.get("parent_files") != _file_hashes(paths)):
            raise ValueError("派生行业视图与原回测或账户账本不一致。")
        output = {name: replay._file(manifest_path.parent, name) for name in _output_names(view)}
        if _file_hashes(output) != manifest.get("files"):
            raise ValueError("派生行业视图工件哈希不一致。")
        return manifest_path.parent
    except (KeyError, OSError, TypeError, latent_api.RouteError) as error:
        raise ValueError("无法核验该回测的派生行业视图。") from error


def _frozen_inputs(parent_source: dict, details: dict, tail: dict | None) -> tuple[dict[str, Path], dict[str, str]]:
    source_id = parent_source["source_run_id"]
    if (details.get("source_run_id") != source_id or details.get("generated_tail") != tail
            or details.get("local_tail_inputs") != parent_source.get("local_tail_inputs")
            or (tail and tail.get("input_revision") != parent_source.get("local_tail_inputs"))):
        raise ValueError("原回测报告、来源与尾段输入身份不一致。")
    folder, _, config = replay._source(source_id)
    files, digests = replay._data_files(folder, config)
    if digests != parent_source.get("datasets") or digests != details.get("input_hashes"):
        raise ValueError("原回测所引用的冻结行情输入哈希不一致。")
    return files, digests


def build_sector_view(parent: Path, *, view: str = "capco", snapshot_identity: dict[str, str] | None = None) -> Path:
    """Publish a new sector view using market inputs and the parent's existing decision ledger."""
    from .expert_sector import _reconcile, write_sector_artifacts

    if (view == "capco" and snapshot_identity is not None
            or view == "ths_verified" and (not snapshot_identity or set(snapshot_identity) != {"snapshot", "manifest_sha256"})):
        raise ValueError("派生同花顺视图需要明确的快照编号与清单哈希。")
    report = _json(replay._file(parent, f"reports/{replay.REPORT}"))
    source = report["source"]
    prefix = f"full_pool_{source['cost']}"
    root = _view_root(parent, source["cost"], view)
    paths, ledger_id = _parent_paths(parent, report, prefix)
    hashes = _file_hashes(paths)
    daily = archive.read_ledger(parent, report, "full_pool", "daily")
    selection = pd.read_parquet(paths["selection_candidates"])
    candidates = pd.read_parquet(paths["sector_candidate_daily"])
    if any("run_id" not in frame or not frame["run_id"].eq(ledger_id).all() for frame in (daily, selection)):
        raise ValueError("全池日账本与逐股候选并非同一封存账户。")
    window = expert_replay_window.from_daily(report, daily["date"])
    if report.get("ledger_scope") and report["ledger_scope"] != window.describe()["ledger_scope"]:
        raise ValueError("原回测声明的账户区间与日账本不符。")
    _verify_ledger(parent, report, ledger_id, hashes, window.ledger_dates)
    for frame in (selection, candidates):
        frame["date"] = pd.to_datetime(frame["date"], errors="raise")
        if set(frame["date"].dt.strftime("%Y-%m-%d")) - set(window.ledger_dates):
            raise ValueError("原回测候选账本包含区间外交易日。")
    if selection.duplicated(["date", "stock"]).any():
        raise ValueError("原回测候选账本包含重复股票交易日。")
    _reconcile(selection, candidates)

    tail = report["coverage"].get("generated_tail")
    files, input_hashes = _frozen_inputs(source, _json(paths["source_references"]), tail)
    binding = {"run_id": parent.name, "parent_files": hashes, "account": "full_pool", "ledger_run_id": ledger_id,
               "cost": source["cost"], "view": view, "snapshot": snapshot_identity,
               "source_run_id": source["source_run_id"], "input_hashes": input_hashes,
               "raw_tail_sha256": (tail or {}).get("raw_bars_sha256"), "window": window.describe()}
    if view == "ths_verified":
        binding["native_benchmark_warmup"] = True
    view_id = stable_hash(binding)
    destination = root / view_id
    root.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        panel, benchmark = rebuild_market_panel(files, window.ledger_dates, tail)
        with TemporaryDirectory(dir=root) as temporary:
            stage = Path(temporary)
            options = {"snapshot_identity": snapshot_identity} if snapshot_identity else {}
            sector = write_sector_artifacts(stage, panel, benchmark, selection, candidates, provider=_PROVIDERS[view],
                                            include_figures=False, **options)
            if (sector.get("status") != "available" or sector.get("first_date") != window.ledger_dates[0]
                    or sector.get("last_date") != window.ledger_dates[-1]):
                raise ValueError("派生行业行情没有覆盖原回测实际区间。")
            if _file_hashes(paths) != hashes or not archive.completed(parent, report):
                raise ValueError("生成期间原回测账本、报告或状态发生变化。")
            output = {name: stage / name for name in _output_names(view)}
            write_json(stage / "manifest.json", {"schema": _SCHEMA, "view_id": view_id, "binding": binding,
                                                 "files": _file_hashes(output)})
            try:
                stage.rename(destination)
            except OSError:
                if not destination.is_dir():
                    raise
    manifest_path = replay._file(root, f"{view_id}/manifest.json")
    manifest = _json(manifest_path)
    outputs = {name: replay._file(destination, name) for name in _output_names(view)}
    if (manifest.get("schema") != _SCHEMA or manifest.get("view_id") != view_id
            or manifest.get("binding") != binding or manifest.get("files") != _file_hashes(outputs)
            or _file_hashes(paths) != hashes or not archive.completed(parent, report)):
        raise ValueError("派生行业视图版本校验失败，未切换指针。")
    write_json(root / "current.json", {"view_id": view_id, "manifest_sha256": replay._sha(manifest_path)})
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description="从已完成的全池回测发布可核验的行业视图。")
    parser.add_argument("run_id")
    parser.add_argument("--view", choices=tuple(_PROVIDERS), default="capco")
    parser.add_argument("--snapshot")
    parser.add_argument("--manifest-sha256")
    args = parser.parse_args()
    if bool(args.snapshot) != bool(args.manifest_sha256):
        parser.error("--snapshot 和 --manifest-sha256 必须同时提供。")
    snapshot = {"snapshot": args.snapshot, "manifest_sha256": args.manifest_sha256} if args.snapshot else None
    parent = latent_api._run_folder(args.run_id)
    print(build_sector_view(parent, view=args.view, snapshot_identity=snapshot))


if __name__ == "__main__":
    main()
