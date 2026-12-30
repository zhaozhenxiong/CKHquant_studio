"""Unified model registry backed by SQLite with a JSON compatibility snapshot."""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import sqlite3
from uuid import uuid4
from contextlib import contextmanager
from contextvars import ContextVar
from collections.abc import Iterator
from typing import Any

from my_strategy.core.paths import PROCESSED_DATA_ROOT, PROJECT_ROOT
from my_strategy.core.run_context import current_git_commit, stable_hash
from my_strategy.model_registry.schema import ModelEntry, ModelStage
from my_strategy.storage.persistence_guard import require_run_id

DEFAULT_REGISTRY_PATH = Path(os.environ.get(
    "KHQUANT_MODEL_REGISTRY", str(PROCESSED_DATA_ROOT / "model_registry" / "unified_model_registry.sqlite")
))
DEFAULT_REGISTRY_SNAPSHOT_PATH = Path(os.environ.get(
    "KHQUANT_MODEL_REGISTRY_SNAPSHOT", str(PROCESSED_DATA_ROOT / "model_registry" / "unified_model_registry.json")
))
_READ_ONLY = ContextVar("khquant_registry_read_only", default=False)


@contextmanager
def read_only_registry() -> Iterator[None]:
    """Prevent migrations and writes by all registry lookups in a preview request."""
    token = _READ_ONLY.set(True)
    try:
        yield
    finally:
        _READ_ONLY.reset(token)


class ModelRegistry:
    def __init__(self, path: str | Path = DEFAULT_REGISTRY_PATH, *, snapshot_path: str | Path | None = DEFAULT_REGISTRY_SNAPSHOT_PATH):
        self.path = Path(path)
        if not self.path.is_absolute():
            self.path = PROJECT_ROOT / self.path
        if self.path.suffix.lower() == ".json":
            self.snapshot_path = self.path
            self.path = self.path.with_suffix(".sqlite")
        else:
            self.snapshot_path = Path(snapshot_path) if snapshot_path else None
            if self.snapshot_path is not None and not self.snapshot_path.is_absolute():
                self.snapshot_path = PROJECT_ROOT / self.snapshot_path
        self._read_only = _READ_ONLY.get()
        if self._read_only:
            self.snapshot_path = None
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_schema()
        self._migrate_legacy_json()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        if self._read_only or _READ_ONLY.get():
            conn = sqlite3.connect(self.path.resolve(strict=True).as_uri() + "?mode=ro", uri=True, timeout=30)
        else:
            conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _ensure_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                create table if not exists models (
                    model_id text primary key,
                    name text not null,
                    kind text not null,
                    stage text not null,
                    run_id text not null default '',
                    model_path text not null default '',
                    report_path text not null default '',
                    metrics_json text not null default '{}',
                    feature_columns_json text not null default '[]',
                    data_range_json text not null default '{}',
                    params_json text not null default '{}',
                    git_commit text not null default '',
                    created_at text not null,
                    updated_at text not null
                )
                """
            )
            conn.execute("create index if not exists idx_models_kind_stage_updated on models(kind, stage, updated_at)")
            conn.execute("create unique index if not exists idx_models_one_champion on models(kind) where stage='champion'")
            from .strategy_lifecycle import ensure_schema

            ensure_schema(conn)

    def _migrate_legacy_json(self) -> None:
        if self.snapshot_path is None or not self.snapshot_path.exists():
            return
        from .strategy_lifecycle import _v3_only

        with self._connect() as conn:
            if _v3_only(conn):
                return
        if self.entries():
            return
        try:
            data = json.loads(self.snapshot_path.read_text(encoding="utf-8"))
            self.save(data)
        except (OSError, ValueError, TypeError, KeyError, sqlite3.Error) as error:
            raise ValueError("旧模型快照迁移失败；SQLite 未进行部分导入。") from error

    def _row_to_entry(self, row: sqlite3.Row) -> ModelEntry:
        return ModelEntry(
            model_id=str(row["model_id"]),
            name=str(row["name"]),
            kind=str(row["kind"]),
            stage=str(row["stage"]),
            run_id=str(row["run_id"]),
            model_path=str(row["model_path"]),
            report_path=str(row["report_path"]),
            metrics=json.loads(row["metrics_json"] or "{}"),
            feature_columns=json.loads(row["feature_columns_json"] or "[]"),
            data_range=json.loads(row["data_range_json"] or "{}"),
            params=json.loads(row["params_json"] or "{}"),
            git_commit=str(row["git_commit"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

    def _snapshot_payload(self) -> dict[str, Any]:
        return {
            "version": 2,
            "storage": "sqlite",
            "sqlite_path": str(self.path),
            "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "models": [entry.to_dict() for entry in self.entries()],
        }

    def export_snapshot(self) -> Path | None:
        if self.snapshot_path is None or _READ_ONLY.get():
            return None
        self.snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.snapshot_path.with_name(f"{self.snapshot_path.name}.{uuid4().hex}.tmp")
        try:
            with self._connect() as conn:
                conn.execute("begin immediate")
                payload = self._snapshot_payload()
                payload["strategy_lifecycle"] = {
                    "packages": [dict(row) for row in conn.execute("select * from strategy_packages")],
                    "aliases": [dict(row) for row in conn.execute("select * from strategy_aliases")],
                }
                tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
                tmp.replace(self.snapshot_path)
        finally:
            tmp.unlink(missing_ok=True)
        return self.snapshot_path

    def load(self) -> dict[str, Any]:
        return self._snapshot_payload()

    def save(self, data: dict[str, Any]) -> None:
        entries = [ModelEntry.from_dict(row) for row in data.get("models", [])]
        if len({entry.model_id for entry in entries}) != len(entries):
            raise ValueError("模型快照包含重复身份。")
        for entry in entries:
            self._validate_entry(entry, snapshot_import=True)
        with self._connect() as conn:
            conn.execute("begin immediate")
            existing = conn.execute("select * from models").fetchall()
            proposed = {entry.model_id: entry for entry in entries}
            for row in existing:
                old = self._row_to_entry(row)
                if old.stage in {"champion", "retired"} and old.model_id not in proposed:
                    raise ValueError("快照不能删除已发布或已归档模型。")
                if old.model_id in proposed:
                    self._guard_existing(old, proposed[old.model_id], published=self._published_compat(conn, old))
            conn.execute("delete from models")
            for entry in entries:
                self._write_entry(conn, entry)
        self.export_snapshot()

    @staticmethod
    def _guard_existing(old: ModelEntry, entry: ModelEntry, *, published: bool = False) -> None:
        if old.stage != entry.stage:
            raise ValueError("模型阶段必须通过生命周期切换，不能由 upsert/save 改写。")
        if old.stage in {"champion", "retired"} or published:
            before, after = old.to_dict(), entry.to_dict()
            for payload in (before, after):
                payload.pop("updated_at", None)
                payload.pop("created_at", None)
            if before != after:
                raise ValueError("已发布或已归档模型的身份与证据不可改写。")

    @staticmethod
    def _published_compat(conn: sqlite3.Connection, entry: ModelEntry) -> bool:
        """A package-published full strategy keeps an immutable candidate row."""
        if entry.kind != "expert_full_rag":
            return False
        rows = conn.execute("select distinct p.package_id, p.manifest_json from strategy_packages p join strategy_events e on e.package_id=p.package_id where e.channel='production' and e.action='activated'").fetchall()
        for row in rows:
            manifest = json.loads(row["manifest_json"])
            if manifest.get("run_id") == entry.run_id:
                if stable_hash(manifest) != row["package_id"]:
                    raise ValueError("已发布策略包摘要已经变化。")
                return True
        return False

    @staticmethod
    def _validate_entry(entry: ModelEntry, *, snapshot_import: bool = False) -> None:
        if entry.stage not in {"candidate", "validated", "champion", "retired"}:
            raise ValueError("无效的模型生命周期阶段。")
        if entry.kind == "rag_shadow_candidate" and entry.stage not in {"candidate", "retired"}:
            raise ValueError("RAG shadow registrations are limited to the research lifecycle")
        if entry.kind == "expert_full_rag" and entry.stage == "champion":
            if not snapshot_import:
                raise ValueError("全池 RAG 必须通过同口径前瞻收益比较切换生产版本。")
            from .expert_full_rag_release import verify_release

            verify_release(entry)
        if entry.kind == "rag_expert_fusion_120" and entry.stage in {"validated", "champion"}:
            from .rag_expert_fusion_release import verify_release

            verify_release(entry)

    def entries(self, *, kind: str | None = None, stage: ModelStage | None = None) -> list[ModelEntry]:
        sql = "select * from models"
        params: list[Any] = []
        clauses = []
        if kind:
            clauses.append("kind = ?")
            params.append(kind)
        if stage:
            clauses.append("stage = ?")
            params.append(stage)
        if clauses:
            sql += " where " + " and ".join(clauses)
        sql += " order by updated_at desc, created_at desc"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_entry(row) for row in rows]

    def upsert(
        self, entry: ModelEntry, *, write_snapshot: bool = True, _snapshot_import: bool = False,
    ) -> ModelEntry:
        self._validate_entry(entry, snapshot_import=_snapshot_import)
        now = datetime.now().astimezone().isoformat(timespec="seconds")
        if not entry.created_at:
            entry.created_at = now
        entry.updated_at = now
        with self._connect() as conn:
            conn.execute("begin immediate")
            row = conn.execute("select * from models where model_id=?", (entry.model_id,)).fetchone()
            if row is not None:
                old = self._row_to_entry(row)
                self._guard_existing(old, entry, published=self._published_compat(conn, old))
            self._write_entry(conn, entry)
        if write_snapshot:
            self.export_snapshot()
        return entry

    @staticmethod
    def _write_entry(conn: sqlite3.Connection, entry: ModelEntry) -> None:
        conn.execute(
                """
                insert into models (
                    model_id, name, kind, stage, run_id, model_path, report_path,
                    metrics_json, feature_columns_json, data_range_json, params_json,
                    git_commit, created_at, updated_at
                ) values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                on conflict(model_id) do update set
                    name=excluded.name,
                    kind=excluded.kind,
                    stage=excluded.stage,
                    run_id=excluded.run_id,
                    model_path=excluded.model_path,
                    report_path=excluded.report_path,
                    metrics_json=excluded.metrics_json,
                    feature_columns_json=excluded.feature_columns_json,
                    data_range_json=excluded.data_range_json,
                    params_json=excluded.params_json,
                    git_commit=excluded.git_commit,
                    updated_at=excluded.updated_at
                """,
                (
                    entry.model_id,
                    entry.name,
                    entry.kind,
                    entry.stage,
                    entry.run_id,
                    entry.model_path,
                    entry.report_path,
                    json.dumps(entry.metrics, ensure_ascii=False, sort_keys=True, default=str),
                    json.dumps(entry.feature_columns, ensure_ascii=False, default=str),
                    json.dumps(entry.data_range, ensure_ascii=False, sort_keys=True, default=str),
                    json.dumps(entry.params, ensure_ascii=False, sort_keys=True, default=str),
                    entry.git_commit,
                    entry.created_at,
                    entry.updated_at,
                ),
        )

    def register(
        self,
        *,
        name: str,
        kind: str,
        stage: ModelStage = "candidate",
        run_id: str = "",
        model_path: str | Path = "",
        report_path: str | Path = "",
        metrics: dict[str, Any] | None = None,
        feature_columns: list[str] | None = None,
        data_range: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        git_commit: str | None = None,
    ) -> ModelEntry:
        run_id = require_run_id(run_id, operation="model registry registration")
        model_id = stable_hash({"kind": kind, "name": name, "run_id": run_id, "model_path": str(model_path)})[:16]
        entry = ModelEntry(
            model_id=model_id,
            name=name,
            kind=kind,
            stage=stage,
            run_id=run_id,
            model_path=str(model_path),
            report_path=str(report_path),
            metrics=metrics or {},
            feature_columns=feature_columns or [],
            data_range=data_range or {},
            params=params or {},
            git_commit=git_commit or current_git_commit(),
        )
        return self.upsert(entry)

    def promote(self, model_id: str, stage: ModelStage = "champion", *, retire_existing: bool = True) -> ModelEntry:
        target = None
        now = datetime.now().astimezone().isoformat(timespec="seconds")
        if stage not in {"candidate", "validated", "champion", "retired"}:
            raise ValueError("无效的模型生命周期阶段。")
        with self._connect() as conn:
            conn.execute("begin immediate")
            row = conn.execute("select * from models where model_id = ?", (model_id,)).fetchone()
            if row is not None:
                target = self._row_to_entry(row)
            if target is None:
                raise KeyError(f"model_id not found: {model_id}")
            if target.kind in {"multimodal_expert", "expert_hybrid_tuned_fallback", "rag_expert_fusion_120"} and conn.execute(
                "select 1 from strategy_aliases where channel='production'"
            ).fetchone():
                raise ValueError("统一策略通道已启用；旧入口只能登记候选，发布或回滚须经策略生命周期。")
            if target.kind == "rag_shadow_candidate" and stage not in {"candidate", "retired"}:
                raise ValueError("RAG shadow registrations are limited to the research lifecycle")
            if target.kind == "rag_expert_fusion_120" and stage in {"validated", "champion"}:
                from .rag_expert_fusion_release import verify_release

                verify_release(target)
            if target.kind == "expert_full_rag" and (stage == "champion" or target.stage == "champion"):
                raise ValueError("全池 RAG 必须通过前瞻收益比较或受控回滚切换生产版本。")
            if retire_existing and stage == "champion":
                conn.execute(
                    "update models set stage = 'retired', updated_at = ? where kind = ? and stage = 'champion' and model_id <> ?",
                    (now, target.kind, model_id),
                )
            conn.execute("update models set stage = ?, updated_at = ? where model_id = ?", (stage, now, model_id))
        self.export_snapshot()
        promoted = self.entries(kind=target.kind, stage=stage)
        for entry in promoted:
            if entry.model_id == model_id:
                return entry
        raise KeyError(f"model_id not found after promotion: {model_id}")

    def replace_full_rag_champion(
        self, expected: dict[str, str | None], replacement_id: str | None,
    ) -> bool:
        """Replace the RAG champion only if the compared champions remain unchanged."""
        from .expert_full_rag_release import KIND, is_prospective, verify_release

        if KIND not in expected:
            raise ValueError("缺少全池 RAG 生产版本的预期状态。")
        now = datetime.now().astimezone().isoformat(timespec="seconds")
        with self._connect() as conn:
            # Acquire the write lock before checking the incumbent, even for a rollback.
            conn.execute("begin immediate")
            if conn.execute("select 1 from strategy_aliases where channel='production'").fetchone():
                raise ValueError("统一策略通道已启用；旧全池冠军切换必须转到策略生命周期。")
            for kind, model_id in expected.items():
                current = conn.execute(
                    "select model_id from models where kind = ? and stage = 'champion'", (kind,),
                ).fetchall()
                if [row["model_id"] for row in current] != ([] if model_id is None else [model_id]):
                    return False
            if replacement_id is not None:
                row = conn.execute(
                    "select * from models where kind = ? and model_id = ?", (KIND, replacement_id),
                ).fetchone()
                if row is None:
                    raise ValueError("全池 RAG 回退版本未登记。")
                replacement = self._row_to_entry(row)
                if not is_prospective(replacement):
                    raise ValueError("新全池 RAG 生产版本须有独立前瞻确认。")
                verify_release(replacement)
            conn.execute(
                "update models set stage = 'retired', updated_at = ? where kind = ? and stage = 'champion'",
                (now, KIND),
            )
            if replacement_id is not None:
                conn.execute(
                    "update models set stage = 'champion', updated_at = ? where kind = ? and model_id = ?",
                    (now, KIND, replacement_id),
                )
        self.export_snapshot()
        return True

    def champion(self, kind: str) -> ModelEntry | None:
        # After cutover these rows are historical records, never fallback signals.
        from .strategy_lifecycle import _v3_only

        with self._connect() as conn:
            if _v3_only(conn):
                return None
        champions = self.entries(kind=kind, stage="champion")
        return champions[0] if champions else None

    def find_by_name(self, kind: str, name: str, *, stage: ModelStage | None = None) -> ModelEntry | None:
        """Find the newest model with an exact name without changing lifecycle state."""

        matches = [entry for entry in self.entries(kind=kind, stage=stage) if entry.name == name]
        return matches[0] if matches else None


def default_registry() -> ModelRegistry:
    return ModelRegistry()


def register_candidate(**kwargs: Any) -> ModelEntry:
    kwargs.setdefault("stage", "candidate")
    return default_registry().register(**kwargs)


def promote_model(model_id: str, stage: ModelStage = "champion") -> ModelEntry:
    return default_registry().promote(model_id, stage=stage)
