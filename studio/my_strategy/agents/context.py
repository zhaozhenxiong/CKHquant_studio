"""Agent context helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from my_strategy.core.run_context import RunContext


@dataclass
class AgentContext:
    run: RunContext
    task_id: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def run_id(self) -> str:
        return self.run.run_id

    @property
    def as_of_date(self) -> str:
        return self.run.as_of_date

    def to_dict(self) -> dict[str, Any]:
        return {
            "run": self.run.to_dict(),
            "task_id": self.task_id,
            "metadata": self.metadata,
        }
