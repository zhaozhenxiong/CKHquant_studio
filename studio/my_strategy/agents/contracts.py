"""Standard Agent input/output contracts."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

AgentStatus = Literal["success", "partial", "failed", "blocked", "abstain"]
SignalAction = Literal["buy", "hold", "sell", "reduce", "abstain"]


@dataclass
class AgentRequest:
    agent: str
    task_id: str
    run_id: str
    as_of_date: str
    inputs: dict[str, Any] = field(default_factory=dict)
    context: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AgentResult:
    agent: str
    task_id: str
    run_id: str
    status: AgentStatus
    summary: str = ""
    signal: SignalAction = "abstain"
    score: float = 0.0
    confidence: float = 0.0
    reason_codes: list[str] = field(default_factory=list)
    data_version: str = ""
    model_version: str = ""
    inputs: dict[str, Any] = field(default_factory=dict)
    outputs: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    risks: list[str] = field(default_factory=list)
    tests: list[str] = field(default_factory=list)
    artifacts: list[str] = field(default_factory=list)
    next_actions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def abstain(cls, *, agent: str, task_id: str, run_id: str, reason: str, as_signal: SignalAction = "abstain") -> "AgentResult":
        return cls(
            agent=agent,
            task_id=task_id,
            run_id=run_id,
            status="abstain",
            signal=as_signal,
            confidence=0.0,
            summary=reason,
            reason_codes=["ABSTAIN_LOW_CONFIDENCE"],
            risks=[reason],
        )


def normalize_agent_result(value: Any, *, agent: str, task_id: str, run_id: str) -> AgentResult:
    if isinstance(value, AgentResult):
        return value
    if isinstance(value, dict):
        return AgentResult(
            agent=str(value.get("agent") or agent),
            task_id=str(value.get("task_id") or task_id),
            run_id=str(value.get("run_id") or run_id),
            status=value.get("status", "success"),
            summary=str(value.get("summary", "")),
            signal=value.get("signal", value.get("action", "abstain")),
            score=float(value.get("score", 0.0) or 0.0),
            confidence=float(value.get("confidence", 0.0) or 0.0),
            reason_codes=list(value.get("reason_codes", [])),
            data_version=str(value.get("data_version", "")),
            model_version=str(value.get("model_version", "")),
            inputs=dict(value.get("inputs", {})),
            outputs=dict(value.get("outputs", {})),
            metrics=dict(value.get("metrics", {})),
            risks=list(value.get("risks", [])),
            tests=list(value.get("tests", [])),
            artifacts=list(value.get("artifacts", [])),
            next_actions=list(value.get("next_actions", [])),
        )
    raise TypeError(f"cannot normalize agent result: {type(value)!r}")
