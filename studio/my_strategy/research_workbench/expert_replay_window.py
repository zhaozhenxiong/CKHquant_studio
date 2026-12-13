"""Resolve the observation window of a completed replay from its account ledger."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from . import expert_replay as replay


@dataclass(frozen=True)
class ReplayWindow:
    requested_start: str
    requested_end: str
    sessions: tuple[str, ...]
    ledger_dates: tuple[str, ...]

    @property
    def start(self) -> str:
        return self.sessions[0]

    @property
    def end(self) -> str:
        return self.sessions[-1]

    def describe(self) -> dict:
        return {
            "requested_range": {"start": self.requested_start, "end": self.requested_end},
            "effective_range": {"start": self.start, "end": self.end},
            "ledger_scope": {"start": self.ledger_dates[0], "end": self.ledger_dates[-1],
                             "sessions": len(self.ledger_dates)},
        }


def from_daily(report: dict, dates: Iterable[str]) -> ReplayWindow:
    days = tuple(sorted(replay._day(day) for day in dates))
    if not days or len(days) != len(set(days)):
        raise ValueError("封存日账本缺少有效日期或含重复交易日。")
    scope = report.get("ledger_scope")
    if scope and report.get("mode") == "expert_portfolio" and (
        scope.get("start") != days[0] or scope.get("end") != days[-1] or scope.get("sessions") != len(days)
    ):
        raise ValueError("封存日账本与记录的完整区间不一致。")
    coverage, source, window = (report.get(key) or {} for key in ("coverage", "source", "window"))
    start = replay._day(coverage.get("requested_start") or source.get("start") or window.get("start") or days[0])
    end = replay._day(coverage.get("requested_end") or source.get("end") or window.get("end") or days[-1])
    selected = tuple(day for day in days if start <= day <= end)
    if not selected:
        raise ValueError("请求区间内没有已封存的账户交易日。")
    return ReplayWindow(start, end, selected, days)


def resolve(root: Path, report: dict, account: str = "full_pool") -> ReplayWindow:
    from .expert_replay_archive import read_ledger

    daily = read_ledger(root, report, account, "daily")
    return from_daily(report, daily["date"])
