"""Agent that turns point-in-time external market features into one signal."""

from __future__ import annotations

import pandas as pd

from .base_agent import AgentSignal, BaseAgent, clamp


class MarketSentimentAgent(BaseAgent):
    def __init__(
        self,
        weight: float = 0.10,
        score_column: str = "external_sentiment_score",
        confidence_column: str = "external_sentiment_confidence",
        min_confidence: float = 0.35,
        buy_threshold: float = 0.30,
        sell_threshold: float = -0.30,
        enabled: bool = True,
    ):
        super().__init__("MarketSentimentAgent", weight, enabled)
        self.score_column = score_column
        self.confidence_column = confidence_column
        self.min_confidence = max(0.0, min(float(min_confidence), 1.0))
        self.buy_threshold = float(buy_threshold)
        self.sell_threshold = float(sell_threshold)

    def run(self, row, context=None) -> AgentSignal:
        raw_score = clamp(_safe_number(row.get(self.score_column), 0.0))
        confidence = max(0.0, min(_safe_number(row.get(self.confidence_column), 0.0), 1.0))
        status = str(row.get("external_sentiment_status", "unavailable") or "unavailable")
        available = status in {"ok", "partial"} and confidence >= self.min_confidence
        contribution = raw_score if available else 0.0
        if contribution >= self.buy_threshold:
            action = "buy"
        elif contribution <= self.sell_threshold:
            action = "sell"
        else:
            action = "hold"
        reason = str(row.get("external_sentiment_reason", "external market cache unavailable"))
        if not available:
            reason = f"{reason}; skipped due to status={status}, confidence={confidence:.2f}"
        return AgentSignal(
            self.name,
            contribution,
            confidence,
            action,
            reason,
            {
                "sentiment_score": raw_score,
                "sentiment_score_signal": contribution,
                "sentiment_confidence": confidence,
                "sentiment_action": action,
                "sentiment_status": status,
                "sentiment_asof": str(row.get("external_sentiment_asof", "") or ""),
                "sentiment_reason": reason,
                "sentiment_components": str(row.get("external_sentiment_components", "{}") or "{}"),
                "available": available,
            },
        )


def _safe_number(value, default: float) -> float:
    if pd.isna(value):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default
