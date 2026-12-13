"""Trading cost model."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from my_strategy.execution.order import OrderSide


@dataclass(frozen=True)
class CostModel:
    commission: float = 0.0003
    stamp_tax: float = 0.0005
    slippage: float = 0.0005
    min_commission: float = 5.0

    def __post_init__(self) -> None:
        for name in ("commission", "stamp_tax", "slippage", "min_commission"):
            value = float(getattr(self, name))
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.slippage >= 1:
            raise ValueError("slippage must be below one")

    def execution_price(self, side: OrderSide, reference_price: float) -> float:
        if side not in {"BUY", "SELL"} or not isfinite(float(reference_price)) or reference_price <= 0:
            raise ValueError("execution price requires BUY or SELL and a finite positive reference price")
        if side == "BUY":
            return float(reference_price) * (1 + self.slippage)
        return float(reference_price) * (1 - self.slippage)

    def fees(self, side: OrderSide, notional: float) -> float:
        if side not in {"BUY", "SELL"} or not isfinite(float(notional)) or notional < 0:
            raise ValueError("fees require BUY or SELL and a finite nonnegative notional")
        commission_fee = max(float(notional) * self.commission, self.min_commission)
        tax = float(notional) * self.stamp_tax if side == "SELL" else 0.0
        return commission_fee + tax
