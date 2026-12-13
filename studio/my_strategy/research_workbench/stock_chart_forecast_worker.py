"""Offline adapter run by the explicitly configured KCPredict interpreter."""

from __future__ import annotations

import json
import sys


def main() -> int:
    try:
        import pandas as pd
        from kcpredict.prediction import predict

        request = json.load(sys.stdin.buffer)
        frame = pd.DataFrame(request["history"]).assign(
            symbol=request["symbol"], source="sina_unadjusted_v1", has_trade_price=1,
        )
        # The caller verifies the sealed Sina KLC manifests and raw units before
        # using this provider's name from KCPredict's input vocabulary.
        frame.attrs.update(price_basis="unadjusted", volume_unit="shares", amount_unit="CNY")
        result = predict(
            frame, request["future_dates"], symbol=request["symbol"], as_of=request["as_of"],
            calendar_identity=request["calendar"], calendar_verified=True, **request["parameters"],
        )
        sys.stdout.buffer.write(json.dumps(result, ensure_ascii=False, allow_nan=False).encode("utf-8"))
        return 0
    except (ImportError, OSError, RuntimeError, TypeError, ValueError) as error:
        sys.stderr.buffer.write(str(error).encode("utf-8", errors="replace"))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
