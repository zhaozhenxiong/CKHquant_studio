"""Offline adapter run by the explicitly configured KCPredict interpreter."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import sys
import time


def _batch(request: dict, index: int, device: str) -> dict:
    import pandas as pd
    from kcpredict.prediction import predict

    frame = pd.DataFrame(request["history"]).assign(
        symbol=request["symbol"], source="sina_unadjusted_v1", has_trade_price=1,
    )
    frame.attrs.update(price_basis="unadjusted", volume_unit="shares", amount_unit="CNY")
    params = dict(request["parameters"], device=device, samples=128,
                  seed=request["parameters"]["seed"] + index)
    return predict(
        frame, request["future_dates"], symbol=request["symbol"], as_of=request["as_of"],
        calendar_identity=request["calendar"], calendar_verified=True, **params,
    )


def _predict(request: dict) -> dict:
    import numpy as np
    import torch
    from kcpredict.prediction import summarize_samples

    params = request["parameters"]
    if params["samples"] == 128:
        return _batch(request, 0, params["device"])
    started = time.monotonic()
    count = params["samples"] // 128
    # Torch seed and model caches are process-wide. Isolate the second GPU.
    if torch.cuda.device_count() >= 2:
        with ProcessPoolExecutor(max_workers=1) as pool:
            other = [pool.submit(_batch, request, i, "cuda:1") for i in range(1, count, 2)]
            local = [_batch(request, i, "cuda:0") for i in range(0, count, 2)]
            batches = [item for pair in zip(local, (f.result() for f in other), strict=True) for item in pair]
    else:
        batches = [_batch(request, i, "cuda:0") for i in range(count)]
    result = batches[0]
    identity = result["identity"]
    proof = []
    for i, batch in enumerate(batches):
        other = batch["identity"]
        if (any(other[key] != identity[key] for key in ("assets", "input", "source", "calendar", "future_dates"))
                or not all(batch["quality"][field] for field in
                           ("calendar_verified", "input_contract_verified", "source_verified"))
                or len(batch["samples"]) != 128 or other["parameters"]["seed"] != params["seed"] + i):
            raise ValueError("Kronos 批次输入、来源或采样参数不同。")
        proof.append({"cache_key": batch["cache_key"], "parameters": other["parameters"],
                      "execution": batch["resource"]["execution"]})
    samples = [path for batch in batches for path in batch["samples"]]
    combined = summarize_samples(np.asarray(samples, dtype=float), request["future_dates"], result["input"]["last_close"])
    combined["quality"].update(calendar_verified=True, input_contract_verified=True, source_verified=True)
    devices = ", ".join(dict.fromkeys(item["parameters"]["device"] for item in proof))
    identity.update(parameters={**identity["parameters"], "samples": len(samples), "device": devices}, batches=proof)
    result.update(combined, samples=samples, resource={"actual_device": devices, "batches": proof,
                  "elapsed_seconds": time.monotonic() - started, "model_training_started": False},
                  cache_key=sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest())
    return result


def main() -> int:
    try:
        request = json.load(sys.stdin.buffer)
        result = [_predict(item) for item in request] if isinstance(request, list) else _predict(request)
        sys.stdout.buffer.write(json.dumps(result, ensure_ascii=False, allow_nan=False).encode("utf-8"))
        return 0
    except (ImportError, OSError, RuntimeError, TypeError, ValueError) as error:
        sys.stderr.buffer.write(str(error).encode("utf-8", errors="replace"))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
