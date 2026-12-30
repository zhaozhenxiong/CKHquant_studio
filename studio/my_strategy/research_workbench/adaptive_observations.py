"""Two additional prospective comparisons using the unchanged A18 execution protocol."""

from __future__ import annotations

from pathlib import Path

from my_strategy.core.run_context import create_run_context, stable_hash

from . import adaptive_forward as forward
from . import rotation_lab
from .runner import write_json

ADDITIONAL = ("A17", "KnnAdd")


def _engine(candidate):
    """Bind a fresh namespace so neither the original A18 globals nor its ledgers can change."""
    if candidate not in ADDITIONAL:
        raise ValueError("未登记的观察候选。")
    engine = rotation_lab._private(forward)
    engine.ARMS = ("base", candidate)

    def result(seal, records, evaluation):
        # The legacy result formatter addresses the challenger by its A18 key.
        # Alias it only in memory. Signals, ledgers and stored summaries retain the actual name.
        if evaluation is None:
            return forward._result(seal, records, None)
        arms = evaluation["summaries"]
        paired = {"base": arms["base"], "A18": arms[candidate]}
        summary = forward._result(seal, records, dict(evaluation, summaries=paired))
        summary["summaries"] = arms
        return summary

    engine._result = result
    return engine


def observe(ctx, source, scores, *, policy: str, period: int) -> dict:
    """Observe one published close for each pair. No historical catch-up or promotion."""
    observations = {"A18": forward.observe(ctx, source, scores, policy=policy, period=period)}
    for candidate in ADDITIONAL:
        pair = {
            "source_policy": policy,
            "candidate": candidate,
            "reference": "A0",
            "implementation": forward.inputs.sha(Path(__file__)),
            "protocol": forward.inputs.sha(Path(forward.__file__)),
        }
        identity = stable_hash(pair)
        # The legacy simulator stores the base leg at the same relative path in
        # every comparison. Isolate runs even when all three use the same close.
        child = create_run_context(
            task="adaptive-observe-" + candidate.lower(),
            as_of_date=source["as_of"],
            config={"pair": pair, "parent": ctx.run_id, "source": source, "research_only": True},
            data_version=stable_hash(source),
            seed=42,
        )
        row = _engine(candidate).observe(child, source, scores, policy=identity, period=period)
        row.update(candidate=candidate, reference="A0", observation_run=child.run_id)
        write_json(
            child.run_dir() / "status.json",
            {
                "status": "blocked" if row["status"] == "观察受阻" else "completed",
                "run_id": child.run_id,
                "parent": ctx.run_id,
                "research_only": True,
                "observation": row,
            },
        )
        observations[candidate] = row
    return observations
