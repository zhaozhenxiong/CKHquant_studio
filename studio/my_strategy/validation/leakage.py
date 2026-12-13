"""Future-function and validation leakage checks."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

import pandas as pd


@dataclass
class LeakageIssue:
    code: str
    message: str
    severity: str = "error"

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "message": self.message, "severity": self.severity}


def validate_time_split(
    *,
    train_end: str,
    valid_end: str,
    data_end: str | None = None,
) -> dict[str, Any]:
    issues: list[LeakageIssue] = []
    values = {"train_end": train_end, "valid_end": valid_end}
    if data_end is not None:
        values["data_end"] = data_end
    parsed = {name: pd.to_datetime(value, errors="coerce", utc=True) for name, value in values.items()}
    for name, value in parsed.items():
        if not isinstance(value, pd.Timestamp) or pd.isna(value):
            issues.append(LeakageIssue("INVALID_SPLIT_DATE", f"{name} must be a valid date"))
    if issues:
        return {"ok": False, "issues": [issue.to_dict() for issue in issues]}
    train_ts, valid_ts = parsed["train_end"], parsed["valid_end"]
    if train_ts >= valid_ts:
        issues.append(LeakageIssue("TRAIN_VALID_OVERLAP", "train_end must be earlier than valid_end"))
    if data_end is not None:
        data_ts = parsed["data_end"]
        if valid_ts > data_ts:
            issues.append(LeakageIssue("VALID_AFTER_DATA_END", "valid_end is after data_end"))
    return {"ok": not issues, "issues": [issue.to_dict() for issue in issues]}


def validate_feature_label_timing(
    frame: pd.DataFrame,
    *,
    date_col: str = "date",
    label_horizon_days: int | None = None,
    feature_available_col: str | None = None,
    label_end_col: str | None = None,
) -> dict[str, Any]:
    issues: list[LeakageIssue] = []
    required = [column for column in (date_col, feature_available_col, label_end_col) if column]
    for column in required:
        if column not in frame.columns:
            issues.append(LeakageIssue("MISSING_TIMING_COLUMN", f"missing {column}"))
    if frame.empty:
        issues.append(LeakageIssue("EMPTY_TIMING_DATA", "no rows supplied for timing validation"))
    if issues:
        return {"ok": False, "issues": [issue.to_dict() for issue in issues]}
    parsed = {column: pd.to_datetime(frame[column], errors="coerce", utc=True) for column in required}
    for column, values in parsed.items():
        if values.isna().any():
            issues.append(LeakageIssue("INVALID_TIMING_DATE", f"{column} contains invalid or missing timestamps"))
    dates = parsed[date_col]
    if feature_available_col:
        available = parsed[feature_available_col]
        if (available > dates).any():
            issues.append(LeakageIssue("FEATURE_AVAILABLE_AFTER_SIGNAL", "feature availability is after signal date"))
    if label_end_col:
        label_end = parsed[label_end_col]
        if (label_end <= dates).any():
            issues.append(LeakageIssue("LABEL_NOT_FORWARD", "label end date must be after feature date"))
    if label_horizon_days is not None and label_horizon_days <= 0:
        issues.append(LeakageIssue("INVALID_LABEL_HORIZON", "label horizon must be positive"))
    if dates.is_monotonic_increasing is False:
        issues.append(LeakageIssue("DATES_NOT_SORTED", "dates are not sorted", severity="warning"))
    return {"ok": not any(issue.severity == "error" for issue in issues), "issues": [issue.to_dict() for issue in issues]}


def validate_feature_columns_no_lookahead(
    feature_columns: list[str],
    *,
    label_columns: list[str] | None = None,
    allowed_future_columns: list[str] | None = None,
) -> dict[str, Any]:
    labels = {str(item).strip().lower() for item in (label_columns or []) if str(item).strip()}
    allowed = {str(item).strip().lower() for item in (allowed_future_columns or [])}
    future_tokens = ("future_", "next_", "lead_", "forward_", "tomorrow")
    issues: list[LeakageIssue] = []
    for column in feature_columns:
        name = str(column).strip()
        lower = name.lower()
        if lower in labels:
            issues.append(LeakageIssue("LABEL_IN_FEATURES", f"label column cannot be a feature: {name}"))
            continue
        if lower in allowed:
            continue
        if any(token in lower for token in future_tokens):
            issues.append(
                LeakageIssue(
                    "FUTURE_NAMED_FEATURE",
                    f"feature column appears to contain future information: {name}",
                )
            )
    return {"ok": not issues, "issues": [issue.to_dict() for issue in issues], "checked": len(feature_columns)}


def label_end_dates(frame: pd.DataFrame, label_column: str) -> pd.Series:
    """Return observed label exit dates, preserving unknown exits as NaT.

    Legacy datasets without an explicit label_end require a label suffix such
    as _5d and a separate, ordered trading history for every stock.
    """
    if "label_end" in frame:
        ends = pd.to_datetime(frame["label_end"], errors="coerce")
        if (frame["label_end"].notna() & ends.isna()).any():
            raise ValueError("training label_end contains invalid dates")
        return ends
    match = re.search(r"_(\d+)d$", label_column)
    if match is None or int(match[1]) <= 0 or not {"stock", "date"}.issubset(frame.columns):
        raise ValueError("training requires explicit label_end dates or a dated per-stock forward label")
    dates = pd.to_datetime(frame["date"], errors="coerce")
    if dates.isna().any() or frame.duplicated(["stock", "date"]).any():
        raise ValueError("training history contains invalid or duplicate stock dates")
    ordered = frame.assign(date=dates).sort_values(["stock", "date"])
    return ordered.groupby("stock", sort=False)["date"].shift(-int(match[1])).reindex(frame.index)


def purged_time_masks(
    frame: pd.DataFrame, *, train_end: str, valid_end: str,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Split by signal date and keep labels strictly before the next split."""
    split = validate_time_split(train_end=train_end, valid_end=valid_end)
    if not split["ok"]:
        raise ValueError(f"invalid time split: {split['issues']}")
    if not {"date", "label_end"}.issubset(frame.columns):
        raise ValueError("purged splitting requires date and label_end")
    dates = pd.to_datetime(frame["date"], errors="coerce", utc=True)
    ends = pd.to_datetime(frame["label_end"], errors="coerce", utc=True)
    if dates.isna().any() or (ends.notna() & ends.le(dates)).any():
        raise ValueError("training contains invalid signal dates or label endpoints")
    first, second = pd.to_datetime([train_end, valid_end], utc=True)
    validation_start = dates.loc[dates.gt(first)].min()
    test_start = dates.loc[dates.gt(second)].min()
    train = dates.le(first) & ends.notna() & ends.lt(validation_start)
    valid = dates.gt(first) & dates.le(second) & ends.notna()
    if pd.notna(test_start):
        valid &= ends.lt(test_start)
    test = dates.gt(second) & ends.notna()
    return train, valid, test
