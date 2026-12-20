"""Known-value tests for descriptive statistics and rule-based findings."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from imgstats.describe import (
    class_balance,
    class_summary,
    describe_frame,
    prioritised_findings,
    rule_based_findings,
    split_balance,
    zscore_outliers,
)


def test_describe_frame_known_values() -> None:
    frame = pd.DataFrame({"value": [1.0, 2.0, 3.0, 4.0, 100.0]})
    table = describe_frame(frame, ["value"]).iloc[0]
    assert table["count"] == 5
    assert table["mean"] == pytest.approx(22.0)
    assert table["median"] == pytest.approx(3.0)
    assert table["q1"] == pytest.approx(2.0)
    assert table["q3"] == pytest.approx(4.0)
    assert table["iqr"] == pytest.approx(2.0)
    assert table["skew"] > 1.0
    assert table["max"] == 100.0


def test_describe_handles_missing_values() -> None:
    frame = pd.DataFrame({"value": [1.0, np.nan, 3.0]})
    table = describe_frame(frame, ["value"]).iloc[0]
    assert table["missing"] == 1
    assert table["count"] == 2
    assert table["mean"] == pytest.approx(2.0)


def test_class_summary_uses_group_statistics(feature_frame: pd.DataFrame) -> None:
    table = class_summary(feature_frame, ["brightness"])
    cat = table.loc[table["label"] == "cat"].iloc[0]
    dog = table.loc[table["label"] == "dog"].iloc[0]
    assert cat["count"] == 6
    assert cat["median"] == pytest.approx(100.0)
    assert dog["count"] == 2
    assert dog["median"] == pytest.approx(141.0)


def test_class_balance_ratio(feature_frame: pd.DataFrame) -> None:
    balance = class_balance(feature_frame)
    assert balance.iloc[0]["label"] == "cat"
    assert balance.iloc[0]["count"] == 6
    assert balance.iloc[0]["share"] == pytest.approx(0.75)
    assert balance.iloc[1]["ratio_to_largest"] == pytest.approx(2 / 6)


def test_split_balance_rows_sum_to_counts(feature_frame: pd.DataFrame) -> None:
    table = split_balance(feature_frame)
    assert int(table[["cat", "dog"]].to_numpy().sum()) == len(feature_frame)


def test_zscore_flags_the_extreme_value() -> None:
    frame = pd.DataFrame(
        {
            "file": [f"image_{index}.png" for index in range(21)],
            "label": ["cat"] * 21,
            "brightness": [100.0] * 20 + [160.0],
        }
    )
    outliers = zscore_outliers(frame, "brightness", threshold=2.0)
    assert len(outliers) == 1
    assert outliers.iloc[0]["brightness"] == 160.0
    assert outliers.iloc[0]["z"] > 2.0


def test_zscore_constant_column_returns_empty() -> None:
    frame = pd.DataFrame({"file": ["a.png"], "label": ["cat"], "brightness": [5.0]})
    assert zscore_outliers(frame, "brightness").empty


def test_findings_report_imbalance_and_brightness_shift(feature_frame: pd.DataFrame) -> None:
    extra_cats = feature_frame.loc[feature_frame["label"] == "cat"].head(2)
    imbalanced = pd.concat([feature_frame, extra_cats], ignore_index=True)
    findings = rule_based_findings(imbalanced)
    by_id = {finding["id"]: finding for finding in findings}
    assert len(findings) >= 7
    assert by_id["class_balance"]["severity"] == "warning"
    assert by_id["brightness_shift"]["severity"] == "warning"
    assert "8 images" in by_id["class_balance"]["evidence"]
    for finding in findings:
        assert finding["observation"]
        assert finding["action"]
        assert finding["severity"] in {"info", "warning"}


def test_findings_respect_custom_threshold(feature_frame: pd.DataFrame) -> None:
    findings = rule_based_findings(feature_frame, {"imbalance_ratio": 10.0})
    by_id = {finding["id"]: finding for finding in findings}
    assert by_id["class_balance"]["severity"] == "info"


def test_prioritised_findings_put_warnings_first(feature_frame: pd.DataFrame) -> None:
    findings = rule_based_findings(feature_frame)
    top = prioritised_findings(findings, count=3)
    assert len(top) == 3
    assert top[0]["severity"] == "warning"
    severities = [finding["severity"] for finding in top]
    assert severities == sorted(severities, key=lambda value: 0 if value == "warning" else 1)


def test_empty_frame_rejected() -> None:
    with pytest.raises(ValueError):
        rule_based_findings(pd.DataFrame())
