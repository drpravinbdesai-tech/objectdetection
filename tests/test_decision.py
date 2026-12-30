from __future__ import annotations

from objectdetection.config import DecisionConfig
from objectdetection.decision import decide_item

CFG = DecisionConfig(
    sugar_class="sugar_bag",
    wrong_class="wrong_item",
    empty_class="empty_belt",
    sugar_min_prob=0.85,
    sugar_min_margin=0.30,
    empty_min_prob=0.70,
    min_luma=35.0,
    max_luma=225.0,
)


def test_accepts_clear_sugar_bag() -> None:
    res = decide_item(
        {"sugar_bag": 0.94, "wrong_item": 0.04, "empty_belt": 0.02},
        CFG,
        mean_luma=120.0,
    )
    assert res.verdict == "SUGAR_BAG"
    assert res.increment_sugar_count is True
    assert res.trigger_wrong_alarm is False


def test_flags_explicit_wrong_item() -> None:
    res = decide_item(
        {"sugar_bag": 0.05, "wrong_item": 0.91, "empty_belt": 0.04},
        CFG,
        mean_luma=120.0,
    )
    assert res.verdict == "WRONG_ITEM"
    assert res.label == "wrong_item"
    assert res.increment_sugar_count is False
    assert res.trigger_wrong_alarm is True


def test_rejects_ambiguous_or_unseen_object_as_wrong_item() -> None:
    # Unseen wrong item where sugar_bag is highest but below 0.85 confidence.
    res = decide_item(
        {"sugar_bag": 0.62, "wrong_item": 0.30, "empty_belt": 0.08},
        CFG,
        mean_luma=130.0,
    )
    assert res.verdict == "WRONG_ITEM"
    assert res.label == "unknown"
    assert res.increment_sugar_count is False


def test_ignores_empty_belt_trigger() -> None:
    res = decide_item(
        {"sugar_bag": 0.10, "wrong_item": 0.08, "empty_belt": 0.82},
        CFG,
        mean_luma=110.0,
    )
    assert res.verdict == "EMPTY_TRIGGER"
    assert res.increment_sugar_count is False
    assert res.trigger_wrong_alarm is False


def test_flags_dark_and_overexposed_frames_as_check_item() -> None:
    dark = decide_item(
        {"sugar_bag": 0.99, "wrong_item": 0.01, "empty_belt": 0.0}, CFG, mean_luma=10.0
    )
    bright = decide_item(
        {"sugar_bag": 0.99, "wrong_item": 0.01, "empty_belt": 0.0}, CFG, mean_luma=245.0
    )
    assert dark.verdict == "CHECK_ITEM"
    assert bright.verdict == "CHECK_ITEM"
    assert dark.increment_sugar_count is False
