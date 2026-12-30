"""Conveyor item classification decision engine.

Mirrors the exact rules implemented in firmware/esp32_s3_cam/decision_rules.h so
offline evaluation and CI gates match standalone ESP32-S3-CAM runtime behavior.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from objectdetection.config import DecisionConfig

Verdict = Literal["SUGAR_BAG", "WRONG_ITEM", "EMPTY_TRIGGER", "CHECK_ITEM"]


@dataclass(frozen=True)
class DecisionResult:
    verdict: Verdict
    label: str
    confidence: float
    margin: float
    reason: str

    @property
    def increment_sugar_count(self) -> bool:
        return self.verdict == "SUGAR_BAG"

    @property
    def trigger_wrong_alarm(self) -> bool:
        return self.verdict == "WRONG_ITEM"


def decide_item(
    probs: dict[str, float],
    cfg: DecisionConfig,
    *,
    mean_luma: float | None = None,
) -> DecisionResult:
    """Apply open-set safety rules to class probabilities for one triggered frame.

    Rules (in order):
    1. Reject frames outside brightness bounds as ``CHECK_ITEM``.
    2. Ignore false IR triggers classified as ``empty_belt``.
    3. Count ``SUGAR_BAG`` only when ``p(sugar) >= sugar_min_prob`` AND
       ``p(sugar) - max_other >= sugar_min_margin``.
    4. Treat everything else (explicit wrong item or low-confidence/unseen object)
       as ``WRONG_ITEM`` so wrong items are never silently counted as sugar.
    """
    if mean_luma is not None and (mean_luma < cfg.min_luma or mean_luma > cfg.max_luma):
        return DecisionResult(
            verdict="CHECK_ITEM",
            label="lighting_error",
            confidence=0.0,
            margin=0.0,
            reason=f"Frame luma {mean_luma:.1f} outside [{cfg.min_luma:.1f}, {cfg.max_luma:.1f}]",
        )

    p_sugar = float(probs.get(cfg.sugar_class, 0.0))
    p_wrong = float(probs.get(cfg.wrong_class, 0.0))
    p_empty = float(probs.get(cfg.empty_class, 0.0))

    if p_empty >= cfg.empty_min_prob and p_empty > p_sugar and p_empty > p_wrong:
        margin = p_empty - max(p_sugar, p_wrong)
        return DecisionResult(
            verdict="EMPTY_TRIGGER",
            label=cfg.empty_class,
            confidence=p_empty,
            margin=margin,
            reason="Empty conveyor belt detected",
        )

    sugar_margin = p_sugar - max(p_wrong, p_empty)
    if p_sugar >= cfg.sugar_min_prob and sugar_margin >= cfg.sugar_min_margin:
        return DecisionResult(
            verdict="SUGAR_BAG",
            label=cfg.sugar_class,
            confidence=p_sugar,
            margin=sugar_margin,
            reason="Valid sugar bag above confidence and margin thresholds",
        )

    if p_wrong >= p_sugar and p_wrong >= p_empty:
        return DecisionResult(
            verdict="WRONG_ITEM",
            label=cfg.wrong_class,
            confidence=p_wrong,
            margin=p_wrong - max(p_sugar, p_empty),
            reason="Non-sugar item detected",
        )

    return DecisionResult(
        verdict="WRONG_ITEM",
        label="unknown",
        confidence=max(p_sugar, p_wrong, p_empty),
        margin=sugar_margin,
        reason="Low confidence or insufficient margin; safely flagged as WRONG_ITEM",
    )
