"""Combine L0-L3 into BrowseVis-Score (0–100 scale)."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_weights() -> dict:
    for path in (ROOT / "config" / "eval.yaml", Path(__file__).resolve().parent / "eval_config.yaml"):
        if path.exists():
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            w = data.get("score_weights")
            if w:
                return w
    return {"data": 0.35, "structure": 0.25, "vlm": 0.40}


def aggregate_score(
    *,
    pass_execute: bool,
    data_score: float,
    structure_score: float,
    vlm_score: float,
    skip_data: bool = False,
) -> dict:
    """All component scores are on 0–100 scale.

    When pass_execute is False, L1–L3 and BrowseVis_score are all zero for the item.
    When skip_data is True (oracle / L1 skipped), renormalize structure+vlm weights.
    """
    weights = load_weights()
    if not pass_execute:
        data_score = 0.0
        structure_score = 0.0
        vlm_score = 0.0
    components = {
        "data": None if skip_data else data_score,
        "structure": structure_score,
        "vlm": vlm_score,
    }
    if not pass_execute:
        if skip_data:
            components["data"] = None
        else:
            components["data"] = data_score
        return {
            "BrowseVis_score": 0.0,
            "components": components,
            "weights": weights,
            "zeroed_by_execute": True,
            **({"skipped_l1": True} if skip_data else {}),
        }
    if skip_data:
        w_s = float(weights["structure"])
        w_v = float(weights["vlm"])
        norm = w_s + w_v
        total = (w_s / norm) * structure_score + (w_v / norm) * vlm_score
        return {
            "BrowseVis_score": round(total, 4),
            "components": components,
            "weights": weights,
            "effective_weights": {
                "structure": round(w_s / norm, 6),
                "vlm": round(w_v / norm, 6),
            },
            "skipped_l1": True,
            "zeroed_by_execute": False,
        }
    total = (
        weights["data"] * data_score
        + weights["structure"] * structure_score
        + weights["vlm"] * vlm_score
    )
    return {
        "BrowseVis_score": round(total, 4),
        "components": components,
        "weights": weights,
        "zeroed_by_execute": False,
    }
