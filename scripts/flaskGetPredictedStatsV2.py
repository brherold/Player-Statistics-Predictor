"""Skill-model V2 prediction path for the Player Stat Predictor page.

The active model artifacts are in Models-NoD-v2:
  * 12 targets x 5 positions (PG, SG, SF, PF, C)
  * selected skill/physical features only
  * no players_skills.Pos as a predictor
  * no prior-season outcome features

Legacy Models-NoD and scripts/flaskGetPredictedStats.py remain intact.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scripts.pygetPlayerSkills import flask_get_player_info

MODEL_DIR = Path(__file__).resolve().parent.parent / "Models-NoD-v2"
MODEL_VERSION = "Skills V2 (Rim% & Mid%) + Legacy Models"
POSITIONS = ("PG", "SG", "SF", "PF", "C")

STAT_TOOLTIPS = {
    "OPM+": "Legacy offensive plus-minus prediction.",
    "DPM+": "Legacy defensive plus-minus prediction.",
    "EPM+": "Legacy estimated plus-minus prediction.",
}


def percentile_to_rgb(percentile: float) -> str:
    p = max(0.0, min(100.0, float(percentile)))
    if p <= 50:
        t = p / 50.0
        r = int(255 + (70 - 255) * t)
        g = int(50 + (70 - 50) * t)
        b = int(50 + (75 - 50) * t)
    else:
        t = (p - 50.0) / 50.0
        r = int(70 + (0 - 70) * t)
        g = int(70 + (200 - 70) * t)
        b = int(75 + (100 - 75) * t)
    return f"rgb({r},{g},{b})"


@lru_cache(maxsize=None)
def _load_artifact(target_key: str, position: str) -> dict:
    path = MODEL_DIR / f"{target_key}_{position}.pkl"
    if not path.exists():
        raise FileNotFoundError(f"V2 model not found: {path}")
    return joblib.load(path)


def _inverse_transform(values: np.ndarray, transform: str, clip: list[float]) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if transform == "raw":
        decoded = values
    elif transform == "logit":
        decoded = 1.0 / (1.0 + np.exp(-np.clip(values, -20.0, 20.0)))
    elif transform == "log1p":
        decoded = np.expm1(np.clip(values, -20.0, 20.0))
    else:
        raise ValueError(f"Unsupported model transform: {transform}")
    return np.clip(decoded, float(clip[0]), float(clip[1]))


def _predict_value(artifact: dict, player_df: pd.DataFrame) -> float:
    features = artifact["features"]
    X = (
        player_df.reindex(columns=features, fill_value=0)
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0.0)
    )
    raw = artifact["model"].predict(X)
    pred = _inverse_transform(raw, artifact["transform"], artifact["clip"])
    return float(pred[0])


def _percentile(artifact: dict, prediction: float, lower_is_better: bool) -> int:
    reference = artifact.get("reference_predictions")
    if reference is None or len(reference) == 0:
        return 50
    ref = np.asarray(reference, dtype=float)
    pct = float(np.searchsorted(ref, prediction, side="left")) / len(ref) * 100.0
    if lower_is_better:
        pct = 100.0 - pct
    return int(round(max(0.0, min(100.0, pct))))


def _stat_payload(artifact: dict, prediction: float, scale_percent: bool, lower_is_better: bool) -> dict:
    display_value = prediction * 100.0 if scale_percent else prediction
    pct = _percentile(artifact, prediction, lower_is_better)
    return {
        "value": float(format(display_value, ".1f")),
        "percentile": pct,
        "color": percentile_to_rgb(pct),
    }


def _legacy_prediction(
    player_df: pd.DataFrame,
    model_name: str,
    *,
    percent: bool = False,
    opposite_comparison: bool = False,
    allow_negative: bool = False,
    is_bpm: bool = False,
) -> tuple[dict, dict]:
    """Run one legacy Models-NoD card and return its formatted + raw result."""
    from scripts.flaskGetPredictedStats import (
        format_stat,
        load_model_components,
        preprocess_and_predict,
    )

    scaler, pca, model, expected_columns, avg_pred, df = load_model_components(model_name)
    raw = preprocess_and_predict(
        df,
        player_df,
        scaler,
        pca,
        model,
        expected_columns,
        avg_pred,
        allow_negative=allow_negative,
        is_bpm=is_bpm,
        opposite_comparison=opposite_comparison,
    )
    return raw, format_stat(raw, percent=percent)


def _legacy_non_shooting_stats(player_df: pd.DataFrame, position: str) -> dict:
    """Legacy Models-NoD cards retained on the active Player Predictor page.

    Fin%, IS%, and the old Mid% card are intentionally omitted: the page
    replaces those with the Skills V2 Rim% and Mid% cards.
    """
    predicted: dict[str, dict] = {}

    for label, model_name, percent, opposite in (
        ("3PT%", "3P", True, False),
        ("FT%", "FT", True, False),
        ("Reb", f"RebP_{position}", False, False),
        ("Ast", f"Ast_{position}", False, False),
        ("Stl", f"Stl_{position}", False, False),
        ("Blk", f"Blk_{position}", False, False),
        ("FD", f"FD_{position}", False, False),
        ("Ast/TO", f"AST-TO_{position}", False, False),
        ("O2%", f"2OF%_{position}", True, True),
        ("O3%", "3OF%", True, True),
    ):
        _, formatted = _legacy_prediction(
            player_df,
            model_name,
            percent=percent,
            opposite_comparison=opposite,
        )
        predicted[label] = formatted

    # Legacy plus-minus cards are kept on the page too.
    for label, model_name in (
        ("OPM+", f"OPM+_{position}"),
        ("DPM+", f"DPM+_{position}"),
    ):
        _, formatted = _legacy_prediction(
            player_df,
            model_name,
            allow_negative=True,
            is_bpm=True,
        )
        predicted[label] = formatted

    # EPM+ uses the legacy EPM+ percentile/color with OPM+ + DPM+ prediction,
    # matching the original predictor page.
    _, epm_legacy = _legacy_prediction(
        player_df,
        f"EPM+_{position}",
        allow_negative=True,
        is_bpm=True,
    )
    predicted["EPM+"] = {
        "value": float(format(predicted["OPM+"]["value"] + predicted["DPM+"]["value"], ".1f")),
        "percentile": epm_legacy["percentile"],
        "color": epm_legacy["color"],
    }
    return predicted


def _predict_stats_for_position(player_df: pd.DataFrame, position: str) -> dict:
    position = str(position or "").strip().upper()
    if position not in POSITIONS:
        raise ValueError(f"Unsupported position: {position!r}")

    predicted_player_stats: dict[str, dict] = {}

    # Replace legacy Fin%, IS%, and old Mid% with the newer Skills V2 Rim% and Mid%.
    for target_key, label, scale_percent, lower_is_better in (
        ("Rim", "Rim%", True, False),
        ("Mid", "Mid%", True, False),
    ):
        artifact = _load_artifact(target_key, position)
        prediction = _predict_value(artifact, player_df)
        predicted_player_stats[label] = _stat_payload(
            artifact, prediction, scale_percent, lower_is_better
        )

    predicted_player_stats.update(_legacy_non_shooting_stats(player_df, position))
    return predicted_player_stats


def givePlayerStats(player_html_link, position, from_file=False):
    position = str(position or "").strip().upper()
    if position not in POSITIONS:
        raise ValueError(f"Unsupported position: {position!r}")

    player, playerID = flask_get_player_info(player_html_link, from_file)
    player_name = player["Name"]
    player = dict(player)
    player.pop("Name", None)
    player_df = pd.DataFrame([player])
    return player_name, _predict_stats_for_position(player_df, position), playerID


def givePlayerStatsAllPositions(player_html_link, from_file=False):
    """Return predictions for all five positions for one uploaded player."""
    player, playerID = flask_get_player_info(player_html_link, from_file)
    player_name = player["Name"]
    player = dict(player)
    player.pop("Name", None)
    player_df = pd.DataFrame([player])
    positions_stats = {
        position: _predict_stats_for_position(player_df, position)
        for position in POSITIONS
    }
    return player_name, positions_stats, playerID
