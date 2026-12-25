#!/usr/bin/env python3
"""
Position-separated, skill-based player-stat models.

Key modeling decisions:
  * Split training/evaluation by primary position: PG, SG, SF, PF, C.
  * Predictors come only from players_skills ratings/physicals.
    players_skills.Pos is never a predictor (position is the split key only).
  * Position is derived from player_avg minute shares, not from Pos, because
    Pos is multi-valued in this database.
  * Skill predictors for each (target, position) are ranked with validation
    permutation importance and the top K are used in the final model.
  * Shooting percentages are modeled as rates with attempt-based weights and
    optional logit/raw transforms. Rate stats use exposure weights.
  * Targets include AST-TO (AST/TO) in addition to the shooting, rebounding,
    assist, turnover, steal, block, and opponent-shot-percentage targets.
  * Evaluation is temporal: seasons 2050-2053 train, 2054 validation, 2055 test.
    Final artifacts are refit on all requested seasons (default 2050-2055).

Run from the Player-Statistics-Predictor project directory:
    python train_player_models_v2.py

Outputs:
    Models-NoD-v2/<TargetKey>_<POS>.pkl
    Models-NoD-v2/metrics.csv
    Models-NoD-v2/feature_importance.csv
    Models-NoD-v2/summary.json
    Models-NoD-v2/model_manifest.json
"""
from __future__ import annotations

import argparse
import json
import math
import sqlite3
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DB_PATH = Path(r"D:\Hardwood\Hardwood-Cloud\instance\basketball.db")
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "Models-NoD-v2"
DEFAULT_SEASONS = [2050, 2051, 2052, 2053, 2054, 2055]
DEFAULT_TRAIN_SEASONS = [2050, 2051, 2052, 2053]
DEFAULT_VALIDATION_SEASON = 2054
DEFAULT_TEST_SEASON = 2055

# Only skill/athletic attributes from players_skills are predictors.
# Excluded: Pos (split key), Class/POT/Stars (not skills), SI (sum of ratings).
FEATURE_COLUMNS = [
    "height",
    "weight",
    "wingspan",
    "vertical",
    "IS",
    "OS",
    "Rng",
    "Fin",
    "Reb",
    "IDef",
    "PDef",
    "IQ",
    "Pass",
    "Hnd",
    "Drv",
    "Str",
    "Spd",
    "Sta",
]

POSITION_MIN_COLUMNS = {
    "PG": "PG_Min",
    "SG": "SG_Min",
    "SF": "SF_Min",
    "PF": "PF_Min",
    "C": "C_Min",
}
POSITIONS = ["PG", "SG", "SF", "PF", "C"]

# All player_avg columns needed to define targets and sample weights.
PLAYER_AVG_COLUMNS = [
    "game_type",
    "GP",
    "PG_Min",
    "SG_Min",
    "SF_Min",
    "PF_Min",
    "C_Min",
    "Min",
    "Poss",
    "AST",
    "TO",
    "TRB_P",
    "AST_P",
    "STL_P",
    "BLK_P",
    "TO_P",
    "Rim_M",
    "Rim_A",
    "Rim_P",
    "Mid_M",
    "Mid_A",
    "Mid_P",
    "_3P_M",
    "_3P_A",
    "_3P_P",
    "FT_M",
    "FT_A",
    "FT_P",
    "O_2P_M",
    "O_2P_A",
    "O_2P_P",
    "O_3P_M",
    "O_3P_A",
    "O_3P_P",
]


@dataclass(frozen=True)
class TargetSpec:
    key: str
    display: str
    column: str
    denominator: str | None
    y_min: float
    y_max: float
    weight_kind: str  # attempts | minutes | turnovers
    clip_min: float
    clip_max: float
    transforms: tuple[str, ...] = ("raw",)
    notes: str = ""


TARGETS: tuple[TargetSpec, ...] = (
    TargetSpec("Rim", "Rim%", "Rim_P", "Rim_A", 0.0, 1.0, "attempts", 0.0, 1.0, ("raw", "logit")),
    TargetSpec("Mid", "Mid%", "Mid_P", "Mid_A", 0.0, 1.0, "attempts", 0.0, 1.0, ("raw", "logit")),
    TargetSpec("3P", "3P%", "_3P_P", "_3P_A", 0.0, 1.0, "attempts", 0.0, 1.0, ("raw", "logit")),
    TargetSpec("FT", "FT%", "FT_P", "FT_A", 0.0, 1.0, "attempts", 0.0, 1.0, ("raw", "logit")),
    TargetSpec("O2P", "O2P%", "O_2P_P", "O_2P_A", 0.0, 1.0, "attempts", 0.0, 1.0, ("raw", "logit"),
               "Opponent 2P% on shots attributed to the defender."),
    TargetSpec("O3P", "O3P%", "O_3P_P", "O_3P_A", 0.0, 1.0, "attempts", 0.0, 1.0, ("raw", "logit"),
               "Opponent 3P% on shots attributed to the defender."),
    TargetSpec("TRB", "TRB%", "TRB_P", None, 0.0, 50.0, "minutes", 0.0, 50.0),
    TargetSpec("AST", "AST%", "AST_P", None, 0.0, 80.0, "minutes", 0.0, 80.0),
    TargetSpec("TOV", "TOV%", "TO_P", None, 0.0, 100.0, "minutes", 0.0, 100.0),
    TargetSpec("STL", "STL%", "STL_P", None, 0.0, 20.0, "minutes", 0.0, 20.0),
    TargetSpec("BLK", "BLK%", "BLK_P", None, 0.0, 30.0, "minutes", 0.0, 30.0),
    TargetSpec("AST_TO", "AST-TO", "AST_TO", None, 0.0, 10.0, "turnovers", 0.0, 10.0),
)

def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def load_dataset(db_path: Path, seasons: Iterable[int]) -> pd.DataFrame:
    """Load skill ratings + College season averages and derive position."""
    seasons = tuple(int(s) for s in seasons)
    if not seasons:
        raise ValueError("At least one season is required")

    skill_select = ", ".join(f"ps.{_quote_ident(c)}" for c in FEATURE_COLUMNS)
    avg_select = ", ".join(f"pa.{_quote_ident(c)}" for c in PLAYER_AVG_COLUMNS)
    placeholders = ", ".join("?" for _ in seasons)
    query = f"""
        SELECT
            ps.{_quote_ident('player_id')},
            ps.{_quote_ident('season_id')},
            {skill_select},
            {avg_select}
        FROM players_skills AS ps
        JOIN player_avg AS pa
          ON ps.{_quote_ident('player_id')} = pa.{_quote_ident('player_id')}
         AND ps.{_quote_ident('season_id')} = pa.{_quote_ident('season_id')}
        WHERE pa.{_quote_ident('game_type')} = 'College'
          AND pa.{_quote_ident('season_id')} IN ({placeholders})
    """
    # The two-season join is one-to-one for player/season in this database.
    # Do not select or use ps.Pos as a feature.
    with sqlite3.connect(str(db_path)) as conn:
        df = pd.read_sql_query(query, conn, params=seasons)

    numeric_cols = FEATURE_COLUMNS + [c for c in PLAYER_AVG_COLUMNS if c != "game_type"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    minute_cols = list(POSITION_MIN_COLUMNS.values())
    minute_values = df[minute_cols].fillna(0.0)
    total_minutes = minute_values.sum(axis=1)
    valid_position = total_minutes > 0
    df = df.loc[valid_position].copy()
    minute_values = minute_values.loc[valid_position]
    primary_index = minute_values.idxmax(axis=1)
    pos_map = {col: pos for pos, col in POSITION_MIN_COLUMNS.items()}
    df["primary_position"] = primary_index.map(pos_map)

    df["GP"] = pd.to_numeric(df["GP"], errors="coerce").fillna(0.0)
    df["Min"] = pd.to_numeric(df["Min"], errors="coerce").fillna(0.0)
    df["AST_TO"] = np.where(
        df["TO"].notna() & (df["TO"] > 0),
        df["AST"] / df["TO"],
        np.nan,
    )

    # Evidence that the forbidden field is not carried into modeling.
    if "Pos" in df.columns:
        raise AssertionError("players_skills.Pos must not be loaded as a feature")

    return df


def _target_mask(df: pd.DataFrame, spec: TargetSpec) -> pd.Series:
    y = pd.to_numeric(df[spec.column], errors="coerce")
    mask = y.notna() & np.isfinite(y) & y.between(spec.y_min, spec.y_max)
    if spec.denominator:
        den = pd.to_numeric(df[spec.denominator], errors="coerce")
        mask &= den.notna() & (den > 0)
    if spec.key == "AST_TO":
        mask &= df["TO"].notna() & (df["TO"] > 0)
    if spec.weight_kind == "attempts":
        mask &= df["GP"].notna() & (df["GP"] > 0)
    elif spec.weight_kind == "minutes":
        mask &= df["GP"].notna() & (df["GP"] > 0) & (df["Min"].notna()) & (df["Min"] > 0)
    elif spec.weight_kind == "turnovers":
        mask &= df["GP"].notna() & (df["GP"] > 0) & df["TO"].notna() & (df["TO"] > 0)
    else:
        raise ValueError(f"Unknown weight kind: {spec.weight_kind}")
    return mask


def prepare_target_frame(df: pd.DataFrame, spec: TargetSpec) -> pd.DataFrame:
    """Return rows with a valid target, model feature columns, y, and weight."""
    out = df.loc[_target_mask(df, spec)].copy()
    out["_y"] = pd.to_numeric(out[spec.column], errors="coerce")
    if spec.weight_kind == "attempts":
        assert spec.denominator is not None
        den = pd.to_numeric(out[spec.denominator], errors="coerce").clip(lower=0.05)
        out["_w"] = den * out["GP"].clip(lower=0.05)
    elif spec.weight_kind == "minutes":
        out["_w"] = out["Min"].clip(lower=0.5) * out["GP"].clip(lower=0.5)
    else:
        out["_w"] = out["TO"].clip(lower=0.05) * out["GP"].clip(lower=0.05)

    required = FEATURE_COLUMNS + ["_y", "_w", "primary_position"]
    out = out.loc[np.isfinite(out["_y"]) & np.isfinite(out["_w"]) & (out["_w"] > 0)]
    out = out.dropna(subset=required)
    return out


def transform_target(y: np.ndarray, transform: str) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    if transform == "raw":
        return y
    if transform == "logit":
        eps = 0.005
        p = np.clip(y, eps, 1.0 - eps)
        return np.log(p / (1.0 - p))
    if transform == "log1p":
        return np.log1p(np.maximum(y, 0.0))
    raise ValueError(f"Unknown transform: {transform}")


def inverse_target(z: np.ndarray, transform: str, spec: TargetSpec) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    if transform == "raw":
        pred = z
    elif transform == "logit":
        pred = 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
    elif transform == "log1p":
        pred = np.expm1(np.clip(z, -20.0, 20.0))
    else:
        raise ValueError(f"Unknown transform: {transform}")
    return np.clip(pred, spec.clip_min, spec.clip_max)


def predict_original(model: Pipeline, X: pd.DataFrame, transform: str, spec: TargetSpec) -> np.ndarray:
    return inverse_target(model.predict(X), transform, spec)


def weighted_r2(y_true: np.ndarray, y_pred: np.ndarray, weights: np.ndarray) -> float | None:
    if len(y_true) < 2 or float(np.sum(weights)) <= 0:
        return None
    try:
        return float(r2_score(y_true, y_pred, sample_weight=weights))
    except Exception:
        return None


def weighted_mae(y_true: np.ndarray, y_pred: np.ndarray, weights: np.ndarray) -> float | None:
    if len(y_true) == 0 or float(np.sum(weights)) <= 0:
        return None
    return float(np.average(np.abs(np.asarray(y_true) - np.asarray(y_pred)), weights=weights))


def weighted_rmse(y_true: np.ndarray, y_pred: np.ndarray, weights: np.ndarray) -> float | None:
    if len(y_true) == 0 or float(np.sum(weights)) <= 0:
        return None
    mse = np.average((np.asarray(y_true) - np.asarray(y_pred)) ** 2, weights=weights)
    return float(math.sqrt(max(float(mse), 0.0)))


def weighted_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    # Rank correlation is useful for player ranking even when rate error is noisy.
    if len(y_true) < 3:
        return None
    try:
        return float(pd.Series(y_true).corr(pd.Series(y_pred), method="spearman"))
    except Exception:
        return None


def fit_ridge(X: pd.DataFrame, y: np.ndarray, weights: np.ndarray, alpha: float) -> Pipeline:
    w = np.asarray(weights, dtype=float)
    mean_w = float(np.mean(w))
    if not math.isfinite(mean_w) or mean_w <= 0:
        raise ValueError("Invalid sample weights")
    w_scaled = w / mean_w
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=float(alpha), fit_intercept=True)),
        ]
    )
    model.fit(X, y, ridge__sample_weight=w_scaled)
    return model


def choose_alpha(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    spec: TargetSpec,
    features: list[str],
    transform: str,
    alphas: Iterable[float],
) -> tuple[float, float]:
    X_tr = train[features]
    X_va = validation[features]
    y_tr = transform_target(train["_y"].values, transform)
    y_va = validation["_y"].values
    w_va = validation["_w"].values
    best_alpha = float(next(iter(alphas)))
    best_score = -float("inf")
    for alpha in alphas:
        model = fit_ridge(X_tr, y_tr, train["_w"].values, alpha)
        pred = predict_original(model, X_va, transform, spec)
        score = weighted_r2(y_va, pred, w_va)
        if score is None:
            score = -float("inf")
        if score > best_score:
            best_score = score
            best_alpha = float(alpha)
    return best_alpha, best_score


def permutation_importance_raw(
    model: Pipeline,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    w_val: np.ndarray,
    spec: TargetSpec,
    transform: str,
    features: list[str],
    n_repeats: int = 3,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted raw-target permutation importance (MSE increase)."""
    rng = np.random.default_rng(seed)
    base_pred = predict_original(model, X_val, transform, spec)
    base_mse = float(np.average((base_pred - y_val) ** 2, weights=w_val))
    means: list[float] = []
    stds: list[float] = []
    for feature in features:
        deltas: list[float] = []
        for _ in range(n_repeats):
            X_perm = X_val.copy()
            X_perm[feature] = rng.permutation(X_perm[feature].to_numpy())
            pred = predict_original(model, X_perm, transform, spec)
            mse = float(np.average((pred - y_val) ** 2, weights=w_val))
            deltas.append(mse - base_mse)
        means.append(float(np.mean(deltas)))
        stds.append(float(np.std(deltas, ddof=0)))
    return np.asarray(means, dtype=float), np.asarray(stds, dtype=float)


def metrics_dict(y: np.ndarray, pred: np.ndarray, weights: np.ndarray) -> dict[str, float | int | None]:
    return {
        "n": int(len(y)),
        "weighted_r2": _round(weighted_r2(y, pred, weights)),
        "weighted_mae": _round(weighted_mae(y, pred, weights)),
        "weighted_rmse": _round(weighted_rmse(y, pred, weights)),
        "unweighted_mae": _round(float(np.mean(np.abs(y - pred)))) if len(y) else None,
        "spearman": _round(weighted_spearman(y, pred)),
    }


def _round(value: Any, digits: int = 4) -> Any:
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return value
    if not math.isfinite(v):
        return None
    return round(v, digits)


def train_one_position_target(
    df: pd.DataFrame,
    spec: TargetSpec,
    position: str,
    train_seasons: list[int],
    validation_season: int,
    test_season: int,
    all_seasons: list[int],
    top_k: int,
    alpha_grid: list[float],
    n_repeats: int,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Train one target/position model; return artifact and importance rows."""
    target_df = prepare_target_frame(df, spec)
    target_df = target_df.loc[target_df["primary_position"] == position]
    train = target_df.loc[target_df["season_id"].isin(train_seasons)]
    validation = target_df.loc[target_df["season_id"] == validation_season]
    test = target_df.loc[target_df["season_id"] == test_season]
    all_data = target_df.loc[target_df["season_id"].isin(all_seasons)]

    if len(train) < 40 or len(validation) < 15 or len(test) < 15:
        return None, []

    # Pick the best transform + alpha on validation, using all skill features.
    best_choice: tuple[float, float, str] | None = None
    for transform in spec.transforms:
        alpha, score = choose_alpha(train, validation, spec, FEATURE_COLUMNS, transform, alpha_grid)
        if best_choice is None or score > best_choice[1]:
            best_choice = (alpha, score, transform)
    assert best_choice is not None
    alpha_all, _, transform = best_choice

    y_train = transform_target(train["_y"].values, transform)
    model_all = fit_ridge(train[FEATURE_COLUMNS], y_train, train["_w"].values, alpha_all)
    val_pred_all = predict_original(model_all, validation[FEATURE_COLUMNS], transform, spec)

    # Compute skill importance on the held-out validation season, then choose
    # the target/position-specific primary predictor set.
    imp_mean, imp_std = permutation_importance_raw(
        model_all,
        validation[FEATURE_COLUMNS],
        validation["_y"].values,
        validation["_w"].values,
        spec,
        transform,
        FEATURE_COLUMNS,
        n_repeats=n_repeats,
        seed=42 + sum(ord(c) for c in spec.key) + sum(ord(c) for c in position),
    )
    order = np.argsort(-imp_mean)
    selected_count = min(max(1, int(top_k)), len(FEATURE_COLUMNS))
    selected_features = [FEATURE_COLUMNS[int(i)] for i in order[:selected_count]]
    positive = np.clip(imp_mean, 0.0, None)
    denom = float(np.sum(positive))
    relative = (positive / denom) if denom > 0 else np.zeros_like(positive)

    # Re-tune alpha for the selected feature subset on validation.
    alpha_selected, _ = choose_alpha(
        train, validation, spec, selected_features, transform, alpha_grid
    )

    # Evaluate test using a model refit on train+validation (no test leakage).
    train_val = pd.concat([train, validation], ignore_index=True)
    model_test = fit_ridge(
        train_val[selected_features],
        transform_target(train_val["_y"].values, transform),
        train_val["_w"].values,
        alpha_selected,
    )
    test_pred = predict_original(model_test, test[selected_features], transform, spec)

    # All-feature baseline for comparison on the same temporal test.
    model_test_all = fit_ridge(
        train_val[FEATURE_COLUMNS],
        transform_target(train_val["_y"].values, transform),
        train_val["_w"].values,
        alpha_all,
    )
    test_pred_all = predict_original(model_test_all, test[FEATURE_COLUMNS], transform, spec)

    # Final artifact: refit selected model on all requested seasons.
    final_train = train_val if set(all_seasons) == set(list(train_seasons) + [validation_season]) else all_data
    final_model = fit_ridge(
        final_train[selected_features],
        transform_target(final_train["_y"].values, transform),
        final_train["_w"].values,
        alpha_selected,
    )
    reference_predictions = predict_original(
        final_model, final_train[selected_features], transform, spec
    )
    reference_predictions = np.sort(
        np.round(np.asarray(reference_predictions, dtype=np.float32), 6)
    )

    selected_set = set(selected_features)
    importance_rows: list[dict[str, Any]] = []
    for rank, idx in enumerate(order, start=1):
        feature = FEATURE_COLUMNS[int(idx)]
        importance_rows.append(
            {
                "target_key": spec.key,
                "target": spec.display,
                "position": position,
                "rank": rank,
                "feature": feature,
                "importance_mean": _round(imp_mean[int(idx)], 6),
                "importance_std": _round(imp_std[int(idx)], 6),
                "relative_importance": _round(relative[int(idx)], 6),
                "selected": feature in selected_set,
            }
        )

    val_metrics = metrics_dict(validation["_y"].values, val_pred_all, validation["_w"].values)
    test_metrics_selected = metrics_dict(test["_y"].values, test_pred, test["_w"].values)
    test_metrics_all = metrics_dict(test["_y"].values, test_pred_all, test["_w"].values)

    artifact = {
        "schema_version": 2,
        "target_key": spec.key,
        "target": spec.display,
        "target_column": spec.column,
        "denominator_column": spec.denominator,
        "position": position,
        "features": selected_features,
        "all_skill_features": FEATURE_COLUMNS,
        "model": final_model,
        "transform": transform,
        "clip": [spec.clip_min, spec.clip_max],
        "alpha": float(alpha_selected),
        "alpha_all_features": float(alpha_all),
        "train_seasons": sorted(int(s) for s in all_seasons),
        "validation_season": int(validation_season),
        "test_season": int(test_season),
        "n_train": int(len(train)),
        "n_validation": int(len(validation)),
        "n_test": int(len(test)),
        "n_final_train": int(len(final_train)),
        "reference_count": int(len(reference_predictions)),
        "reference_predictions": reference_predictions,
        "sample_weight": spec.weight_kind,
        "position_source": "primary position from player_avg minute shares; players_skills.Pos is excluded",
        "feature_importance": importance_rows,
        "metrics": {
            "validation_all_features": val_metrics,
            "test_all_features": test_metrics_all,
            "test_selected_features": test_metrics_selected,
        },
    }

    metrics_row = {
        "target_key": spec.key,
        "target": spec.display,
        "position": position,
        "train_rows": int(len(train)),
        "validation_rows": int(len(validation)),
        "test_rows": int(len(test)),
        "transform": transform,
        "alpha_all": float(alpha_all),
        "alpha_selected": float(alpha_selected),
        "validation_r2_all": val_metrics["weighted_r2"],
        "validation_mae_all": val_metrics["weighted_mae"],
        "test_r2_all": test_metrics_all["weighted_r2"],
        "test_mae_all": test_metrics_all["weighted_mae"],
        "test_r2_selected": test_metrics_selected["weighted_r2"],
        "test_mae_selected": test_metrics_selected["weighted_mae"],
        "test_rmse_selected": test_metrics_selected["weighted_rmse"],
        "test_spearman_selected": test_metrics_selected["spearman"],
        "selected_features": ";".join(selected_features),
        "primary_features": ";".join(selected_features[: min(5, len(selected_features))]),
        "artifact_file": f"{spec.key}_{position}.pkl",
    }
    return {"artifact": artifact, "metrics": metrics_row}, importance_rows


def aggregate_primary_importance(importance_df: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
    """Average normalized skill importance across positions for a target summary."""
    if importance_df.empty:
        return {}
    out: dict[str, list[dict[str, Any]]] = {}
    for target_key, group in importance_df.groupby("target_key"):
        agg = (
            group.groupby("feature", as_index=False)["relative_importance"]
            .mean()
            .sort_values("relative_importance", ascending=False)
        )
        out[str(target_key)] = [
            {"feature": str(r.feature), "mean_relative_importance": _round(r.relative_importance, 4)}
            for r in agg.head(8).itertuples(index=False)
        ]
    return out


def run_pipeline(
    db_path: Path,
    output_dir: Path,
    seasons: list[int],
    train_seasons: list[int],
    validation_season: int,
    test_season: int,
    top_k: int,
    alpha_grid: list[float],
    n_repeats: int,
) -> dict[str, Any]:
    all_seasons = sorted(int(s) for s in seasons)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataset(db_path, all_seasons)
    available_test = df.loc[df["season_id"] == test_season]
    if available_test.empty:
        raise ValueError(f"No College rows for test season {test_season}")

    metrics_rows: list[dict[str, Any]] = []
    importance_frames: list[pd.DataFrame] = []
    artifacts: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []

    for spec in TARGETS:
        for position in POSITIONS:
            result, imp_rows = train_one_position_target(
                df=df,
                spec=spec,
                position=position,
                train_seasons=sorted(int(s) for s in train_seasons),
                validation_season=int(validation_season),
                test_season=int(test_season),
                all_seasons=all_seasons,
                top_k=int(top_k),
                alpha_grid=[float(a) for a in alpha_grid],
                n_repeats=int(n_repeats),
            )
            if result is None:
                skipped.append({"target": spec.display, "position": position, "reason": "insufficient rows"})
                continue
            artifact = result["artifact"]
            artifact_path = output_dir / result["metrics"]["artifact_file"]
            joblib.dump(artifact, artifact_path, compress=3)
            artifacts.append(
                {
                    "target_key": artifact["target_key"],
                    "target": artifact["target"],
                    "position": position,
                    "file": artifact_path.name,
                    "features": artifact["features"],
                }
            )
            metrics_rows.append(result["metrics"])
            if imp_rows:
                importance_frames.append(pd.DataFrame(imp_rows))

    if not metrics_rows:
        raise RuntimeError("No models were trained")

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(output_dir / "metrics.csv", index=False)

    importance_df = (
        pd.concat(importance_frames, ignore_index=True)
        if importance_frames
        else pd.DataFrame(columns=["target_key", "target", "position", "rank", "feature"])
    )
    importance_df.to_csv(output_dir / "feature_importance.csv", index=False)

    target_primary = aggregate_primary_importance(importance_df)
    aggregate = (
        metrics_df.groupby(["target_key", "target"], as_index=False)
        .agg(
            positions=("position", "count"),
            test_r2_selected=("test_r2_selected", "mean"),
            test_mae_selected=("test_mae_selected", "mean"),
            test_r2_all=("test_r2_all", "mean"),
        )
        .sort_values("target_key")
    )
    summary = {
        "schema_version": 2,
        "seasons": all_seasons,
        "train_seasons": sorted(int(s) for s in train_seasons),
        "validation_season": int(validation_season),
        "test_season": int(test_season),
        "position_columns_used_for_split": POSITION_MIN_COLUMNS,
        "positions": POSITIONS,
        "skill_features": FEATURE_COLUMNS,
        "excluded_non_predictors": ["Pos", "Class", "POT", "Stars", "SI"],
        "excluded_reason": "Pos is the split key; Class/POT/Stars are not skill attributes; SI is the sum of skill ratings",
        "targets": [asdict(t) for t in TARGETS],
        "top_k_features": int(top_k),
        "alpha_grid": [float(a) for a in alpha_grid],
        "metrics_by_target": aggregate.to_dict(orient="records"),
        "primary_skills_by_target": target_primary,
        "skipped": skipped,
        "artifacts": artifacts,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output_dir / "model_manifest.json").write_text(json.dumps(artifacts, indent=2), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seasons", nargs="+", type=int, default=DEFAULT_SEASONS)
    parser.add_argument("--train-seasons", nargs="+", type=int, default=DEFAULT_TRAIN_SEASONS)
    parser.add_argument("--validation-season", type=int, default=DEFAULT_VALIDATION_SEASON)
    parser.add_argument("--test-season", type=int, default=DEFAULT_TEST_SEASON)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--alpha-grid", nargs="+", type=float, default=[0.01, 0.1, 1.0, 10.0, 100.0])
    parser.add_argument("--importance-repeats", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_pipeline(
        db_path=args.db_path,
        output_dir=args.output_dir,
        seasons=args.seasons,
        train_seasons=args.train_seasons,
        validation_season=args.validation_season,
        test_season=args.test_season,
        top_k=args.top_k,
        alpha_grid=args.alpha_grid,
        n_repeats=args.importance_repeats,
    )
    print(f"Saved {len(summary['artifacts'])} models to {args.output_dir}")
    for row in summary["metrics_by_target"]:
        print(
            f"{row['target_key']:>6}  n_positions={row['positions']}  "
            f"mean_test_R2_selected={row['test_r2_selected']:.3f}  "
            f"mean_test_R2_all={row['test_r2_all']:.3f}"
        )
    if summary["skipped"]:
        print("Skipped:", summary["skipped"])


if __name__ == "__main__":
    main()
