"""ML wildfire ignition & vulnerability risk model training and evaluation."""

from __future__ import annotations

import json
from typing import Any, Dict, List
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import brier_score_loss, precision_recall_fscore_support, roc_auc_score

from . import config, paths
from .preprocessing import get_features_path, run_preprocessing

FEATURE_COLS: List[str] = [
    "elev",
    "veg",
    "moist",
    "slope",
    "aspect",
    "dryness_index",
    "fuel_load",
    "dist_to_water",
    "dist_to_road",
    "wind_u",
    "wind_v",
]


def _spatial_block_split(n: int = config.N, block_size: int = 16, seed: int = 42) -> np.ndarray:
    """Return boolean train_mask using spatial checkerboard blocks to avoid spatial leakage."""
    rng = np.random.default_rng(seed)
    blocks_per_side = n // block_size
    block_ids = np.arange(blocks_per_side * blocks_per_side)
    rng.shuffle(block_ids)
    test_blocks = set(block_ids[: max(1, len(block_ids) // 4)].tolist())

    yy, xx = np.mgrid[0:n, 0:n]
    by = yy // block_size
    bx = xx // block_size
    cell_block = by * blocks_per_side + bx
    test_mask = np.isin(cell_block, list(test_blocks))
    return ~test_mask


def train_risk_model(seed: int = 42) -> Dict[str, Any]:
    """Train GradientBoostingClassifier on spatial blocks, evaluate, and save data/processed/risk.npy."""
    paths.ensure_data_dirs()
    features_path = get_features_path()
    if not features_path.is_file():
        run_preprocessing(generate_demo_if_empty=True, seed=seed)

    with np.load(features_path) as data:
        X_grid = np.stack([np.asarray(data[col], dtype=np.float32) for col in FEATURE_COLS], axis=-1)
        y_grid = np.asarray(data["label"], dtype=np.int32)
        veg_grid = np.asarray(data["veg"], dtype=np.uint8)

    n = config.N
    train_mask_2d = _spatial_block_split(n=n, block_size=16, seed=seed)

    X_all = X_grid.reshape(-1, len(FEATURE_COLS))
    y_all = y_grid.ravel()
    train_mask = train_mask_2d.ravel()
    test_mask = ~train_mask

    X_train, y_train = X_all[train_mask], y_all[train_mask]
    X_test, y_test = X_all[test_mask], y_all[test_mask]

    model = GradientBoostingClassifier(
        n_estimators=120,
        max_depth=3,
        learning_rate=0.06,
        subsample=0.85,
        random_state=seed,
    )
    model.fit(X_train, y_train)

    probs_test = model.predict_proba(X_test)[:, 1]
    preds_test = (probs_test >= 0.5).astype(np.int32)

    if len(np.unique(y_test)) > 1:
        auc = float(roc_auc_score(y_test, probs_test))
    else:
        auc = 0.5

    prec, rec, f1, _ = precision_recall_fscore_support(
        y_test, preds_test, average="binary", zero_division=0
    )
    brier = float(brier_score_loss(y_test, probs_test))

    prob_true, prob_pred = calibration_curve(y_test, probs_test, n_bins=5, strategy="uniform")
    calibration_bins = [
        {"pred_mean": round(float(pp), 4), "obs_frac": round(float(pt), 4)}
        for pp, pt in zip(prob_pred, prob_true)
    ]

    importances = {
        col: round(float(imp), 4)
        for col, imp in sorted(
            zip(FEATURE_COLS, model.feature_importances_),
            key=lambda x: x[1],
            reverse=True,
        )
    }

    # Predict risk for all 64x64 cells, forcing non-flammable water/rock cells to 0
    probs_all = model.predict_proba(X_all)[:, 1].reshape(n, n).astype(np.float32)
    probs_all[veg_grid == 0] = 0.0
    probs_all = np.clip(probs_all, 0.0, 1.0)

    np.save(paths.RISK_NPY_PATH, probs_all)

    metrics = {
        "model": "GradientBoostingClassifier",
        "split_strategy": "spatial_16x16_blocks",
        "train_cells": int(np.sum(train_mask)),
        "test_cells": int(np.sum(test_mask)),
        "roc_auc": round(auc, 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1": round(float(f1), 4),
        "brier_score": round(brier, 4),
        "calibration": calibration_bins,
        "feature_importance": importances,
        "output_risk_npy": str(paths.RISK_NPY_PATH),
    }

    with open(paths.MODEL_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics
