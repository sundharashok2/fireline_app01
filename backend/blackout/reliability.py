"""Source reliability calibration (CAL01-only), conflict detection, and stale/late weighting."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd

from .. import config
from .ingest import cell_id_to_xy, filter_packets_at_cutoff


def fit_source_reliability(
    thermal_df: pd.DataFrame,
    cal_truth: pd.DataFrame,
    allowed_cutoffs: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Estimate per-source (and over-time) reliability, bias, and latency strictly from CAL01 truth.

    Never inspects BLIND01/BLIND02 or cutoffs outside allowed_cutoffs (zero leakage).
    """
    cal_only_th = thermal_df[thermal_df["scenario_id"] == "CAL01"].copy()
    cal_only_truth = cal_truth[cal_truth["scenario_id"] == "CAL01"].copy()
    if allowed_cutoffs is not None:
        cut_set = set(int(c) for c in allowed_cutoffs)
        cal_only_truth = cal_only_truth[cal_only_truth["cutoff_step"].isin(cut_set)]
        max_cut = max(cut_set) if cut_set else 0
        cal_only_th, _ = filter_packets_at_cutoff(cal_only_th, "CAL01", max_cut)

    # Match observations within [cutoff_step - 3, cutoff_step] for robust sample size on CAL01
    valid_th = cal_only_th[cal_only_th["thermal_norm"].notna()].copy()
    merged = valid_th.merge(
        cal_only_truth,
        on=["cell_id"],
        how="inner",
        suffixes=("", "_truth"),
    )
    # Enforce no future packet arrival beyond the truth cutoff being evaluated, and recent <= 3 steps
    merged = merged[
        (merged["available_step"] <= merged["cutoff_step"])
        & (merged["event_step"] <= merged["cutoff_step"])
        & ((merged["cutoff_step"] - merged["event_step"]) <= 3)
    ].copy()

    sources_meta: Dict[str, Dict[str, Any]] = {}
    all_sources = sorted(cal_only_th["source_id"].dropna().unique().tolist())

    for src in all_sources:
        src_all = cal_only_th[cal_only_th["source_id"] == src]
        artifact_rate = float(
            (src_all["is_sentinel"] | src_all["is_artifact"] | src_all["thermal_norm"].isna()).mean()
        )
        mean_delay = float(src_all["delay_steps"].mean()) if len(src_all) > 0 else 0.0

        g = merged[merged["source_id"] == src]
        if len(g) < 5:
            sources_meta[src] = {
                "source_id": src,
                "n_eval": int(len(g)),
                "rmse": 0.35,
                "bias": 0.0,
                "corr_burning": 0.4,
                "corr_affected": 0.2,
                "mean_delay_steps": round(mean_delay, 2),
                "artifact_rate": round(artifact_rate, 4),
                "early_weight": 0.5,
                "late_weight": 0.5,
                "base_weight": 0.5,
                "reason": "Insufficient CAL01 overlap; assigned neutral prior weight.",
            }
            continue

        obs = g["thermal_norm"].to_numpy(dtype=np.float64)
        truth_b = g["burning_now"].to_numpy(dtype=np.float64)
        truth_a = g["affected_now"].to_numpy(dtype=np.float64)

        rmse = float(np.sqrt(np.mean((obs - truth_b) ** 2)))
        bias = float(np.mean(obs - truth_b))
        corr_b = float(np.corrcoef(obs, truth_b)[0, 1]) if np.std(obs) > 1e-6 and np.std(truth_b) > 1e-6 else 0.0
        corr_a = float(np.corrcoef(obs, truth_a)[0, 1]) if np.std(obs) > 1e-6 and np.std(truth_a) > 1e-6 else 0.0

        # Early (<=36) vs late (>36) accuracy over time
        early_g = g[g["event_step"] <= 36]
        late_g = g[g["event_step"] > 36]
        early_rmse = (
            float(np.sqrt(np.mean((early_g["thermal_norm"] - early_g["burning_now"]) ** 2)))
            if len(early_g) >= 5
            else rmse
        )
        late_rmse = (
            float(np.sqrt(np.mean((late_g["thermal_norm"] - late_g["burning_now"]) ** 2)))
            if len(late_g) >= 5
            else rmse
        )

        # Calibrated reliability score: severely suppresses zero/negative-correlation (corrupted/flipped) sensors
        def _score(r: float, cb: float) -> float:
            if cb <= 0.05:
                return 0.01
            raw = max(0.05, (cb ** 1.5) / (0.15 + r * r) * (1.0 - 0.5 * artifact_rate))
            return raw

        base_raw = _score(rmse, corr_b)
        early_raw = _score(early_rmse, corr_b)
        late_raw = _score(late_rmse, corr_b)

        mean_b1 = float(g.loc[g["burning_now"] == 1, "thermal_norm"].mean()) if (g["burning_now"] == 1).any() else 0.0
        mean_b0 = float(g.loc[g["burning_now"] == 0, "thermal_norm"].mean()) if (g["burning_now"] == 0).any() else 0.0

        if corr_b <= 0.05:
            reason = (
                f"{src}: FLAGGED UNRELIABLE (corr={corr_b:.2f}, RMSE={rmse:.3f}); "
                f"down-weighted near zero."
            )
        else:
            reason = (
                f"{src}: CAL01 recent burning corr={corr_b:.2f}, RMSE={rmse:.3f}, "
                f"mean(burn=1)={mean_b1:.2f} vs mean(burn=0)={mean_b0:.2f}, "
                f"mean delay={mean_delay:.1f} steps, artifact/missing rate={artifact_rate*100:.1f}%."
            )
        sources_meta[src] = {
            "source_id": src,
            "n_eval": int(len(g)),
            "rmse": round(rmse, 4),
            "early_rmse": round(early_rmse, 4),
            "late_rmse": round(late_rmse, 4),
            "bias": round(bias, 4),
            "corr_burning": round(corr_b, 4),
            "corr_affected": round(corr_a, 4),
            "mean_delay_steps": round(mean_delay, 2),
            "artifact_rate": round(artifact_rate, 4),
            "_raw_base": base_raw,
            "_raw_early": early_raw,
            "_raw_late": late_raw,
            "reason": reason,
        }

    # Normalize weights into [0.02, 1.0] (corrupted/negative-corr sensors drop to 0.02)
    max_raw = max((m.get("_raw_base", 1.0) for m in sources_meta.values()), default=1.0)
    for src, m in sources_meta.items():
        floor = 0.02 if m["corr_burning"] <= 0.05 else 0.20
        m["base_weight"] = round(float(np.clip(m.pop("_raw_base", 0.5) / max(max_raw, 1e-6), floor, 1.0)), 4)
        m["early_weight"] = round(float(np.clip(m.pop("_raw_early", 0.5) / max(max_raw, 1e-6), floor, 1.05)), 4)
        m["late_weight"] = round(float(np.clip(m.pop("_raw_late", 0.5) / max(max_raw, 1e-6), floor, 1.05)), 4)

    return {
        "calibrated_on": "CAL01",
        "allowed_cutoffs": list(allowed_cutoffs) if allowed_cutoffs is not None else "all_cal01",
        "sources": sources_meta,
    }


def score_packets_at_cutoff(
    thermal_filtered: pd.DataFrame,
    reliability_profile: Dict[str, Any],
    cutoff_step: int,
    use_reliability: bool = True,
    use_latency: bool = True,
    conflict_threshold: float = 0.35,
) -> Dict[str, Any]:
    """Aggregate strictly-filtered thermal packets at cutoff_step with conflict & staleness handling."""
    n = config.N
    if len(thermal_filtered) > 0:
        max_avail = int(thermal_filtered["available_step"].max())
        if max_avail > int(cutoff_step):
            raise AssertionError(f"Leakage detected in reliability scorer: {max_avail} > {cutoff_step}")

    valid = thermal_filtered[thermal_filtered["thermal_norm"].notna()].copy()

    # Grids indexed as [y, x] where y=North (0..63), x=East (0..63)
    burn_num = np.zeros((n, n), dtype=np.float64)
    burn_den = np.zeros((n, n), dtype=np.float64)
    aff_pos_max = np.zeros((n, n), dtype=np.float64)
    aff_num = np.zeros((n, n), dtype=np.float64)
    aff_den = np.zeros((n, n), dtype=np.float64)
    coverage = np.zeros((n, n), dtype=np.uint8)  # 0=blackout, 1=observed, 2=conflicting

    sources_cfg = reliability_profile.get("sources", {})
    conflicts: List[Dict[str, Any]] = []
    conflict_penalty_map: Dict[Tuple[str, int], float] = {}

    # 1. Vectorized multi-source conflict detection on (cell_idx, event_step)
    if len(valid) > 0:
        stats = valid.groupby(["cell_idx", "event_step"], sort=False)["thermal_norm"].agg(
            ["min", "max", "count"]
        )
        cand = stats[(stats["count"] >= 2) & ((stats["max"] - stats["min"]) >= conflict_threshold)]
        if len(cand) > 0:
            cand_keys = cand.index
            sub_conf = valid.set_index(["cell_idx", "event_step"]).loc[cand_keys]
            for (cidx_val, estep_val), grp in sub_conf.groupby(level=[0, 1], sort=False):
                if grp["source_id"].nunique() < 2:
                    continue
                vals = grp.groupby("source_id")["thermal_norm"].mean().to_dict()
                spread = float(max(vals.values()) - min(vals.values()))
                if spread < conflict_threshold:
                    continue
                cidx_int = int(cidx_val)
                estep_int = int(estep_val)
                cx, cy = cidx_int % n, cidx_int // n
                cid = f"C{cidx_int:04d}"
                coverage[cy, cx] = 2
                conflict_penalty_map[(cidx_int, estep_int)] = 1.0 / (1.0 + 3.0 * spread)

                ranked = sorted(
                    vals.keys(),
                    key=lambda s: sources_cfg.get(s, {}).get("base_weight", 0.5),
                    reverse=True,
                )
                best_src = ranked[0]
                conflicts.append(
                    {
                        "cell_id": cid,
                        "x": cx,
                        "y": cy,
                        "event_step": estep_int,
                        "sources": {k: round(float(v), 3) for k, v in vals.items()},
                        "spread": round(spread, 3),
                        "preferred_source": best_src,
                        "resolution": (
                            f"{' vs '.join(ranked)} disagreed by {spread:.2f} at step {estep_int}; "
                            f"down-weighted and favored higher-reliability {best_src}."
                        ),
                    }
                )

    conflicts.sort(key=lambda c: (c["event_step"], c["spread"]), reverse=True)

    # 2. Vectorized packet weight computation and grid accumulation
    source_pkt_counts: Dict[str, int] = {s: 0 for s in sources_cfg}
    source_conflict_counts: Dict[str, int] = {s: 0 for s in sources_cfg}

    if len(valid) > 0:
        src_arr = valid["source_id"].astype(str).to_numpy()
        estep_arr = valid["event_step"].to_numpy(dtype=np.int32)
        delay_arr = np.maximum(0, valid["delay_steps"].to_numpy(dtype=np.int32))
        age_arr = np.maximum(0, int(cutoff_step) - estep_arr)
        val_arr = valid["thermal_norm"].to_numpy(dtype=np.float64)
        cidx_arr = valid["cell_idx"].to_numpy(dtype=np.int32)
        art_arr = valid["is_artifact"].to_numpy(dtype=bool)

        if use_reliability:
            w_src_arr = np.empty(len(valid), dtype=np.float64)
            bias_arr = np.empty(len(valid), dtype=np.float64)
            for s_name in np.unique(src_arr):
                smask = src_arr == s_name
                sinfo = sources_cfg.get(s_name, {})
                w_early = float(sinfo.get("early_weight", sinfo.get("base_weight", 0.6)))
                w_late = float(sinfo.get("late_weight", sinfo.get("base_weight", 0.6)))
                w_src_arr[smask] = np.where(estep_arr[smask] <= 36, w_early, w_late)
                bias_arr[smask] = float(sinfo.get("bias", 0.0))
            val_corr = np.clip(val_arr - 0.35 * bias_arr, 0.0, 1.0)
        else:
            w_src_arr = np.ones(len(valid), dtype=np.float64)
            val_corr = val_arr

        if use_latency:
            w_age_burn = np.where(age_arr <= 4, np.exp(-age_arr / 1.8), 0.0)
            w_delay = np.exp(-delay_arr / 8.0)
            w_age_aff = np.exp(-age_arr / 18.0)
        else:
            w_age_burn = np.where(age_arr <= 4, 1.0, 0.0)
            w_delay = np.ones(len(valid), dtype=np.float64)
            w_age_aff = np.ones(len(valid), dtype=np.float64)

        w_art = np.where(art_arr, 0.10, 1.0)
        if conflict_penalty_map:
            w_conf = np.array(
                [conflict_penalty_map.get((int(c), int(e)), 1.0) for c, e in zip(cidx_arr, estep_arr)],
                dtype=np.float64,
            )
        else:
            w_conf = np.ones(len(valid), dtype=np.float64)

        w_burn = w_src_arr * w_age_burn * w_delay * w_art * w_conf
        w_aff = w_src_arr * w_age_aff * w_delay * w_art * w_conf

        burn_num_flat = burn_num.ravel()
        burn_den_flat = burn_den.ravel()
        aff_num_flat = aff_num.ravel()
        aff_den_flat = aff_den.ravel()
        aff_pos_flat = aff_pos_max.ravel()
        cov_flat = coverage.ravel()

        b_pos = w_burn > 0.0
        if np.any(b_pos):
            np.add.at(burn_num_flat, cidx_arr[b_pos], w_burn[b_pos] * val_corr[b_pos])
            np.add.at(burn_den_flat, cidx_arr[b_pos], w_burn[b_pos])

        np.add.at(aff_num_flat, cidx_arr, w_aff * val_corr)
        np.add.at(aff_den_flat, cidx_arr, w_aff)

        strong_pos = (val_corr >= 0.50) & (w_src_arr >= 0.5) & (~art_arr)
        if np.any(strong_pos):
            pos_score = np.minimum(
                1.0, val_corr[strong_pos] * (0.7 + 0.3 * w_src_arr[strong_pos]) * w_delay[strong_pos] * w_conf[strong_pos]
            )
            np.maximum.at(aff_pos_flat, cidx_arr[strong_pos], pos_score)

        # Mark observed cells (without overwriting conflict=2)
        obs_cells = np.unique(cidx_arr)
        cov_flat[obs_cells] = np.where(cov_flat[obs_cells] == 0, 1, cov_flat[obs_cells])

        uniq_s, cnt_s = np.unique(src_arr, return_counts=True)
        for s_name, cnt in zip(uniq_s, cnt_s):
            source_pkt_counts[str(s_name)] = int(cnt)
        if conflict_penalty_map:
            conf_mask = w_conf < 1.0
            if np.any(conf_mask):
                uc_s, cc_s = np.unique(src_arr[conf_mask], return_counts=True)
                for s_name, cnt in zip(uc_s, cc_s):
                    if str(s_name) in source_conflict_counts:
                        source_conflict_counts[str(s_name)] = int(cnt)

    obs_burn_prob = np.where(burn_den > 0.0, burn_num / np.maximum(burn_den, 1e-9), np.nan)
    obs_aff_prob = np.where(
        aff_den > 0.0,
        np.where(aff_pos_max > 0.0, np.maximum(aff_pos_max, aff_num / np.maximum(aff_den, 1e-9)), aff_num / np.maximum(aff_den, 1e-9)),
        np.nan,
    )

    source_summary: List[Dict[str, Any]] = []
    for src, info in sources_cfg.items():
        source_summary.append(
            {
                "source_id": src,
                "weight": info.get("base_weight", 0.5),
                "early_weight": info.get("early_weight", 0.5),
                "late_weight": info.get("late_weight", 0.5),
                "corr_burning": info.get("corr_burning", 0.0),
                "rmse": info.get("rmse", 0.0),
                "bias": info.get("bias", 0.0),
                "mean_delay_steps": info.get("mean_delay_steps", 0.0),
                "packets_at_cutoff": source_pkt_counts.get(src, 0),
                "conflicts_involved": source_conflict_counts.get(src, 0),
                "reason": info.get("reason", ""),
            }
        )
    source_summary.sort(key=lambda s: s["weight"], reverse=True)

    return {
        "obs_burn_prob": obs_burn_prob,
        "obs_burn_weight": burn_den,
        "obs_aff_prob": obs_aff_prob,
        "obs_aff_weight": aff_den,
        "coverage": coverage,
        "conflicts": conflicts,
        "source_summary": source_summary,
        "blackout_cells": int(np.sum(coverage == 0)),
        "observed_cells": int(np.sum(coverage == 1)),
        "conflicting_cells": int(np.sum(coverage == 2)),
    }
