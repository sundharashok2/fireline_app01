"""Comprehensive CAL01 LOOCV evaluation: baselines, ablations, stratification, stress tests, bootstrap CIs, and multi-seed containment."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from PIL import Image, ImageDraw
from scipy.stats import rankdata
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)

from .. import config
from .containment import evaluate_containment_strategies
from .forecaster import fit_calibrators_from_samples, forecast_checkpoint
from .ingest import (
    BLACKOUT_RESULTS_DIR,
    CUTOFF_STEPS,
    filter_packets_at_cutoff,
    run_blackout_ingest,
)
from .reliability import fit_source_reliability, score_packets_at_cutoff
from .state_estimator import (
    build_terrain_arrays,
    compute_physics_prior_at_cutoff,
    fit_spread_law,
)


def _compute_target_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    with_ci: bool = False,
    n_boot: int = 250,
    seed: int = 2026,
) -> Dict[str, Any]:
    y_t = y_true.astype(np.int32).ravel()
    y_p = np.clip(y_prob.astype(np.float64).ravel(), 1e-6, 1.0 - 1e-6)

    brier = float(brier_score_loss(y_t, y_p))
    ll = float(log_loss(y_t, y_p, labels=[0, 1]))
    auc = float(roc_auc_score(y_t, y_p)) if len(np.unique(y_t)) > 1 else 0.5

    preds = (y_p >= threshold).astype(np.int32)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_t, preds, average="binary", zero_division=0
    )

    prob_true, prob_pred = calibration_curve(y_t, y_p, n_bins=5, strategy="uniform")
    cal_curve = [
        {"pred_mean": round(float(pp), 4), "obs_frac": round(float(pt), 4)}
        for pp, pt in zip(prob_pred, prob_true)
    ]

    res: Dict[str, Any] = {
        "n": int(len(y_t)),
        "positives": int(np.sum(y_t)),
        "threshold": threshold,
        "brier": round(brier, 5),
        "log_loss": round(ll, 5),
        "auc": round(auc, 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1": round(float(f1), 4),
        "calibration_curve": cal_curve,
    }

    if with_ci and len(y_t) > 10 and len(np.unique(y_t)) > 1:
        rng = np.random.default_rng(seed)
        n_obs = len(y_t)
        aucs, briers, lls = [], [], []
        for _ in range(n_boot):
            idx = rng.integers(0, n_obs, size=n_obs)
            yt_b = y_t[idx]
            yp_b = y_p[idx]
            n_pos = int(np.sum(yt_b))
            n_neg = n_obs - n_pos
            if n_pos == 0 or n_neg == 0:
                continue
            briers.append(float(np.mean((yp_b - yt_b) ** 2)))
            lls.append(-float(np.mean(yt_b * np.log(yp_b) + (1 - yt_b) * np.log(1 - yp_b))))
            # Exact tie-aware rank-based ROC-AUC (Mann-Whitney U)
            ranks = rankdata(yp_b, method="average")
            pos_rank_sum = float(np.sum(ranks[yt_b == 1]))
            aucs.append((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))

        def _ci(vals: List[float], digits: int) -> List[float]:
            if not vals:
                return [0.0, 0.0]
            return [round(float(np.percentile(vals, 2.5)), digits), round(float(np.percentile(vals, 97.5)), digits)]

        res["ci95"] = {
            "auc": _ci(aucs, 4),
            "brier": _ci(briers, 5),
            "log_loss": _ci(lls, 5),
        }

    return res


def _naive_sensor_avg_forecast(
    thermal_df, cutoff_step: int, burnable_mask: np.ndarray
) -> Dict[str, np.ndarray]:
    """Baseline (c): unweighted mean of ALL available thermal packets <= cutoff_step + neighbor diffusion."""
    n = config.N
    flt, _ = filter_packets_at_cutoff(thermal_df, "CAL01", cutoff_step)
    valid = flt[flt["thermal_norm"].notna()]
    sum_g = np.zeros((n, n), dtype=np.float64)
    cnt_g = np.zeros((n, n), dtype=np.float64)
    for row in valid.itertuples(index=False):
        cidx = int(row.cell_idx)
        sum_g[cidx // n, cidx % n] += float(row.thermal_norm)
        cnt_g[cidx // n, cidx % n] += 1.0

    burnable = burnable_mask > 0
    avg = np.where(cnt_g > 0, sum_g / np.maximum(cnt_g, 1.0), 0.05)
    avg = np.where(burnable, np.clip(avg, 0.0, 1.0), 0.0)

    padded = np.pad(avg, 1, mode="edge")
    neigh_max = np.maximum.reduce(
        [
            padded[:-2, :-2], padded[:-2, 1:-1], padded[:-2, 2:],
            padded[1:-1, :-2], padded[1:-1, 2:],
            padded[2:, :-2], padded[2:, 1:-1], padded[2:, 2:],
        ]
    )
    p_new30 = np.where(burnable, np.clip((neigh_max - avg) * 0.25, 0.0, 1.0), 0.0)
    p_new60 = np.where(burnable, np.clip((neigh_max - avg) * 0.45, 0.0, 1.0), 0.0)
    return {
        "p_burning_now": avg,
        "p_affected_now": avg,
        "p_new_30": p_new30,
        "p_new_60": p_new60,
    }


def _persistence_forecast(
    thermal_df, cutoff_step: int, burnable_mask: np.ndarray
) -> Dict[str, np.ndarray]:
    """Baseline (a): true sensor persistence — latest packet per cell <= cutoff_step persisted unchanged (zero new spread)."""
    n = config.N
    flt, _ = filter_packets_at_cutoff(thermal_df, "CAL01", cutoff_step)
    valid = flt[flt["thermal_norm"].notna()].sort_values(["event_step", "available_step"])

    last_val = np.full((n, n), 0.05, dtype=np.float64)
    seen_pos = np.zeros((n, n), dtype=np.float64)
    for row in valid.itertuples(index=False):
        cidx = int(row.cell_idx)
        cy, cx = cidx // n, cidx % n
        val = float(row.thermal_norm)
        last_val[cy, cx] = val
        # Persistent affected state retains maximum strong detection seen up to cutoff
        seen_pos[cy, cx] = max(seen_pos[cy, cx], val)

    burnable = burnable_mask > 0
    p_burn = np.where(burnable, np.clip(last_val, 0.0, 1.0), 0.0)
    p_aff = np.where(burnable, np.clip(np.maximum(last_val, seen_pos), 0.0, 1.0), 0.0)
    return {
        "p_burning_now": p_burn,
        "p_affected_now": p_aff,
        "p_new_30": np.zeros((n, n), dtype=np.float64),
        "p_new_60": np.zeros((n, n), dtype=np.float64),
    }


def evaluate_per_source_alone(data: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate each individual sensor source alone against CAL01 truth (recent <=3 steps vs all steps)."""
    th = data["thermal"]
    ct = data["cal_truth"]
    out: Dict[str, Any] = {}

    for src in sorted(th["source_id"].dropna().unique().tolist()):
        yr_list, pr_list = [], []
        ya_list, pa_list = [], []
        for cs in CUTOFF_STEPS:
            sub_ct = ct[ct["cutoff_step"] == cs].sort_values("cell_idx")
            yb = sub_ct["burning_now"].to_numpy()
            flt, _ = filter_packets_at_cutoff(th, "CAL01", cs)
            s_flt = flt[(flt["source_id"] == src) & flt["thermal_norm"].notna()]

            rec = s_flt[s_flt["event_step"] >= cs - 3]
            if len(rec) > 0:
                g = rec.groupby("cell_idx")["thermal_norm"].mean()
                yr_list.append(yb[g.index.to_numpy()])
                pr_list.append(g.to_numpy())

            if len(s_flt) > 0:
                g2 = s_flt.groupby("cell_idx")["thermal_norm"].mean()
                ya_list.append(yb[g2.index.to_numpy()])
                pa_list.append(g2.to_numpy())

        yr, pr = np.concatenate(yr_list), np.concatenate(pr_list)
        ya, pa = np.concatenate(ya_list), np.concatenate(pa_list)
        out[src] = {
            "recent_3_steps": {
                "n": int(len(yr)),
                "auc": round(float(roc_auc_score(yr, pr)), 4),
                "brier": round(float(brier_score_loss(yr, np.clip(pr, 0, 1))), 5),
            },
            "all_steps_to_cutoff": {
                "n": int(len(ya)),
                "auc": round(float(roc_auc_score(ya, pa)), 4),
                "brier": round(float(brier_score_loss(ya, np.clip(pa, 0, 1))), 5),
            },
        }
    return out


def run_stress_test(
    data: Dict[str, Any],
    terrain_arrays: Dict[str, np.ndarray],
    spread_law: Dict[str, Any],
    n_particles: int = 16,
    seed: int = 2026,
    precomputed_priors: Optional[Dict[int, Dict[str, Any]]] = None,
    wp_filt_by_cs: Optional[Dict[int, Tuple[Any, Any]]] = None,
    verbose: bool = False,
) -> Dict[str, Any]:
    """Inject extra corruption on CAL01 and verify reliability-weighted fusion degrades less than naive fusion."""
    t0 = time.perf_counter()
    ct = data["cal_truth"]
    rng = np.random.default_rng(seed + 77)
    th_base = data["thermal"].copy()

    scenarios: Dict[str, Any] = {}

    if precomputed_priors is None:
        precomputed_priors = {}
        for cs in CUTOFF_STEPS:
            wp_f, _ = filter_packets_at_cutoff(data["weather"], "CAL01", cs)
            precomputed_priors[cs] = compute_physics_prior_at_cutoff(
                "CAL01", cs, "C2015", terrain_arrays, spread_law, wp_f, n_particles=n_particles, seed=seed
            )

    def _corrupt_drop_ground(df):
        out = df.copy()
        return out[~((out["scenario_id"] == "CAL01") & (out["source_id"] == "GROUND_A"))]

    def _corrupt_flip_drone_a(df):
        out = df.copy()
        m = (out["scenario_id"] == "CAL01") & (out["source_id"] == "DRONE_A") & out["thermal_norm"].notna()
        out.loc[m, "thermal_norm"] = 1.0 - out.loc[m, "thermal_norm"]
        return out

    def _corrupt_extra_delay(df):
        out = df.copy()
        m = (out["scenario_id"] == "CAL01") & out["source_id"].isin(["SAT_A", "DRONE_A"])
        out.loc[m, "available_step"] = out.loc[m, "available_step"] + 6
        out.loc[m, "delay_steps"] = out.loc[m, "delay_steps"] + 6
        return out

    def _corrupt_extra_noise(df):
        out = df.copy()
        m = (out["scenario_id"] == "CAL01") & out["source_id"].isin(["DRONE_A", "SAT_A"]) & out["thermal_norm"].notna()
        noise = rng.normal(0.0, 0.30, size=int(m.sum()))
        out.loc[m, "thermal_norm"] = np.clip(out.loc[m, "thermal_norm"] + noise, 0.0, 1.0)
        return out

    def _corrupt_combined(df):
        return _corrupt_extra_noise(_corrupt_extra_delay(_corrupt_flip_drone_a(_corrupt_drop_ground(df))))

    stress_fns = {
        "clean_baseline": lambda df: df,
        "drop_ground_a": _corrupt_drop_ground,
        "flip_drone_a": _corrupt_flip_drone_a,
        "extra_delay_6steps": _corrupt_extra_delay,
        "extra_noise_0.30": _corrupt_extra_noise,
        "combined_stress": _corrupt_combined,
    }

    for s_idx, (s_name, fn) in enumerate(stress_fns.items(), start=1):
        th_mod = fn(th_base)
        rel_mod = fit_source_reliability(th_mod, ct)

        res_rel = {"yb": [], "pb": [], "fresh": []}
        res_naive_fusion = {"yb": [], "pb": [], "fresh": []}
        res_naive_avg = {"yb": [], "pb": [], "fresh": []}

        for cs in CUTOFF_STEPS:
            sub = ct[ct["cutoff_step"] == cs].sort_values("cell_idx")
            yb = sub["burning_now"].to_numpy()
            th_f, th_a = filter_packets_at_cutoff(th_mod, "CAL01", cs)
            wp_a = wp_filt_by_cs[cs][1] if wp_filt_by_cs else filter_packets_at_cutoff(data["weather"], "CAL01", cs)[1]
            aud = {"thermal": th_a, "weather": wp_a}
            obs_rel = score_packets_at_cutoff(th_f, rel_mod, cs, use_reliability=True, use_latency=True)
            obs_nf = score_packets_at_cutoff(th_f, rel_mod, cs, use_reliability=False, use_latency=False)

            fc_rel = forecast_checkpoint(
                "CAL01", cs, "C2015", terrain_arrays, spread_law, th_mod, data["weather"],
                rel_mod, calibrators=None, n_particles=n_particles, seed=seed,
                use_observations=True, use_reliability=True, use_latency=True,
                precomputed_prior=precomputed_priors[cs], precomputed_obs=obs_rel, precomputed_audits=aud,
            )
            fc_nf = forecast_checkpoint(
                "CAL01", cs, "C2015", terrain_arrays, spread_law, th_mod, data["weather"],
                rel_mod, calibrators=None, n_particles=n_particles, seed=seed,
                use_observations=True, use_reliability=False, use_latency=False,
                precomputed_prior=precomputed_priors[cs], precomputed_obs=obs_nf, precomputed_audits=aud,
            )
            naive_p = _naive_sensor_avg_forecast(th_mod, cs, terrain_arrays["burnable"])

            fresh_mask = (np.isfinite(obs_rel["obs_burn_prob"]) & (obs_rel["obs_burn_weight"] > 0)).ravel()

            res_rel["yb"].append(yb)
            res_rel["pb"].append(fc_rel["probs"]["p_burning_now"].ravel())
            res_rel["fresh"].append(fresh_mask)

            res_naive_fusion["yb"].append(yb)
            res_naive_fusion["pb"].append(fc_nf["probs"]["p_burning_now"].ravel())
            res_naive_fusion["fresh"].append(fresh_mask)

            res_naive_avg["yb"].append(yb)
            res_naive_avg["pb"].append(naive_p["p_burning_now"].ravel())
            res_naive_avg["fresh"].append(fresh_mask)

        def _summarize(bucket):
            y = np.concatenate(bucket["yb"])
            p = np.concatenate(bucket["pb"])
            fm = np.concatenate(bucket["fresh"])
            out_d = {
                "all_auc": round(float(roc_auc_score(y, p)), 4),
                "all_brier": round(float(brier_score_loss(y, p)), 5),
            }
            if fm.any() and len(np.unique(y[fm])) > 1:
                out_d["fresh_auc"] = round(float(roc_auc_score(y[fm], p[fm])), 4)
                out_d["fresh_brier"] = round(float(brier_score_loss(y[fm], p[fm])), 5)
            return out_d

        scenarios[s_name] = {
            "reliability_weighted_fusion": _summarize(res_rel),
            "naive_unweighted_fusion": _summarize(res_naive_fusion),
            "naive_sensor_avg": _summarize(res_naive_avg),
            "source_weights": {k: v["base_weight"] for k, v in rel_mod["sources"].items()},
        }
        if verbose:
            print(
                f"  [stress {s_idx}/{len(stress_fns)}] {s_name} elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    return scenarios


def evaluate_containment_all_checkpoints(
    data: Dict[str, Any],
    terrain_arrays: Dict[str, np.ndarray],
    spread_law: Dict[str, Any],
    seeds: Tuple[int, ...] = (101, 202, 303, 404, 505),
    n_particles: int = 16,
    precomputed_priors: Optional[Dict[int, Dict[str, Any]]] = None,
    verbose: bool = False,
) -> Dict[str, Any]:
    """Run all 5 CAL01 checkpoints x multiple seeds and report mean +/- std & min/max spread."""
    t0 = time.perf_counter()
    rel = fit_source_reliability(data["thermal"], data["cal_truth"])
    per_strategy: Dict[str, Dict[str, List[float]]] = {
        s: {"total_ha": [], "additional_ha": [], "travel_km": [], "suppressed": []}
        for s in ("none", "random", "nearest", "smart_uncertainty")
    }
    by_checkpoint: Dict[str, Any] = {}

    for c_idx, cs in enumerate(CUTOFF_STEPS, start=1):
        prior_cs = precomputed_priors.get(cs) if precomputed_priors else None
        fc = forecast_checkpoint(
            "CAL01", cs, "C2015", terrain_arrays, spread_law, data["thermal"], data["weather"],
            rel, calibrators=None, n_particles=n_particles, seed=2026, precomputed_prior=prior_cs,
        )
        cs_acc: Dict[str, List[float]] = {s: [] for s in per_strategy}
        for sd in seeds:
            comp = evaluate_containment_strategies(
                fc, data["resources"], terrain_arrays, spread_law, horizon_steps=12, n_rollouts=2, seed=sd
            )["strategy_comparison"]
            for s, vals in comp.items():
                per_strategy[s]["total_ha"].append(vals["mean_total_burned_ha"])
                per_strategy[s]["additional_ha"].append(vals["mean_additional_burned_ha"])
                per_strategy[s]["travel_km"].append(vals["mean_travel_km"])
                per_strategy[s]["suppressed"].append(vals["mean_suppressed"])
                cs_acc[s].append(vals["mean_additional_burned_ha"])

        by_checkpoint[str(cs)] = {
            s: {
                "add_mean": round(float(np.mean(v)), 2),
                "add_std": round(float(np.std(v)), 2),
            }
            for s, v in cs_acc.items()
        }
        if verbose:
            print(
                f"  [containment {c_idx}/{len(CUTOFF_STEPS)}] cutoff={cs} elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    overall = {}
    for s, metrics in per_strategy.items():
        overall[s] = {
            "total_ha_mean": round(float(np.mean(metrics["total_ha"])), 2),
            "total_ha_std": round(float(np.std(metrics["total_ha"])), 2),
            "additional_ha_mean": round(float(np.mean(metrics["additional_ha"])), 2),
            "additional_ha_std": round(float(np.std(metrics["additional_ha"])), 2),
            "additional_ha_min": round(float(np.min(metrics["additional_ha"])), 2),
            "additional_ha_max": round(float(np.max(metrics["additional_ha"])), 2),
            "travel_km_mean": round(float(np.mean(metrics["travel_km"])), 2),
            "suppressed_mean": round(float(np.mean(metrics["suppressed"])), 2),
        }

    return {
        "checkpoints": list(CUTOFF_STEPS),
        "seeds": list(seeds),
        "runs_per_strategy": len(CUTOFF_STEPS) * len(seeds),
        "overall": overall,
        "by_checkpoint_additional_ha": by_checkpoint,
    }


def _draw_evaluation_plots(eval_report: Dict[str, Any], out_dir: Path) -> List[str]:
    """Generate clean dark-themed PNG comparison and calibration charts using Pillow."""
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: List[str] = []

    methods = [
        ("fireline_blackout", "Blackout AI", (34, 211, 238)),
        ("ablation_no_reliability", "No Rel.", (56, 189, 248)),
        ("ablation_no_latency", "No Lat.", (168, 85, 247)),
        ("ablation_static_weather", "Static Wx", (236, 72, 153)),
        ("baseline_simulator_no_obs", "Phys Only", (245, 158, 11)),
        ("baseline_naive_sensor_avg", "Naive Avg", (239, 68, 68)),
        ("baseline_persistence", "Persist.", (148, 163, 184)),
    ]
    targets = ["p_burning_now", "p_affected_now", "p_new_30", "p_new_60"]

    w, h = 980, 440
    img = Image.new("RGB", (w, h), (11, 17, 32))
    draw = ImageDraw.Draw(img)
    draw.text((24, 14), "CAL01 Leave-One-Checkpoint-Out Brier Score (Lower is Better)", fill=(248, 250, 252))

    max_brier = 0.01
    for m_key, _, _ in methods:
        for t_key in targets:
            val = eval_report["methods"][m_key][t_key]["brier"]
            max_brier = max(max_brier, val)
    max_brier = min(0.35, max(0.12, max_brier * 1.1))

    plot_x0, plot_y0, plot_x1, plot_y1 = 70, 56, 950, 365
    draw.line([(plot_x0, plot_y0), (plot_x0, plot_y1), (plot_x1, plot_y1)], fill=(71, 85, 105), width=2)

    group_w = (plot_x1 - plot_x0) / len(targets)
    bar_w = int((group_w - 30) / len(methods))

    for g_idx, t_key in enumerate(targets):
        gx = plot_x0 + g_idx * group_w + 15
        draw.text((int(gx + 10), plot_y1 + 10), t_key, fill=(203, 213, 225))
        for m_idx, (m_key, _, color) in enumerate(methods):
            val = eval_report["methods"][m_key][t_key]["brier"]
            frac = min(1.0, val / max_brier)
            bx0 = int(gx + m_idx * bar_w)
            bx1 = bx0 + bar_w - 3
            by1 = plot_y1
            by0 = int(plot_y1 - frac * (plot_y1 - plot_y0))
            draw.rectangle([bx0, by0, bx1, by1], fill=color)

    lx = 50
    for _, label, color in methods:
        draw.rectangle([lx, 405, lx + 12, 417], fill=color)
        draw.text((lx + 18, 404), label, fill=(226, 232, 240))
        lx += 130

    bar_path = out_dir / "blackout_eval_brier.png"
    img.save(bar_path)
    saved_paths.append(str(bar_path))

    cw, ch = 640, 440
    cimg = Image.new("RGB", (cw, ch), (11, 17, 32))
    cdraw = ImageDraw.Draw(cimg)
    cdraw.text((24, 14), "CAL01 Calibration Curves (LOOCV Blackout AI)", fill=(248, 250, 252))

    cx0, cy0, cx1, cy1 = 65, 55, 595, 375
    cdraw.rectangle([cx0, cy0, cx1, cy1], outline=(51, 65, 85), width=1)
    cdraw.line([(cx0, cy1), (cx1, cy0)], fill=(100, 116, 139), width=2)

    curve_colors = {
        "p_burning_now": (249, 115, 22),
        "p_affected_now": (34, 211, 238),
        "p_new_30": (16, 185, 129),
        "p_new_60": (168, 85, 247),
    }
    lx = 65
    for t_key, col in curve_colors.items():
        pts = eval_report["methods"]["fireline_blackout"][t_key]["calibration_curve"]
        coords = []
        for pt in pts:
            px = int(cx0 + pt["pred_mean"] * (cx1 - cx0))
            py = int(cy1 - pt["obs_frac"] * (cy1 - cy0))
            coords.append((px, py))
            cdraw.ellipse([px - 4, py - 4, px + 4, py + 4], fill=col)
        if len(coords) >= 2:
            cdraw.line(coords, fill=col, width=2)
        cdraw.rectangle([lx, 405, lx + 12, 417], fill=col)
        cdraw.text((lx + 18, 404), t_key, fill=(226, 232, 240))
        lx += 135

    cal_path = out_dir / "blackout_calibration.png"
    cimg.save(cal_path)
    saved_paths.append(str(cal_path))
    return saved_paths


def evaluate_cal01_loocv(
    bundle: Dict[str, Any] | None = None,
    n_particles: int = 24,
    seed: int = 2026,
    save: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run strict leave-one-checkpoint-out evaluation on CAL01 with stratification, stress tests, and 95% CIs."""
    t_eval = time.perf_counter()
    data = bundle or run_blackout_ingest(save=False)
    terrain_arrays = build_terrain_arrays(data["terrain"])
    spread_law = fit_spread_law(data["hist_transitions"])
    cal_truth = data["cal_truth"]
    burnable = terrain_arrays["burnable"]
    n = config.N

    variants = {
        "fireline_blackout": dict(use_observations=True, use_reliability=True, use_latency=True, use_weather_packets=True),
        "ablation_no_reliability": dict(use_observations=True, use_reliability=False, use_latency=True, use_weather_packets=True),
        "ablation_no_latency": dict(use_observations=True, use_reliability=True, use_latency=False, use_weather_packets=True),
        "ablation_static_weather": dict(use_observations=True, use_reliability=True, use_latency=True, use_weather_packets=False),
        "baseline_simulator_no_obs": dict(use_observations=False, use_reliability=False, use_latency=False, use_weather_packets=True),
    }

    if verbose:
        print(f"  [eval] Precomputing CAL01 physics priors ({n_particles} particles) & packet filters...", flush=True)

    th_filt_by_cs: Dict[int, Tuple[Any, Any]] = {}
    wp_filt_by_cs: Dict[int, Tuple[Any, Any]] = {}
    priors_dyn: Dict[int, Dict[str, Any]] = {}
    priors_static: Dict[int, Dict[str, Any]] = {}
    truth_by_cs: Dict[int, Dict[str, np.ndarray]] = {}

    for cs in CUTOFF_STEPS:
        th_filt_by_cs[cs] = filter_packets_at_cutoff(data["thermal"], "CAL01", cs)
        wp_filt_by_cs[cs] = filter_packets_at_cutoff(data["weather"], "CAL01", cs)
        priors_dyn[cs] = compute_physics_prior_at_cutoff(
            "CAL01", cs, "C2015", terrain_arrays, spread_law, wp_filt_by_cs[cs][0],
            n_particles=n_particles, seed=seed, use_weather_packets=True,
        )
        priors_static[cs] = compute_physics_prior_at_cutoff(
            "CAL01", cs, "C2015", terrain_arrays, spread_law, wp_filt_by_cs[cs][0],
            n_particles=n_particles, seed=seed, use_weather_packets=False,
        )
        sub = cal_truth[cal_truth["cutoff_step"] == cs].sort_values("cell_idx")
        truth_by_cs[cs] = {
            "p_burning_now": sub["burning_now"].to_numpy().reshape(n, n),
            "p_affected_now": sub["affected_now"].to_numpy().reshape(n, n),
            "p_new_30": sub["new_affected_3"].to_numpy().reshape(n, n),
            "p_new_60": sub["new_affected_6"].to_numpy().reshape(n, n),
        }

    if verbose:
        print(f"  [eval] Priors ready in {time.perf_counter()-t_eval:.1f}s. Running 5-fold LOOCV...", flush=True)

    # Fold-independent raw forecasts (do not depend on reliability weights)
    fold_indep_raw: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for v_name in ("baseline_simulator_no_obs", "ablation_no_reliability"):
        v_flags = variants[v_name]
        for cs in CUTOFF_STEPS:
            aud = {"thermal": th_filt_by_cs[cs][1], "weather": wp_filt_by_cs[cs][1]}
            obs = score_packets_at_cutoff(
                th_filt_by_cs[cs][0], {"sources": {}}, cs,
                use_reliability=v_flags["use_reliability"], use_latency=v_flags["use_latency"],
            )
            fold_indep_raw[(v_name, cs)] = forecast_checkpoint(
                scenario_id="CAL01",
                cutoff_step=cs,
                initial_ignition_cell="C2015",
                terrain_arrays=terrain_arrays,
                spread_law=spread_law,
                thermal_df=data["thermal"],
                weather_df=data["weather"],
                reliability_profile={"sources": {}},
                calibrators=None,
                n_particles=n_particles,
                seed=seed,
                precomputed_prior=priors_dyn[cs],
                precomputed_obs=obs,
                precomputed_audits=aud,
                **v_flags,
            )

    collected: Dict[str, Dict[str, List[np.ndarray]]] = {
        name: {k: [] for k in ("p_burning_now", "p_affected_now", "p_new_30", "p_new_60")}
        for name in (list(variants.keys()) + ["baseline_naive_sensor_avg", "baseline_persistence"])
    }
    truth_concat = {k: [] for k in ("p_burning_now", "p_affected_now", "p_new_30", "p_new_60")}
    fresh_masks: List[np.ndarray] = []
    stale_masks: List[np.ndarray] = []
    blackout_masks: List[np.ndarray] = []
    per_checkpoint_metrics: Dict[str, Any] = {}

    for f_idx, held_out_cs in enumerate(CUTOFF_STEPS, start=1):
        train_cutoffs = [c for c in CUTOFF_STEPS if c != held_out_cs]
        rel_fold = fit_source_reliability(
            data["thermal"], data["cal_truth"], allowed_cutoffs=train_cutoffs
        )

        for t_key in truth_concat:
            truth_concat[t_key].append(truth_by_cs[held_out_cs][t_key].ravel())

        per_checkpoint_metrics[str(held_out_cs)] = {}

        # Cache score_packets_at_cutoff per (cs, use_latency) for this fold
        obs_cache_lat: Dict[Tuple[int, bool], Dict[str, Any]] = {}
        for cs_i in CUTOFF_STEPS:
            obs_cache_lat[(cs_i, True)] = score_packets_at_cutoff(
                th_filt_by_cs[cs_i][0], rel_fold, cs_i, use_reliability=True, use_latency=True
            )
            obs_cache_lat[(cs_i, False)] = score_packets_at_cutoff(
                th_filt_by_cs[cs_i][0], rel_fold, cs_i, use_reliability=True, use_latency=False
            )

        for v_name, v_flags in variants.items():
            if v_name in ("baseline_simulator_no_obs", "ablation_no_reliability"):
                train_raw = [fold_indep_raw[(v_name, tr_cs)]["raw_probs"] for tr_cs in train_cutoffs]
                train_truth = [truth_by_cs[tr_cs] for tr_cs in train_cutoffs]
                cals = fit_calibrators_from_samples(train_raw, train_truth, burnable, method="platt")
                from .forecaster import apply_calibrators
                fc_test_probs = apply_calibrators(
                    fold_indep_raw[(v_name, held_out_cs)]["raw_probs"], cals, burnable
                )
                fc_test_obs = fold_indep_raw[(v_name, held_out_cs)]["obs_result"]
            else:
                priors_map = priors_dyn if v_flags["use_weather_packets"] else priors_static
                train_raw = []
                train_truth = []
                for tr_cs in train_cutoffs:
                    aud_tr = {"thermal": th_filt_by_cs[tr_cs][1], "weather": wp_filt_by_cs[tr_cs][1]}
                    fc_tr = forecast_checkpoint(
                        scenario_id="CAL01",
                        cutoff_step=tr_cs,
                        initial_ignition_cell="C2015",
                        terrain_arrays=terrain_arrays,
                        spread_law=spread_law,
                        thermal_df=data["thermal"],
                        weather_df=data["weather"],
                        reliability_profile=rel_fold,
                        calibrators=None,
                        n_particles=n_particles,
                        seed=seed,
                        precomputed_prior=priors_map[tr_cs],
                        precomputed_obs=obs_cache_lat[(tr_cs, v_flags["use_latency"])],
                        precomputed_audits=aud_tr,
                        **v_flags,
                    )
                    train_raw.append(fc_tr["raw_probs"])
                    train_truth.append(truth_by_cs[tr_cs])

                cals = fit_calibrators_from_samples(train_raw, train_truth, burnable, method="platt")
                aud_te = {"thermal": th_filt_by_cs[held_out_cs][1], "weather": wp_filt_by_cs[held_out_cs][1]}
                fc_test = forecast_checkpoint(
                    scenario_id="CAL01",
                    cutoff_step=held_out_cs,
                    initial_ignition_cell="C2015",
                    terrain_arrays=terrain_arrays,
                    spread_law=spread_law,
                    thermal_df=data["thermal"],
                    weather_df=data["weather"],
                    reliability_profile=rel_fold,
                    calibrators=cals,
                    n_particles=n_particles,
                    seed=seed,
                    precomputed_prior=priors_map[held_out_cs],
                    precomputed_obs=obs_cache_lat[(held_out_cs, v_flags["use_latency"])],
                    precomputed_audits=aud_te,
                    **v_flags,
                )
                fc_test_probs = fc_test["probs"]
                fc_test_obs = fc_test["obs_result"]

            for t_key in collected[v_name]:
                collected[v_name][t_key].append(fc_test_probs[t_key].ravel())

            if v_name == "fireline_blackout":
                fm = (np.isfinite(fc_test_obs["obs_burn_prob"]) & (fc_test_obs["obs_burn_weight"] > 0)).ravel()
                bm = (fc_test_obs["coverage"] == 0).ravel()
                sm = (~fm) & (~bm)
                fresh_masks.append(fm)
                blackout_masks.append(bm)
                stale_masks.append(sm)

            if v_name in ("fireline_blackout", "baseline_simulator_no_obs"):
                per_checkpoint_metrics[str(held_out_cs)][v_name] = {
                    t_key: {
                        "auc": _compute_target_metrics(truth_by_cs[held_out_cs][t_key], fc_test_probs[t_key])["auc"],
                        "brier": _compute_target_metrics(truth_by_cs[held_out_cs][t_key], fc_test_probs[t_key])["brier"],
                    }
                    for t_key in ("p_burning_now", "p_affected_now", "p_new_30", "p_new_60")
                }

        naive_probs = _naive_sensor_avg_forecast(data["thermal"], held_out_cs, burnable)
        for t_key in collected["baseline_naive_sensor_avg"]:
            collected["baseline_naive_sensor_avg"][t_key].append(naive_probs[t_key].ravel())

        pers_probs = _persistence_forecast(data["thermal"], held_out_cs, burnable)
        for t_key in collected["baseline_persistence"]:
            collected["baseline_persistence"][t_key].append(pers_probs[t_key].ravel())

        if verbose:
            print(
                f"  [eval fold {f_idx}/{len(CUTOFF_STEPS)}] held_out={held_out_cs} elapsed={time.perf_counter()-t_eval:.1f}s",
                flush=True,
            )

    if verbose:
        print(f"  [eval] Computing bootstrap 95% CIs...", flush=True)

    thresholds = {
        "p_burning_now": 0.30,
        "p_affected_now": 0.50,
        "p_new_30": 0.10,
        "p_new_60": 0.15,
    }
    methods_summary: Dict[str, Dict[str, Any]] = {}
    for m_name, preds_dict in collected.items():
        methods_summary[m_name] = {}
        compute_ci = m_name in (
            "fireline_blackout",
            "baseline_simulator_no_obs",
            "baseline_naive_sensor_avg",
            "baseline_persistence",
            "ablation_static_weather",
        )
        for t_key in ("p_burning_now", "p_affected_now", "p_new_30", "p_new_60"):
            y_true_all = np.concatenate(truth_concat[t_key])
            y_pred_all = np.concatenate(preds_dict[t_key])
            methods_summary[m_name][t_key] = _compute_target_metrics(
                y_true_all,
                y_pred_all,
                threshold=thresholds[t_key],
                with_ci=compute_ci,
                seed=seed,
            )

    # Stratified evaluation by observation coverage
    fm_all = np.concatenate(fresh_masks)
    sm_all = np.concatenate(stale_masks)
    bm_all = np.concatenate(blackout_masks)
    stratified: Dict[str, Any] = {}
    for zone_name, zmask in (("fresh_obs", fm_all), ("stale_obs", sm_all), ("blackout_zones", bm_all)):
        stratified[zone_name] = {}
        for m_name in ("fireline_blackout", "baseline_simulator_no_obs", "baseline_naive_sensor_avg"):
            stratified[zone_name][m_name] = {
                t_key: _compute_target_metrics(
                    np.concatenate(truth_concat[t_key])[zmask],
                    np.concatenate(collected[m_name][t_key])[zmask],
                    threshold=thresholds[t_key],
                )
                for t_key in ("p_burning_now", "p_affected_now")
            }

    if verbose:
        print(f"  [eval] Running per-source, stress tests, and multi-seed containment...", flush=True)

    per_source = evaluate_per_source_alone(data)
    stress_results = run_stress_test(
        data, terrain_arrays, spread_law,
        n_particles=min(n_particles, 16), seed=seed,
        precomputed_priors=priors_dyn if n_particles <= 16 else None,
        wp_filt_by_cs=wp_filt_by_cs,
        verbose=verbose,
    )
    containment_summary = evaluate_containment_all_checkpoints(
        data, terrain_arrays, spread_law,
        n_particles=min(n_particles, 16),
        precomputed_priors=priors_dyn if n_particles <= 16 else None,
        verbose=verbose,
    )

    report = {
        "evaluation_protocol": "Leave-One-Checkpoint-Out CV on CAL01 ONLY (cutoffs 18, 30, 42, 54, 66); generalization to BLIND01/BLIND02 is untested.",
        "particles": n_particles,
        "elapsed_sec": round(time.perf_counter() - t_eval, 2),
        "spread_law_fit": spread_law,
        "methods": methods_summary,
        "per_checkpoint": per_checkpoint_metrics,
        "stratified_by_coverage": stratified,
        "per_source_alone": per_source,
        "stress_test_resilience": stress_results,
        "containment_multi_seed": containment_summary,
        "plots": [],
    }

    if save:
        BLACKOUT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        plots = _draw_evaluation_plots(report, BLACKOUT_RESULTS_DIR)
        report["plots"] = plots
        (BLACKOUT_RESULTS_DIR / "blackout_eval.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )

    report["_cached_cal01_priors"] = priors_dyn
    if verbose:
        print(f"  [eval] Completed in {time.perf_counter()-t_eval:.2f}s", flush=True)
    return report


def main() -> None:
    report = evaluate_cal01_loocv(save=True)
    report.pop("_cached_cal01_priors", None)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
