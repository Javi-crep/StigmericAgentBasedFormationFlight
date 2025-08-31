# --------------
# Stigmergic Agent Based Formation Flight - sensitivityAnalysis.py
# Sensitivity analysis for the ABFF model
# --------------
from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Tuple
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from config import PARAMS, Params, MODEL_WIDTH, MODEL_HEIGHT, N_AGENTS, SEED
import config as _cfg
from main import run_to_completion

# ====================== Parameters =============================
DO_RUN_SIM         = True    # False => don't run sims, only plot from existing CSVs
DO_MAKE_PLOTS      = True    # True  => produce plots and stats
SKIP_IF_CSV_EXISTS = True    # When DO_RUN_SIM=True, reuse CSV if present (no rerun)

USE_PARALLEL  = True                                # Use parallel computation
WORKERS       = max(1, (os.cpu_count() or 2) - 1)   # Maximum number of workers by machine

LEVELS        = 10                                                          # Amount of Parameter runs
RANGE_PCT     = 0.20                                                        # Range of deviation per parameter
SCENARIOS     = ["baseline", "corner_crossing_diagonals", "fourcol_lr"]     # Scenarios to run

# Default seed
N_SEEDS       = 10
SEED_OFFSET   = 0

# Runtime caps
CAP_T         = 200.0
WALL_CAP_S    = 30.0

OUTROOT       = "outputs/sensitivity_simple"  # Output file path
TORNADO_TOP_N = 12
# ==============================================================================

# Avoid oversubscription inside workers
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

# ----- Plot configuration -----
plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "figure.dpi": 140,
    "savefig.dpi": 140,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "-",
    "grid.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# ----- Factors to sweep -----
PARAM_NUMERIC_FACTORS = [
    "pher_decay_hl",
    "pher_Q",
    "pher_diffuse",
    "corridor_halfwidth_W",
    "pher_heading_window_deg",
    "avoid_radius_W",
    "avoid_side_step_deg",
    "omega_max",
    "pher_cone_len_W",
    "pher_cone_angle_deg",
    "pher_min_strength",
]
SPECIAL_FACTORS = ["N_AGENTS"]  # Integer sweep

# ----- Metrics to record -----
_METRICS = [
    ("fuel_saved_pct", "Fuel saved (%)"),
    ("avg_delay",      "Average delay (s)"),
    ("min_sep_min",    "Minimum separation (W)"),
    ("frac_arrived",   "Arrival fraction"),
    ("t_end",          "End of simulation time (s)"),
    ("share_following","Fraction of time following"),
    ("share_avoiding", "Fraction of time avoiding"),
    ("wallclock_s",    "Wall-clock runtime (s)"),
]

# ----- Titles/labels -----
SCENARIO_LABELS = {
    "baseline": "Baseline",
    "corner_crossing_diagonals": "Corner-crossing (diagonals)",
    "fourcol_lr": "Four-column, left-right (stochastic)",
}

FACTOR_LABELS = {
    "pher_decay_hl":          r"Pheromone half-life $t_{1/2}$",
    "pher_Q":                 r"Pheromone deposition $Q$",
    "pher_diffuse":           r"Pheromone diffusion coefficient",
    "corridor_halfwidth_W":   r"Corridor half-width ($W$)",
    "pher_heading_window_deg":r"Heading window (deg)",
    "avoid_radius_W":         r"Avoidance radius ($W$)",
    "avoid_side_step_deg":    r"Avoidance sidestep (deg)",
    "omega_max":              r"Max turn rate $\omega_{\max}$",
    "pher_cone_len_W":        r"Sensing cone length ($W$)",
    "pher_cone_angle_deg":    r"Sensing cone angle (deg)",
    "pher_min_strength":      r"Minimum pheromone strength",
    "N_AGENTS":               r"Number of agents $N$",
}

METRIC_LABELS = {
    "fuel_saved_pct": "Fuel saved (%)",
    "avg_delay": "Average delay (s)",
    "min_sep_min": "Minimum separation (W)",
    "frac_arrived": "Arrival fraction",
    "t_end": "Simulation time at end (s)",
    "share_following": "Time spent following (share)",
    "share_avoiding": "Time spent avoiding (share)",
    "wallclock_s": "Wall-clock runtime (s)",
}

def _lbl_metric(k: str) -> str:
    return METRIC_LABELS.get(k, k.replace("_", " ").title())

def _lbl_factor(k: str) -> str:
    return FACTOR_LABELS.get(k, k.replace("_", " ").title())

def _lbl_scenario(s: str) -> str:
    return SCENARIO_LABELS.get(s, s)

# ----- Helpers -----

def sweep_values_around(base: float, k: int, pct: float, nonneg: bool = True) -> List[float]:
    lo = base * (1.0 - pct)
    hi = base * (1.0 + pct)
    if nonneg and base >= 0.0:
        lo = max(0.0, lo)
    return list(np.linspace(lo, hi, k)) if lo != hi else [base] * k

def sweep_integers_around(base_int: int, k: int, pct: float) -> List[int]:
    lo = int(np.floor(base_int * (1.0 - pct)))
    hi = int(np.ceil (base_int * (1.0 + pct)))
    lo = max(1, lo)
    if lo > hi: lo, hi = hi, lo
    vals = np.linspace(lo, hi, k).round().astype(int).tolist()
    seen, uniq = set(), []
    for v in vals:
        v = max(1, v)
        if v not in seen:
            uniq.append(v); seen.add(v)
    if len(uniq) == 1 and hi - lo >= 1:
        uniq = [lo, hi]
    return uniq

def _compute_state_shares(telemetry: dict) -> Dict[str, float]:
    T = np.array(telemetry.get("T", []), dtype=float)
    if T.size < 2:
        return dict(share_following=np.nan, share_avoiding=np.nan)
    dt = np.diff(T)
    total_time = (T[-1] - T[0])
    n_agents = len(telemetry.get("arrived", [])) or 1
    out = {}
    for key, out_name in [("following", "share_following"), ("avoiding", "share_avoiding")]:
        S = telemetry.get(key, [])
        if not S or not isinstance(S, list):
            out[out_name] = np.nan; continue
        accum = 0.0
        for arr in S:
            a = np.array(arr, dtype=float)
            if a.size >= 2:
                accum += float(np.sum(a[1:] * dt))
        denom = n_agents * total_time if total_time > 0 else np.nan
        out[out_name] = float(accum / denom) if denom and np.isfinite(denom) else np.nan
    return out

def collect_metrics(model, telemetry: dict, scenario: str, seed: int,
                    applied: dict, wall_s: float) -> dict:
    s = model.summary_metrics() or {}
    min_seps = [getattr(a, "min_sep", float("inf")) for a in model.agents]
    if telemetry.get("arrived"):
        frac_arrived = float(np.mean([bool(a[-1]) if a else False for a in telemetry["arrived"]]))
    else:
        frac_arrived = float(np.mean([a.arrived for a in model.agents])) if model.agents else 0.0
    shares = _compute_state_shares(telemetry)
    abort_reason = str(getattr(model, "abort_reason", "") or "")
    capped_T   = int(("sim-time cap" in abort_reason.lower()) or ("sim time cap" in abort_reason.lower()))
    capped_wall = int(("wall-time cap" in abort_reason.lower()) or ("wall time cap" in abort_reason.lower()))
    factor = applied.get("factor")
    runtime_value = float(len(model.agents)) if factor == "N_AGENTS" else float(getattr(model.params, factor, np.nan))
    return dict(
        scenario=scenario, seed=seed, n_agents=len(model.agents),
        width=model.width, height=model.height,
        aborted=int(bool(getattr(model, "aborted", False))),
        abort_reason=abort_reason, capped_T=capped_T, capped_wall=capped_wall,
        t_end=float(getattr(model, "time", 0.0)), frac_arrived=frac_arrived,
        wallclock_s=float(wall_s),
        fuel_saved_pct=s.get("fuel_saved_pct", np.nan),
        avg_delay=s.get("avg_delay", np.nan),
        min_sep_min=float(np.min(min_seps)) if len(min_seps) > 0 else np.nan,
        **shares, **applied, runtime_value=runtime_value,
    )

def _apply_overrides_inplace(p: Params, overrides: Dict[str, Any]) -> Dict[str, Any]:
    originals: Dict[str, Any] = {}
    for k, v in overrides.items():
        if hasattr(p, k):
            originals[k] = getattr(p, k); setattr(p, k, v)
    return originals

def _restore_overrides_inplace(p: Params, originals: Dict[str, Any]) -> None:
    for k, v in originals.items():
        setattr(p, k, v)

def _worker_one(scenario: str, factor: str, value: float, seed: int) -> Dict[str, Any]:
    p = _cfg.PARAMS
    overrides: Dict[str, Any] = {}
    if hasattr(p, "sim_wall_time_cap_s"): overrides["sim_wall_time_cap_s"] = float(WALL_CAP_S)
    if hasattr(p, "sim_time_cap_T"):      overrides["sim_time_cap_T"] = float(CAP_T)
    n_agents_override = None
    if factor == "N_AGENTS":
        n_agents_override = int(value)
    elif hasattr(p, factor):
        overrides[factor] = float(value)

    originals = _apply_overrides_inplace(p, overrides)
    try:
        t0 = time.perf_counter()
        model, telemetry, _ = run_to_completion(
            width=MODEL_WIDTH, height=MODEL_HEIGHT,
            n_agents=(n_agents_override if n_agents_override is not None else N_AGENTS),
            seed=seed, scenario=scenario,
            hist_skip=5, hist_max=300, capture_history=False
        )
        wall = time.perf_counter() - t0
        return collect_metrics(model, telemetry, scenario, seed,
                               {"factor": factor, "value": float(value)}, wall)
    finally:
        _restore_overrides_inplace(p, originals)

# ----- Plots -----

def _figure_caption_caps(sub: pd.DataFrame) -> str:
    if {"capped_T","capped_wall"}.issubset(sub.columns):
        capT = float(sub["capped_T"].mean()) * 100.0
        capW = float(sub["capped_wall"].mean()) * 100.0
        if capT > 0 or capW > 0:
            return f"Share of capped runs - sim-time: {capT:.0f}%, wall-time: {capW:.0f}%."
    return ""

def plot_combined_raw_subplots(df: pd.DataFrame, factor: str, scenario: str, outdir: str):
    # Per-factor response curves across all metrics
    sub = df[(df["factor"] == factor) & (df["scenario"] == scenario)].copy()
    if sub.empty: return

    multi_seed = (scenario == "fourcol_lr") and (sub["seed"].nunique() > 1)
    seed_colors = {}
    if multi_seed:
        seeds = sorted(sub["seed"].unique())
        default_colors = plt.rcParams["axes.prop_cycle"].by_key().get("color", [f"C{i}" for i in range(10)])
        for i, s in enumerate(seeds):
            seed_colors[int(s)] = default_colors[i % len(default_colors)]

    fig, axes = plt.subplots(4, 2, figsize=(10.5, 12), sharex=True)
    axes = axes.ravel()

    for i, (col, _ylab) in enumerate(_METRICS):
        ax = axes[i]
        if multi_seed:
            # Overlay lines per seed with distinct colors
            for s in sorted(sub["seed"].unique()):
                g = sub[sub["seed"] == s].sort_values("value")
                xs = g["value"].to_numpy(dtype=float)
                y  = g[col].to_numpy(dtype=float)
                ax.plot(xs, y, marker="o", linewidth=1.4, alpha=0.9,
                        color=seed_colors[int(s)])
        else:
            g = sub.sort_values("value")
            xs = g["value"].to_numpy(dtype=float); y = g[col].to_numpy(dtype=float)
            ax.plot(xs, y, marker="o", linewidth=1.8, alpha=0.95)

        ax.set_ylabel(_lbl_metric(col))
        if not np.any(np.isfinite(sub[col].to_numpy(dtype=float))):
            ax.text(0.5, 0.5, "no finite data", transform=ax.transAxes,
                    ha="center", va="center", fontsize=10, color="gray")

    axes[-2].set_xlabel(_lbl_factor(factor))
    axes[-1].set_xlabel(_lbl_factor(factor))

    scen_label = _lbl_scenario(scenario)
    fig.suptitle(f"One-at-a-time sweep of {_lbl_factor(factor)} - {scen_label}", y=0.995)
    caption = _figure_caption_caps(sub)
    if caption:
        fig.text(0.01, 0.005, caption, ha="left", va="bottom", fontsize=9, color="dimgray")

    fig.tight_layout(rect=[0, 0.02, 1, 0.97])
    fig.savefig(os.path.join(outdir, f"{factor}__combined_raw.png"), bbox_inches="tight")
    plt.close(fig)

# ----- Stats utils -----

def _polyfit_r2(x: np.ndarray, y: np.ndarray, deg: int) -> float:
    mask = np.isfinite(x) & np.isfinite(y); x, y = x[mask], y[mask]
    if x.size < deg + 1: return np.nan
    coeffs = np.polyfit(x, y, deg); yhat = np.polyval(coeffs, x)
    ss_res = np.nansum((y - yhat)**2); ss_tot = np.nansum((y - np.nanmean(y))**2)
    return float(1.0 - ss_res / ss_tot) if ss_tot != 0 else np.nan

def _linfit(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    mask = np.isfinite(x) & np.isfinite(y); x, y = x[mask], y[mask]
    if x.size < 2: return (np.nan, np.nan, np.nan)
    slope, intercept = np.polyfit(x, y, 1); r2 = _polyfit_r2(x, y, 1)
    return float(slope), float(intercept), float(r2)

def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y); x, y = x[mask], y[mask]
    if x.size < 3: return np.nan
    if np.nanstd(x) < 1e-12 or np.nanstd(y) < 1e-12: return np.nan
    rx = pd.Series(x).rank(method="average").to_numpy()
    ry = pd.Series(y).rank(method="average").to_numpy()
    r = np.corrcoef(rx, ry)[0, 1]; return float(r)

def build_base_map() -> dict:
    base_map = {name: float(getattr(PARAMS, name)) for name in PARAM_NUMERIC_FACTORS if hasattr(PARAMS, name)}
    base_map["N_AGENTS"] = float(N_AGENTS); return base_map

def compute_stats(df_raw: pd.DataFrame, base_map: dict, metrics=_METRICS, scenario: str | None = None) -> pd.DataFrame:
    data = df_raw if scenario is None else df_raw[df_raw["scenario"] == scenario]
    xcol = "runtime_value" if "runtime_value" in data.columns else "value"

    def summarize(one: pd.DataFrame, factor: str, metric_col: str) -> dict | None:
        sub = one[one["factor"] == factor].copy()
        if sub.empty: return None
        capT_all = float(sub["capped_T"].mean()) if "capped_T" in sub.columns else 0.0
        capW_all = float(sub["capped_wall"].mean()) if "capped_wall" in sub.columns else 0.0
        if {"capped_T","capped_wall"}.issubset(sub.columns):
            sub = sub[(sub["capped_T"] == 0) & (sub["capped_wall"] == 0)]
        x = sub[xcol].to_numpy(dtype=float); y = sub[metric_col].to_numpy(dtype=float)
        x0 = float(base_map.get(factor, np.nan))
        if np.isfinite(x0) and x.size > 0:
            idx0 = int(np.nanargmin(np.abs(x - x0))); y0 = float(y[idx0]) if np.isfinite(y[idx0]) else np.nan
        else:
            y0 = np.nan
        y_min = float(np.nanmin(y)) if y.size else np.nan
        y_max = float(np.nanmax(y)) if y.size else np.nan
        y_rng = y_max - y_min if (np.isfinite(y_max) and np.isfinite(y_min)) else np.nan
        y_mean = float(np.nanmean(y)) if y.size else np.nan
        y_sd = float(np.nanstd(y, ddof=1)) if x.size >= 2 else np.nan
        cv = (y_sd / abs(y_mean)) if (np.isfinite(y_sd) and abs(y_mean) > 0) else np.nan
        pct_range = (y_rng / abs(y0) * 100.0) if (np.isfinite(y_rng) and np.isfinite(y0) and abs(y0) > 0) else np.nan
        slope, intercept, r2_lin = _linfit(x, y); r2_quad = _polyfit_r2(x, y, 2)
        delta_r2 = (r2_quad - r2_lin) if (np.isfinite(r2_quad) and np.isfinite(r2_lin)) else np.nan
        elasticity = (slope * (x0 / y0)) if (np.isfinite(slope) and np.isfinite(x0) and np.isfinite(y0) and abs(y0) > 0) else np.nan
        rho = _spearman(x, y)
        return dict(
            scenario=sub["scenario"].iloc[0] if "scenario" in sub.columns and len(sub)>0 else (scenario or "unknown"),
            factor=factor, metric=metric_col, n=len(sub),
            base_x=x0, base_y=y0, y_min=y_min, y_max=y_max, y_range=y_rng,
            y_mean=y_mean, y_sd=y_sd, cv=cv, pct_range=pct_range,
            slope=slope, r2_lin=r2_lin, r2_quad=r2_quad, delta_r2=delta_r2,
            elasticity=elasticity, spearman_rho=rho,
            cap_ratio_T=capT_all, cap_ratio_wall=capW_all,
            unique_x=sub[xcol].nunique()
        )

    rows = []
    metric_cols = [m[0] for m in metrics]
    for fac in sorted(data["factor"].dropna().unique()):
        for mcol in metric_cols:
            r = summarize(data, fac, mcol)
            if r is not None: rows.append(r)
    return pd.DataFrame(rows)

# ----- Analysis plots -----

def plot_tornado_percent(stats_df: pd.DataFrame, metric_col: str, outdir: str, top_n: int = 12):
    sub = stats_df[stats_df["metric"] == metric_col].copy()
    if sub.empty: return
    safe = sub["base_y"].abs() > 1e-12; sub = sub[safe].copy()
    if sub.empty: return

    d_low  = (sub["y_min"] / sub["base_y"] - 1.0) * 100.0
    d_high = (sub["y_max"] / sub["base_y"] - 1.0) * 100.0
    score = np.maximum(d_low.abs(), d_high.abs())
    sub = sub.assign(d_low=d_low, d_high=d_high, score=score).sort_values("score", ascending=False).head(top_n)

    ylabels = [_lbl_factor(f) for f in sub["factor"]]
    ypos = np.arange(len(sub))[::-1]
    fig, ax = plt.subplots(figsize=(10, max(5, 0.45*len(sub)+1.5)))
    ax.barh(ypos, sub["d_low"],  alpha=0.9, label="Min vs baseline")
    ax.barh(ypos, sub["d_high"], alpha=0.9, label="Max vs baseline")
    ax.axvline(0.0, color="k", linewidth=1.0)
    ax.set_yticks(ypos); ax.set_yticklabels(ylabels); ax.invert_yaxis()
    ax.set_xlabel(f"Relative change in {_lbl_metric(metric_col)} (%)")
    ax.set_title(f"Relative sensitivity (tornado) - {_lbl_metric(metric_col)}")
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"tornado_{metric_col}_pct.png"), bbox_inches="tight")
    plt.close(fig)

def plot_heatmap_pct_range_log_swapped(stats_df: pd.DataFrame, outpath: str, title: str,
                                       vmin=None, vmax=None):
    piv = stats_df.pivot(index="metric", columns="factor", values="pct_range")
    rows = [ _lbl_metric(r) for r in list(piv.index) ]   # metrics on Y
    cols = [ _lbl_factor(c) for c in list(piv.columns) ] # factors on X
    data = piv.values.astype(float)

    pos_vals = data[data > 0]
    if pos_vals.size == 0:
        print("[HEATMAP] No positive pct_range values to plot (log scale)."); return
    if vmin is None: vmin = float(np.nanmin(pos_vals))
    if vmax is None: vmax = float(np.nanmax(pos_vals))

    M = np.ma.masked_invalid(data)
    M = np.ma.masked_less_equal(M, 0.0)

    try: cmap = plt.get_cmap("turbo").copy()
    except Exception: cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(color=(0.95, 0.95, 0.95))

    fig_w = max(7, 0.4 * len(cols) + 1.5)
    fig_h = max(5.5, 0.55 * len(rows) + 1.5)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = ax.imshow(M, aspect="auto", cmap=cmap, norm=LogNorm(vmin=vmin, vmax=vmax))
    ax.set_yticks(np.arange(len(rows))); ax.set_yticklabels(rows)
    ax.set_xticks(np.arange(len(cols))); ax.set_xticklabels(cols, rotation=45, ha="right")
    ax.set_title(title)
    cb = fig.colorbar(im, ax=ax, shrink=0.82); cb.set_label("Percent range around baseline (%) - log scale")
    fig.tight_layout()
    fig.savefig(outpath, bbox_inches="tight")
    plt.close(fig)

def plot_bar_top(stats_df: pd.DataFrame, metric_col: str, val_col: str, outpath: str,
                 title: str, absval: bool = True, top_n: int = 12):
    sub = stats_df[stats_df["metric"] == metric_col].copy()
    if sub.empty: return
    sub["score"] = sub[val_col].abs() if absval else sub[val_col]
    sub = sub.replace([np.inf, -np.inf], np.nan).dropna(subset=["score"]).sort_values("score", ascending=False).head(top_n)
    if sub.empty: return
    ylabels = [_lbl_factor(f) for f in sub["factor"]]
    ypos = np.arange(len(sub))[::-1]
    fig, ax = plt.subplots(figsize=(10, max(5, 0.45*len(sub)+1.5)))
    ax.barh(ypos, sub[val_col], alpha=0.9)
    ax.set_yticks(ypos); ax.set_yticklabels(ylabels); ax.invert_yaxis()
    ax.set_title(title); ax.set_xlabel(val_col)
    fig.tight_layout(); fig.savefig(outpath, bbox_inches="tight"); plt.close(fig)

def plot_caps_bar(df_raw: pd.DataFrame, outpath: str):
    if not {"capped_T", "capped_wall"}.issubset(df_raw.columns): return
    caps = df_raw.groupby("factor")[["capped_T", "capped_wall"]].mean().sort_values("capped_T", ascending=False)
    factors = list(caps.index); y = np.arange(len(factors))[::-1]
    labels = [_lbl_factor(f) for f in factors]
    fig, ax = plt.subplots(figsize=(10, max(5, 0.45*len(factors)+1.5)))
    ax.barh(y, caps.loc[factors, "capped_T"] * 100.0, alpha=0.85, label="Sim-time cap")
    ax.barh(y, caps.loc[factors, "capped_wall"] * 100.0, alpha=0.85, label="Wall-time cap")
    ax.set_yticks(y); ax.set_yticklabels(labels); ax.invert_yaxis()
    ax.set_xlabel("Share of capped runs (%)")
    ax.set_title("Termination by caps across factor sweeps")
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout(); fig.savefig(outpath, bbox_inches="tight"); plt.close(fig)

# ----- Validation -----

def validate(df: pd.DataFrame):
    print("\n[VALIDATION]")
    for fac in sorted(df["factor"].unique()):
        sub = df[df["factor"] == fac]
        uniq_req  = sub["value"].nunique()
        uniq_seen = sub["runtime_value"].nunique() if "runtime_value" in sub.columns else -1
        capT = float(sub["capped_T"].mean()) if "capped_T" in sub.columns else 0.0
        capW = float(sub["capped_wall"].mean()) if "capped_wall" in sub.columns else 0.0
        print(f"- {fac}: values={uniq_req}  runtime_values={uniq_seen}  capped_T={capT*100:.0f}%  capped_wall={capW*100:.0f}%")
        if uniq_seen != uniq_req:
            print("  ! MISMATCH: requested vs runtime values differ (check factor name or patch)")

# ----- I/O Helpers -----

def scenario_outdir(scenario: str) -> str:
    d = os.path.join(OUTROOT, scenario)
    os.makedirs(d, exist_ok=True); return d

def scenario_csv_path(scenario: str) -> str:
    return os.path.join(scenario_outdir(scenario), f"OAT_{scenario}.csv")

def load_df_if_exists(scenario: str) -> pd.DataFrame | None:
    path = scenario_csv_path(scenario)
    if os.path.isfile(path):
        try:
            df = pd.read_csv(path)
            req = {"scenario","factor","value","runtime_value","seed"}
            if not req.issubset(df.columns):
                print(f"[LOAD] {scenario}: CSV missing required columns; skipping load.")
                return None
            print(f"[LOAD] {scenario}: loaded {len(df)} rows from {path}")
            return df
        except Exception as e:
            print(f"[LOAD] {scenario}: failed to read CSV: {e}")
    return None

# ----- Scenario pipeline -----

def run_scenario(scenario: str) -> pd.DataFrame:
    outdir = scenario_outdir(scenario)

    # Seed policy
    seeds_for_scen = [SEED + SEED_OFFSET + i for i in range(N_SEEDS)] if scenario == "fourcol_lr" else [SEED + SEED_OFFSET]

    scen_label = _lbl_scenario(scenario)
    print(f"\n[SCENARIO] {scen_label} - levels={LEVELS} range=±{int(RANGE_PCT*100)}% "
          f"caps: T={CAP_T}s, wall={WALL_CAP_S}s  seeds={len(seeds_for_scen)} "
          f"parallel={'on' if USE_PARALLEL else 'off'} workers={WORKERS}")

    # Build tasks
    tasks: List[Tuple[str, float, int]] = []
    for name in PARAM_NUMERIC_FACTORS:
        if not hasattr(PARAMS, name):
            print(f"[SWEEP] Skip unknown PARAMS factor: {name}"); continue
        base = float(getattr(PARAMS, name))
        values = sweep_values_around(base, LEVELS, RANGE_PCT, nonneg=True)
        print(f"[SWEEP] {name}: base={base:.6g}  range=[{values[0]:.6g}, {values[-1]:.6g}]  (n={len(values)})")
        for v in values:
            for seed_i in seeds_for_scen:
                tasks.append((name, float(v), seed_i))

    baseN = int(N_AGENTS)
    n_values = sweep_integers_around(baseN, LEVELS, RANGE_PCT)
    print(f"[SWEEP] N_AGENTS: base={baseN}  range=[{n_values[0]}, {n_values[-1]}]  (n={len(n_values)})")
    for nv in n_values:
        for seed_i in seeds_for_scen:
            tasks.append(("N_AGENTS", float(nv), seed_i))

    rows: List[Dict[str, Any]] = []
    if USE_PARALLEL and WORKERS > 1:
        with ProcessPoolExecutor(max_workers=WORKERS) as ex:
            futs = [ex.submit(_worker_one, scenario, fac, val, seed) for (fac, val, seed) in tasks]
            for i, fut in enumerate(as_completed(futs), 1):
                rows.append(fut.result())
                if i % 50 == 0 or i == len(tasks):
                    print(f"[SWEEP:{scenario}] completed {i}/{len(tasks)}")
    else:
        for i, (fac, val, seed) in enumerate(tasks, 1):
            rows.append(_worker_one(scenario, fac, val, seed))
            if i % 50 == 0 or i == len(tasks):
                print(f"[SWEEP:{scenario}] completed {i}/{len(tasks)}")

    df = pd.DataFrame(rows)
    df_path = scenario_csv_path(scenario)
    df.to_csv(df_path, index=False)
    print(f"[SAVE] {scen_label}: {len(df)} rows -> {df_path}")
    return df

def per_scenario_plots_and_stats(df: pd.DataFrame, scenario: str):
    outdir = scenario_outdir(scenario)
    validate(df)
    for f in sorted(df["factor"].unique()):
        plot_combined_raw_subplots(df, f, scenario, outdir)

    BASE_MAP = build_base_map()
    df["base_value"] = df["factor"].map(BASE_MAP)
    stats = compute_stats(df, BASE_MAP, scenario=scenario)
    scen_label = _lbl_scenario(scenario)

    stats_path = os.path.join(outdir, f"OAT_{scenario}_stats.csv")
    stats.to_csv(stats_path, index=False)
    print(f"[STATS] {scen_label}: -> {stats_path}")

    # per-scenario analysis
    for mcol, _label in _METRICS:
        plot_tornado_percent(stats, mcol, outdir, top_n=TORNADO_TOP_N)
        plot_bar_top(stats, mcol, "elasticity",
                     os.path.join(outdir, f"top_elasticity_{mcol}.png"),
                     title=f"Elasticity of {_lbl_metric(mcol)} (|slope·x0/y0|) - {scen_label}", absval=True, top_n=TORNADO_TOP_N)
        plot_bar_top(stats, mcol, "spearman_rho",
                     os.path.join(outdir, f"top_spearman_{mcol}.png"),
                     title=f"Monotonic association (Spearman rho) - {_lbl_metric(mcol)} - {scen_label}", absval=True, top_n=TORNADO_TOP_N)
        plot_bar_top(stats, mcol, "delta_r2",
                     os.path.join(outdir, f"top_deltar2_{mcol}.png"),
                     title=f"Nonlinearity (Delta R^2 quadratic-linear) - {_lbl_metric(mcol)} - {scen_label}", absval=False, top_n=TORNADO_TOP_N)

    # heatmap (log)
    stats_pos = stats["pct_range"].to_numpy()
    stats_pos = stats_pos[np.isfinite(stats_pos) & (stats_pos > 0)]
    vmin = float(np.min(stats_pos)) if stats_pos.size else None
    vmax = float(np.max(stats_pos)) if stats_pos.size else None
    plot_heatmap_pct_range_log_swapped(
        stats,
        os.path.join(outdir, "heatmap_pct_range_log_swapped.png"),
        title=f"Sensitivity by factor and metric (percent range, log scale) - {scen_label}",
        vmin=vmin, vmax=vmax
    )
    return stats

def compare_scenarios(stats_by_scen: Dict[str, pd.DataFrame]):
    os.makedirs(OUTROOT, exist_ok=True)

    # Global vmin/vmax across scenarios
    all_pos_list = []
    for s in stats_by_scen.values():
        v = s["pct_range"].to_numpy()
        v = v[np.isfinite(v) & (v > 0)]
        if v.size: all_pos_list.append(v)
    if len(all_pos_list):
        all_pos_arr = np.concatenate(all_pos_list)
        gmin, gmax = float(np.min(all_pos_arr)), float(np.max(all_pos_arr))
    else:
        gmin = gmax = None

    # Multi-panel heatmaps
    n = len(stats_by_scen)
    fig, axes = plt.subplots(1, n, figsize=(8*n, 6.5), squeeze=False)
    try: cmap = plt.get_cmap("turbo").copy()
    except Exception: cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(color=(0.95, 0.95, 0.95))

    last_im = None
    for ax, (scen, stats) in zip(axes[0], stats_by_scen.items()):
        piv = stats.pivot(index="metric", columns="factor", values="pct_range")
        rows = [ _lbl_metric(r) for r in list(piv.index) ]
        cols = [ _lbl_factor(c) for c in list(piv.columns) ]
        data = piv.values.astype(float)
        if gmin is None:
            ax.set_axis_off(); continue
        M = np.ma.masked_invalid(data)
        M = np.ma.masked_less_equal(M, 0.0)
        last_im = ax.imshow(M, aspect="auto", cmap=cmap, norm=LogNorm(vmin=gmin, vmax=gmax))
        ax.set_title(_lbl_scenario(scen))
        ax.set_yticks(np.arange(len(rows))); ax.set_yticklabels(rows)
        ax.set_xticks(np.arange(len(cols))); ax.set_xticklabels(cols, rotation=45, ha="right")
    fig.suptitle("Cross-scenario sensitivity (percent range around baseline, log scale)")
    if gmin is not None and last_im is not None:
        cbar = fig.colorbar(last_im, ax=axes.ravel().tolist(), shrink=0.7)
        cbar.set_label("Percent range around baseline (%) - log scale")
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    fig.savefig(os.path.join(OUTROOT, "heatmap_pct_range_log_compare_swapped.png"), bbox_inches="tight")
    plt.close(fig)

    # Grouped bars per metric: top factors by max pct_range across scenarios
    topN = 12
    any_stats = next(iter(stats_by_scen.values()))
    metrics = any_stats["metric"].unique()
    scenarios = list(stats_by_scen.keys())
    for m in metrics:
        frames = []
        for scen, st in stats_by_scen.items():
            sub = st[st["metric"] == m][["factor", "pct_range"]].copy()
            sub = sub.set_index("factor").rename(columns={"pct_range": _lbl_scenario(scen)})
            frames.append(sub)
        tbl = pd.concat(frames, axis=1)
        tbl["max_any"] = tbl.max(axis=1, numeric_only=True)
        tbl = tbl.sort_values("max_any", ascending=False).head(topN).drop(columns=["max_any"])
        if tbl.empty: continue

        factors = [ _lbl_factor(f) for f in list(tbl.index) ]
        x = np.arange(len(factors)); width = 0.8 / max(1, len(scenarios))
        fig, ax = plt.subplots(figsize=(max(10, 0.8*len(factors)+4), 6))
        for i, scen in enumerate([_lbl_scenario(s) for s in scenarios]):
            y = tbl[scen].to_numpy(dtype=float)
            ax.bar(x + i*width, y, width, label=scen)
        ax.set_xticks(x + width*(len(scenarios)-1)/2)
        ax.set_xticklabels(factors, rotation=45, ha="right")
        ax.set_ylabel("Percent range around baseline (%)")
        ax.set_title(f"Most sensitive factors for {_lbl_metric(m)} (by scenario)")
        ax.legend(ncol=min(3, len(scenarios)), frameon=True)
        ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout(); fig.savefig(os.path.join(OUTROOT, f"compare_{m}_pct_range_grouped.png"), bbox_inches="tight"); plt.close(fig)

# ----- Main -----

def main():
    os.makedirs(OUTROOT, exist_ok=True)
    dfs: Dict[str, pd.DataFrame] = {}
    stats_map: Dict[str, pd.DataFrame] = {}

    for scen in SCENARIOS:
        df_loaded = load_df_if_exists(scen)

        # Decide whether to run sim
        if DO_RUN_SIM:
            if SKIP_IF_CSV_EXISTS and df_loaded is not None:
                print(f"[SKIP] {_lbl_scenario(scen)}: CSV exists, skipping simulation.")
                df = df_loaded
            else:
                df = run_scenario(scen)
        else:
            if df_loaded is None:
                print(f"[WARN] {_lbl_scenario(scen)}: no CSV present and DO_RUN_SIM=False. Skipping scenario.")
                continue
            df = df_loaded

        dfs[scen] = df

        if DO_MAKE_PLOTS:
            stats = per_scenario_plots_and_stats(df, scen)
            stats_map[scen] = stats

    # Cross-scenario figures
    if DO_MAKE_PLOTS and len(stats_map) >= 1:
        compare_scenarios(stats_map)

    print("\n[DONE]")
    for scen in dfs.keys():
        print(f"  - {_lbl_scenario(scen)}: {scenario_outdir(scen)}")

if __name__ == "__main__":
    main()
