# --------------
# Stigmergic Agent Based Formation Flight - plots.py
# Figure builders for the ABFF model
# --------------
from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt

__all__ = [
    "fig_metrics_per_flight",
    "fig_trajectories_over_emissions",
    "fig_speeds_with_events",
    "fig_system_state_counts",
]

# ----- Function Helpers -----
def contiguous_segments(boolean_array: np.ndarray):
    # Yield (t0_idx, t1_idx) half-open segments where boolean_array is True
    a = boolean_array.astype(np.int8)
    da = np.diff(np.concatenate(([0], a, [0])))
    starts = np.where(da == 1)[0]
    ends = np.where(da == -1)[0]
    for s, e in zip(starts, ends):
        yield s, e  

def auto_vrange_positive(H: np.ndarray):
    #Return (vmin, vmax) focused on positive values, or None if all zero
    pos = H[H > 0]
    if pos.size == 0:
        return None
    vmax = float(np.percentile(pos, 99))
    return 0.0, max(vmax, 1e-9)

def _composite_emissions(emiss_history, time_history, tau_half, t_end):
    """
    Build a composite of *emission* snapshots E_t ≈ max(H_t - H_{t-1}, 0).

    If tau_half > 0: weight newer snapshots: w_t = 0.5 ** ((t_end - t_t) / tau_half)
    If tau_half <= 0: uniform weights.
    """
    if not emiss_history:
        return None
    if tau_half and tau_half > 0:
        weights = np.array([0.5 ** (max(0.0, t_end - ti) / tau_half) for ti in time_history],
                           dtype=np.float32)
    else:
        weights = np.ones(len(emiss_history), dtype=np.float32)

    Hc = None
    for w, E in zip(weights, emiss_history):
        if Hc is None:
            Hc = w * E.astype(np.float32, copy=False)
        else:
            Hc += w * E.astype(np.float32, copy=False)
    return Hc

# ----- Figures -----
def fig_metrics_per_flight(model: ABFFModel):
    arrived = [a for a in model.agents if a.arrived]
    if not arrived:
        fig, ax = plt.subplots(figsize=(8, 3), dpi=100)
        ax.text(0.5, 0.5, "No arrived flights", ha="center", va="center")
        ax.axis("off")
        fig.tight_layout()
        return fig

    arrived.sort(key=lambda x: x.aid)
    labels = [f"A{a.aid}" for a in arrived]

    bdist = np.array([a.baseline_dist for a in arrived], dtype=float)
    adist = np.array([a.actual_dist for a in arrived], dtype=float)
    btime = np.array([a.baseline_time for a in arrived], dtype=float)
    atime = np.array([a.actual_time for a in arrived], dtype=float)
    bfuel = np.array([a.baseline_fuel_units for a in arrived], dtype=float)
    afuel = np.array([a.actual_fuel_units for a in arrived], dtype=float)

    x = np.arange(len(arrived))
    w = 0.38

    fig, axs = plt.subplots(1, 3, figsize=(14, 4.6), dpi=110)

    # Distance
    ax = axs[0]
    ax.bar(x - w/2, bdist, width=w, label="Minimum Distance Path", alpha=0.85)
    ax.bar(x + w/2, adist, width=w, label="Pheromone Induced Path", alpha=0.85)
    ax.set_title("Distance per flight")
    ax.set_xticks(x, labels, rotation=45, ha="right")
    ax.set_ylabel("units")
    ax.set_xlabel("Aircraft")
    ax.grid(True, axis="y", alpha=0.3)

    # Time
    ax = axs[1]
    ax.bar(x - w/2, btime, width=w, label="Minimum Distance Path", alpha=0.85)
    ax.bar(x + w/2, atime, width=w, label="Pheromone Induced Path", alpha=0.85)
    ax.set_title("Time per flight")
    ax.set_xticks(x, labels, rotation=45, ha="right")
    ax.set_ylabel("seconds")
    ax.set_xlabel("Aircraft")
    ax.grid(True, axis="y", alpha=0.3)

    # Fuel
    ax = axs[2]
    ax.bar(x - w/2, bfuel, width=w, label="Minimum Distance Path", alpha=0.85)
    ax.bar(x + w/2, afuel, width=w, label="Pheromone Induced Path", alpha=0.85)
    ax.set_title("Fuel per flight")
    ax.set_xticks(x, labels, rotation=45, ha="right")
    ax.set_ylabel("fuel units")
    ax.set_xlabel("Aircraft")
    ax.grid(True, axis="y", alpha=0.3)

    # Labels
    with np.errstate(divide="ignore", invalid="ignore"):
        dist_pct = (adist / np.maximum(bdist, 1e-9) - 1.0) * 100.0
        time_pct = (atime / np.maximum(btime, 1e-9) - 1.0) * 100.0
        fuel_sav_pct = -(1.0 - afuel / np.maximum(bfuel, 1e-9)) * 100.0

    for i, pct in enumerate(dist_pct):
        if np.isfinite(pct):
            axs[0].text(i + w/2, max(bdist[i], adist[i]) * 1.02, f"{pct:+.1f}%",
                        ha="center", va="bottom", fontsize=8)
    for i, pct in enumerate(time_pct):
        if np.isfinite(pct):
            axs[1].text(i + w/2, max(btime[i], atime[i]) * 1.02, f"{pct:+.1f}%",
                        ha="center", va="bottom", fontsize=8)
    for i, pct in enumerate(fuel_sav_pct):
        if np.isfinite(pct):
            axs[2].text(i + w/2, max(bfuel[i], afuel[i]) * 1.02, f"{pct:.1f}%",
                        ha="center", va="bottom", fontsize=8)

    # Legend + title layout
    handles, labels_leg = None, None
    for ax in axs:
        h, l = ax.get_legend_handles_labels()
        if h:
            handles, labels_leg = h, l
            break

    fig.suptitle("Flight metrics comparison", y=0.975, fontsize=12)
    if handles:
        fig.legend(handles, labels_leg, loc="upper center", ncol=2, frameon=False,
                   bbox_to_anchor=(0.5, 0.94))
    fig.tight_layout(rect=(0, 0, 1, 0.88), pad=1.0)
    return fig

def fig_trajectories_over_emissions(model: ABFFModel, telemetry, emiss_history, time_history, tau_half):
    fig, ax = plt.subplots(figsize=(12, 7), dpi=110)
    ax.set_xlim(0, model.width)
    ax.set_ylim(0, model.height)
    ax.set_facecolor("#f0f0f0")
    ax.grid(True, color="#cfcfcf", linestyle="--", linewidth=0.6)

    Hc = _composite_emissions(emiss_history, time_history, tau_half=tau_half, t_end=model.time)
    if Hc is None:
        Hc = np.array(model.pher.conc, copy=False)

    vr = auto_vrange_positive(Hc)
    if vr is not None:
        vmin, vmax = vr
        ax.imshow(
            np.flipud(Hc),
            extent=[0, model.width, 0, model.height],
            cmap="magma",
            vmin=vmin, vmax=vmax,
            alpha=0.75, interpolation="bilinear", zorder=0
        )

    # Trajectories
    xs_list, ys_list = telemetry["xs"], telemetry["ys"]
    n = len(xs_list)
    for i in range(n):
        xs = np.array(xs_list[i]); ys = np.array(ys_list[i])
        ax.plot(xs, ys, linewidth=1.2, alpha=0.9, zorder=2)

    # Origins/Destinations
    for a in model.agents:
        ox, oy = a.origin; dx, dy = a.dest
        ax.plot([ox, dx], [oy, dy], color=(0.2, 0.5, 1.0, 0.25), linewidth=1.0, zorder=1)
        ax.plot(ox, oy, marker="s", color="black", markersize=5, zorder=3)
        ax.plot(dx, dy, marker="*", color="crimson", markersize=7, zorder=3)

    ax.set_title("Trajectories with emission heatmap per time step")
    fig.tight_layout()
    return fig

def fig_speeds_with_events(model: ABFFModel, telemetry):
    T = telemetry["T"]
    vs_list = telemetry["vs"]
    foll_list = telemetry["following"]
    inslot_list = telemetry["inslot"]
    avoid_list = telemetry.get("avoiding", [[] for _ in vs_list])
    arr_list = telemetry["arrived"]
    hw_list   = telemetry.get("heading_window_blocked", [[] for _ in vs_list])
    corr_list = telemetry.get("corridor_blocked", [[] for _ in vs_list])


    n = len(vs_list)
    rows = 3
    cols = int(np.ceil(n / rows))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.3 * rows), dpi=110, squeeze=False)
    vmax = model.params.v_max

    for i in range(n):
        r, c = divmod(i, cols)
        ax = axes[r, c]
        v = np.array(vs_list[i], dtype=float)
        following = np.array(foll_list[i], dtype=bool)
        inslot = np.array(inslot_list[i], dtype=bool)
        arrived = np.array(arr_list[i], dtype=bool)
        avoiding = np.array(avoid_list[i], dtype=bool)  
        hw = np.array(hw_list[i], dtype=bool)
        co = np.array(corr_list[i], dtype=bool)

        for s0, s1 in contiguous_segments(co):
            ax.axvspan(T[s0], T[s1-1], color="plum", alpha=0.18, lw=0)         
        for s0, s1 in contiguous_segments(hw):
            ax.axvspan(T[s0], T[s1-1], color="lightskyblue", alpha=0.18, lw=0)  
        for s0, s1 in contiguous_segments(avoiding):           
            ax.axvspan(T[s0], T[s1-1], color="tomato", alpha=0.20, lw=0)  
        for s0, s1 in contiguous_segments(following & (~inslot)):
            ax.axvspan(T[s0], T[s1-1], color="gold", alpha=0.22, lw=0)
        for s0, s1 in contiguous_segments(inslot):
            ax.axvspan(T[s0], T[s1-1], color="mediumseagreen", alpha=0.22, lw=0)
        for s0, s1 in contiguous_segments(arrived):
            ax.axvspan(T[s0], T[s1-1], color="gray", alpha=0.20, lw=0)

        ax.plot(T, v, lw=1.2)
        ax.set_ylim(0, vmax * 1.1)
        ax.set_title(f"A{i}")
        ax.set_ylabel("speed")
        ax.set_xlabel("t [s]")
        ax.grid(True, alpha=0.25)

    total_axes = rows * cols
    for k in range(n, total_axes):
        r, c = divmod(k, cols)
        axes[r, c].axis("off")

    # Legend + title
    handles = [
    plt.Rectangle((0,0),1,1, color="lightskyblue", alpha=0.18, label="heading window block"),
    plt.Rectangle((0,0),1,1, color="plum",        alpha=0.18, label="corridor block"),
    plt.Rectangle((0,0),1,1, color="gold",        alpha=0.22, label="following"),
    plt.Rectangle((0,0),1,1, color="mediumseagreen", alpha=0.22, label="in-slot"),
    plt.Rectangle((0,0),1,1, color="tomato",      alpha=0.20, label="avoiding"),
    plt.Rectangle((0,0),1,1, color="gray",        alpha=0.20, label="arrived"),
    ]
    fig.suptitle("Speeds with event shading", y=0.975, fontsize=12)
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.94))
    fig.tight_layout(rect=(0, 0, 1, 0.88), pad=1.0)
    return fig

def fig_system_state_counts(model: ABFFModel, telemetry):
    #Counts of aircraft in each state over time
    T = telemetry["T"]
    foll = np.array(telemetry["following"], dtype=object)
    inslot = np.array(telemetry["inslot"], dtype=object)
    arrived = np.array(telemetry["arrived"], dtype=object)
    avoid = np.array(telemetry.get("avoiding", []), dtype=object)

    F = np.vstack([np.array(x, dtype=bool) for x in foll])
    S = np.vstack([np.array(x, dtype=bool) for x in inslot])
    A = np.vstack([np.array(x, dtype=bool) for x in arrived])

    if avoid.size:
        AV = np.vstack([np.array(x, dtype=bool) for x in avoid])  
    else:
        AV = np.zeros_like(F, dtype=bool)                  

    C = ~(A | AV | F)

    nC  = C.sum(axis=0)
    nAV = AV.sum(axis=0)                
    nS  = S.sum(axis=0)
    nF  = (F & ~S).sum(axis=0)
    nA  = A.sum(axis=0)

    fig, ax = plt.subplots(figsize=(12, 4), dpi=110)
    ax.plot(T, nC,  label="cruise",   lw=1.6)
    ax.plot(T, nF,  label="following",lw=1.6)
    ax.plot(T, nS,  label="in-slot",  lw=1.6)
    ax.plot(T, nAV, label="avoiding", lw=1.6)  
    ax.plot(T, nA,  label="arrived",  lw=1.6)

    ax.set_xlabel("t [s]")
    ax.set_ylabel("count")
    ax.set_title("System state counts over time")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig
