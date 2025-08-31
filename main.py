# --------------
# Stigmergic Agent Based Formation Flight - main.py
# Script to run the ABFF model
# --------------

from __future__ import annotations
import argparse
import os
from datetime import datetime
import math
import random
from typing import List, Tuple
import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.widgets import Button, Slider

from config import MODEL_WIDTH, MODEL_HEIGHT, N_AGENTS, SEED, PARAMS
from model import ABFFModel, Aircraft
from plots import (
    fig_metrics_per_flight,
    fig_trajectories_over_emissions,
    fig_speeds_with_events,
    fig_system_state_counts,
)

# ----- Scenario helpers -----
def _reset_agent(a: Aircraft, pos: Tuple[float, float], dest: Tuple[float, float]) -> None:
    # Reposition an already-constructed agent and recompute baselines
    a.origin = (float(pos[0]), float(pos[1]))
    a.pos = a.origin
    a.dest = (float(dest[0]), float(dest[1]))
    # Heading to destination 
    dx, dy = a.dest[0] - a.pos[0], a.dest[1] - a.pos[1]
    a.heading = math.atan2(dy, dx)
    a.speed = PARAMS.v_cruise
    a.arrived = False
    a.min_sep = float("inf")
    # Reset trail and metrics
    a.trail = [a.pos]
    a.actual_dist = 0.0
    a.actual_time = 0.0
    a.actual_fuel_units = 0.0
    a.trailing_time = 0.0
    # Baselines
    a.baseline_dist = math.hypot(dx, dy)
    a.baseline_time = a.baseline_dist / max(1e-6, PARAMS.v_cruise)
    a.baseline_fuel_units = a._fuel_rate_for_speed(PARAMS.v_cruise) * a.baseline_time
    # Register with space
    try:
        a.model.space.move_agent(a, a.pos)
    except KeyError:
        a.model.space.place_agent(a, a.pos)


def _apply_scenario(model: ABFFModel, scenario: str, rng: random.Random) -> None:
    # Rewrite initial positions/destinations for the given scenario
    agents: List[Aircraft] = sorted(list(model.agents), key=lambda ag: ag.aid)
    n = len(agents)
    Wd, Hd = model.width, model.height
    mx, my = 80.0, 80.0  # margins

    def linspace(a, b, k): 
        return [a + (b - a) * (i + 1) / (k + 1) for i in range(k)]

    def clamp(v, lo, hi):
        return lo if v < lo else (hi if v > hi else v)

    if scenario == "baseline":
        return

    elif scenario == "single_column":
        ys = linspace(my, Hd - my, n)
        x0 = mx
        xd = Wd - mx
        for a, y in zip(agents, ys):
            _reset_agent(a, (x0, y), (xd, y))

    elif scenario == "diagonal_start":
        # Wider horizontal spread for the diagonal start band
        span_frac = 0.60
        x_left  = mx
        x_right = x_left + span_frac * (Wd - 2 * mx)
        xs = linspace(x_left, x_right, n)
        ys = linspace(my, Hd - my, n)
        for a, x0, y0 in zip(agents, xs, ys):
            _reset_agent(a, (x0, y0), (Wd - mx, y0))

    elif scenario == "fourcol_lr":
        # Random start in 4 left columns -> random end in 4 right columns
        span = 0.22 * Wd
        left_cols  = [mx + i * (span / 3.0) for i in range(4)]
        right_cols = [Wd - mx - span + i * (span / 3.0) for i in range(4)]
        for a in agents:
            x0 = rng.choice(left_cols)
            y0 = rng.uniform(my, Hd - my)
            xd = rng.choice(right_cols)
            yd = rng.uniform(my, Hd - my)
            _reset_agent(a, (x0, y0), (xd, yd))

    elif scenario == "corner_crossing_diagonals":
        # Two bundles of parallel diagonals (NW->SE and SW->NE), with lane spacing and stagger
        lanes = 3                                   # number of parallels per bundle
        lane_sep = 0.06 * min(Wd, Hd)               # spacing between lanes
        stagger_frac = 0.030                        # along-track stagger

        sA = (mx,       Hd - my)    # NW
        eA = (Wd - mx,  my)         # SE
        sB = (mx,       my)         # SW
        eB = (Wd - mx,  Hd - my)    # NE

        def lane_points(s, e, lane_index):
            vx, vy = (e[0] - s[0], e[1] - s[1])
            L = math.hypot(vx, vy) + 1e-9
            ux, uy = vx / L, vy / L
            nx, ny = -uy, ux                    
            offset = (lane_index - (lanes - 1)/2.0) * lane_sep
            s_off = (s[0] + nx*offset, s[1] + ny*offset)
            e_off = (e[0] + nx*offset, e[1] + ny*offset)
            return s_off, e_off, (ux, uy), L

        half = n // 2
        agents_A = agents[:half]
        agents_B = agents[half:]

        for k, a in enumerate(agents_A):
            li = k % lanes
            s, e, u, L = lane_points(sA, eA, li)
            d = min(stagger_frac * L * (k // lanes), 0.15 * L)
            p0 = (s[0] + u[0]*d, s[1] + u[1]*d)
            _reset_agent(a, p0, e)

        for k, a in enumerate(agents_B):
            li = k % lanes
            s, e, u, L = lane_points(sB, eB, li)
            d = min(stagger_frac * L * (k // lanes), 0.15 * L)
            p0 = (s[0] + u[0]*d, s[1] + u[1]*d)
            _reset_agent(a, p0, e)

    elif scenario == "left_ramp":
        # Stacked ramps:
        # - Starts move to the right as you go up (x-start stagger).
        # - Ends are also different (line lengths decrease with height).
        # - Every line rises by the same vertical amount.

        # Tuneable parameters as fractions of usable length
        band_frac        = 0.90   # vertical band thickness
        band_offset      = 0.06   # band offset above bottom
        rise_frac        = 0.10   # same vertical rise for all lines
        start_stagger    = 0.30   # how much to spread the start x across the width
        L_max_frac       = 0.92   # longest length (bottom line)
        L_min_frac       = 0.30   # shortest length (top line)
        end_margin_frac  = 0.02   # keep this margin from the right edge

        Wuse = Wd - 2 * mx
        Huse = Hd - 2 * my
        clamp = lambda v, lo, hi: lo if v < lo else (hi if v > hi else v)

        # y-positions: bottom to top within a low band
        y0 = my + band_offset * Huse
        y1 = y0 + band_frac   * Huse
        ys = linspace(y0, y1, n)

        # start x: left to right stagger
        x_start_min = mx
        # keep some room so even the longest line fits
        x_start_max = (Wd - mx - end_margin_frac * Wuse) - L_min_frac * Wuse
        # limit by desired stagger
        x_start_max = min(x_start_max, x_start_min + start_stagger * Wuse)
        xs = linspace(x_start_min, x_start_max, n)

        # lengths: long (bottom) to short (top)
        if n > 1:
            Ls = [L_max_frac * Wuse - i * (L_max_frac - L_min_frac) * Wuse / (n - 1) for i in range(n)]
        else:
            Ls = [L_max_frac * Wuse]

        rise = rise_frac * Huse

        # Build start/end for each aircraft
        for a, x0, y, L in zip(agents, xs, ys, Ls):
            # different end x for each line
            xe = clamp(x0 + L, mx + 0.05 * Wuse, Wd - mx - end_margin_frac * Wuse)
            ye = clamp(y + rise, my, Hd - my)
            _reset_agent(a, (x0, y), (xe, ye))
    elif scenario == "star":
        # Rays that all pass through a common hub point H.
        # Each aircraft i starts at H - u_i*R_back and ends at H + u_i*R_fwd,
        # so the straight line crosses H exactly.

        # Hub is slightly right of center
        Hx, Hy = 0.55 * Wd, 0.50 * Hd
        # Usable margins
        R_back = max(60.0, Hx - mx - 20.0)
        R_fwd  = max(60.0, (Wd - mx) - Hx - 20.0)

        # Angular spread around pure east 
        spread_deg = 70.0              # total spread +-35°
        if n <= 1:
            thetas = [0.0]
        else:
            thetas = [
                math.radians(-0.5 * spread_deg + i * (spread_deg / (n - 1)))
                for i in range(n)
            ]

        for a, th in zip(agents, thetas):
            ux, uy = math.cos(th), math.sin(th)
            x0 = clamp(Hx - ux * R_back, mx, Wd - mx)
            y0 = clamp(Hy - uy * R_back, my, Hd - my)
            xd = clamp(Hx + ux * R_fwd,  mx, Wd - mx)
            yd = clamp(Hy + uy * R_fwd,  my, Hd - my)
            _reset_agent(a, (x0, y0), (xd, yd))

    elif scenario == "opposing_lanes":
        # Parallel lanes with explicit spacing:
        # - Upper band: eastbound
        # - Lower band: westbound
        #
        # Tuning parameters
        LANE_SPACING_FACTOR = 0.080   # fraction of usable height (smaller = tighter)
        BAND_CENTER_SEP_FACTOR = 0.25 # fraction of usable height between band centers
        MAX_LANES_PER_DIR = 4       
        # --------------------------------

        # Lane counts per direction
        half = n // 2
        lanes_E = min(MAX_LANES_PER_DIR, max(1, half))
        lanes_W = lanes_E

        # Split agents
        A_E = agents[:half]          # eastbound 
        A_W = agents[half:]          # westbound

        # Geometry
        Huse = Hd - 2 * my
        Wuse = Wd - 2 * mx
        y_mid = my + 0.5 * Huse

        # Control parameters as pixels
        LANE_SPACING = LANE_SPACING_FACTOR * Huse
        BAND_CENTER_SEP = BAND_CENTER_SEP_FACTOR * Huse

        # Band centers (upper/lower)
        center_E = y_mid + 0.5 * BAND_CENTER_SEP
        center_W = y_mid - 0.5 * BAND_CENTER_SEP

        # Keep some margin from top/bottom
        lane_margin = 0.05 * Huse
        y_min = my + lane_margin
        y_max = Hd - my - lane_margin

        def fit_spacing(center_y, lanes, spacing):
            # Shrink spacing if needed so all lanes fit between y_min and y_max
            if lanes <= 1:
                return spacing
            half_span = 0.5 * spacing * (lanes - 1)
            if center_y - half_span >= y_min and center_y + half_span <= y_max:
                return spacing
            max_half_span = max(0.0, min(center_y - y_min, y_max - center_y))
            if max_half_span <= 0.0:
                return max(1.0, spacing * 0.5)  # fallback
            return (2.0 * max_half_span) / max(1, (lanes - 1)) * 0.98  # slight slack

        # Adjust spacing to fit if necessary
        S_E = fit_spacing(center_E, lanes_E, LANE_SPACING)
        S_W = fit_spacing(center_W, lanes_W, LANE_SPACING)

        # Lane centers (symmetric around band center)
        def lane_centers(center_y, lanes, spacing):
            if lanes == 1:
                return [center_y]
            idx = [i - (lanes - 1) / 2.0 for i in range(lanes)]
            return [clamp(center_y + k * spacing, y_min, y_max) for k in idx]

        y_east = lane_centers(center_E, lanes_E, S_E)
        y_west = lane_centers(center_W, lanes_W, S_W)

        # Along track stagger so lanes don’t start nose-to-tail on same x
        d_step = 0.08 * Wuse

        # Eastbound 
        for k, a in enumerate(A_E):
            li = k % lanes_E
            row = k // lanes_E
            x0 = clamp(mx + row * d_step, mx, Wd - mx - 10.0)
            xd = Wd - mx
            y  = y_east[li]
            _reset_agent(a, (x0, y), (xd, y))

        # Westbound 
        for k, a in enumerate(A_W):
            li = k % lanes_W
            row = k // lanes_W
            x0 = clamp(Wd - mx - row * d_step, mx + 10.0, Wd - mx)
            xd = mx
            y  = y_west[li]
            _reset_agent(a, (x0, y), (xd, y))


    # Reset model time and clear pheromone field
    model.time = 0.0
    model.pher.conc[:] = 0.0
    model.pher.vx[:] = 0.0
    model.pher.vy[:] = 0.0
    model.pher.vs[:] = 0.0


# ----- Runner -----
def run_to_completion(width: float, height: float, n_agents: int, seed: int,
                      scenario: str,
                      hist_skip: int = 1, hist_max: int = 1000, capture_history: bool = True):
    """
    Runs until all agents arrive.
    Records:
      - stepwise telemetry (positions, states)
      - exact pheromone field snapshots (history['fields']) every 'hist_skip' steps
      - the mapping from snapshots to telemetry indices (history['frame_idx'])
    """
    rng = random.Random(seed)
    model = ABFFModel(width, height, n_agents, seed, PARAMS)

    # Apply scenario before any steps
    _apply_scenario(model, scenario=scenario, rng=rng)

    # Telemetry containers
    T: List[float] = []
    xs = [[] for _ in range(n_agents)]
    ys = [[] for _ in range(n_agents)]
    vs = [[] for _ in range(n_agents)]
    following = [[] for _ in range(n_agents)]
    inslot = [[] for _ in range(n_agents)]
    arrived = [[] for _ in range(n_agents)]
    avoiding = [[] for _ in range(n_agents)]
    hw_blocked = [[] for _ in range(n_agents)]       
    corridor_blocked = [[] for _ in range(n_agents)] 

    # History of the exact pheromone fields (for animation)
    field_history: List[np.ndarray] = []
    frame_idx: List[int] = []   # index into T for each stored field
    field_times: List[float] = []

    # Precompute "slot window" for the in-slot flag
    p = model.params
    target_sep = p.slot_sep_W * p.W
    min_ok = p.fuel_saving_gap_min_mult * target_sep
    max_ok = p.fuel_saving_gap_max_mult * target_sep

    # Telemetry at t=0
    T.append(model.time)
    for i, a in enumerate(model.agents):
        xs[i].append(a.pos[0])
        ys[i].append(a.pos[1])
        vs[i].append(a.speed)
        following[i].append(bool(a.following))
        gap = a.gap_ahead if a.gap_ahead is not None else math.inf
        inslot[i].append(bool(a.following and (min_ok <= gap <= max_ok)))
        arrived[i].append(bool(a.arrived))
        avoiding[i].append(bool(getattr(a, "avoiding", False)))
        hw_blocked[i].append(bool(getattr(a, "hw_blocked", False)))          
        corridor_blocked[i].append(bool(getattr(a, "corridor_blocked", False)))

    # Field at t=0 (frame 0 to telemetry index 0)
    if capture_history:
        field_history.append(np.array(model.pher.conc, copy=True))
        frame_idx.append(0)
        field_times.append(model.time)

    steps = 0
    start_wall = time.perf_counter()                    
    cap_s = float(getattr(model.params, "sim_wall_time_cap_s", 0.0) or 0.0)
    cap_T = float(getattr(model.params, "sim_time_cap_T", 0.0) or 0.0)

    while True:
        model.step()
        steps += 1

        # record telemetry at the new time
        T.append(model.time)
        for i, a in enumerate(model.agents):
            xs[i].append(a.pos[0])
            ys[i].append(a.pos[1])
            vs[i].append(a.speed)
            following[i].append(bool(a.following))
            gap = a.gap_ahead if a.gap_ahead is not None else math.inf
            inslot[i].append(bool(a.following and (min_ok <= gap <= max_ok)))
            arrived[i].append(bool(a.arrived))
            avoiding[i].append(bool(getattr(a, "avoiding", False)))
            hw_blocked[i].append(bool(getattr(a, "hw_blocked", False)))            
            corridor_blocked[i].append(bool(getattr(a, "corridor_blocked", False)))


        # exact field snapshot for this frame
        if capture_history and (steps % max(1, hist_skip) == 0):
            field_history.append(np.array(model.pher.conc, copy=True))
            frame_idx.append(len(T) - 1)
            field_times.append(model.time)
            if hist_max and hist_max > 0 and len(field_history) > hist_max:
                field_history = field_history[-hist_max:]
                frame_idx = frame_idx[-hist_max:]
                field_times = field_times[-hist_max:]
        
        # Simulation time cap
        if cap_T > 0.0 and model.time >= cap_T:
            if capture_history and (not field_history or frame_idx[-1] != len(T) - 1):
                field_history.append(np.array(model.pher.conc, copy=True))
                frame_idx.append(len(T) - 1)
                field_times.append(model.time)
            model.aborted = True
            model.abort_reason = f"Sim-time cap reached (T={model.time:.1f}s ≥ {cap_T:.1f}s)"
            break


        if cap_s > 0.0 and (time.perf_counter() - start_wall) >= cap_s:
            if capture_history and (not field_history or frame_idx[-1] != len(T) - 1):
                field_history.append(np.array(model.pher.conc, copy=True))
                frame_idx.append(len(T) - 1)
                field_times.append(model.time)
            model.aborted = True
            model.abort_reason = f"Wall-time cap reached ({cap_s:.2f}s)"
            break

        if all(a.arrived for a in model.agents):
            # ensure we have a snapshot at the end
            if capture_history and (not field_history or frame_idx[-1] != len(T) - 1):
                field_history.append(np.array(model.pher.conc, copy=True))
                frame_idx.append(len(T) - 1)
                field_times.append(model.time)
            break

    telemetry = dict(
        T=np.array(T),
        xs=xs, ys=ys, vs=vs,
        following=following, inslot=inslot, arrived=arrived, avoiding=avoiding,
        heading_window_blocked=hw_blocked,
        corridor_blocked=corridor_blocked
    )
    history = dict(fields=field_history, frame_idx=frame_idx, times=field_times)
    return model, telemetry, history


# ----- Animation (Matplotlib) -----

def _distinct_colors(n: int):
    tab = plt.get_cmap("tab20").colors
    if n <= len(tab):
        return list(tab[:n])
    cmap = plt.get_cmap("hsv", n)
    return [cmap(i) for i in range(n)]

def _legend_cols(n: int) -> int:
    if n <= 10:  return 1
    if n <= 22:  return 2
    if n <= 36:  return 3
    return 4

def animate_telemetry(model: ABFFModel, telemetry, history, interval_ms: int = 40):

    fields = history.get("fields", [])
    frame_idx = history.get("frame_idx", [])
    if not fields:
        fields = [np.array(model.pher.conc, copy=True)]
        frame_idx = [len(telemetry["T"]) - 1]

    # Fixed color scale to avoid flicker
    pos_vals = np.concatenate([F[F > 0].ravel() for F in fields if np.any(F > 0)]) if any(np.any(F > 0) for F in fields) else np.array([1.0])
    vmax = float(np.percentile(pos_vals, 99)) if pos_vals.size else 1.0
    vmax = max(vmax, 1e-9)

    # Layout: main plot, legend panel, slider, buttons
    fig = plt.figure(figsize=(13.6, 7.9), dpi=110)
    gs = fig.add_gridspec(3, 2, width_ratios=(1.0, 0.34), height_ratios=(1.0, 0.10, 0.09),
                          wspace=0.05, hspace=0.16)
    ax        = fig.add_subplot(gs[0, 0])
    ax_panel  = fig.add_subplot(gs[0, 1]); ax_panel.axis("off")
    ax_slider = fig.add_subplot(gs[1, 0])
    ax_btnrow = fig.add_subplot(gs[2, 0]); ax_btnrow.axis("off")

    # Title + axes 
    fig.suptitle("Simulation Playback", color="black", fontsize=13)
    ax.set_xlabel("x-position", color="black")
    ax.set_ylabel("y-position", color="black")
    ax.set_xlim(0, model.width)
    ax.set_ylim(0, model.height)
    ax.set_facecolor("white")
    ax.grid(True, color="#e0e0e0", linestyle="--", linewidth=0.6, alpha=1.0)
    ax.tick_params(colors="black")
    for s in ax.spines.values():
        s.set_color("black")

    # Heatmap
    im = ax.imshow(
        np.flipud(fields[0]),
        extent=[0, model.width, 0, model.height],
        cmap="magma", vmin=0.0, vmax=vmax,
        alpha=0.78, interpolation="bilinear", zorder=0
    )

    # Colors & artists
    xs_list, ys_list = telemetry["xs"], telemetry["ys"]
    n = len(xs_list)
    colors = _distinct_colors(n)

    # Origins / Destinations
    origins, dests = [], []
    for i, a in enumerate(model.agents):
        ox, oy = getattr(a, "origin", (xs_list[i][0], ys_list[i][0]))
        dx, dy = getattr(a, "dest",   (xs_list[i][-1], ys_list[i][-1]))
        origins.append(ax.scatter([ox], [oy], s=44, marker='o', facecolors='none',
                                  edgecolors=colors[i], linewidths=1.4, zorder=4))
        dests.append(ax.scatter([dx], [dy], s=44, marker='d', facecolors=colors[i],
                                edgecolors='black', linewidths=0.9, zorder=4))

    # Trails + heads
    lines, heads = [], []
    for i in range(n):
        (ln,) = ax.plot([], [], lw=1.8, alpha=0.95, zorder=2, color=colors[i], label=f"A{i}")
        (hd,) = ax.plot([], [], marker="o", ms=6.2, lw=0, zorder=3, color=colors[i],
                        markeredgewidth=1.1)
        lines.append(ln); heads.append(hd)

    # Legends
    def style_legend(leg):
        # Background
        frame = leg.get_frame()
        frame.set_facecolor("#f0f0f0")
        frame.set_edgecolor("#666666")
        frame.set_alpha(0.95)

        # Title
        leg.set_title(leg.get_title().get_text(), prop={"size": 10})
        leg.get_title().set_color("black")
        for txt in leg.get_texts():
            txt.set_color("black")


    ac_handles = [Line2D([0], [0], color=colors[i], lw=2.1, label=f"A{i}") for i in range(n)]
    leg_ac = ax_panel.legend(
        ac_handles, [h.get_label() for h in ac_handles],
        loc="upper left", bbox_to_anchor=(0.02, 0.98), borderaxespad=0.0,
        frameon=True, title="Aircraft", fontsize=8, ncol=_legend_cols(n),
        columnspacing=1.2, handlelength=2.6, handletextpad=0.6
    )
    style_legend(leg_ac); ax_panel.add_artist(leg_ac)

    state_handles = [
        Line2D([0], [0], marker='o', lw=0, label='Cruise',
               markerfacecolor='none', markeredgecolor='black', markeredgewidth=1.2),
        Line2D([0], [0], marker='s', lw=0, label='Following',
               markerfacecolor='black', markeredgecolor='black'),
        Line2D([0], [0], marker='*', lw=0, label='In-slot',
               markerfacecolor='black', markeredgecolor='black'),
        Line2D([0], [0], marker='x', lw=0, label='Avoiding',
               markerfacecolor='none', markeredgecolor='black', markeredgewidth=2.0),
        Line2D([0], [0], marker='X', lw=0, label='Arrived',
               markerfacecolor='black', markeredgecolor='black'),
        Line2D([0], [0], marker='o', lw=0, label='Origin',
               markerfacecolor='none', markeredgecolor='black', markeredgewidth=1.2),
        Line2D([0], [0], marker='d', lw=0, label='Destination',
               markerfacecolor='black', markeredgecolor='black'),
    ]
    leg_state = ax_panel.legend(
        handles=state_handles,
        loc="lower left", bbox_to_anchor=(0.02, 0.02), borderaxespad=0.0,
        frameon=True, title="State & markers", fontsize=8
    )
    style_legend(leg_state)

    # Telemetry state arrays
    T = telemetry["T"]
    following, inslot, arrived = telemetry["following"], telemetry["inslot"], telemetry["arrived"]
    avoiding = telemetry["avoiding"]

    def set_head_style(hd, state: str, base_color):
        if state == "arrived":
            hd.set_marker("X"); hd.set_markerfacecolor(base_color); hd.set_markeredgecolor("black"); hd.set_markersize(7.4)
        elif state == "inslot":
            hd.set_marker("*"); hd.set_markerfacecolor(base_color); hd.set_markeredgecolor("black"); hd.set_markersize(8.6)
        elif state == "following":
            hd.set_marker("s"); hd.set_markerfacecolor(base_color); hd.set_markeredgecolor("black"); hd.set_markersize(6.8)
        elif state == "avoiding":
            hd.set_marker("x"); hd.set_markerfacecolor("none"); hd.set_markeredgecolor("black"); hd.set_markersize(7.2)
        else:
            hd.set_marker("o"); hd.set_markerfacecolor("none"); hd.set_markeredgecolor(base_color); hd.set_markersize(6.8)

    # Slider
    slider = Slider(ax_slider, "Frame", 0, len(fields) - 1, valinit=0, valstep=1,
                    facecolor="#b0c4ff")
    for spine in ax_slider.spines.values():
        spine.set_color("#aaaaaa")
    ax_slider.set_facecolor("#f7f7f7")
    ax_slider.tick_params(colors="black")
    slider.label.set_color("black")
    slider.valtext.set_color("black")

    # Buttons
    s_pos = ax_slider.get_position()
    btn_h = 0.04
    btn_w = s_pos.width * 0.065
    gap   = s_pos.width * 0.012
    total = 3*btn_w + 2*gap
    left0 = s_pos.x0 + (s_pos.width - total)/2.0
    ybtn  = s_pos.y0 - 0.06

    def make_btn(rect, label):
        axb = fig.add_axes(rect)
        b = Button(axb, label, color="#e6e6e6", hovercolor="#f2f2f2")
        b.label.set_color("black")
        for sp in axb.spines.values():
            sp.set_color("#888888")
        return b

    back_ax = [left0,              ybtn, btn_w, btn_h]
    mid_ax  = [left0 + btn_w+gap,  ybtn, btn_w, btn_h]
    fwd_ax  = [left0 + 2*(btn_w+gap), ybtn, btn_w, btn_h]

    btn_back = make_btn(back_ax, "◀")
    btn_pp   = make_btn(mid_ax,  "Play")
    btn_fwd  = make_btn(fwd_ax,  "▶")

    # Animation core
    _lock = {"slider": False}
    _cur  = {"k": 0}
    _playing = {"on": False}

    def init():
        for ln, hd in zip(lines, heads):
            ln.set_data([], []); hd.set_data([], [])
        im.set_data(np.flipud(fields[0]))
        ax.set_title(f"t = {T[frame_idx[0]]:.1f} s", color="black")
        return [im] + lines + heads

    def update(k: int):
        im.set_data(np.flipud(fields[k]))
        j = frame_idx[k]
        for i in range(n):
            x = xs_list[i][:j + 1]; y = ys_list[i][:j + 1]
            lines[i].set_data(x, y)
            if x:
                heads[i].set_data([x[-1]], [y[-1]])
                st = ("arrived" if arrived[i][j] else
                     ("avoiding" if avoiding[i][j] else
                     ("inslot" if inslot[i][j] else
                     ("following" if following[i][j] else "cruise"))))

                set_head_style(heads[i], st, colors[i])
            else:
                heads[i].set_data([], [])
        ax.set_title(f"t = {T[j]:.1f} s", color="black")
        if not _lock["slider"]:
            _lock["slider"] = True; slider.set_val(k); _lock["slider"] = False
        _cur["k"] = k
        return [im] + lines + heads

    anim = FuncAnimation(fig, update, frames=len(fields), init_func=init,
                         interval=interval_ms, blit=False, repeat=False)
    anim.event_source.stop()  # start paused

    # UI
    def scrub(val):
        if _lock["slider"]: return
        anim.event_source.stop(); _playing["on"] = False; btn_pp.label.set_text("Play")
        update(int(val)); fig.canvas.draw_idle()
    slider.on_changed(scrub)

    def toggle_play(event=None):
        if _playing["on"]:
            anim.event_source.stop(); btn_pp.label.set_text("Play"); _playing["on"] = False
        else:
            anim.event_source.start(); btn_pp.label.set_text("Pause"); _playing["on"] = True

    def step(delta):
        def _inner(event=None):
            anim.event_source.stop(); _playing["on"] = False; btn_pp.label.set_text("Play")
            k = int(np.clip(_cur["k"] + delta, 0, len(fields) - 1))
            _lock["slider"] = True; slider.set_val(k); _lock["slider"] = False
            update(k); fig.canvas.draw_idle()
        return _inner

    btn_pp.on_clicked(toggle_play)
    btn_back.on_clicked(step(-1))
    btn_fwd.on_clicked(step(1))

    # Key controls: space (toggle), arrows (step)
    def on_key(event):
        if not event.key: return
        key = event.key.lower()
        if key == ' ':       toggle_play()
        elif key in ('left','a'):  step(-1)()
        elif key in ('right','d'): step(1)()
    fig.canvas.mpl_connect('key_press_event', on_key)

    plt.show()
  
# ----- Command Line Interface -----
SCENARIOS = [
    "baseline",
    "single_column",
    "diagonal_start",
    "fourcol_lr",
    "corner_crossing_diagonals",
    "left_ramp",
    "star",
    "opposing_lanes",
]

def pick_scenario_interactively() -> str:
    print("\nSelect a scenario:")
    for i, name in enumerate(SCENARIOS, start=1):
        print(f"  {i}) {name}")
    while True:
        s = input("Enter number [1-{}]: ".format(len(SCENARIOS))).strip()
        if s.isdigit():
            k = int(s)
            if 1 <= k <= len(SCENARIOS):
                return SCENARIOS[k - 1]
        print("Invalid choice.")

def _history_for_static_fig(history: dict, no_history: bool):
    # Return (emiss_history, time_history) for fig_trajectories_over_emissions
    if no_history:
        return [], []
    if "emiss" in history:
        return history["emiss"], history.get("times", [])
    fields = history.get("fields", [])
    times  = history.get("times", [])
    if not fields:
        return [], []
    emiss = []
    prev = np.zeros_like(fields[0])
    for F in fields:
        E = F - prev
        E[E < 0] = 0.0
        emiss.append(E.astype(np.float32, copy=False))
        prev = F
    return emiss, times

def _print_run_summary(model, telemetry, history):
    # Console summary immediately after the simulation, before plotting
    n_total = len(model.agents)
    n_arrived = sum(1 for a in model.agents if a.arrived)
    steps = len(telemetry.get("T", []))
    t_end = float(getattr(model, "time", 0.0))
    frames = len(history.get("fields", [])) if isinstance(history, dict) else 0

    aborted = bool(getattr(model, "aborted", False))
    prefix = "INCOMPLETE — " if aborted else "Simulation complete: "
    print(f"\n[ABFF] {prefix}steps={steps}, t_end={t_end:.1f}s, arrived={n_arrived}/{n_total}.")
    if aborted:
        print(f"[ABFF] Reason: {getattr(model, 'abort_reason', 'Aborted')}")

    metrics = getattr(model, "summary_metrics", lambda: None)()
    if metrics:
        print(
            "[ABFF] Fuel saved: "
            f"{metrics['fuel_saved_abs']:.3f} units "
            f"({metrics['fuel_saved_pct']:.1f}%).  "
            f"Avg delay per arrived flight: {metrics['avg_delay']:.2f} s."
        )
    else:
        print("[ABFF] No arrivals yet — metrics not computed.")

    print("[ABFF] Close all figures to continue")

RANDOM_SCENARIOS = {"fourcol_lr"}

def scenario_uses_rng(name: str) -> bool:
    return name in RANDOM_SCENARIOS

def pick_seed_interactively(current_seed: int) -> int:
    try:
        s = input(f"This scenario uses randomness. Enter seed "
                  f"[press Enter to keep {current_seed}]: ").strip()
        if not s:
            print(f"[ABFF] Using seed: {current_seed}")
            return current_seed
        val = int(s)
        print(f"[ABFF] Using seed: {val}")
        return val
    except Exception:
        print(f"[ABFF] Invalid seed. Falling back to {current_seed}.")
        return current_seed


def main():
    ap = argparse.ArgumentParser(description="ABFF — one-shot runner with scenario selection, plots, and optional animation.")
    ap.add_argument("--scenario", type=str, choices=SCENARIOS, help="scenario to run")
    ap.add_argument("--n", type=int, default=N_AGENTS, help="number of agents")
    ap.add_argument("--seed", type=int, default=SEED, help="random seed")
    ap.add_argument("--width", type=float, default=MODEL_WIDTH, help="world width")
    ap.add_argument("--height", type=float, default=MODEL_HEIGHT, help="world height")
    ap.add_argument("--hist-skip", type=int, default=1, help="record emission snapshot every k steps")
    ap.add_argument("--hist-max", type=int, default=0, help="max emission snapshots to keep")
    ap.add_argument("--no-history", action="store_true", help="disable emission history capture")
    args = ap.parse_args()

    scenario = args.scenario or pick_scenario_interactively()
    # If the user selected scenario interactively and it’s stochastic, ask for a seed
    seed_to_use = args.seed
    if args.scenario is None and scenario_uses_rng(scenario):
        seed_to_use = pick_seed_interactively(args.seed)

    print(f"\n[ABFF] Running scenario: {scenario}")

    model, telemetry, history = run_to_completion(
        width=args.width, height=args.height, n_agents=args.n, seed=seed_to_use,
        scenario=scenario,
        hist_skip=args.hist_skip, hist_max=args.hist_max, capture_history=not args.no_history
    )

    _print_run_summary(model, telemetry, history)

    # Build analysis figures
    emiss_hist, time_hist = _history_for_static_fig(history, args.no_history)

    fig1 = fig_metrics_per_flight(model)
    fig2 = fig_trajectories_over_emissions(
        model, telemetry,
        emiss_history=emiss_hist,
        time_history=time_hist,
        tau_half=0.0,
    )
    fig3 = fig_speeds_with_events(model, telemetry)
    fig4 = fig_system_state_counts(model, telemetry)


    # Show them
    plt.show()

    # Ask to save
    ans = input("\nSave figures? [y/N]: ").strip().lower()
    if ans == "y":
        os.makedirs("outputs", exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        for name, fig in [
            ("metrics", fig1),
            ("trajectories_emissions", fig2),
            ("speeds_events", fig3),
            ("state_counts", fig4),
        ]:
            path = os.path.join("outputs", f"{name}_{scenario}_{stamp}.png")
            fig.savefig(path, dpi=140, bbox_inches="tight", pad_inches=0.25)
            print(f"[ABFF] Saved: {path}")
        plt.close('all')

    # Optional animation
    ans = input("Run Matplotlib animation of this run? [y/N]: ").strip().lower()
    if ans == "y":
        animate_telemetry(model, telemetry, history, interval_ms=40)

if __name__ == "__main__":
    main()
