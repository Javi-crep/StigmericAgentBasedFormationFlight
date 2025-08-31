# --------------
# Stigmergic Agent Based Formation Flight - model.py
# Mesa Model Definition
# --------------
from __future__ import annotations
import math
import random
from typing import Tuple, Optional, List

import numpy as np
from mesa import Model, Agent
from mesa.space import ContinuousSpace

from config import PARAMS, Params, USE_NUMBA 

# ----- Numba optional accelerator (CPU only) -----
_NUMBA_OK = False
try:
    from numba import njit, prange 
    _NUMBA_OK = True
except Exception:
    _NUMBA_OK = False

_USE_NUMBA = bool(USE_NUMBA and _NUMBA_OK)

# Public flags for visibility/UI
NUMBA_ACTIVE = bool(_USE_NUMBA)
NUMBA_STATUS = "Numba JIT (parallel)" if NUMBA_ACTIVE else "NumPy"

# ----- Function Helpers -----
def clamp_open(x: float, lo: float, hi: float, eps: float) -> float:
    if x <= lo + eps:
        return lo + eps
    if x >= hi - eps:
        return hi - eps
    return x

def ang_wrap(a: float) -> float:
    while a <= -math.pi:
        a += 2 * math.pi
    while a > math.pi:
        a -= 2 * math.pi
    return a

def ang_of(dx: float, dy: float) -> float:
    return math.atan2(dy, dx)

# ----- Numba kernels -----
if _USE_NUMBA:
    @njit(fastmath=True, parallel=True)
    def _diffuse4(A: np.ndarray, alpha: float) -> np.ndarray:
        ny, nx = A.shape
        out = A.copy()
        for j in prange(ny):
            jm = j - 1 if j > 0 else 0
            jp = j + 1 if j < ny - 1 else ny - 1
            for i in range(nx):
                im = i - 1 if i > 0 else 0
                ip = i + 1 if i < nx - 1 else nx - 1
                mean4 = 0.25 * (A[jm, i] + A[jp, i] + A[j, im] + A[j, ip])
                out[j, i] = (1.0 - alpha) * A[j, i] + alpha * mean4
        return out
else:
    def _diffuse4(A: np.ndarray, alpha: float) -> np.ndarray:
        P = np.pad(A, ((1, 1), (1, 1)), mode="edge")
        up = P[0:-2, 1:-1]; dn = P[2:, 1:-1]; lf = P[1:-1, 0:-2]; rt = P[1:-1, 2:]
        mean4 = 0.25 * (up + dn + lf + rt)
        return (1.0 - alpha) * A + alpha * mean4

# ----------------- Pheromone field -----------------
class PheromoneField:
    """
    Grid field storing:
      conc  : scalar strength (persistent cone)
      vx,vy : weighted unit vector (points from the cell to the leader position)
      vs    : weighted speed recommendation
      conc_tmp, vs_tmp : transient (donut) speed
      vx_tmp, vy_tmp   : transient avg unit vector (cell -> emitter) for "ahead" gating & turn-away
    """
    def __init__(self, width: float, height: float, cell: float):
        self.width = float(width)
        self.height = float(height)
        self.cell = float(cell)
        self.nx = int(math.ceil(self.width / self.cell))
        self.ny = int(math.ceil(self.height / self.cell))

        # Persistent (trailing cone)
        self.conc = np.zeros((self.ny, self.nx), dtype=np.float32)
        self.vx   = np.zeros_like(self.conc)
        self.vy   = np.zeros_like(self.conc)
        self.vs   = np.zeros_like(self.conc)

        # Transient (instantaneous donut), cleared every step
        self.conc_tmp = np.zeros_like(self.conc)
        self.vs_tmp   = np.zeros_like(self.conc)
        self.vx_tmp   = np.zeros_like(self.conc)
        self.vy_tmp   = np.zeros_like(self.conc)

    def _ij(self, x: float, y: float) -> Tuple[int, int]:
        ix = int(x / self.cell)
        iy = int(y / self.cell)
        ix = max(0, min(self.nx - 1, ix))
        iy = max(0, min(self.ny - 1, iy))
        return ix, iy

    def reset_temp(self):
        # Clear instantaneous (one-step) fields
        self.conc_tmp.fill(0.0)
        self.vs_tmp.fill(0.0)
        self.vx_tmp.fill(0.0)
        self.vy_tmp.fill(0.0)

    # ----- Deposits -----
    def deposit_ring_speedonly(
        self,
        x: float, y: float,
        radius: float,           # outer radius
        inner_radius: float,     # inner hole
        amount: float,           # total weight to distribute 
        v_leader: float,         # speed to recommend
    ):
        # Full annulus (donut), transient; writes speed and (cell->emitter) direction
        R  = max(radius, 1e-6)
        r0 = max(min(inner_radius, R - 1e-6), 0.0)

        x0 = max(0, int((x - R) / self.cell))
        x1 = min(self.nx - 1, int((x + R) / self.cell))
        y0 = max(0, int((y - R) / self.cell))
        y1 = min(self.ny - 1, int((y + R) / self.cell))
        if x1 < x0 or y1 < y0:
            return

        xs = (np.arange(x0, x1 + 1) + 0.5) * self.cell
        ys = (np.arange(y0, y1 + 1) + 0.5) * self.cell
        X, Y = np.meshgrid(xs, ys)

        # Vector from cell -> emitter
        RX = x - X
        RY = y - Y
        r2 = RX*RX + RY*RY

        mask = (r2 <= R*R) & (r2 >= r0*r0)
        if not np.any(mask):
            return

        r = np.sqrt(np.maximum(r2, 1e-12))
        sigma = 0.35 * R
        W = np.exp(-0.5 * ((r - 0.7*R) / max(1e-6, sigma))**2) * mask

        S = W.sum()
        if S <= 0:
            return
        W = (amount / S).astype(np.float32) * W.astype(np.float32)

        # Unit direction from cell -> emitter
        Ux = RX / np.where(r > 1e-9, r, 1.0)
        Uy = RY / np.where(r > 1e-9, r, 1.0)

        sl = slice(y0, y1 + 1)
        sc = slice(x0, x1 + 1)
        self.conc_tmp[sl, sc] += W
        self.vs_tmp  [sl, sc] += W * float(v_leader)
        self.vx_tmp  [sl, sc] += W * Ux
        self.vy_tmp  [sl, sc] += W * Uy

    def deposit_cone_vector(
        self,
        x: float, y: float,              # leader position
        ux: float, uy: float,            # leader heading (unit)
        amount: float,
        length: float, angle_deg: float, sigma0: float, s_scale: float,
        s_start: float,                  # start behind aircraft to avoid self-sensing
        v_max_rec: float,                # default recommended speed
        v_leader: float,                 # current leader speed (to encode inside slot window)
        slot_min: float,                 # min_ok separation (abs distance behind)
        slot_max: float,                 # max_ok separation (abs distance behind)
    ):

        if amount <= 0.0 or length <= 0.0:
            return

        if slot_max < slot_min:
            slot_min, slot_max = slot_max, slot_min

        half = 0.5 * math.radians(angle_deg)
        tan_half = math.tan(half)
        max_lat = sigma0 + length * tan_half
        R = length + 3.0 * max_lat

        x0 = max(0, int((x - R) / self.cell))
        x1 = min(self.nx - 1, int((x + R) / self.cell))
        y0 = max(0, int((y - R) / self.cell))
        y1 = min(self.ny - 1, int((y + R) / self.cell))
        if x1 < x0 or y1 < y0:
            return

        xs = (np.arange(x0, x1 + 1) + 0.5) * self.cell
        ys = (np.arange(y0, y1 + 1) + 0.5) * self.cell
        X, Y = np.meshgrid(xs, ys)
        RX = X - x
        RY = Y - y

        # Cone coordinates relative to leader heading (behind = s >= 0)
        s = -(RX * ux + RY * uy)                 # along (-u): distance behind
        c = (RX * (-uy) + RY * ux)               # lateral

        mask = (s >= s_start) & (s <= length)
        if not np.any(mask):
            return

        sigma_c = np.maximum(sigma0 + s * math.tan(half), 1e-6)
        Wc = np.exp(-0.5 * (c * c) / (sigma_c * sigma_c))
        Ws = np.exp(-s / max(1e-6, s_scale))
        W = (Wc * Ws) * mask

        S = W.sum()
        if S <= 0:
            return
        W = (amount / S) * W.astype(np.float32)

        # Heading toward the leader position
        DXt = x - X
        DYt = y - Y
        N = np.hypot(DXt, DYt)
        N_safe = np.where(N > 1e-9, N, 1.0)
        Ux = DXt / N_safe
        Uy = DYt / N_safe

        # Speed instruction: leader speed within slot window, v_max otherwise
        Vs = np.full_like(Ux, v_max_rec, dtype=np.float32)
        in_slot = (s >= slot_min) & (s <= slot_max) & mask
        if np.any(in_slot):
            Vs[in_slot] = float(v_leader)

        # Accumulate weighted field
        self.conc[y0:y1 + 1, x0:x1 + 1] += W
        self.vx  [y0:y1 + 1, x0:x1 + 1] += W * Ux
        self.vy  [y0:y1 + 1, x0:x1 + 1] += W * Uy
        self.vs  [y0:y1 + 1, x0:x1 + 1] += W * Vs

    # ----- Readouts -----
    def vector_at(self, x: float, y: float) -> Tuple[float, float, float, float]:
        """
        Returns (ux, uy, v_rec, strength) from the PERSISTENT (cone) field only
        Donut (transient) is read separately via temp_at()
        """
        ix, iy = self._ij(x, y)
        c = float(self.conc[iy, ix])
        if c <= 1e-12:
            return 0.0, 0.0, 0.0, 0.0
        ux = float(self.vx[iy, ix]) / c
        uy = float(self.vy[iy, ix]) / c
        n = math.hypot(ux, uy)
        if n > 1e-9:
            ux /= n; uy /= n
        else:
            ux = uy = 0.0
        v = float(self.vs[iy, ix]) / c
        return ux, uy, v, c

    def temp_at(self, x: float, y: float) -> Tuple[float, float, float, float]:
        """
        Donut-only readout: (ux_tmp, uy_tmp, v_tmp, strength_tmp)
        ux_tmp,uy_tmp is the average unit vector from cell -> emitter
        """
        ix, iy = self._ij(x, y)
        c = float(self.conc_tmp[iy, ix])
        if c <= 1e-12:
            return 0.0, 0.0, 0.0, 0.0
        ux = float(self.vx_tmp[iy, ix]) / c
        uy = float(self.vy_tmp[iy, ix]) / c
        n = math.hypot(ux, uy)
        if n > 1e-9:
            ux /= n; uy /= n
        else:
            ux = uy = 0.0
        v = float(self.vs_tmp[iy, ix]) / c
        return ux, uy, v, c

    def step(self, dt: float, decay_lambda: float, diff_alpha: float):
        if decay_lambda > 0:
            f = math.exp(-decay_lambda * dt)
            self.conc *= f; self.vx *= f; self.vy *= f; self.vs *= f
        if diff_alpha > 0:
            alpha = 1.0 - math.exp(-diff_alpha * dt)
            self.conc = _diffuse4(self.conc, alpha)
            self.vx   = _diffuse4(self.vx, alpha)
            self.vy   = _diffuse4(self.vy, alpha)
            self.vs   = _diffuse4(self.vs, alpha)


# ----- Agent -----
class Aircraft(Agent):
    def __init__(
        self,
        model: "ABFFModel",
        pos: Tuple[float, float],
        dest: Tuple[float, float],
        heading: Optional[float] = None,
        speed: Optional[float] = None,
    ):
        super().__init__(model)
        self.aid: int = self.model._alloc_id()

        self.pos = (float(pos[0]), float(pos[1]))
        self.origin = (float(pos[0]), float(pos[1]))
        self.dest = (float(dest[0]), float(dest[1]))
        self.p: Params = model.params

        self.heading = heading if heading is not None else ang_of(
            self.dest[0] - self.pos[0], self.dest[1] - self.pos[1]
        )
        self.speed = speed if speed is not None else self.p.v_cruise
        self.arrived = False
        self.min_sep = float("inf")

        # ----- Baseline (solo) metrics -----
        self.baseline_dist: float = math.hypot(self.dest[0] - self.origin[0],
                                               self.dest[1] - self.origin[1])
        self.baseline_time: float = self.baseline_dist / max(1e-6, self.p.v_cruise)
        self.baseline_fuel_units: float = self._fuel_rate_for_speed(self.p.v_cruise) * self.baseline_time

        # ----- Actual metrics accumulators -----
        self.actual_dist: float = 0.0
        self.actual_time: float = 0.0
        self.actual_fuel_units: float = 0.0
        self.trailing_time: float = 0.0

        # UI / logic flags
        self.following: bool = False
        self.gap_ahead: Optional[float] = None
        self.avoiding: bool = False
        self.hw_blocked: bool = False
        self.corridor_blocked: bool = False

        self.trail: List[Tuple[float, float]] = [self.pos]

        # Next-state buffers
        self._next_pos = self.pos
        self._next_heading = self.heading
        self._next_speed = self.speed

        # Per-step factors & cached rate
        self._fuel_factor: float = 1.0
        self._fuel_rate_next: float = 0.0

    # ----- Speed to fuel model (aero power) -----
    def _fuel_rate_for_speed(self, v: float) -> float:
        p = self.p
        rho = float(getattr(p, "rho", 1.225))
        S   = float(getattr(p, "Sref", 1.0))
        CD0 = float(getattr(p, "CD0", 0.02))
        k   = float(getattr(p, "k_induced", 0.045))
        WN  = float(getattr(p, "weight_N", 1.0))
        c_p = float(getattr(p, "power2fuel", 1.0))

        v = max(v, 1e-6)
        q = 0.5 * rho * v * v
        d_par = q * S * CD0
        d_ind = k * (WN * WN) / (max(q * S, 1e-9))
        D = d_par + d_ind
        P = D * v
        return c_p * P

    def _leaders_ahead_in_lane(self, u_x: float, u_y: float, lane_half: float) -> List[tuple]:
        out = []
        ax, ay = self.pos
        for b in self.model.agents:
            if b is self or getattr(b, "arrived", False):
                continue
            dx = b.pos[0] - ax
            dy = b.pos[1] - ay
            along = dx * u_x + dy * u_y
            if along <= 0:
                continue
            lat = -dx * u_y + dy * u_x
            if abs(lat) > lane_half:
                continue
            d = math.hypot(dx, dy)
            out.append((along, d, b))
        out.sort(key=lambda t: t[0])
        return out

    def _perp_dist_to_baseline(self, x: float, y: float) -> float:
        # Unsigned perpendicular distance from (x,y) to the agent's straight baseline (origin to dest)
        ox, oy = self.origin
        dx = self.dest[0] - ox
        dy = self.dest[1] - oy
        L = math.hypot(dx, dy) + 1e-12
        # 2D cross product magnitude divided by |baseline|
        return abs(dx*(y - oy) - dy*(x - ox)) / L

    def step(self):
        p = self.p
        self.following = False
        self.gap_ahead = None
        self.avoiding = False
        self.hw_blocked = False
        self.corridor_blocked = False
        self._fuel_factor = 1.0
        self._fuel_rate_next = 0.0

        if self.arrived:
            self._next_pos, self._next_heading, self._next_speed = self.pos, self.heading, 0.0
            return

       # Distance to FINAL destination
        rem_dest = math.hypot(self.dest[0] - self.pos[0], self.dest[1] - self.pos[1])

        if rem_dest <= p.arrive_radius:
            # Add the last short hop we snap over
            self.actual_dist += rem_dest

            # time at current speed
            v_eps = max(self.speed, 1e-6)
            t_fin = rem_dest / v_eps
            self.actual_time += t_fin

            # fuel for that residual hop
            self.actual_fuel_units += self._fuel_rate_for_speed(v_eps) * t_fin

            # finalize state
            self._next_pos = (self.dest[0], self.dest[1])
            self._next_heading = ang_of(self.dest[0] - self.pos[0], self.dest[1] - self.pos[1]) if rem_dest > 1e-9 else self.heading
            self._next_speed = 0.0
            self.arrived = True
            return


        # Nominal unit vector toward FINAL destination (no waypoints)
        dx = self.dest[0] - self.pos[0]
        dy = self.dest[1] - self.pos[1]
        norm = math.hypot(dx, dy) + 1e-9
        u_nom_x, u_nom_y = dx / norm, dy / norm
        psi_cmd = ang_of(u_nom_x, u_nom_y)
        v_cmd = p.v_cruise

        chosen_leader: Optional[Aircraft] = None
        chosen_gap: Optional[float] = None

        # Pheromone gating: (1) far enough from destination, and (2) inside straight line corridor if enabled.
        allow_pher = rem_dest >= getattr(p, "ignore_pher_near_dest_W", 30.0) * p.W
        if allow_pher and getattr(p, "limit_pher_to_corridor", False):
            half = getattr(p, "corridor_halfwidth_W", 4.0) * p.W
            d_perp = self._perp_dist_to_baseline(self.pos[0], self.pos[1])
            allow_pher = (d_perp <= half)
            if d_perp > half:
                allow_pher = False
                self.corridor_blocked = True

        # Follow persistent cone (directional)
        if allow_pher:
            ux_phi, uy_phi, v_rec, strength = self.model.pher.vector_at(self.pos[0], self.pos[1])
            if strength > p.pher_min_strength and (abs(ux_phi) + abs(uy_phi) > 0.0):
                n = math.hypot(ux_phi, uy_phi)
                if n > 0:
                    ux_phi /= n; uy_phi /= n
                    # Heading-window gating (toggle + threshold from config)
                    angle_ok = True
                    if getattr(p, "limit_pher_to_heading_window", False):
                        maxdiff = math.radians(getattr(p, "pher_heading_window_deg", 45.0))
                        psi_phi = ang_of(ux_phi, uy_phi)
                        if abs(ang_wrap(psi_phi - self.heading)) > maxdiff:
                            angle_ok = False
                            self.hw_blocked = True

                    if angle_ok:
                        lane_half = 2.0 * p.W
                        candidates = self._leaders_ahead_in_lane(ux_phi, uy_phi, lane_half)
                        if candidates:
                            along, dist, leader = candidates[0]
                            chosen_leader, chosen_gap = leader, along

                if chosen_leader is not None:
                    self.following = True
                    psi_cmd = ang_of(ux_phi, uy_phi)
                    v_cmd = max(p.v_min, min(p.v_max, v_rec))

                    # Spacing management
                    target_sep = p.slot_sep_W * p.W
                    hyst = getattr(p, "follow_gap_hyst_W", 5.0) * p.W
                    self.gap_ahead = chosen_gap

                    dx = chosen_leader.pos[0] - self.pos[0]
                    dy = chosen_leader.pos[1] - self.pos[1]
                    d = math.hypot(dx, dy)
                    if d < self.min_sep:
                        self.min_sep = d

                    if chosen_gap is not None:
                        if chosen_gap < target_sep:
                            leader_speed = chosen_leader.speed if chosen_leader.speed > 0 else p.v_cruise
                            v_cmd = min(v_cmd, max(p.v_min, 0.80 * leader_speed))
                        elif chosen_gap > target_sep + hyst:
                            v_cmd = max(v_cmd, p.v_max)

                    # Fuel reduction only when within the good slot window
                    self._fuel_factor = 1.0
                    if chosen_gap is not None:
                        min_ok = p.fuel_saving_gap_min_mult * target_sep
                        max_ok = p.fuel_saving_gap_max_mult * target_sep
                        if min_ok <= chosen_gap <= max_ok:
                            self._fuel_factor = 0.8

        # ----- Donut reaction: ONLY if emitter is AHEAD; slow to v_min and turn away from emitter ---
        ux_tmp, uy_tmp, v_tmp, c_tmp = self.model.pher.temp_at(self.pos[0], self.pos[1])
        if c_tmp > p.pher_min_strength and getattr(p, "avoid_enable", True):
            fx, fy = math.cos(self.heading), math.sin(self.heading)
            # Emitter ahead?  dot(forward, cell->emitter) > 0
            if fx * ux_tmp + fy * uy_tmp > 0.0:
                # Slow to minimum while avoiding
                v_cmd = p.v_min
                # Choose side away from emitter using z-cross sign
                # Cross > 0 then emitter is LEFT of us so turn RIGHT; cross < 0 then emitter RIGHT so turn LEFT
                cross = fx * uy_tmp - fy * ux_tmp
                turn_sign = -1.0 if cross > 0.0 else (1.0 if cross < 0.0 else 0.0)
                theta = math.radians(getattr(p, "avoid_side_step_deg", 90.0))
                psi_cmd = ang_wrap(self.heading + turn_sign * theta)

                # Cancel following benefits while actively avoiding
                self.following = False
                self.gap_ahead = None
                self._fuel_factor = 1.0
                self.avoiding = True

        # Integrate with rate/accel limits
        dpsi = ang_wrap(psi_cmd - self.heading)
        dpsi = max(min(dpsi, p.omega_max * p.dt), -p.omega_max * p.dt)
        next_heading = ang_wrap(self.heading + dpsi)

        dv = max(min(v_cmd - self.speed, p.a_max * p.dt), -p.a_max * p.dt)
        next_speed = max(min(self.speed + dv, p.v_max), p.v_min)

        nx = self.pos[0] + math.cos(next_heading) * next_speed * p.dt
        ny = self.pos[1] + math.sin(next_heading) * next_speed * p.dt
        nx = clamp_open(nx, 0.0, self.model.width, self.model.EPS)
        ny = clamp_open(ny, 0.0, self.model.height, self.model.EPS)

        self._next_pos = (nx, ny)
        self._next_heading = next_heading
        self._next_speed = next_speed

        # Cache fuel rate for this step (speed dependent * formation factor)
        self._fuel_rate_next = self._fuel_factor * self._fuel_rate_for_speed(next_speed)

    def advance(self):
        if not self.arrived:
            step_dist = math.hypot(self._next_pos[0] - self.pos[0], self._next_pos[1] - self.pos[1])
            self.actual_dist += step_dist
            self.actual_time += self.p.dt
            self.actual_fuel_units += self._fuel_rate_next * self.p.dt
            if self._fuel_factor < 1.0:
                self.trailing_time += self.p.dt

        self.pos = self._next_pos
        self.heading = self._next_heading
        self.speed = self._next_speed

        self.trail.append(self.pos)
        if len(self.trail) > self.model.TRAIL_MAX:
            del self.trail[0 : len(self.trail) - self.model.TRAIL_MAX]

        # Spatial update
        try:
            self.model.space.move_agent(self, self.pos)
        except KeyError:
            self.model.space.place_agent(self, self.pos)


# ----- model -----
class ABFFModel(Model):
    EPS: float = 1e-6
    TRAIL_MAX: int = 1000

    def __init__(self, width: float, height: float, n_agents: int, seed: int, params: Optional[Params] = None):
        super().__init__(seed=seed)
        random.seed(seed)

        self.width, self.height = float(width), float(height)
        self.params: Params = params if params is not None else PARAMS
        self.time = 0.0

        self.space = ContinuousSpace(x_max=self.width, y_max=self.height, torus=False)
        self.pher = PheromoneField(width=self.width, height=self.height, cell=self.params.pher_cell)

        # Expose backend label for UI
        self.backend_label = NUMBA_STATUS
        print(f"[ABFF] Diffusion backend: {self.backend_label}")

        # ID allocator for Aircraft.aid
        self._id_counter = 0

        # Three alternating x-columns near the left edge
        margin_x = 80.0
        margin_y = 80.0
        dy = (self.height - 2 * margin_y) / (n_agents + 1)

        # Column step based on param (fallback to 12 W if missing)
        step_x = getattr(self.params, "spawn_column_step_W", 12.0) * self.params.W
        x_cols = [margin_x + k * step_x for k in range(3)]

        for i in range(n_agents):
            y = margin_y + (i + 1) * dy
            x0 = x_cols[i % 3]
            pos = (x0, y)
            dest = (self.width - margin_x, y)
            a = Aircraft(self, pos, dest, heading=0.0)
            self._safe_place(a, pos)

    def _alloc_id(self) -> int:
        aid = self._id_counter
        self._id_counter += 1
        return aid

    def _safe_place(self, agent: Agent, pos: Tuple[float, float]) -> None:
        px = clamp_open(pos[0], 0.0, self.width, self.EPS)
        py = clamp_open(pos[1], 0.0, self.height, self.EPS)
        pos = (px, py)
        try:
            self.space.move_agent(agent, pos)
        except KeyError:
            self.space.place_agent(agent, pos)

    def step(self):
        # Agents sense previous fields and decide
        self.agents.do("step")
        self.agents.do("advance")
        self.time += self.params.dt

        # Clear instantaneous layer for the new tick
        self.pher.reset_temp()

        # Deposit current emissions (these will be sensed next tick)
        p = self.params
        W = p.W
        length = p.pher_cone_len_W * W
        sigma0 = p.pher_cone_sigma0_W * W
        s_scale = p.pher_cone_s_decay_W * W
        amount = p.pher_Q * p.dt
        angle = p.pher_cone_angle_deg

        target_sep = p.slot_sep_W * W
        min_ok = p.fuel_saving_gap_min_mult * target_sep
        max_ok = p.fuel_saving_gap_max_mult * target_sep

        # Donut geometry
        R_avoid   = getattr(p, "avoid_radius_W", 5.0) * W
        r0_avoid  = getattr(p, "avoid_inner_radius_W", 0.75) * W
        Qm        = getattr(p, "avoid_Q_mult", 2.0)

        # Start trailing cone after donut outer radius
        s_start_base = getattr(p, "pher_cone_start_W", 0.5) * W
        s_start = max(s_start_base, R_avoid)

        for a in self.agents:
            if getattr(a, "arrived", False):
                continue
            ux, uy = math.cos(a.heading), math.sin(a.heading)

            # Instantaneous speedcap donut (transient layer)
            if getattr(p, "avoid_enable", True):
                self.pher.deposit_ring_speedonly(
                    a.pos[0], a.pos[1],
                    radius=R_avoid, inner_radius=r0_avoid,
                    amount=amount * Qm,
                    v_leader=a.speed,  
                )

            # Trailing cone (persistent), starting right after donut
            self.pher.deposit_cone_vector(
                a.pos[0], a.pos[1],
                ux, uy,
                amount=amount,
                length=length,
                angle_deg=angle,
                sigma0=sigma0,
                s_scale=s_scale,
                s_start=s_start,
                v_max_rec=p.v_max,
                v_leader=a.speed,
                slot_min=min_ok,
                slot_max=max_ok,
            )

        # Decay & diffuse ONLY the persistent field
        decay_lambda = math.log(2.0) / max(1e-6, p.pher_decay_hl)
        self.pher.step(dt=p.dt, decay_lambda=decay_lambda, diff_alpha=p.pher_diffuse)

    # ----- Metrics summary for UI -----
    def summary_metrics(self):
        arrived = [a for a in self.agents if a.arrived]
        if not arrived:
            return None
        sum_bfuel = sum(a.baseline_fuel_units for a in arrived)
        sum_afuel = sum(a.actual_fuel_units for a in arrived)
        sum_bdist = sum(a.baseline_dist for a in arrived)
        sum_adist = sum(a.actual_dist for a in arrived)
        sum_btime = sum(a.baseline_time for a in arrived)
        sum_atime = sum(a.actual_time for a in arrived)

        fuel_sav_abs = sum_bfuel - sum_afuel
        fuel_sav_pct = (fuel_sav_abs / sum_bfuel * 100.0) if sum_bfuel > 0 else 0.0
        delay_avg = (sum_atime - sum_btime) / len(arrived)

        return dict(
            n=len(arrived),
            fuel_baseline=sum_bfuel, fuel_actual=sum_afuel,
            fuel_saved_abs=fuel_sav_abs, fuel_saved_pct=fuel_sav_pct,
            dist_baseline=sum_bdist, dist_actual=sum_adist,
            time_baseline=sum_btime, time_actual=sum_atime,
            avg_delay=delay_avg,
        )


def diffusion_backend_probe() -> str:
    return "Numba" if type(_diffuse4).__name__ == "CPUDispatcher" else "NumPy"
