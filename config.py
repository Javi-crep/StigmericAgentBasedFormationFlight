# --------------
# Stigmergic Agent Based Formation Flight - config.py
# Configuration parameters for the ABFF model
# --------------
from dataclasses import dataclass

# ===== Environment  =====
MODEL_WIDTH: float = 2000.0
MODEL_HEIGHT: float = 1000.0
SEED: int = 32

# ===== Number of Agents =====
N_AGENTS: int = 12

# ===== CPU acceleration =====
# If True and Numba is installed, diffusion uses a parallel @njit kernel.
USE_NUMBA: bool = True


@dataclass
class Params:
    # ===== Geometry =====
    W: float = 10.0                 # wingspan unit reference 1W = 10 units
    arrive_radius: float = 12.0     # stop radius around destination [W]

    # ===== Kinematics =====
    dt: float = 0.20                # integration step [s]
    v_min: float = 8.0              # min speed [u/s]
    v_cruise: float = 24.0          # cruise speed [u/s]
    v_max: float = 30.0             # max speed [u/s]
    a_max: float = 4.0              # accel limit [u/s^2]
    omega_max: float = 0.35         # turn-rate limit [rad/s]

    # ===== Near Destination Logic =====
    # Ignore pheromones when within this many W of destination
    ignore_pher_near_dest_W: float = 30.0

    # ===== Formation Spacing Logic =====
    slot_sep_W: float = 10.0        # target spacing behind leader (10W)
    follow_gap_hyst_W: float = 5.0  # re-accelerate at more than (10W + 5W)

    # ===== Pheromone Field =====
    # Grid resolution (smaller = finer but heavier to compute)
    pher_cell: float = 6.0
    # Deposit strength per dt
    pher_Q: float = 0.6       
    # Cone geometry behind each aircraft
    pher_cone_len_W: float = 20.0       # Cone length in W
    pher_cone_angle_deg: float = 20.0   # Cone angle in deg
    pher_cone_sigma0_W: float = 0.8     # Base lateral stddev at cone start
    pher_cone_s_decay_W: float = 6.0    # Along-cone decay (smaller = faster drop)
    pher_cone_start_W: float = 0.8      # Start depositing slightly behind A/C to avoid following own pheromones
    # Field dynamics
    pher_decay_hl: float = 3.0      # Half-life [s]
    pher_diffuse: float = 0.012     # Diffusion rate
    # Minimum strength to consider present pheromones
    pher_min_strength: float = 1.0e-4  # Filters out distant weak scent

    # ===== Formation Fuel saving Window =====
    # Fuel saving (0.8x) applies only if along-trail separation is within window
    fuel_saving_gap_min_mult: float = 0.7 # Lower deviation from slot
    fuel_saving_gap_max_mult: float = 1.5 # Upper deviation from slot

    # ===== Consumption =====
    CD0 = 0.02          # Parasitic drag coefficient
    k_induced = 0.045   # Induced drag factor
    Sref = 1.0          # Reference area (units)
    rho = 1.225         # Density
    weight_N = 1.0      # Aircraft weight (units)
    power2fuel = 1.0    # Convert power to "fuel units per second"

    # ===== Corridor gating of pheromones =====
    # If True, an aircraft will only consider pheromones while it is within a
    # perpendicular distance 'corridor_halfwidth_W' (in W units) of its own
    # straight line origin to dest path.
    limit_pher_to_corridor: bool = True
    corridor_halfwidth_W: float = 10.0   # half-width in W

    # ===== Avoidance Donut =====
    avoid_enable: bool = True           # Avoid if logic enabled
    avoid_radius_W: float = 7.0         # Outer radius of donut (W)
    avoid_inner_radius_W: float = 1.0   # Inner hole so emitter doesn't self-sense (W)
    avoid_Q_mult: float = 4.0           # Relative weight vs normal Q (for speed averaging)
    avoid_side_step_deg: float = 90.0   # Induced heading deviation to avoid

    # ===== Heading deviation limit =====
    limit_pher_to_heading_window: bool = True   # If True agent ignores pheromones outside this heading window
    pher_heading_window_deg: float = 90.0       # Window of +/- degrees

    # ===== Runtime cap =====
    # Stop simulation after this many wall-clock seconds. 0.0 = disabled.
    sim_wall_time_cap_s: float = 0.0

    # Stop simulation after this many simulation seconds. 0.0 = disabled.
    sim_time_cap_T: float = 120.0

    # ===== Baseline Spawn layout =====
    # Horizontal spacing between the three initial, in wingspans (W).
    spawn_column_step_W: float = 12.0

# Export a single params object
PARAMS = Params()
