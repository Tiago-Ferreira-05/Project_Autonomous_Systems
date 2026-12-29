"""
Offline EKF SLAM Parameter Tuner.
==================================

Loads the NPZ data file produced by ekf_slam_node.py at shutdown and
re-runs the full EKF sensor sequence — no ROS, no bag replay — for any
candidate parameter set in milliseconds.

Optimisation target
-------------------
Absolute Trajectory Error (ATE): the root-mean-square of per-step
Euclidean distances between the EKF-estimated path and the slam_toolbox
ground-truth path after index alignment.  Both paths are sampled at the
same odom-step indices before computing the RMSE.

Parameters optimised
--------------------
Six scalar parameters (all strictly positive):

    alpha1   — rotation  noise from rotation      (rad² / rad)
    alpha2   — rotation  noise from translation   (rad² / m)
    alpha3   — translation noise from translation (m²   / m)
    alpha4   — translation noise from rotation    (m²   / rad)
    sig_r    — range-measurement std deviation    (m)
    sig_phi  — bearing-measurement std deviation  (rad)

Optimiser
---------
scipy.optimize.minimize with method='Nelder-Mead' (derivative-free).
Nelder-Mead is chosen because:
  * No gradient required (the EKF is a non-differentiable replay loop).
  * Robust to mild discontinuities in the ATE landscape.
  * Simple to restart from multiple initial points.

Usage
-----
    cd functional_ros/
    python3 tune_parameters.py                        # use default NPZ path
    python3 tune_parameters.py results/my_run.npz    # explicit NPZ path

Output
------
  * Console: best parameters, ATE improvement, scipy OptimizeResult.
  * Plot: EKF path (initial params), EKF path (optimised params), and
    slam_toolbox GT — three curves on one figure, saved to
    results/tuning_result.png.

Reference
---------
Probabilistic Robotics (Thrun, Burgard, Fox) — Section 5.3 (alpha model),
Chapter 6 (measurement noise), Chapter 10 (EKF SLAM).
"""

from __future__ import annotations

import sys
import os
import time
import copy
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

# ---------------------------------------------------------------------------
# Resolve functional_ros root so imports work regardless of working directory
# ---------------------------------------------------------------------------
_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import config as cfg
from ekf_core.ekf_slam     import ekf_predict, ekf_update, initialise_landmark
from ekf_core.motion_model import _odometry_primitives   # shared primitive decomposition


# ===========================================================================
# SECTION 1 — DATA LOADING
# ===========================================================================

def load_run(npz_path: str) -> dict:
    """
    Loads and validates the NPZ file produced by ekf_slam_node._save_npz().

    Args:
        npz_path : Path to the .npz file.

    Returns:
        data : dict with keys:
            'odom_controls'  — np.float32  (T, 2, 3)
            'aruco_log'      — list of (odom_step_idx, obs_list)
            'slam_path'      — np.float32  (S, 2)   or empty (0, 2)
            'robot_path'     — np.float32  (T, 2)
            'odom_path'      — np.float32  (T, 2)
            'init_pose'      — np.float64  (3,)
            'landmark_map'   — dict {lm_id -> mu_index}  (from original run)
            'mu_final'       — np.float64  (n,)

    Raises:
        FileNotFoundError : if npz_path does not exist.
        KeyError          : if a required array is missing from the NPZ.
    """
    if not os.path.isfile(npz_path):
        raise FileNotFoundError(
            f'NPZ file not found: {npz_path}\n'
            f'Run ekf_slam_node.py with cfg.SAVE_NPZ = True first.'
        )

    raw = np.load(npz_path, allow_pickle=True)

    # aruco_log is stored as a 1-D object array; convert to list of tuples.
    aruco_log_raw = raw['aruco_log']
    aruco_log: list = []
    for entry in aruco_log_raw:
        step_idx, obs_list = entry
        # obs_list items: (lm_id, [r, phi]) — convert to (int, np.array)
        obs_converted = [
            (int(lm_id), np.asarray(z, dtype=float))
            for lm_id, z in obs_list
        ]
        aruco_log.append((int(step_idx), obs_converted))

    # landmark_map is stored as a length-1 object array containing a dict.
    lm_map_arr   = raw['landmark_map']
    landmark_map = dict(lm_map_arr[0]) if len(lm_map_arr) > 0 else {}

    return {
        'odom_controls' : raw['odom_controls'].astype(np.float64),  # (T, 2, 3)
        'aruco_log'     : aruco_log,
        'slam_path'     : raw['slam_path'].astype(np.float64),       # (S, 2)
        'robot_path'    : raw['robot_path'].astype(np.float64),      # (T, 2)
        'odom_path'     : raw['odom_path'].astype(np.float64),       # (T, 2)
        'init_pose'     : raw['init_pose'].astype(np.float64),       # (3,)
        'landmark_map'  : landmark_map,
        'mu_final'      : raw['mu_final'].astype(np.float64),
    }


# ===========================================================================
# SECTION 2 — OFFLINE EKF REPLAY
# ===========================================================================

def replay_ekf(
    odom_controls : np.ndarray,
    aruco_log     : list,
    init_pose     : np.ndarray,
    alpha1        : float,
    alpha2        : float,
    alpha3        : float,
    alpha4        : float,
    sig_r         : float,
    sig_phi       : float,
    mahal_threshold: float = 9.21,
) -> np.ndarray:
    """
    Re-runs the full EKF SLAM pipeline offline over the recorded sensor log.

    This function replaces ekf_slam_node.py entirely for a single parameter
    set.  It iterates over every odometry control u and applies every ArUco
    correction at the step index where it was originally recorded.

    Args:
        odom_controls   : np.float64  (T, 2, 3) — all control inputs.
        aruco_log       : list of (odom_step_idx, observations) — corrections.
        init_pose       : np.float64  (3,)       — [x0, y0, theta0].
        alpha1 – alpha4 : Motion noise alphas passed to compute_R() indirectly
                          via a temporary monkeypatch of the config module.
                          (See Notes below.)
        sig_r           : Range std dev  (m).
        sig_phi         : Bearing std dev (rad).
        mahal_threshold : Chi-squared gate.

    Returns:
        ekf_path : np.float64  (T, 2) — EKF-estimated [x, y] at each step.

    Notes — alpha monkeypatch
    -------------------------
    motion_model.compute_R() reads alpha values from config.py at call time
    via  `_cfg.ALPHA1`, etc.  To avoid modifying config.py or adding
    function arguments to a deeply nested call chain, this function
    temporarily patches the config module's attributes, runs the replay,
    and restores the original values afterwards.  The patch is always
    reverted even if an exception occurs (try/finally).
    """
    # ------------------------------------------------------------------ #
    # Temporarily override alpha parameters in config                    #
    # ------------------------------------------------------------------ #
    orig_alpha1 = cfg.ALPHA1
    orig_alpha2 = cfg.ALPHA2
    orig_alpha3 = cfg.ALPHA3
    orig_alpha4 = cfg.ALPHA4

    try:
        cfg.ALPHA1 = float(alpha1)
        cfg.ALPHA2 = float(alpha2)
        cfg.ALPHA3 = float(alpha3)
        cfg.ALPHA4 = float(alpha4)

        # Build Q from sig_r and sig_phi
        Q = np.diag([sig_r ** 2, sig_phi ** 2])

        # ----------------------------------------------------------------
        # Initialise EKF state
        # ----------------------------------------------------------------
        mu           = np.array(init_pose, dtype=float)
        Sigma        = np.zeros((3, 3))   # the node starts with no pose uncertainty
        landmark_map = {}

        # Build a fast lookup: odom_step_idx → list of obs batches.
        # A single odom step can have at most one ArUco callback, but we
        # use a dict-of-lists for robustness.
        aruco_index: dict[int, list] = {}
        for step_idx, obs_list in aruco_log:
            # step_idx counts the odometry steps already applied by the node.
            aruco_index.setdefault(max(step_idx - 1, 0), []).append(obs_list)

        T        = len(odom_controls)
        ekf_path = np.empty((T, 2), dtype=float)

        # ----------------------------------------------------------------
        # Main replay loop
        # ----------------------------------------------------------------
        for t in range(T):
            u_raw = odom_controls[t]               # shape (2, 3)
            u     = (list(u_raw[0]), list(u_raw[1]))

            # --- Prediction ---
            mu, Sigma = ekf_predict(
                mu    = mu,
                Sigma = Sigma,
                u     = u,
            )

            # --- Correction (if any ArUco batch arrived at this step) ---
            for obs_list in aruco_index.get(t, []):
                mu, Sigma, landmark_map = ekf_update(
                    mu_bar          = mu,
                    Sigma_bar       = Sigma,
                    observations    = obs_list,
                    landmark_map    = landmark_map,
                    Q               = Q,
                    mahal_threshold = mahal_threshold,
                )

            ekf_path[t] = mu[:2]

    finally:
        # Always restore original alpha values
        cfg.ALPHA1 = orig_alpha1
        cfg.ALPHA2 = orig_alpha2
        cfg.ALPHA3 = orig_alpha3
        cfg.ALPHA4 = orig_alpha4

    return ekf_path


# ===========================================================================
# SECTION 3 — ABSOLUTE TRAJECTORY ERROR (ATE)
# ===========================================================================

def compute_ate(
    ekf_path  : np.ndarray,
    slam_path : np.ndarray,
    max_pairs : int = 2000,
) -> float:
    """
    Computes the Absolute Trajectory Error (ATE) between the EKF-estimated
    path and the slam_toolbox ground-truth path.

    Both paths are sampled at equidistant integer indices before computing
    the per-step L2 distances.  This index-based alignment is appropriate
    because both paths are indexed by odom step, and slam_path was recorded
    at the same wall-clock times as robot_path.

    Args:
        ekf_path  : np.float64 (T, 2) — EKF [x, y] estimates.
        slam_path : np.float64 (S, 2) — slam_toolbox [x, y] ground truth.
        max_pairs : Maximum number of (EKF, GT) pairs to use.  Subsampling
                    keeps computation fast when T is large.

    Returns:
        ate_rmse : float — root mean squared position error in metres.
                   Returns np.inf if either path is empty or shorter than 2.

    Notes:
        slam_path may be shorter than ekf_path if slam_toolbox started
        late.  We align on the shorter length and subsample from there.
    """
    T = len(ekf_path)
    S = len(slam_path)

    if T < 2 or S < 2:
        return np.inf

    # Align on the shorter path — slam_toolbox may lag at startup
    N      = min(T, S)
    ekf_a  = ekf_path[:N]
    slam_a = slam_path[:N]

    # Subsample uniformly to at most max_pairs pairs
    if N > max_pairs:
        idx    = np.linspace(0, N - 1, max_pairs, dtype=int)
        ekf_a  = ekf_a[idx]
        slam_a = slam_a[idx]

    diff     = ekf_a - slam_a
    ate_rmse = float(np.sqrt(np.mean(diff[:, 0] ** 2 + diff[:, 1] ** 2)))
    return ate_rmse


# ===========================================================================
# SECTION 4 — OPTIMISATION
# ===========================================================================

def make_objective(
    odom_controls   : np.ndarray,
    aruco_log       : list,
    slam_path       : np.ndarray,
    init_pose       : np.ndarray,
    mahal_threshold : float,
    call_counter    : list,         # mutable counter passed by reference
) -> callable:
    """
    Builds and returns the scalar objective function for Nelder-Mead.

    The returned function maps a parameter vector x (length 6) to an ATE
    scalar.  All parameters are internally clipped to physically meaningful
    positive ranges before the replay.

    Parameter vector layout (x)
    ----------------------------
        x[0] = log10(alpha1)
        x[1] = log10(alpha2)
        x[2] = log10(alpha3)
        x[3] = log10(alpha4)
        x[4] = sig_r           (metres,  clipped to [0.01, 2.0])
        x[5] = sig_phi         (radians, clipped to [0.01, 1.0])

    Using log-space for the alpha parameters prevents the optimizer from
    exploring negative values and keeps the search scale invariant across
    several orders of magnitude.

    Args:
        odom_controls   : shape (T, 2, 3) from NPZ.
        aruco_log       : list of (step, obs) from NPZ.
        slam_path       : shape (S, 2) from NPZ.
        init_pose       : shape (3,) from NPZ.
        mahal_threshold : chi-squared gate (passed through to ekf_update).
        call_counter    : length-1 list holding an int — incremented on each
                          call so progress can be printed without closures.

    Returns:
        objective : callable (x: np.ndarray[6]) -> float
    """
    def objective(x: np.ndarray) -> float:
        # --- Unpack and clip parameters ---
        alpha1  = float(np.clip(10.0 ** x[0], 1e-8, 1.0))
        alpha2  = float(np.clip(10.0 ** x[1], 1e-8, 1.0))
        alpha3  = float(np.clip(10.0 ** x[2], 1e-8, 1.0))
        alpha4  = float(np.clip(10.0 ** x[3], 1e-8, 1.0))
        sig_r   = float(np.clip(x[4], 0.01, 2.0))
        sig_phi = float(np.clip(x[5], 0.01, 1.0))

        ekf_path = replay_ekf(
            odom_controls    = odom_controls,
            aruco_log        = aruco_log,
            init_pose        = init_pose,
            alpha1           = alpha1,
            alpha2           = alpha2,
            alpha3           = alpha3,
            alpha4           = alpha4,
            sig_r            = sig_r,
            sig_phi          = sig_phi,
            mahal_threshold  = mahal_threshold,
        )

        ate = compute_ate(ekf_path, slam_path)

        call_counter[0] += 1
        if call_counter[0] % 20 == 0:
            print(
                f'  [{call_counter[0]:>4d}]  '
                f'α=({alpha1:.2e},{alpha2:.2e},{alpha3:.2e},{alpha4:.2e})  '
                f'σ_r={sig_r:.3f}  σ_φ={sig_phi:.3f}  '
                f'ATE={ate:.4f} m'
            )
        return ate

    return objective


def params_to_x(
    alpha1: float,
    alpha2: float,
    alpha3: float,
    alpha4: float,
    sig_r : float,
    sig_phi: float,
) -> np.ndarray:
    """Converts physical parameters to the optimiser's search-space vector."""
    return np.array([
        np.log10(alpha1),
        np.log10(alpha2),
        np.log10(alpha3),
        np.log10(alpha4),
        sig_r,
        sig_phi,
    ], dtype=float)


def x_to_params(x: np.ndarray) -> dict:
    """Converts the optimiser's search-space vector back to physical values."""
    return {
        'alpha1' : float(np.clip(10.0 ** x[0], 1e-8, 1.0)),
        'alpha2' : float(np.clip(10.0 ** x[1], 1e-8, 1.0)),
        'alpha3' : float(np.clip(10.0 ** x[2], 1e-8, 1.0)),
        'alpha4' : float(np.clip(10.0 ** x[3], 1e-8, 1.0)),
        'sig_r'  : float(np.clip(x[4], 0.01, 2.0)),
        'sig_phi': float(np.clip(x[5], 0.01, 1.0)),
    }


# ===========================================================================
# SECTION 5 — RESULT PLOTTING
# ===========================================================================

def plot_tuning_result(
    ekf_path_init : np.ndarray,
    ekf_path_opt  : np.ndarray,
    slam_path     : np.ndarray,
    odom_path     : np.ndarray,
    ate_init      : float,
    ate_opt       : float,
    best_params   : dict,
    save_path     : str = 'results/tuning_result.png',
) -> None:
    """
    Produces a comparison figure: initial vs optimised EKF path vs GT.

    Args:
        ekf_path_init : (T, 2) — EKF path with original config parameters.
        ekf_path_opt  : (T, 2) — EKF path with optimised parameters.
        slam_path     : (S, 2) — slam_toolbox ground-truth path.
        odom_path     : (T, 2) — raw odometry path (dead-reckoning reference).
        ate_init      : ATE with original parameters (metres).
        ate_opt       : ATE with optimised parameters (metres).
        best_params   : dict of optimised parameter values.
        save_path     : File path for the saved PNG.
    """
    fig, ax = plt.subplots(figsize=(10, 10))
    fig.suptitle('EKF SLAM — Parameter Tuning Result', fontsize=13, fontweight='bold')

    # Raw odometry dead-reckoning (grey dashed — reference for how much EKF helps)
    if len(odom_path) > 1:
        ax.plot(
            odom_path[:, 0], odom_path[:, 1],
            color='grey', linestyle=':', linewidth=1.0,
            label='Raw odometry',
            zorder=2,
        )

    # EKF with original parameters
    if len(ekf_path_init) > 1:
        ax.plot(
            ekf_path_init[:, 0], ekf_path_init[:, 1],
            color='steelblue', linestyle='--', linewidth=1.4,
            label=f'EKF (original)   ATE = {ate_init:.4f} m',
            zorder=3,
        )

    # EKF with optimised parameters
    if len(ekf_path_opt) > 1:
        ax.plot(
            ekf_path_opt[:, 0], ekf_path_opt[:, 1],
            color='royalblue', linestyle='-', linewidth=1.8,
            label=f'EKF (optimised)  ATE = {ate_opt:.4f} m',
            zorder=4,
        )

    # slam_toolbox ground truth
    if len(slam_path) > 1:
        ax.plot(
            slam_path[:, 0], slam_path[:, 1],
            color='darkred', linestyle='-', linewidth=1.6,
            label='slam_toolbox (GT)',
            zorder=5,
        )

    ax.set_xlabel('x  (m)', fontsize=10)
    ax.set_ylabel('y  (m)', fontsize=10)
    ax.set_aspect('equal')
    ax.grid(True, linewidth=0.4, alpha=0.5)
    ax.legend(fontsize=9, loc='upper right', framealpha=0.9)

    # Parameter annotation box in lower-left corner
    param_text = (
        f"Optimised parameters\n"
        f"  α₁ = {best_params['alpha1']:.4e}\n"
        f"  α₂ = {best_params['alpha2']:.4e}\n"
        f"  α₃ = {best_params['alpha3']:.4e}\n"
        f"  α₄ = {best_params['alpha4']:.4e}\n"
        f"  σ_r  = {best_params['sig_r']:.4f} m\n"
        f"  σ_φ  = {best_params['sig_phi']:.4f} rad"
    )
    ax.text(
        0.02, 0.02, param_text,
        transform  = ax.transAxes,
        fontsize   = 8,
        verticalalignment = 'bottom',
        bbox       = dict(boxstyle='round', facecolor='white', alpha=0.8),
    )

    fig.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f'[tune] Plot saved → {save_path}')

    plt.show()


# ===========================================================================
# SECTION 6 — MAIN ENTRY POINT
# ===========================================================================

def main(npz_path: str | None = None) -> None:
    """
    Top-level tuning routine.

    Steps:
        1. Load NPZ data from ekf_slam_node run.
        2. Compute ATE with the original config parameters (baseline).
        3. Run Nelder-Mead optimisation over the 6-parameter space.
        4. Compute ATE with the best-found parameters.
        5. Print a comparison and copy-pasteable config snippet.
        6. Save a comparison plot.

    Args:
        npz_path : Path to the .npz file.  Defaults to cfg.NPZ_FILENAME.
    """
    if npz_path is None:
        npz_path = cfg.NPZ_FILENAME

    # ------------------------------------------------------------------ #
    # 1. Load data                                                        #
    # ------------------------------------------------------------------ #
    print(f'\n[tune] Loading run data from {npz_path} ...')
    data = load_run(npz_path)

    odom_controls = data['odom_controls']   # (T, 2, 3)
    aruco_log     = data['aruco_log']       # list
    slam_path     = data['slam_path']       # (S, 2)
    odom_path     = data['odom_path']       # (T, 2)
    init_pose     = data['init_pose']       # (3,)

    T = len(odom_controls)
    S = len(slam_path)
    print(f'[tune] Odom steps: {T}  |  ArUco batches: {len(aruco_log)}  '
          f'|  slam_toolbox GT pts: {S}')

    if S < 10:
        print(
            '[tune] WARNING: slam_toolbox GT path has fewer than 10 points.\n'
            '       ATE will be unreliable — check that slam_toolbox was '
            'running during the bag replay.'
        )

    # ------------------------------------------------------------------ #
    # 2. Baseline: ATE with the original config parameters               #
    # ------------------------------------------------------------------ #
    print('\n[tune] Computing baseline ATE with original config parameters ...')
    t0            = time.perf_counter()
    ekf_path_init = replay_ekf(
        odom_controls   = odom_controls,
        aruco_log       = aruco_log,
        init_pose       = init_pose,
        alpha1          = cfg.ALPHA1,
        alpha2          = cfg.ALPHA2,
        alpha3          = cfg.ALPHA3,
        alpha4          = cfg.ALPHA4,
        sig_r           = cfg.MEAS_STD_RANGE,
        sig_phi         = cfg.MEAS_STD_BEARING,
        mahal_threshold = cfg.MAHALANOBIS_THRESHOLD,
    )
    ate_init  = compute_ate(ekf_path_init, slam_path)
    elapsed_0 = time.perf_counter() - t0
    print(f'[tune] Baseline ATE = {ate_init:.4f} m  '
          f'(replay took {elapsed_0:.2f} s)')

    # ------------------------------------------------------------------ #
    # 3. Nelder-Mead optimisation                                        #
    # ------------------------------------------------------------------ #
    print('\n[tune] Starting Nelder-Mead optimisation ...')
    print('       (printing every 20 objective evaluations)\n')

    call_counter = [0]
    objective    = make_objective(
        odom_controls   = odom_controls,
        aruco_log       = aruco_log,
        slam_path       = slam_path,
        init_pose       = init_pose,
        mahal_threshold = cfg.MAHALANOBIS_THRESHOLD,
        call_counter    = call_counter,
    )

    # Initial search-space point from current config values
    x0_opt = params_to_x(
        alpha1  = cfg.ALPHA1,
        alpha2  = cfg.ALPHA2,
        alpha3  = cfg.ALPHA3,
        alpha4  = cfg.ALPHA4,
        sig_r   = cfg.MEAS_STD_RANGE,
        sig_phi = cfg.MEAS_STD_BEARING,
    )

    # Nelder-Mead options:
    #   xatol / fatol — convergence tolerances (tighten for higher accuracy)
    #   maxiter       — safety cap on function evaluations (one per ~0.5 s)
    t1     = time.perf_counter()
    result = minimize(
        objective,
        x0     = x0_opt,
        method = 'Nelder-Mead',
        options = {
            'xatol'   : 1e-4,
            'fatol'   : 1e-4,
            'maxiter' : 600,
            'disp'    : False,
        },
    )
    elapsed_opt = time.perf_counter() - t1

    best_params = x_to_params(result.x)

    print(f'\n[tune] Optimisation complete — {result.nit} iterations, '
          f'{result.nfev} function evaluations, {elapsed_opt:.1f} s')
    print(f'[tune] Converged: {result.success}  |  Message: {result.message}')

    # ------------------------------------------------------------------ #
    # 4. ATE with optimised parameters                                   #
    # ------------------------------------------------------------------ #
    ekf_path_opt = replay_ekf(
        odom_controls   = odom_controls,
        aruco_log       = aruco_log,
        init_pose       = init_pose,
        mahal_threshold = cfg.MAHALANOBIS_THRESHOLD,
        **best_params,    # alpha1-4, sig_r, sig_phi
    )
    ate_opt = compute_ate(ekf_path_opt, slam_path)

    # ------------------------------------------------------------------ #
    # 5. Summary                                                         #
    # ------------------------------------------------------------------ #
    improvement = (ate_init - ate_opt) / max(ate_init, 1e-9) * 100.0

    print('\n' + '=' * 60)
    print('  TUNING RESULT SUMMARY')
    print('=' * 60)
    print(f'  ATE (original params) : {ate_init:.4f} m')
    print(f'  ATE (optimised)       : {ate_opt:.4f} m')
    print(f'  Improvement           : {improvement:.1f} %')
    print()
    print('  Best parameters found:')
    for k, v in best_params.items():
        print(f'    {k:<10s} = {v:.6e}')
    print()
    print('  ── Copy-paste snippet for config.py ──────────────────')
    print(f'  ALPHA1 = {best_params["alpha1"]:.6e}')
    print(f'  ALPHA2 = {best_params["alpha2"]:.6e}')
    print(f'  ALPHA3 = {best_params["alpha3"]:.6e}')
    print(f'  ALPHA4 = {best_params["alpha4"]:.6e}')
    print(f'  MEAS_STD_RANGE   = {best_params["sig_r"]:.6f}')
    print(f'  MEAS_STD_BEARING = {best_params["sig_phi"]:.6f}')
    print('=' * 60 + '\n')

    # ------------------------------------------------------------------ #
    # 6. Plot and save                                                    #
    # ------------------------------------------------------------------ #
    plot_tuning_result(
        ekf_path_init = ekf_path_init,
        ekf_path_opt  = ekf_path_opt,
        slam_path     = slam_path,
        odom_path     = odom_path,
        ate_init      = ate_init,
        ate_opt       = ate_opt,
        best_params   = best_params,
        save_path     = 'results/tuning_result.png',
    )


# ===========================================================================
# CLI
# ===========================================================================

if __name__ == '__main__':
    _npz = sys.argv[1] if len(sys.argv) > 1 else None
    main(_npz)