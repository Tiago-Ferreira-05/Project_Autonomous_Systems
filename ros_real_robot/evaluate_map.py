"""
Procrustes landmark-map evaluation for the real-robot EKF-SLAM run.
===================================================================

The EKF and the slam_toolbox / ArUco ground truth each recover a landmark map,
but in slightly different frames (the EKF map is anchored to the odometry frame,
the ground-truth map to slam_toolbox's `map` frame). Comparing them directly
would conflate a rigid frame offset with genuine mapping error.

This script removes that offset the standard way: it matches the two maps by
ArUco marker ID, then finds the optimal similarity transform (scale + rotation +
translation, Umeyama 1991) that aligns the EKF map onto the ground truth, and
reports the residual per-landmark error and RMSE. That residual is the actual
map-accuracy metric.

Inputs come from the NPZ written by ekf_slam_node.py at shutdown:
    ekf_slam_landmarks / ekf_slam_landmark_ids           — estimated map
    slam_toolbox_landmarks / slam_toolbox_landmark_ids   — ground-truth map

Usage:
    python3 evaluate_map.py [path/to/run.npz]
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

from evaluation.procrustes import procrustes_align
from evaluation.metrics import compute_rmse


DEFAULT_NPZ  = 'results/ekf_slam_run.npz'
PLOT_OUT     = 'results/procrustes_map_eval.png'
ALIGNED_OUT  = 'results/ekf_slam_aligned.png'

# Colours matching the node's live/final plot (config.py)
C_ODOM = 'darkgreen'
C_EKF  = 'blue'
C_SLAM = 'darkred'
C_EKF_LM = 'red'
C_GT_LM  = 'green'


# ===========================================================================
# HELPERS
# ===========================================================================

def apply_similarity(P, s, R, t):
    """Apply the Procrustes similarity transform  s * (P @ R) + t  to points P.

    Matches the convention in procrustes_align() (Y_aligned = s * (Y @ R) + t).
    """
    P = np.asarray(P, dtype=float)
    if P.size == 0:
        return P.reshape(-1, 2)
    return s * (P @ R) + t


def match_by_id(ekf_pts, ekf_ids, gt_pts, gt_ids):
    """Return (X_gt, Y_ekf, ids) for landmarks present in BOTH maps.

    Rows are ordered by shared marker ID so X_gt[i] and Y_ekf[i] are the
    same physical landmark.
    """
    ekf_lookup = {int(i): p for i, p in zip(ekf_ids, ekf_pts)}
    gt_lookup  = {int(i): p for i, p in zip(gt_ids,  gt_pts)}

    shared = sorted(set(ekf_lookup) & set(gt_lookup))
    if len(shared) < 2:
        sys.exit(
            f"ERROR: need >= 2 landmarks common to both maps, found {len(shared)}."
        )

    X_gt  = np.array([gt_lookup[i]  for i in shared], dtype=float)
    Y_ekf = np.array([ekf_lookup[i] for i in shared], dtype=float)
    return X_gt, Y_ekf, shared


def print_report(ids, res_raw, res_aligned, scale):
    """Print a per-landmark + summary report to stdout."""
    print("\n" + "=" * 58)
    print("  Procrustes landmark-map evaluation")
    print("=" * 58)
    print(f"  Landmarks compared : {res_aligned['n_landmarks']}")
    print(f"  Similarity scale s : {scale:.4f}")
    print("-" * 58)
    print(f"  {'ID':>4} | {'aligned error (m)':>18}")
    print("-" * 58)
    for lm_id, err in zip(ids, res_aligned['errors']):
        print(f"  {lm_id:>4} | {err:>18.4f}")
    print("-" * 58)
    print(f"  RMSE  (raw, frame-offset included) : {res_raw['rmse']:.4f} m")
    print(f"  RMSE  (Procrustes-aligned)         : {res_aligned['rmse']:.4f} m")
    print(f"  mean / max aligned error           : "
          f"{res_aligned['mean_error']:.4f} / {res_aligned['max_error']:.4f} m")
    print("=" * 58 + "\n")


def _draw_map(ax, X_gt, Y_est, ids, title):
    """Ground-truth vs. estimated landmarks on one axis, with error lines."""
    ax.scatter(X_gt[:, 0], X_gt[:, 1], marker='*', s=150,
               color='green', zorder=4, label='Ground truth (ArUco + slam_toolbox)')
    ax.scatter(Y_est[:, 0], Y_est[:, 1], marker='x', s=80,
               color='red', linewidths=2, zorder=4, label='EKF landmarks')

    for (xg, yg), (xe, ye), lm_id in zip(X_gt, Y_est, ids):
        ax.plot([xg, xe], [yg, ye], color='grey', lw=0.9,
                linestyle=':', zorder=3)
        ax.annotate(str(lm_id), (xg, yg), textcoords="offset points",
                    xytext=(6, 6), fontsize=8, color='green')

    ax.set_title(title, fontsize=11)
    ax.set_xlabel('x  (m)')
    ax.set_ylabel('y  (m)')
    ax.set_aspect('equal')
    ax.grid(True, linewidth=0.4, alpha=0.5)
    ax.legend(loc='best', fontsize=8)


def plot_alignment(X_gt, Y_raw, Y_aligned, ids, rmse_raw, rmse_aligned):
    """Before/after comparison: raw EKF map vs. Procrustes-aligned map.

    The left panel is didactic (shows the frame offset Procrustes removes);
    the right panel is the professional map-accuracy result.
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.5))

    _draw_map(axes[0], X_gt, Y_raw, ids,
              f"Before alignment  (RMSE = {rmse_raw:.3f} m)")
    _draw_map(axes[1], X_gt, Y_aligned, ids,
              f"After Procrustes alignment  (RMSE = {rmse_aligned:.3f} m)")

    # Shared axis limits so the two panels are directly comparable.
    all_x = np.concatenate([X_gt[:, 0], Y_raw[:, 0], Y_aligned[:, 0]])
    all_y = np.concatenate([X_gt[:, 1], Y_raw[:, 1], Y_aligned[:, 1]])
    pad = max(np.ptp(all_x), np.ptp(all_y)) * 0.10 + 0.2
    for ax in axes:
        ax.set_xlim(all_x.min() - pad, all_x.max() + pad)
        ax.set_ylim(all_y.min() - pad, all_y.max() + pad)

    fig.suptitle(f"EKF landmark map vs. ground truth — {len(ids)} landmarks",
                 fontsize=13, fontweight='bold')

    os.makedirs(os.path.dirname(PLOT_OUT), exist_ok=True)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(PLOT_OUT, dpi=150)
    print(f"[plot] saved -> {PLOT_OUT}")


def plot_aligned_trajectories(odom, ekf_path, slam_path,
                              ekf_lm, ekf_lm_ids, gt_lm, gt_lm_ids,
                              s, R, t, rmse):
    """Reproduce the node's 'Final Results' plot with the whole EKF estimate
    (path + landmarks + odometry) mapped into the ground-truth frame by the
    Procrustes similarity transform, so it overlays slam_toolbox directly.
    """
    odom_a = apply_similarity(odom,     s, R, t)
    ekf_a  = apply_similarity(ekf_path, s, R, t)
    lm_a   = apply_similarity(ekf_lm,   s, R, t)

    fig, ax = plt.subplots(figsize=(9, 9))

    if len(odom_a) > 1:
        ax.plot(odom_a[:, 0], odom_a[:, 1], color=C_ODOM, lw=1.1,
                ls='--', zorder=2, label='Odometry (raw, aligned)')
    if len(ekf_a) > 1:
        ax.plot(ekf_a[:, 0], ekf_a[:, 1], color=C_EKF, lw=1.4,
                zorder=3, label='EKF SLAM path (aligned)')
    if len(slam_path) > 1:
        sp = np.asarray(slam_path)
        ax.plot(sp[:, 0], sp[:, 1], color=C_SLAM, lw=1.6,
                zorder=5, label='slam_toolbox (GT)')

    # GT landmarks (reference frame) + aligned EKF landmarks
    if len(gt_lm):
        gt = np.asarray(gt_lm)
        ax.scatter(gt[:, 0], gt[:, 1], marker='D', s=80, color=C_GT_LM,
                   edgecolor='k', zorder=4, label='GT landmarks (ArUco+map)')
        for (x, y), lm_id in zip(gt, gt_lm_ids):
            ax.text(x + 0.08, y + 0.08, str(lm_id), fontsize=7, color=C_GT_LM)
    if len(lm_a):
        ax.scatter(lm_a[:, 0], lm_a[:, 1], marker='*', s=120, color=C_EKF_LM,
                   zorder=6, label='EKF landmarks (aligned)')
        for (x, y), lm_id in zip(lm_a, ekf_lm_ids):
            ax.text(x + 0.08, y + 0.08, str(lm_id), fontsize=7, color=C_EKF_LM)

    ax.set_title("EKF SLAM — Procrustes-aligned to ground truth\n"
                 f"landmark map RMSE = {rmse:.3f} m", fontweight='bold')
    ax.set_xlabel('x  (m)')
    ax.set_ylabel('y  (m)')
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best', fontsize=9)

    fig.tight_layout()
    fig.savefig(ALIGNED_OUT, dpi=150)
    print(f"[plot] saved -> {ALIGNED_OUT}")


# ===========================================================================
# MAIN
# ===========================================================================

def main():
    npz_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_NPZ

    if not os.path.exists(npz_path):
        sys.exit(f"ERROR: file not found - {npz_path}")

    data = np.load(npz_path, allow_pickle=True)

    for key in ('ekf_slam_landmarks', 'ekf_slam_landmark_ids',
                'slam_toolbox_landmarks', 'slam_toolbox_landmark_ids'):
        if key not in data:
            sys.exit(f"ERROR: NPZ is missing '{key}' - re-record with the "
                     f"current ekf_slam_node.py.")

    X_gt, Y_ekf, ids = match_by_id(
        data['ekf_slam_landmarks'],     data['ekf_slam_landmark_ids'],
        data['slam_toolbox_landmarks'], data['slam_toolbox_landmark_ids'],
    )

    # Align the EKF map onto the ground truth, then measure the residual.
    Y_aligned, scale, R, t = procrustes_align(X=X_gt, Y=Y_ekf)

    res_raw     = compute_rmse(X_gt, Y_ekf)       # before alignment (has frame offset)
    res_aligned = compute_rmse(X_gt, Y_aligned)   # the real map-accuracy metric

    print_report(ids, res_raw, res_aligned, scale)
    plot_alignment(X_gt, Y_ekf, Y_aligned, ids,
                   res_raw['rmse'], res_aligned['rmse'])

    # Full-scene plot: apply the same transform to the whole EKF estimate.
    plot_aligned_trajectories(
        odom       = data['odom_path'],
        ekf_path   = data['robot_path'],
        slam_path  = data['slam_path'],
        ekf_lm     = data['ekf_slam_landmarks'],
        ekf_lm_ids = data['ekf_slam_landmark_ids'],
        gt_lm      = data['slam_toolbox_landmarks'],
        gt_lm_ids  = data['slam_toolbox_landmark_ids'],
        s=scale, R=R, t=t, rmse=res_aligned['rmse'],
    )


if __name__ == '__main__':
    main()
