import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


# ===========================================================================
# HELPERS
# ===========================================================================

def resample_path(path, n):
    """Resample path to n uniformly spaced points along arc length."""
    if len(path) < 2:
        return np.tile(path[0], (n, 1)) if len(path) else np.zeros((n, 2))

    diffs = np.diff(path, axis=0)
    dists = np.linalg.norm(diffs, axis=1)
    cumlen = np.concatenate([[0], np.cumsum(dists)])
    total = cumlen[-1]

    if total == 0:
        return np.tile(path[0], (n, 1))

    s_new = np.linspace(0, total, n)
    x_new = np.interp(s_new, cumlen, path[:, 0])
    y_new = np.interp(s_new, cumlen, path[:, 1])

    return np.column_stack([x_new, y_new])


def arc_lengths(path):
    """Cumulative arc length along the path, in metres."""
    diffs = np.diff(path, axis=0)
    dists = np.linalg.norm(diffs, axis=1)
    return np.concatenate([[0], np.cumsum(dists)])


# ===========================================================================
# MAIN
# ===========================================================================

def main():
    # ── load data ─────────────────────────────────────────────────────────
    npz_path = 'results/ekf_slam_run.npz'

    if not os.path.exists(npz_path):
        sys.exit(f"ERROR: file not found — {npz_path}")

    data = np.load(npz_path, allow_pickle=True)

    gt_raw = data['slam_path']      # slam_toolbox trajectory, used as GT
    odom_raw = data['odom_path']    # raw odometry trajectory
    ekf_raw = data['robot_path']    # EKF-corrected trajectory

    if not len(gt_raw) or not len(odom_raw) or not len(ekf_raw):
        sys.exit("ERROR: missing data (GT / odom / EKF)")

    # ── resample all three trajectories to common points ─────────────────
    N_pts = 1000

    gt_r = resample_path(gt_raw, N_pts)
    odom_r = resample_path(odom_raw, N_pts)
    ekf_r = resample_path(ekf_raw, N_pts)

    # Pointwise Euclidean error
    err_ekf = np.linalg.norm(ekf_r - gt_r, axis=1)
    err_odom = np.linalg.norm(odom_r - gt_r, axis=1)

    # Final pose/position error
    final_error_ekf = err_ekf[-1]
    final_error_odom = err_odom[-1]

    # ── final ATE over the full trajectory ───────────────────────────────
    ate_ekf_final = np.sqrt(np.mean(err_ekf ** 2))
    ate_odom_final = np.sqrt(np.mean(err_odom ** 2))

    # X-axis: distance travelled by GT
    s = arc_lengths(gt_r)

    # ── trajectory metrics ───────────────────────────────────────────────
    sys.stdout.write("\n── Trajectory Metrics ───────────────────────────\n")
    sys.stdout.write(f"EKF  ATE:                     {ate_ekf_final:.4f} m\n")
    sys.stdout.write(f"ODOM ATE:                     {ate_odom_final:.4f} m\n")
    sys.stdout.write(f"EKF  final pose error:        {final_error_ekf:.4f} m\n")
    sys.stdout.write(f"ODOM final pose error:        {final_error_odom:.4f} m\n")
    sys.stdout.write("──────────────────────────────────────────────────\n\n")

    # ── plot ─────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)

    fig.suptitle(
        "Pointwise Error Along the Trajectory (distance to GT)",
        fontsize=13,
        fontweight='bold'
    )

    # -- upper panel: absolute error --------------------------------------
    ax = axes[0]

    ax.plot(
        s,
        err_ekf,
        color='steelblue',
        lw=1.5,
        label='EKF vs GT'
    )

    ax.plot(
        s,
        err_odom,
        color='darkorange',
        lw=1.5,
        linestyle='--',
        label='ODOM vs GT'
    )

    ax.set_ylabel("Error (m)")
    ax.legend(fontsize=9, ncol=2)
    ax.grid(True, alpha=0.4)
    ax.set_ylim(bottom=0)
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())

    # ── identify EKF error peaks, top 5 ──────────────────────────────────
    from scipy.signal import find_peaks

    peaks, _ = find_peaks(
        err_ekf,
        distance=N_pts // 20,
        height=err_ekf.mean() + 0.5 * err_ekf.std()
    )

    if not len(peaks):
        peaks = np.argsort(err_ekf)[-5:]

    for pk in peaks[:5]:
        ax.annotate(
            f"{err_ekf[pk]:.2f}m",
            xy=(s[pk], err_ekf[pk]),
            xytext=(s[pk], err_ekf[pk] + 0.15),
            fontsize=7,
            color='steelblue',
            arrowprops=dict(
                arrowstyle='->',
                color='steelblue',
                lw=0.8
            )
        )

    # -- lower panel: error difference, EKF − ODOM ------------------------
    ax2 = axes[1]
    delta = err_ekf - err_odom

    ax2.fill_between(
        s,
        delta,
        0,
        where=(delta < 0),
        alpha=0.35,
        color='steelblue',
        label='EKF better than ODOM'
    )

    ax2.fill_between(
        s,
        delta,
        0,
        where=(delta >= 0),
        alpha=0.35,
        color='darkorange',
        label='ODOM better than EKF'
    )

    ax2.plot(
        s,
        delta,
        color='gray',
        lw=0.8,
        alpha=0.6
    )

    ax2.axhline(
        0,
        color='black',
        lw=0.8
    )

    ax2.set_xlabel("Distance traveled (m)")
    ax2.set_ylabel("Δ error  EKF − ODOM  (m)")
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.4)
    ax2.yaxis.set_minor_locator(ticker.AutoMinorLocator())

    plt.tight_layout()

    out = os.path.expanduser('~/plot_error.png')
    plt.savefig(out, dpi=150)

    sys.stdout.write(f"Plot saved at {out}\n")

    # ── landmark metrics ─────────────────────────────────────────────────
    required_keys = [
        'ekf_slam_landmarks',
        'slam_toolbox_landmarks',
        'ekf_slam_landmark_ids',
        'slam_toolbox_landmark_ids',
    ]

    if not all(k in data for k in required_keys):
        sys.stdout.write(
            "\n[WARNING] Landmark arrays or landmark ID arrays missing from NPZ — "
            "landmark section skipped.\n"
        )

    else:
        ekf_lm = data['ekf_slam_landmarks']
        slam_lm = data['slam_toolbox_landmarks']
        ekf_ids = data['ekf_slam_landmark_ids']
        slam_ids = data['slam_toolbox_landmark_ids']

        if len(ekf_lm) == 0 or len(slam_lm) == 0:
            sys.stdout.write(
                "\n[WARNING] Empty landmark arrays — no landmarks to evaluate.\n"
            )

        else:
            ekf_dict = {
                int(lm_id): ekf_lm[i]
                for i, lm_id in enumerate(ekf_ids)
            }

            slam_dict = {
                int(lm_id): slam_lm[i]
                for i, lm_id in enumerate(slam_ids)
            }

            common_ids = sorted(set(ekf_dict.keys()) & set(slam_dict.keys()))

            if not common_ids:
                sys.stdout.write(
                    "\n[WARNING] No common landmark IDs between EKF and SLAM Toolbox.\n"
                )

            else:
                landmark_errors = []

                sys.stdout.write(
                    "\n── Landmark Errors — EKF vs SLAM Toolbox ─────────\n"
                )

                for lm_id in common_ids:
                    err = float(np.linalg.norm(ekf_dict[lm_id] - slam_dict[lm_id]))
                    landmark_errors.append(err)
                    sys.stdout.write(
                        f"  ArUco {lm_id:>3d}  error={err:.4f} m\n"
                    )

                landmark_errors = np.array(landmark_errors)

                landmark_rmse = float(np.sqrt(np.mean(landmark_errors ** 2)))
                landmark_max = float(landmark_errors.max())
                landmark_mean = float(landmark_errors.mean())

                sys.stdout.write(
                    f"\n  GLOBAL Landmark RMSE={landmark_rmse:.4f} m  "
                    f"max error={landmark_max:.4f} m  "
                    f"mean error={landmark_mean:.4f} m\n"
                )

                sys.stdout.write("──────────────────────────────────────────────────\n\n")
                sys.stdout.flush()

    plt.show(block=True)


if __name__ == "__main__":
    main()
