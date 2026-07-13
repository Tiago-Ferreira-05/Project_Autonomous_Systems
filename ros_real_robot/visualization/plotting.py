"""
Visualisation — EKF SLAM Live Animation and Final Plot.
========================================================

Provides two public functions consumed by ekf_slam_node.py:

    update_plot(robot_path, odom_path, slam_path, mu, Sigma,
                landmark_map, cfg, step)
        Called every ANIMATION_STEP odometry callbacks during the run.
        Redraws the live matplotlib figure in-place without opening a new
        window.  Uses plt.pause() for a non-blocking update.

    plot_final(robot_path, odom_path, slam_path, mu, Sigma,
               landmark_map, cfg)
        Called once after the node shuts down.  Produces a clean, static
        summary figure that is saved to disk and displayed interactively.

What the plot shows
-------------------
    EKF SLAM path       — royalblue  solid line       from robot_path
    Raw odometry path   — darkgreen  dashed line      from odom_path
    slam_toolbox GT     — darkred    solid line        from slam_path
    EKF landmarks       — black star markers + ID labels
    EKF landmark cov    — orange dashed ellipses
    Robot pose          — royalblue dot + heading arrow
    Robot pose cov      — royalblue dashed ellipse

Internal helpers (prefixed with _) handle:
    - Covariance ellipse computation and drawing
    - Robot heading arrow
    - Dynamic axis limits from all data sources

Design notes
------------
- All figure/axis objects are kept in a module-level cache (_fig, _ax)
  so update_plot() reuses the same window across calls — essential for
  smooth animation.
- plot_final() always creates a fresh figure, independent of whether
  update_plot() was ever called (ANIMATE = False path).
- No hardcoded colours: every colour is read from the config module.
- Axis limits are computed dynamically from robot_path, odom_path,
  slam_path, and landmark positions — not from a fixed grid size.

Reference
---------
Probabilistic Robotics (Thrun, Burgard, Fox) — Chapter 10 figures.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Wedge
from typing import Optional

# ---------------------------------------------------------------------------
# Module-level figure cache (used by update_plot for live animation)
# ---------------------------------------------------------------------------
_fig: Optional[plt.Figure] = None
_ax:  Optional[plt.Axes]   = None


# ===========================================================================
# PRIVATE HELPERS
# ===========================================================================

def _covariance_ellipse(
    ax:     plt.Axes,
    mean:   np.ndarray,
    cov:    np.ndarray,
    n_std:  float,
    colour: str,
    lw:     float = 1.2,
    alpha:  float = 0.7,
) -> None:
    """
    Draws a 2-D covariance ellipse on *ax*.

    Args:
        ax     : Target matplotlib Axes.
        mean   : Centre of the ellipse  shape (2,).
        cov    : 2×2 covariance matrix.
        n_std  : Number of standard deviations (e.g. 2 = ~95% confidence).
        colour : Edge colour string.
        lw     : Line width.
        alpha  : Line opacity.
    """
    if cov.shape != (2, 2):
        return
    if not np.all(np.isfinite(cov)):
        return

    eigenvals, eigenvecs = np.linalg.eigh(cov)
    eigenvals = np.maximum(eigenvals, 0.0)   # guard against numerical noise

    order     = eigenvals.argsort()[::-1]
    eigenvals = eigenvals[order]
    eigenvecs = eigenvecs[:, order]

    angle  = np.degrees(np.arctan2(eigenvecs[1, 0], eigenvecs[0, 0]))
    width  = 2.0 * n_std * np.sqrt(eigenvals[0])
    height = 2.0 * n_std * np.sqrt(eigenvals[1])

    ellipse = mpatches.Ellipse(
        xy        = mean,
        width     = width,
        height    = height,
        angle     = angle,
        facecolor = colour,
        edgecolor = colour,
        linewidth = lw,
        alpha     = 0.3,
        linestyle = '-',
    )
    ax.add_patch(ellipse)


def _robot_arrow(
    ax:     plt.Axes,
    x:      float,
    y:      float,
    theta:  float,
    colour: str,
    length: float = 0.3,
) -> None:
    """
    Draws a heading arrow for the robot pose on *ax*.

    Args:
        ax     : Target matplotlib Axes.
        x, y   : Robot position (metres).
        theta  : Robot heading (radians).
        colour : Arrow colour.
        length : Arrow shaft length in metres.
    """
    dx = length * np.cos(theta)
    dy = length * np.sin(theta)
    ax.annotate(
        "",
        xy       = (x + dx, y + dy),
        xytext   = (x, y),
        arrowprops=dict(
            arrowstyle = "-|>",
            color      = colour,
            lw         = 1.5,
        ),
    )


def _compute_axis_limits(
    robot_path:   list,
    odom_path:    list,
    slam_path:    list,
    mu:           np.ndarray,
    landmark_map: dict,
    padding:      float = 1.0,
) -> tuple:
    """
    Computes tight axis limits from all data currently in the scene,
    with a fixed padding margin.

    All three paths (EKF, odometry, slam_toolbox) and all EKF landmark
    positions are included so the axes always fit every drawn element.

    Args:
        robot_path   : List of [x, y] EKF-estimated positions.
        odom_path    : List of [x, y] raw odometry positions.
        slam_path    : List of [x, y] slam_toolbox GT positions.
        mu           : Current EKF state vector — robot pose + landmarks.
        landmark_map : Dict {lm_id -> start_index_in_mu}.
        padding      : Extra space (metres) added around the data extent.

    Returns:
        (xlim, ylim) : Each a (min, max) tuple in metres.
                       Falls back to (-5, 5) on each axis if no data yet.
    """
    all_x, all_y = [], []

    # Current robot position (always include even before path data arrives)
    all_x.append(float(mu[0]))
    all_y.append(float(mu[1]))

    # EKF-estimated robot path
    if robot_path:
        rp = np.asarray(robot_path)
        all_x.extend(rp[:, 0].tolist())
        all_y.extend(rp[:, 1].tolist())

    # Raw odometry path
    if odom_path:
        op = np.asarray(odom_path)
        all_x.extend(op[:, 0].tolist())
        all_y.extend(op[:, 1].tolist())

    # slam_toolbox ground-truth path
    if slam_path:
        sp = np.asarray(slam_path)
        all_x.extend(sp[:, 0].tolist())
        all_y.extend(sp[:, 1].tolist())

    # EKF landmark estimates
    for lm_id, j in landmark_map.items():
        if j + 1 < len(mu):
            all_x.append(float(mu[j]))
            all_y.append(float(mu[j + 1]))

    if not all_x:
        return (-5.0, 5.0), (-5.0, 5.0)

    x_min = min(all_x) - padding
    x_max = max(all_x) + padding
    y_min = min(all_y) - padding
    y_max = max(all_y) + padding

    # Enforce a minimum window size so the plot doesn't collapse to a point
    # when the robot has barely moved yet.
    min_span = 2.0
    if (x_max - x_min) < min_span:
        cx = (x_min + x_max) / 2.0
        x_min, x_max = cx - min_span / 2.0, cx + min_span / 2.0
    if (y_max - y_min) < min_span:
        cy = (y_min + y_max) / 2.0
        y_min, y_max = cy - min_span / 2.0, cy + min_span / 2.0

    return (x_min, x_max), (y_min, y_max)


def _draw_scene(
    ax:           plt.Axes,
    robot_path:   list,
    odom_path:    list,
    slam_path:    list,
    mu:           np.ndarray,
    Sigma:        np.ndarray,
    landmark_map: dict,
    cfg,
) -> None:
    """
    Core drawing routine shared by update_plot() and plot_final().

    Clears *ax* and redraws all scene elements in z-order:
        1. Raw odometry path        (darkgreen dashed,  zorder=2)
        2. EKF-estimated robot path (royalblue solid,   zorder=3)
        3. EKF landmark stars + covariance ellipses     (zorder=4)
        4. slam_toolbox GT path     (darkred solid,     zorder=5)
        5. Current robot pose dot + heading arrow + cov ellipse (zorder=6)

    slam_toolbox is drawn last (highest zorder) so it is never obscured.
    Axis limits are computed dynamically from all data — see
    _compute_axis_limits() above.

    Args:
        ax           : Axes to draw on (cleared at the start of each call).
        robot_path   : List of [x, y] EKF-estimated positions.
        odom_path    : List of [x, y] raw odometry positions.
        slam_path    : List of [x, y] slam_toolbox GT positions.
        mu           : Full EKF state vector  shape (3 + 2N,).
        Sigma        : Full EKF covariance     shape (n, n).
        landmark_map : Dict {lm_id -> start_index_in_mu}.
        cfg          : The config module (imported by the caller).
    """
    ax.cla()
    # ------------------------------------------------------------------ #
    # 0. Sensor FOV sector (±20°, range = MAX_RANGE) — green translucent
    # ------------------------------------------------------------------ #
    x_r, y_r, theta_r = float(mu[0]), float(mu[1]), float(mu[2])
    fov_half_deg = float(np.degrees(cfg.MAX_BEARING))   # 20°
    fov_angle1   = np.degrees(theta_r) - fov_half_deg
    fov_angle2   = np.degrees(theta_r) + fov_half_deg
    sector = Wedge(
        center    = (x_r, y_r),
        r         = cfg.MAX_RANGE,
        theta1    = fov_angle1,
        theta2    = fov_angle2,
        facecolor = 'green',
        edgecolor = 'green',
        alpha     = 0.15,
        zorder    = 1,
    )
    ax.add_patch(sector)

    # ------------------------------------------------------------------ #
    # 1. Raw odometry path (dead-reckoning — no EKF or SLAM correction)
    #    Drawn first so EKF and SLAM paths render on top of it.
    # ------------------------------------------------------------------ #
    if len(odom_path) > 1:
        op = np.asarray(odom_path)
        ax.plot(
            op[:, 0], op[:, 1],
            color     = cfg.COLOR_ODOM_PATH,
            linewidth = 1.1,
            linestyle = '--',
            label     = 'Odometry (raw)',
            zorder    = 2,
        )

    # ------------------------------------------------------------------ #
    # 2. EKF-estimated robot path
    # ------------------------------------------------------------------ #
    if len(robot_path) > 1:
        rp = np.asarray(robot_path)
        ax.plot(
            rp[:, 0], rp[:, 1],
            color     = cfg.COLOR_EKF_PATH,
            linewidth = 1.4,
            linestyle = '-',
            label     = 'EKF SLAM path',
            zorder    = 3,
        )

    # ------------------------------------------------------------------ #
    # 3. EKF-estimated landmark positions + covariance ellipses
    #    Star marker (*) used to distinguish landmarks from path points.
    # ------------------------------------------------------------------ #
    ekf_lm_plotted = False
    for lm_id, j in landmark_map.items():
        if j + 1 >= len(mu):
            continue

        lm_x   = float(mu[j])
        lm_y   = float(mu[j + 1])
        lm_cov = Sigma[j:j + 2, j:j + 2]

        ax.scatter(
            lm_x, lm_y,
            marker = '*',
            s      = 120,
            color  = cfg.COLOR_EKF_LANDMARK,
            zorder = 4,
            label  = 'EKF landmarks' if not ekf_lm_plotted else '_nolegend_',
        )
        ekf_lm_plotted = True

        # Landmark ID label slightly offset to avoid overlapping the marker
        ax.text(
            lm_x + 0.1, lm_y + 0.1,
            str(lm_id),
            fontsize = 7,
            color    = cfg.COLOR_EKF_LANDMARK,
            zorder   = 6,
        )

        _covariance_ellipse(
            ax,
            mean   = np.array([lm_x, lm_y]),
            cov    = lm_cov,
            n_std  = cfg.ELLIPSE_N_STD,
            colour = cfg.COLOR_EKF_ELLIPSE,
        )

    # ------------------------------------------------------------------ #
    # 4. slam_toolbox ground-truth path
    #    Drawn after EKF landmarks so it is never obscured by ellipses.
    #    Highest path zorder (5) keeps it readable against all other lines.
    # ------------------------------------------------------------------ #
    if len(slam_path) > 1:
        sp = np.asarray(slam_path)
        ax.plot(
            sp[:, 0], sp[:, 1],
            color     = cfg.COLOR_SLAM_PATH,
            linewidth = 1.6,
            linestyle = '-',
            label     = 'slam_toolbox (GT)',
            zorder    = 5,
        )

    # ------------------------------------------------------------------ #
    # 5. Current robot pose: dot + heading arrow + covariance ellipse
    #    Drawn last so the robot marker is always on top.
    # ------------------------------------------------------------------ #
    x, y, theta = float(mu[0]), float(mu[1]), float(mu[2])

    ax.plot(
        x, y,
        marker     = 'o',
        color      = cfg.COLOR_ROBOT_POSE,
        markersize = 7,
        zorder     = 7,
        label      = 'Robot (EKF)',
    )
    _robot_arrow(ax, x, y, theta, colour=cfg.COLOR_ROBOT_POSE)

    _covariance_ellipse(
        ax,
        mean   = mu[0:2],
        cov    = Sigma[0:2, 0:2],
        n_std  = cfg.ELLIPSE_N_STD,
        colour = cfg.COLOR_ROBOT_ELLIPSE,
    )

    # ------------------------------------------------------------------ #
    # Axes cosmetics — dynamic limits from all three paths + landmarks
    # ------------------------------------------------------------------ #
    xlim, ylim = _compute_axis_limits(
        robot_path   = robot_path,
        odom_path    = odom_path,
        slam_path    = slam_path,
        mu           = mu,
        landmark_map = landmark_map,
        padding      = 1.0,
    )

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_aspect('equal')
    ax.grid(True, linewidth=0.4, alpha=0.5)
    ax.set_xlabel('x  (m)', fontsize=9)
    ax.set_ylabel('y  (m)', fontsize=9)

    # Deduplicate legend entries (same label can appear multiple times
    # across repeated _draw_scene calls)
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(
        by_label.values(),
        by_label.keys(),
        fontsize   = 8,
        loc        = 'upper right',
        framealpha = 0.8,
    )


# ===========================================================================
# PUBLIC API
# ===========================================================================

def update_plot(
    robot_path:   list,
    odom_path:    list,
    slam_path:    list,
    mu:           np.ndarray,
    Sigma:        np.ndarray,
    landmark_map: dict,
    cfg,
    step:         int,
) -> None:
    """
    Updates the live animation figure.

    Called every ANIMATION_STEP odometry callbacks from ekf_slam_node.py.
    All three paths (EKF, odometry, slam_toolbox) and the current landmark
    map are redrawn on the same figure window each call.

    Args:
        robot_path   : List of [x, y] EKF-estimated positions so far.
        odom_path    : List of [x, y] raw odometry positions so far.
        slam_path    : List of [x, y] slam_toolbox GT positions so far.
        mu           : Current EKF state vector.
        Sigma        : Current EKF covariance matrix.
        landmark_map : Dict mapping landmark IDs to state-vector indices.
        cfg          : The config module.
        step         : Current odometry step count (used in the title).
    """
    global _fig, _ax

    if _fig is None or not plt.fignum_exists(_fig.number):
        _fig, _ax = plt.subplots(figsize=(8, 8))
        _fig.suptitle('EKF SLAM — Live', fontsize=12, fontweight='bold')
        plt.ion()

    _ax.set_title(f'Odom step {step}', fontsize=10)

    _draw_scene(
        ax           = _ax,
        robot_path   = robot_path,
        odom_path    = odom_path,
        slam_path    = slam_path,
        mu           = mu,
        Sigma        = Sigma,
        landmark_map = landmark_map,
        cfg          = cfg,
    )

    _fig.tight_layout()
    plt.pause(cfg.PAUSE_TIME)


def plot_final(
    robot_path:   list,
    odom_path:    list,
    slam_path:    list,
    mu:           np.ndarray,
    Sigma:        np.ndarray,
    landmark_map: dict,
    cfg,
    gt_landmarks: dict = None,
) -> None:
    """
    Produces the final static summary plot after the node shuts down.

    Single-panel figure showing all three trajectories, EKF landmarks,
    and optionally the ground-truth landmark positions.

    Args:
        robot_path   : List of [x, y] EKF-estimated positions.
        odom_path    : List of [x, y] raw odometry positions.
        slam_path    : List of [x, y] slam_toolbox GT positions.
        mu           : Final EKF state vector.
        Sigma        : Final EKF covariance matrix.
        landmark_map : Dict mapping landmark IDs to state indices.
        cfg          : The config module.
        gt_landmarks : Optional dict {marker_id -> np.array([x, y])}.
                       Ground-truth landmark positions fused from ArUco+TF
                       projections and occupancy-grid bump detection.
                       Drawn as green diamond markers with ID labels.
                       If None or empty, GT layer is simply omitted.
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    fig.suptitle('EKF SLAM — Final Results', fontsize=13, fontweight='bold')

    n_gt = len(gt_landmarks) if gt_landmarks else 0
    ax.set_title(
        f'Landmarks detected: {len(landmark_map)}  |  '
        f'GT landmarks: {n_gt}  |  '
        f'Path length (EKF): {len(robot_path)} pts  |  '
        f'slam_toolbox GT: {len(slam_path)} pts',
        fontsize=9,
    )

    _draw_scene(
        ax           = ax,
        robot_path   = robot_path,
        odom_path    = odom_path,
        slam_path    = slam_path,
        mu           = mu,
        Sigma        = Sigma,
        landmark_map = landmark_map,
        cfg          = cfg,
    )

    # ------------------------------------------------------------------
    # Draw ground-truth landmark positions (green diamonds)
    # ------------------------------------------------------------------
    if gt_landmarks:
        gt_plotted = False
        for lm_id, pos in gt_landmarks.items():
            ax.scatter(
                float(pos[0]), float(pos[1]),
                marker = 'D',
                s      = 90,
                color  = 'green',
                zorder = 8,
                label  = 'GT landmarks (ArUco+map)' if not gt_plotted else '_nolegend_',
            )
            gt_plotted = True

            # ID label offset slightly above the diamond
            ax.text(
                float(pos[0]) + 0.1, float(pos[1]) + 0.1,
                str(lm_id),
                fontsize = 7,
                color    = 'green',
                zorder   = 9,
            )

            # Draw a thin line connecting GT position to EKF estimate
            # so the error is visually obvious.
            if lm_id in landmark_map:
                j = landmark_map[lm_id]
                if j + 1 < len(mu):
                    ekf_x = float(mu[j])
                    ekf_y = float(mu[j + 1])
                    ax.plot(
                        [float(pos[0]), ekf_x],
                        [float(pos[1]), ekf_y],
                        color     = 'green',
                        linewidth = 0.8,
                        linestyle = ':',
                        zorder    = 7,
                    )

        # Refresh legend so GT entry appears
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(
            by_label.values(),
            by_label.keys(),
            fontsize   = 8,
            loc        = 'upper right',
            framealpha = 0.8,
        )

    fig.tight_layout()

    if cfg.SAVE_PLOT:
        import os
        os.makedirs(os.path.dirname(cfg.PLOT_FILENAME), exist_ok=True)
        fig.savefig(cfg.PLOT_FILENAME, dpi=cfg.PLOT_DPI, bbox_inches='tight')
        print(f'[plot_final] Figure saved → {cfg.PLOT_FILENAME}')

    plt.ioff()
    print('\n  [plot_final] Close the figure window to exit.')
    plt.show()
