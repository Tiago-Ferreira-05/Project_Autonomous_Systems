"""
Configuration — EKF SLAM ROS 2 Node (Week 5)
=============================================
All tunable parameters live here.  Changing a value in this file
propagates automatically to every module that imports it.

Sections:
    1. Motion noise alpha parameters  (fed into compute_R() per step)
    2. Measurement noise              (Q matrix, 2x2)
    3. Sensor constraints
    4. EKF numerical settings
    5. ROS 2 node settings
    6. slam_toolbox ground-truth TF settings
    7. Visualisation settings
    8. Output / logging
"""

import numpy as np


# =============================================================================
# SECTION 1 — MOTION NOISE ALPHA PARAMETERS
# =============================================================================
# These four scalars are the only motion-noise knobs for the ROS node.
# They feed into compute_R() in ekf_core/motion_model.py, which builds
# a velocity-dependent 3x3 covariance matrix R at every prediction step.
#
# There is NO static R matrix in this config — compute_R() owns that logic.
#
# Physical meaning (Probabilistic Robotics, Ch. 5.3):
#   ALPHA1 : rotation  noise from rotation      (rad² / rad)
#   ALPHA2 : rotation  noise from translation   (rad² / m)
#   ALPHA3 : translation noise from translation (m²   / m)
#   ALPHA4 : translation noise from rotation    (m²   / rad)
#
# Tuning guide:
#   Increase ALPHA1/ALPHA2 → filter trusts heading odometry less.
#   Increase ALPHA3/ALPHA4 → filter trusts position odometry less.
#   Values below are empirically calibrated for the TurtleBot3 Waffle Pi.
#   Re-calibrate from a straight-line rosbag run if drift is excessive.

ALPHA1 = 2.25e-04   # rotation    noise from rotation
ALPHA2 = 1.06e-03   # rotation    noise from translation
ALPHA3 = 3.81e-04   # translation noise from translation
ALPHA4 = 8.51e-09   # translation noise from rotation


# =============================================================================
# SECTION 2 — MEASUREMENT NOISE  (Q matrix, 2x2)
# =============================================================================
# Q models the uncertainty in each range-bearing ArUco observation.
#
# Physical meaning:
#   MEAS_STD_RANGE   : std dev of range estimate from marker pixel size (m)
#   MEAS_STD_BEARING : std dev of bearing estimate from pixel offset    (rad)
#
# Tuning guide:
#   Increase Q → filter trusts ArUco detections less → slower but more
#                robust landmark convergence under noisy/flickery detections.
#   Decrease Q → filter trusts detections more → fast convergence but
#                susceptible to bad detections corrupting the map.

MEAS_STD_RANGE   = 0.08198   # metres  (σ_r)
MEAS_STD_BEARING = 0.06746   # radians (σ_φ)

# Build Q as a 2x2 diagonal covariance matrix (built once at import time).
Q = np.diag([
    MEAS_STD_RANGE   ** 2,
    MEAS_STD_BEARING ** 2,
])


# =============================================================================
# SECTION 3 — SENSOR CONSTRAINTS
# =============================================================================
# Observations outside these limits are discarded by the ROS node before
# they reach ekf_update(), matching the behaviour of simulate_observations()
# in the simulator.

MAX_RANGE   = 2              # metres  — beyond this, markers are too small
MAX_BEARING = np.deg2rad(20)   # radians — ±20° half-FOV  (total 40° FOV)

# Physical ArUco marker side length — used by sensors_ros.py for range
# estimation from pixel size (kept here for reference / future use).
ARUCO_MARKER_SIZE = 0.18       # metres


# =============================================================================
# SECTION 4 — EKF NUMERICAL SETTINGS
# =============================================================================

# Mahalanobis chi-squared gate threshold for outlier rejection in ekf_update().
# Observation rejected if:  innov^T @ S^{-1} @ innov  >  MAHALANOBIS_THRESHOLD
#
# chi-squared, 2 DOF (range + bearing):
#   chi2(2, 0.95)  =  5.99  →  rejects the worst  5 % of observations
#   chi2(2, 0.99)  =  9.21  →  rejects the worst  1 % of observations
#   chi2(2, 0.999) = 13.82  →  rejects the worst 0.1 % of observations
MAHALANOBIS_THRESHOLD = 9.21   # chi2(2, 0.99)

# Minimum squared range before the measurement Jacobian is considered
# numerically degenerate (landmark essentially at the robot position).
MIN_RANGE_SQ = 1e-2    # metres²


# =============================================================================
# SECTION 5 — ROS 2 NODE SETTINGS
# =============================================================================

# ROS 2 topic names consumed by the EKF node.
# Change these only if the rosbag or live robot uses non-standard names.
TOPIC_ODOM  = '/odom'              # nav_msgs/Odometry
TOPIC_ARUCO = '/aruco_detections'  # aruco_opencv_msgs/ArucoDetection

# QoS queue depth for all subscribers.
QOS_DEPTH = 10


# =============================================================================
# SECTION 6 — SLAM_TOOLBOX GROUND-TRUTH TF SETTINGS
# =============================================================================
# slam_toolbox always broadcasts the map → base_footprint transform in the
# TF tree, regardless of which version of slam_toolbox is installed.  The
# EKF node reads this transform on a wall-clock timer to build the
# ground-truth reference path used in plot_final() for parameter tuning.
#
# Frame names:
#   SLAM_TF_PARENT : fixed (world) frame published by slam_toolbox.
#                    Always 'map' in standard slam_toolbox configurations.
#   SLAM_TF_CHILD  : robot body frame tracked by slam_toolbox.
#                    TurtleBot3 uses 'base_footprint'.
#                    Change to 'base_link' if your URDF differs.


SLAM_TF_PARENT   = 'map'             # fixed frame  (slam_toolbox output)
SLAM_TF_CHILD    = 'base_footprint'  # robot body frame

# =============================================================================
# SECTION 7 — VISUALISATION SETTINGS
# =============================================================================

# Whether to show the live animation while the ROS node is running.
# Set to False to reduce CPU load during bag replay at high rates (--rate 20).
# With ANIMATE = False the final static plot is still produced at shutdown.
ANIMATE = True

# How many odom callbacks to skip between live animation redraws.
# 1 = redraw on every detection (slow), 10 = redraw every 10 detections.
ANIMATION_STEP = 5

# Pause duration between live animation frames (seconds).
PAUSE_TIME = 0.05       # seconds

# Number of standard deviations for covariance ellipses.
# 1 = ~68 % confidence region, 2 = ~95 %, 3 = ~99.7 %.
ELLIPSE_N_STD = 2

# Colour scheme (applied consistently across live and final plots).
COLOR_EKF_PATH      = 'blue'
COLOR_ODOM_PATH     = 'darkgreen'
COLOR_SLAM_PATH     = 'darkred'
COLOR_TRUE_LANDMARK = 'black'
COLOR_EKF_LANDMARK  = 'red'
COLOR_EKF_ELLIPSE   = 'orange'
COLOR_ROBOT_POSE    = 'blue'
COLOR_ROBOT_ELLIPSE = 'blue'


# =============================================================================
# SECTION 8 — OUTPUT / LOGGING
# =============================================================================

# Save the final plot as a PNG after the node shuts down.
SAVE_PLOT     = True
PLOT_FILENAME = 'results/ekf_slam_ros_final.png'
PLOT_DPI      = 150

# Save the EKF SLAM results as a NumPy .npz file for offline analysis.
SAVE_NPZ     = True
NPZ_FILENAME = 'results/ekf_slam_run.npz'


# =============================================================================
# CONVENIENCE: return a fresh copy of Q
# =============================================================================

def get_Q() -> np.ndarray:
    """Returns a fresh copy of the measurement noise covariance Q (2×2)."""
    return Q.copy()
