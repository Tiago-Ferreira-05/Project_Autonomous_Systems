"""
Public API for the EKF SLAM core module (ROS 2 / Week 4).

Exposes the functions called by ekf_slam_node.py:
    - ekf_predict         : prediction step (velocity-dependent R via compute_R)
    - ekf_update          : correction step (measurement model + Kalman update
                            + Mahalanobis chi-squared gate)
    - initialise_landmark : first-time landmark insertion into state
    - compute_R           : velocity-dependent motion noise covariance

All mathematical details are contained in the submodules:
    - motion_model.py : odometry motion model g(u, x), Jacobian G,
                        and velocity-dependent noise covariance R
    - meas_model.py   : range-bearing model h(x), Jacobian H
    - ekf_slam.py     : EKF predict / update orchestration
"""

from .ekf_slam     import ekf_predict, ekf_update, initialise_landmark
from .motion_model import compute_R

__all__ = ["ekf_predict", "ekf_update", "initialise_landmark", "compute_R"]
