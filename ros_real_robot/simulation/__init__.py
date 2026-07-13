"""
Public API for the simulation package — ROS 2 / Week 4 version.

In this folder the simulation package contains only the ROS 2 sensor
interface.  The map, environment, and noisy-odometry modules from the
Week 3 simulator are not needed here — real data comes from ROS topics.

Exported converters (called by ekf_slam_node.py):
    odom_to_u            : nav_msgs/Odometry × 2  →  (prev_odom, curr_odom)
    aruco_to_observations: aruco_opencv_msgs/ArucoDetection  →  [(id, z), ...]

Both functions return data in the exact same format as the Week 3
simulate_odometry() and simulate_observations() functions, so ekf_core/
works identically with real and simulated data.
"""

from .sensors_ros import odom_to_u, aruco_to_observations

__all__ = [
    "odom_to_u",
    "aruco_to_observations",
]
