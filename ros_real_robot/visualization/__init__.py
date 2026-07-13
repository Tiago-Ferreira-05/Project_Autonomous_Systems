"""
Public API for the visualisation package (ROS 2 / Week 4).

Exposes the two functions used by ekf_slam_node.py:
    - update_plot : live animation frame update (called every ANIMATION_STEP
                    ArUco callbacks)
    - plot_final  : static summary plot shown when the node shuts down

All matplotlib figure management is handled internally in plotting.py.
"""

from .plotting import update_plot, plot_final

__all__ = ["update_plot", "plot_final"]
