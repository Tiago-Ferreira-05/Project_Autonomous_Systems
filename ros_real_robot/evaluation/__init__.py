"""
Public API for the evaluation package.

    procrustes_align : aligns the EKF landmark map to the ground-truth map via
                       a similarity transform (Umeyama), removing the arbitrary
                       offset between the odometry frame and the map frame.

    compute_rmse     : per-landmark and overall RMSE between two matched,
                       same-frame landmark sets.
"""

from .procrustes import procrustes_align
from .metrics    import compute_rmse

__all__ = ["procrustes_align", "compute_rmse"]
