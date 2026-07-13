"""
Evaluation metrics for EKF-SLAM landmark maps.
==============================================

    compute_rmse(landmarks_true, landmarks_estimated)
        Per-landmark Euclidean errors and overall RMSE between two matched
        landmark sets. The estimated set must already be in the same frame
        as the ground truth — i.e. the Procrustes-aligned output of
        procrustes_align(), not the raw EKF estimates.

Reference
---------
Probabilistic Robotics (Thrun, Burgard, Fox) — Chapter 10.
"""

import numpy as np
from typing import Dict


def compute_rmse(
    landmarks_true:      np.ndarray,
    landmarks_estimated: np.ndarray,
) -> Dict:
    """
    Computes per-landmark Euclidean errors and overall RMSE.

    Both arrays must already be in the same coordinate frame — i.e.
    *landmarks_estimated* should be the Procrustes-aligned output, not
    the raw EKF estimates.

    Args:
        landmarks_true      : (N, 2) ground-truth positions.
        landmarks_estimated : (N, 2) aligned estimated positions.
                              Must have the same number of rows as
                              landmarks_true.

    Returns:
        results : dict with keys
            'errors'      — list of N per-landmark Euclidean distances (m)
            'mean_error'  — arithmetic mean of errors (m)
            'rmse'        — root-mean-squared error (m)
            'max_error'   — worst-case landmark error (m)
            'min_error'   — best-case landmark error (m)
            'n_landmarks' — N (number of landmarks evaluated)

    Raises:
        ValueError : If the two arrays do not have the same shape.
    """
    X = np.asarray(landmarks_true,      dtype=float)
    Y = np.asarray(landmarks_estimated, dtype=float)

    if X.shape != Y.shape:
        raise ValueError(
            f"compute_rmse: arrays must have the same shape, "
            f"got true={X.shape}, estimated={Y.shape}."
        )

    # Per-landmark Euclidean distance
    diff   = X - Y                                      # (N, 2)
    errors = np.linalg.norm(diff, axis=1).tolist()      # (N,)  list of floats

    n      = len(errors)
    rmse   = float(np.sqrt(np.mean(np.array(errors) ** 2)))
    mean_e = float(np.mean(errors))
    max_e  = float(np.max(errors))
    min_e  = float(np.min(errors))

    return {
        'errors':       errors,
        'mean_error':   mean_e,
        'rmse':         rmse,
        'max_error':    max_e,
        'min_error':    min_e,
        'n_landmarks':  n,
    }
