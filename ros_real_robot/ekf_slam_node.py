"""
EKF SLAM ROS 2 Node — Real Robot Data Entry Point.
===================================================

This is the Week 5 replacement for the Week 4 ekf_slam_node.py.  It adds
slam_toolbox ground-truth path extraction via TF and unifies animation
triggering so that all three paths (EKF, odometry, slam_toolbox) grow
visually at the same rate.

Topics consumed:
    /odom                — nav_msgs/Odometry
                           Drives: EKF prediction, path recording, TF lookup,
                           and live animation (every ANIMATION_STEP callbacks).

    /aruco_detections    — aruco_opencv_msgs/ArucoDetection
                           Drives: EKF correction only (no longer drives plot).

    /map                 — nav_msgs/OccupancyGrid
                           Latest map from slam_toolbox, kept in memory and
                           used at shutdown to detect easel-frame bumps.

TF lookup (inside _odom_callback):
    map → base_footprint   composed automatically by tf2 from:
        slam_toolbox  : map  → odom            (~5 Hz)
        robot bringup : odom → base_footprint  (~20 Hz)
    Frames confirmed via: ros2 run tf2_tools view_frames

Ground-truth landmark pipeline
--------------------------------
Two complementary sources are fused at shutdown to build gt_landmarks:

  Source A — ArUco + TF projection (ID-aware, noisy position):
      In _aruco_callback, every observation [r, phi] is projected into the
      map frame using the latest slam_toolbox TF.  Multiple readings per
      marker are accumulated in _gt_aruco_proj and averaged at shutdown.

  Source B — Occupancy-grid bump detection (clean position, no ID):
      At shutdown, the latest /map OccupancyGrid is analysed.  Wall lines
      are fitted per axis, and clusters of cells that protrude more than
      BUMP_MIN_PROTRUSION from the nearest wall are extracted.  Each
      cluster centroid is a candidate easel position.

  Fusion:
      Each ArUco-projected position (Source A) is matched to the nearest
      bump centroid (Source B) within BUMP_MATCH_RADIUS metres.  The bump
      centroid provides the geometrically clean position; the ArUco
      projection provides the marker ID.  Bumps with no ArUco match within
      the radius are discarded (furniture, equipment, not easels).

  Result: gt_landmarks = {marker_id: np.array([x, y])}
      Passed to plot_final() and drawn as green diamond markers so the
      EKF landmark estimates can be visually compared against ground truth.

Design change from Week 4
--------------------------
Animation was previously triggered inside _aruco_callback, meaning the plot
only grew when landmarks were visible.  It is now triggered inside
_odom_callback every ANIMATION_STEP odometry messages, so all three paths
(EKF, raw odometry, slam_toolbox GT) update at a consistent, predictable rate.

Offline tuning support
-----------------------
Two additional recording buffers are maintained during the run:

    _odom_controls      : list of u = (prev_odom, curr_odom) tuples.
    _aruco_log          : list of (odom_step_index, observations) pairs.

Together these allow tune_parameters.py to replay the entire sensor sequence
offline without ROS.
"""

import os
import sys
import math
import numpy as np
import rclpy
from rclpy.node              import Node
from rclpy.duration          import Duration
from nav_msgs.msg            import Odometry, OccupancyGrid
from aruco_opencv_msgs.msg   import ArucoDetection

# tf2 imports for slam_toolbox ground-truth path extraction
import tf2_ros
from tf2_ros import TransformException

# All tunable parameters come from config.py — no magic numbers in this file.
import config as cfg

from ekf_core               import ekf_predict, ekf_update
from simulation.sensors_ros import odom_to_u, aruco_to_observations, _quaternion_to_yaw
from visualization          import update_plot, plot_final


# ===========================================================================
# GROUND-TRUTH LANDMARK DETECTION PARAMETERS
# ===========================================================================
# These control the bump detector and the ArUco–bump matching.
# Adjust if the room geometry or easel dimensions change.

# Minimum distance (metres) a cell cluster must protrude beyond the fitted
# wall line to be considered an easel bump rather than wall noise.
# Easels stick out ~20 cm → 0.12 m gives comfortable margin above 5 cm noise.
BUMP_MIN_PROTRUSION = 0.12   # metres

# Maximum distance (metres) between an ArUco-projected position and a bump
# centroid for them to be matched as the same physical easel.
# Should be larger than ArUco projection noise but smaller than easel spacing.
BUMP_MATCH_RADIUS = 0.40     # metres

# Occupancy threshold: cells with value >= this are considered occupied.
# slam_toolbox uses 0-100 scale; 50 is the standard free/occupied boundary.
OCCUPANCY_THRESHOLD = 50     # 0-100


# ===========================================================================
# EKF SLAM NODE
# ===========================================================================

class EkfSlamNode(Node):
    """
    ROS 2 node that runs EKF SLAM on live or bag-replayed sensor data,
    with slam_toolbox ground-truth path and landmark extraction.

    New attributes vs. Week 4
    --------------------------
    _latest_map      : OccupancyGrid | None
                       Most recent /map message.  Overwritten on every map
                       callback so shutdown always has the fullest map.

    _gt_aruco_proj   : dict  {marker_id -> list of [x, y]}
                       Accumulates map-frame ArUco projections during the run.
                       Each detection appends one [x, y] entry.  Averaged at
                       shutdown to produce a single position per marker.
    """

    def __init__(self) -> None:
        super().__init__('ekf_slam_node')

        # ------------------------------------------------------------------
        # EKF state initialisation
        # ------------------------------------------------------------------
        self._mu           = np.zeros(3)
        self._Sigma        = np.zeros((3, 3))
        self._landmark_map = {}

        # ------------------------------------------------------------------
        # Odometry state — two consecutive messages needed to form u
        # ------------------------------------------------------------------
        self._prev_odom = None

        # ------------------------------------------------------------------
        # Path recording buffers (visualisation)
        # ------------------------------------------------------------------
        self._robot_path = []   # EKF-corrected poses [x, y]
        self._odom_path  = []   # raw wheel-encoder poses [x, y]
        self._slam_path  = []   # slam_toolbox GT poses [x, y] from TF

        # ------------------------------------------------------------------
        # Offline-tuning recording buffers
        # ------------------------------------------------------------------
        self._init_pose = np.zeros(3)   # first odometry pose [x, y, theta]
        self._odom_controls: list = []
        self._aruco_log: list = []

        # ------------------------------------------------------------------
        # Animation counter: live plot updates every ANIMATION_STEP
        # ------------------------------------------------------------------
        self._odom_step = 0

        # ------------------------------------------------------------------
        # Ground-truth landmark collection buffers (NEW)
        # ------------------------------------------------------------------
        # Latest OccupancyGrid from slam_toolbox — kept up to date by
        # _map_callback.  Used at shutdown for bump detection.
        self._latest_map: OccupancyGrid = None

        # Per-marker accumulator: {marker_id: [[x,y], [x,y], ...]}
        # Each ArUco detection projects [r, phi] into the map frame and
        # appends the result here.  Averaged at shutdown.
        self._gt_aruco_proj: dict = {}

        # ------------------------------------------------------------------
        # TF2 buffer and listener for slam_toolbox ground-truth extraction
        # ------------------------------------------------------------------
        self._tf_buffer   = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)

        # ------------------------------------------------------------------
        # ROS 2 subscribers
        # ------------------------------------------------------------------
        self._odom_sub = self.create_subscription(
            Odometry,
            cfg.TOPIC_ODOM,
            self._odom_callback,
            qos_profile=cfg.QOS_DEPTH,
        )

        self._aruco_sub = self.create_subscription(
            ArucoDetection,
            cfg.TOPIC_ARUCO,
            self._aruco_callback,
            qos_profile=cfg.QOS_DEPTH,
        )

        # /map subscription — QoS must be transient_local to receive the
        # latched map message that slam_toolbox publishes.
        from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
        map_qos = QoSProfile(
            depth       = 1,
            durability  = DurabilityPolicy.TRANSIENT_LOCAL,
            reliability = ReliabilityPolicy.RELIABLE,
        )
        self._map_sub = self.create_subscription(
            OccupancyGrid,
            '/map',
            self._map_callback,
            qos_profile=map_qos,
        )

        self.get_logger().info(
            f'EKF SLAM node started — initial pose '
            f'({self._mu[0]:.2f}, {self._mu[1]:.2f}, {np.rad2deg(self._mu[2]):.1f}°) — '
            f'waiting for sensor data.'
        )

    # =======================================================================
    # MAP CALLBACK — keep the latest occupancy grid
    # =======================================================================

    def _map_callback(self, msg: OccupancyGrid) -> None:
        """
        Stores the latest OccupancyGrid from slam_toolbox.

        Called at ~1 Hz as the map updates.  We simply overwrite
        _latest_map so that at shutdown we always have the most
        complete version of the map for bump detection.

        Args:
            msg : nav_msgs/OccupancyGrid — current map.
        """
        self._latest_map = msg

    # =======================================================================
    # ODOMETRY CALLBACK — EKF PREDICTION + PATH RECORDING + ANIMATION
    # =======================================================================

    def _odom_callback(self, msg: Odometry) -> None:
        """
        Fires on every /odom message (~20 Hz).

        Responsibilities (in order):
            1. EKF prediction step via odometry motion model.
            2. Record raw odometry position for dead-reckoning path.
            3. Record EKF-estimated position.
            4. TF lookup: map → base_footprint → record slam_toolbox GT pose.
            5. Throttled live animation redraw every ANIMATION_STEP callbacks.
            6. Record odometry control u for offline tuning.
        """

        if self._prev_odom is None:
            self._prev_odom = msg

            x0    = msg.pose.pose.position.x
            y0    = msg.pose.pose.position.y
            qx    = msg.pose.pose.orientation.x
            qy    = msg.pose.pose.orientation.y
            qz    = msg.pose.pose.orientation.z
            qw    = msg.pose.pose.orientation.w
            theta0 = _quaternion_to_yaw(qx, qy, qz, qw)

            self._mu[0] = x0
            self._mu[1] = y0
            self._mu[2] = theta0
            self._init_pose = self._mu[:3].copy()

            return

        # ----------------------------------------------------------------
        # 1. Build the control input tuple and record it for offline tuning.
        # ----------------------------------------------------------------
        u = odom_to_u(self._prev_odom, msg)

        self._odom_controls.append(
            [list(u[0]), list(u[1])]
        )

        # ----------------------------------------------------------------
        # 2. EKF prediction step
        # ----------------------------------------------------------------
        self._mu, self._Sigma = ekf_predict(
            mu    = self._mu,
            Sigma = self._Sigma,
            u     = u,
        )

        # ----------------------------------------------------------------
        # 3. Record raw odometry position
        # ----------------------------------------------------------------
        self._odom_path.append([
            msg.pose.pose.position.x,
            msg.pose.pose.position.y,
        ])

        # ----------------------------------------------------------------
        # 4. Record EKF-estimated robot position
        # ----------------------------------------------------------------
        self._robot_path.append(self._mu[:2].copy())

        # ----------------------------------------------------------------
        # 5. TF lookup: map → base_footprint (slam_toolbox GT)
        # ----------------------------------------------------------------
        try:
            tf_stamped = self._tf_buffer.lookup_transform(
                cfg.SLAM_TF_PARENT,
                cfg.SLAM_TF_CHILD,
                rclpy.time.Time(),
                timeout=Duration(seconds=0),
            )
            slam_x = tf_stamped.transform.translation.x
            slam_y = tf_stamped.transform.translation.y
            self._slam_path.append([slam_x, slam_y])

        except TransformException:
            pass

        # ----------------------------------------------------------------
        # 6. Advance odometry reference and step counter
        # ----------------------------------------------------------------
        self._prev_odom = msg
        self._odom_step += 1

        # ----------------------------------------------------------------
        # 7. Throttled live animation
        # ----------------------------------------------------------------
        if cfg.ANIMATE and (self._odom_step % cfg.ANIMATION_STEP == 0):
            update_plot(
                robot_path   = self._robot_path,
                odom_path    = self._odom_path,
                slam_path    = self._slam_path,
                mu           = self._mu,
                Sigma        = self._Sigma,
                landmark_map = self._landmark_map,
                cfg          = cfg,
                step         = self._odom_step,
            )

        # ----------------------------------------------------------------
        # 8. Console logging (every 200 odom callbacks)
        # ----------------------------------------------------------------
        if self._odom_step % 200 == 0:
            n_lm = len(self._landmark_map)
            self.get_logger().info(
                f'odom step {self._odom_step:>5d}  |  '
                f'robot ({self._mu[0]:6.2f}, {self._mu[1]:6.2f})  |  '
                f'landmarks in map: {n_lm}  |  '
                f'slam pts: {len(self._slam_path)}  |  '
                f'gt aruco seen: {len(self._gt_aruco_proj)}'
            )

    # =======================================================================
    # ARUCO CALLBACK — EKF CORRECTION + GT PROJECTION
    # =======================================================================

    def _aruco_callback(self, msg: ArucoDetection) -> None:
        """
        Fires on every /aruco_detections message.

        Runs the EKF correction step AND projects each valid observation
        into the map frame using the latest slam_toolbox TF, accumulating
        ground-truth landmark position estimates in _gt_aruco_proj.

        The TF projection uses the latest available transform (non-blocking)
        rather than the exact message timestamp, which is more robust during
        bag replay at high rates where the TF buffer may lag slightly.

        Args:
            msg : aruco_opencv_msgs/ArucoDetection — detection message.
        """

        if self._prev_odom is None:
            return

        # --- Convert ArUco message → observations list ---
        observations = aruco_to_observations(msg)

        if not observations:
            return

        # --- Apply sensor FOV and range constraints ---
        observations = [
            (lm_id, z)
            for lm_id, z in observations
            if z[0] <= cfg.MAX_RANGE and abs(z[1]) <= cfg.MAX_BEARING
        ]

        if not observations:
            return

        # --- Record filtered observations for offline tuning ---
        self._aruco_log.append((
            self._odom_step,
            [(int(lm_id), z.tolist()) for lm_id, z in observations],
        ))

        # --- EKF correction step ---
        self._mu, self._Sigma, self._landmark_map = ekf_update(
            mu_bar          = self._mu,
            Sigma_bar       = self._Sigma,
            observations    = observations,
            landmark_map    = self._landmark_map,
            Q               = cfg.Q,
            mahal_threshold = cfg.MAHALANOBIS_THRESHOLD,
        )

        # --- Ground-truth projection: [r, phi] → map frame (NEW) ---
        # Try to get the current map → base_footprint transform.
        # If slam_toolbox is not yet active, skip silently.
        try:
            tf_stamped = self._tf_buffer.lookup_transform(
                cfg.SLAM_TF_PARENT,   # 'map'
                cfg.SLAM_TF_CHILD,    # 'base_footprint'
                rclpy.time.Time(),    # latest available
                timeout=Duration(seconds=0),
            )
        except TransformException:
            return  # slam_toolbox not ready yet — skip GT projection

        # Extract robot pose in map frame from the TF transform
        robot_x   = tf_stamped.transform.translation.x
        robot_y   = tf_stamped.transform.translation.y
        qx = tf_stamped.transform.rotation.x
        qy = tf_stamped.transform.rotation.y
        qz = tf_stamped.transform.rotation.z
        qw = tf_stamped.transform.rotation.w
        robot_theta = _quaternion_to_yaw(qx, qy, qz, qw)

        # Project each observation into the map frame using the
        # inverse measurement model:
        #   lm_x = robot_x + r * cos(robot_theta + phi)
        #   lm_y = robot_y + r * sin(robot_theta + phi)
        for lm_id, z in observations:
            r, phi = float(z[0]), float(z[1])
            lm_x = robot_x + r * math.cos(robot_theta + phi)
            lm_y = robot_y + r * math.sin(robot_theta + phi)

            if lm_id not in self._gt_aruco_proj:
                self._gt_aruco_proj[lm_id] = []
            self._gt_aruco_proj[lm_id].append([lm_x, lm_y])

    # =======================================================================
    # GROUND-TRUTH LANDMARK COMPUTATION (called at shutdown)
    # =======================================================================

    def _compute_gt_landmarks(self) -> dict:
        """
        Fuses ArUco+TF projections with occupancy-grid bump detection to
        produce a clean ground-truth landmark map.

        Pipeline
        --------
        1. Average _gt_aruco_proj → one noisy (x, y) per marker_id.
        2. Detect bump clusters in _latest_map occupancy grid.
        3. Match each averaged ArUco position to the nearest bump centroid
           within BUMP_MATCH_RADIUS.  Use bump centroid as final position.
        4. Return {marker_id: np.array([x, y])}.

        If no map was received, falls back to ArUco projections only.
        If no ArUco projections were collected, returns {}.

        Returns
        -------
        gt_landmarks : dict  {int marker_id -> np.ndarray shape (2,)}
        """
        # ----------------------------------------------------------------
        # Step 1 — Average ArUco+TF projections
        # ----------------------------------------------------------------
        if not self._gt_aruco_proj:
            self.get_logger().warn(
                '[GT] No ArUco projections collected — gt_landmarks empty.'
            )
            return {}

        aruco_avg = {}
        for lm_id, pts in self._gt_aruco_proj.items():
            arr = np.array(pts)           # shape (N, 2)
            aruco_avg[lm_id] = arr.mean(axis=0)   # shape (2,)

        self.get_logger().info(
            f'[GT] ArUco projections averaged for '
            f'{len(aruco_avg)} markers.'
        )

        # ----------------------------------------------------------------
        # Step 2 — Detect bump clusters in the occupancy grid
        # ----------------------------------------------------------------
        bump_centroids = []   # list of np.array([x, y]) in world frame

        if self._latest_map is None:
            self.get_logger().warn(
                '[GT] No /map received — skipping bump detection, '
                'using raw ArUco projections as GT.'
            )
        else:
            bump_centroids = self._detect_bumps(self._latest_map)
            self.get_logger().info(
                f'[GT] Bump detector found {len(bump_centroids)} candidate '
                f'clusters in the occupancy grid.'
            )

        # ----------------------------------------------------------------
        # Step 3 — Match ArUco projections to bump centroids
        # ----------------------------------------------------------------
        gt_landmarks = {}

        if not bump_centroids:
            # No bumps found — use raw ArUco projections directly
            for lm_id, pos in aruco_avg.items():
                gt_landmarks[lm_id] = pos
            self.get_logger().warn(
                '[GT] No bumps detected — gt_landmarks use raw ArUco '
                'projections (less geometrically accurate).'
            )
            return gt_landmarks

        bump_arr = np.array(bump_centroids)   # shape (B, 2)

        for lm_id, aruco_pos in aruco_avg.items():
            # Euclidean distance from this ArUco projection to every bump
            dists = np.linalg.norm(bump_arr - aruco_pos, axis=1)
            nearest_idx  = int(np.argmin(dists))
            nearest_dist = float(dists[nearest_idx])

            if nearest_dist <= BUMP_MATCH_RADIUS:
                gt_landmarks[lm_id] = bump_arr[nearest_idx].copy()
                self.get_logger().debug(
                    f'[GT] marker {lm_id:>3d}  aruco=({aruco_pos[0]:.2f}, '
                    f'{aruco_pos[1]:.2f})  →  bump=({bump_arr[nearest_idx,0]:.2f}, '
                    f'{bump_arr[nearest_idx,1]:.2f})  dist={nearest_dist:.3f} m'
                )
            else:
                # Nearest bump is too far — trust ArUco projection only
                gt_landmarks[lm_id] = aruco_pos.copy()
                self.get_logger().warn(
                    f'[GT] marker {lm_id:>3d}  no bump within '
                    f'{BUMP_MATCH_RADIUS} m (nearest={nearest_dist:.2f} m) '
                    f'— using raw ArUco projection.'
                )

        self.get_logger().info(
            f'[GT] Final gt_landmarks: {len(gt_landmarks)} markers.'
        )
        return gt_landmarks

    # =======================================================================
    # BUMP DETECTOR — occupancy grid → world-frame cluster centroids
    # =======================================================================

    def _detect_bumps(self, grid: OccupancyGrid) -> list:
        """
        Detects easel-frame bumps in a slam_toolbox OccupancyGrid.

        Algorithm
        ---------
        1. Parse the grid into a 2-D numpy array of int8 values.
        2. Threshold at OCCUPANCY_THRESHOLD → binary occupied mask.
        3. For each of the four walls (identified as the dominant
           horizontal and vertical lines of occupied cells), fit a line
           using the median of occupied-cell coordinates along that axis.
        4. Find occupied cells that deviate from the nearest fitted wall
           line by more than BUMP_MIN_PROTRUSION metres.
        5. Cluster those protruding cells with a simple distance-based
           grouping (cells within 0.30 m of each other belong to one cluster).
        6. Compute the centroid of each cluster in world coordinates.

        Args:
            grid : nav_msgs/OccupancyGrid — latest map from slam_toolbox.

        Returns:
            centroids : list of np.ndarray([x, y]) in world frame (metres).
                        Empty list if detection fails or no bumps are found.
        """
        info       = grid.info
        resolution = info.resolution          # metres per cell (0.05)
        width      = info.width               # cells along x
        height     = info.height              # cells along y
        origin_x   = info.origin.position.x  # world x of cell (0, 0)
        origin_y   = info.origin.position.y  # world y of cell (0, 0)

        # ----------------------------------------------------------------
        # 1. Parse flat int8 data into 2-D array (row=y, col=x)
        # ----------------------------------------------------------------
        data = np.array(grid.data, dtype=np.int8).reshape((height, width))

        # ----------------------------------------------------------------
        # 2. Binary occupied mask
        #    Unknown cells (-1) are treated as free.
        # ----------------------------------------------------------------
        occupied = (data >= OCCUPANCY_THRESHOLD)   # bool (height, width)

        # ----------------------------------------------------------------
        # 3. Fit wall lines
        #
        # We identify the four walls as the outermost dense bands of
        # occupied cells.  For a rectangular room axis-aligned to the map:
        #   - Two horizontal walls  → constant row index
        #   - Two vertical walls    → constant column index
        #
        # Strategy: project occupied cells onto each axis, find the two
        # peaks (one near each edge) in the 1-D histogram, and use those
        # peak positions as the wall lines.
        # ----------------------------------------------------------------

        # Column histogram: how many occupied cells per column (vertical walls)
        col_hist = occupied.sum(axis=0).astype(float)   # shape (width,)
        # Row histogram: how many occupied cells per row (horizontal walls)
        row_hist = occupied.sum(axis=1).astype(float)   # shape (height,)

        # Threshold: a wall column/row must have at least 10% of the max
        # count to be considered a real wall (filters noise).
        col_wall_thresh = max(col_hist.max() * 0.10, 3.0)
        row_wall_thresh = max(row_hist.max() * 0.10, 3.0)

        wall_cols = np.where(col_hist >= col_wall_thresh)[0]
        wall_rows = np.where(row_hist >= row_wall_thresh)[0]

        if wall_cols.size == 0 or wall_rows.size == 0:
            self.get_logger().warn(
                '[BumpDetect] Could not identify wall lines — map may be '
                'incomplete. Returning empty bump list.'
            )
            return []

        # The two vertical walls are the leftmost and rightmost dense columns.
        v_wall_left  = int(wall_cols.min())
        v_wall_right = int(wall_cols.max())

        # The two horizontal walls are the bottommost and topmost dense rows.
        h_wall_bottom = int(wall_rows.min())
        h_wall_top    = int(wall_rows.max())

        # ----------------------------------------------------------------
        # 4. Find protruding occupied cells
        #
        # For each occupied cell, compute its distance to the nearest wall
        # line (in cell units).  Cells that are further than
        # BUMP_MIN_PROTRUSION / resolution from every wall are not bumps
        # (they are interior obstacles).  Cells that are between
        # BUMP_MIN_PROTRUSION and ~0.40 m from a wall are bump candidates.
        #
        # We only consider cells that are INSIDE the room bounding box
        # (between the four wall lines) to avoid spurious detections on
        # the outer edges of the map.
        # ----------------------------------------------------------------
        min_protrusion_cells = BUMP_MIN_PROTRUSION / resolution   # e.g. 2.4
        max_protrusion_cells = 0.40 / resolution                  # e.g. 8

        # Grid of row and column indices for all cells
        row_idx, col_idx = np.indices((height, width))

        # Distance of each cell to each wall (in cells, unsigned)
        dist_to_left   = np.abs(col_idx.astype(float) - v_wall_left)
        dist_to_right  = np.abs(col_idx.astype(float) - v_wall_right)
        dist_to_bottom = np.abs(row_idx.astype(float) - h_wall_bottom)
        dist_to_top    = np.abs(row_idx.astype(float) - h_wall_top)

        # Minimum distance to ANY wall
        dist_to_nearest_wall = np.minimum(
            np.minimum(dist_to_left, dist_to_right),
            np.minimum(dist_to_bottom, dist_to_top),
        )

        # Inside the room: strictly between all four walls
        inside_room = (
            (col_idx > v_wall_left)   &
            (col_idx < v_wall_right)  &
            (row_idx > h_wall_bottom) &
            (row_idx < h_wall_top)
        )

        # Bump candidate mask: occupied + inside room + within protrusion band
        bump_mask = (
            occupied &
            inside_room &
            (dist_to_nearest_wall >= min_protrusion_cells) &
            (dist_to_nearest_wall <= max_protrusion_cells)
        )

        bump_rows, bump_cols = np.where(bump_mask)

        if bump_rows.size == 0:
            self.get_logger().warn(
                '[BumpDetect] No protruding cells found. '
                f'Checked {int(occupied.sum())} occupied cells inside room. '
                f'Protrusion band: [{min_protrusion_cells:.1f}, '
                f'{max_protrusion_cells:.1f}] cells.'
            )
            return []

        # ----------------------------------------------------------------
        # 5. Cluster protruding cells
        #
        # Simple greedy clustering: iterate through bump cells; if a cell
        # is within CLUSTER_RADIUS metres of the current cluster's centroid,
        # add it; otherwise start a new cluster.
        #
        # Cells are sorted top-left to bottom-right for deterministic output.
        # ----------------------------------------------------------------
        CLUSTER_RADIUS_CELLS = 0.30 / resolution   # 6 cells at 0.05 m/cell

        # Convert to world coordinates immediately for distance computation
        pts_x = bump_cols * resolution + origin_x + resolution / 2.0
        pts_y = bump_rows * resolution + origin_y + resolution / 2.0
        pts   = np.column_stack([pts_x, pts_y])   # shape (N, 2)

        clusters   = []   # list of list of point indices
        assigned   = np.zeros(len(pts), dtype=bool)

        for i in range(len(pts)):
            if assigned[i]:
                continue
            # Start new cluster
            cluster = [i]
            assigned[i] = True
            centroid = pts[i].copy()

            # Greedily absorb nearby unassigned points
            for j in range(i + 1, len(pts)):
                if assigned[j]:
                    continue
                if np.linalg.norm(pts[j] - centroid) <= CLUSTER_RADIUS_CELLS * resolution:
                    cluster.append(j)
                    assigned[j] = True
                    centroid = pts[cluster].mean(axis=0)

            clusters.append(cluster)

        # ----------------------------------------------------------------
        # 6. Compute cluster centroids in world frame
        #    Discard very small clusters (< 2 cells) — likely noise.
        # ----------------------------------------------------------------
        centroids = []
        for cluster in clusters:
            if len(cluster) < 2:
                continue
            centroid = pts[cluster].mean(axis=0)
            centroids.append(centroid)

        return centroids

    # =======================================================================
    # HELPERS
    # =======================================================================

    def _save_npz(self, gt_landmarks: dict) -> None:
        """
        Serialises all recorded data to a NumPy NPZ file for offline tuning.

        Args:
            gt_landmarks : dict {int marker_id -> np.ndarray shape (2,)}
                           Ground-truth landmark positions computed by
                           _compute_gt_landmarks() and passed in from
                           show_final_plot().  Used to populate the
                           'slam_toolbox_landmarks' key in the NPZ.
        """
        if not self._robot_path:
            self.get_logger().warn('No data to save — skipping NPZ export.')
            return

        os.makedirs(os.path.dirname(cfg.NPZ_FILENAME), exist_ok=True)

        robot_path_arr    = np.asarray(self._robot_path, dtype=np.float32)
        odom_path_arr     = np.asarray(self._odom_path, dtype=np.float32)
        slam_path_arr     = (
            np.asarray(self._slam_path, dtype=np.float32)
            if self._slam_path
            else np.empty((0, 2), dtype=np.float32)
        )
        odom_controls_arr = np.asarray(self._odom_controls, dtype=np.float32)

        aruco_log_arr = np.empty(len(self._aruco_log), dtype=object)
        for i, entry in enumerate(self._aruco_log):
            aruco_log_arr[i] = entry

        lm_map_arr = np.empty(1, dtype=object)
        lm_map_arr[0] = dict(self._landmark_map)

        # ── EKF landmark positions + IDs ─────────────────────────────────
        if self._landmark_map:
            ekf_ids = sorted(self._landmark_map.keys())
            ekf_lm_list = []

            for lm_id in ekf_ids:
                j = self._landmark_map[lm_id]
                ekf_lm_list.append([
                    float(self._mu[j]),
                    float(self._mu[j + 1]),
                ])

            ekf_slam_landmark_ids_arr = np.array(ekf_ids, dtype=np.int32)
            ekf_slam_landmarks_arr = np.array(ekf_lm_list, dtype=np.float64)
        else:
            ekf_slam_landmark_ids_arr = np.empty((0,), dtype=np.int32)
            ekf_slam_landmarks_arr = np.empty((0, 2), dtype=np.float64)

        # ── SLAM Toolbox landmark positions + IDs ────────────────────────
        if gt_landmarks:
            slam_ids = sorted(gt_landmarks.keys())
            slam_lm_list = [gt_landmarks[lm_id] for lm_id in slam_ids]

            slam_toolbox_landmark_ids_arr = np.array(slam_ids, dtype=np.int32)
            slam_toolbox_landmarks_arr = np.array(slam_lm_list, dtype=np.float64)
        else:
            slam_toolbox_landmark_ids_arr = np.empty((0,), dtype=np.int32)
            slam_toolbox_landmarks_arr = np.empty((0, 2), dtype=np.float64)

        # ── covariance matrix ─────────────────────────────────────────────
        Sigma_final_arr = self._Sigma.astype(np.float64)

        np.savez(
            cfg.NPZ_FILENAME,
            robot_path                  = robot_path_arr,
            odom_path                   = odom_path_arr,
            slam_path                   = slam_path_arr,
            odom_controls               = odom_controls_arr,
            aruco_log                   = aruco_log_arr,
            mu_final                    = self._mu,
            landmark_map                = lm_map_arr,
            init_pose                   = self._init_pose,
            ekf_slam_landmarks          = ekf_slam_landmarks_arr,
            slam_toolbox_landmarks      = slam_toolbox_landmarks_arr,
            ekf_slam_landmark_ids       = ekf_slam_landmark_ids_arr,
            slam_toolbox_landmark_ids   = slam_toolbox_landmark_ids_arr,
            Sigma_final                 = Sigma_final_arr,
        )

        self.get_logger().info(
            f'[NPZ] Saved run data → {cfg.NPZ_FILENAME}  '
            f'({len(self._odom_controls)} odom steps, '
            f'{len(self._aruco_log)} ArUco batches, '
            f'{len(self._slam_path)} slam_toolbox GT points, '
            f'{len(ekf_slam_landmarks_arr)} EKF landmarks, '
            f'{len(slam_toolbox_landmarks_arr)} GT landmarks)'
        )
    def show_final_plot(self) -> None:
        """
        Computes ground-truth landmarks, saves NPZ data, then renders the
        final static summary plot.

        Called by the shutdown hook (Ctrl+C or bag ends).
        """
        if not self._robot_path:
            self.get_logger().warn('No data recorded — skipping final plot.')
            return

        # --- Compute ground-truth landmarks from ArUco+TF + bump detection
        gt_landmarks = self._compute_gt_landmarks()

        # --- Save offline-tuning data
        if cfg.SAVE_NPZ:
            self._save_npz(gt_landmarks)

        self.get_logger().info('Rendering final plot ...')

        plot_final(
            robot_path   = self._robot_path,
            odom_path    = self._odom_path,
            slam_path    = self._slam_path,
            mu           = self._mu,
            Sigma        = self._Sigma,
            landmark_map = self._landmark_map,
            gt_landmarks = gt_landmarks,
            cfg          = cfg,
        )


# ===========================================================================
# ENTRY POINT
# ===========================================================================

def main() -> None:
    rclpy.init(args=sys.argv)
    node = EkfSlamNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        print('\n  [ekf_slam_node] Interrupted — showing final plot.')
    finally:
        node.show_final_plot()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
