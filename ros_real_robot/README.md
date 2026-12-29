# EKF-SLAM — Real-Robot (ROS 2) Version

Part of our [EKF-SLAM course project](../README.md). Range–bearing EKF-SLAM on a **TurtleBot3 Waffle Pi** (ROS 2 Humble). The robot localises
itself and maps **ArUco markers** from a monocular camera while fusing wheel odometry. Runs
offline from recorded rosbags and compares the estimate against a `slam_toolbox` lidar-SLAM
reference (ground truth).

## What it does

- **Motion model** — velocity-based odometry motion model with velocity-dependent process
  noise (`compute_R()`, knobs `ALPHA1..4` in `config.py`).
- **Measurement model** — range–bearing observations of ArUco markers; new markers are added
  to the state on first sighting.
- **Data association** — known correspondence by ArUco ID, with a Mahalanobis χ²(2, 0.99)
  outlier gate (`MAHALANOBIS_THRESHOLD = 9.21`).
- **Covariance update** — numerically stable Joseph form.
- **Ground truth** — `slam_toolbox`'s `map → base_footprint` TF gives a reference trajectory,
  and its occupancy map + the ArUco layout give a reference landmark map.
- **Evaluation** — Procrustes/Umeyama alignment of the EKF map to ground truth, with
  per-landmark RMSE (`evaluate_map.py`).

## Layout

```
ros_real_robot/
├── ekf_slam_node.py          # main ROS 2 node: rosbag → EKF → live/final plot + NPZ
├── config.py                 # all tunable parameters
├── ekf_core/                 # EKF engine (predict / update / motion & measurement models)
├── simulation/sensors_ros.py # ROS msg ↔ EKF converters (odom_to_u, aruco_to_observations)
├── visualization/plotting.py # live + final trajectory/map plot
├── evaluation/               # Procrustes alignment + landmark-map RMSE
├── evaluate_map.py           # map-accuracy evaluation from the run NPZ
├── plot_error_over_time.py   # trajectory ATE over arc length from the run NPZ
├── tune_parameters.py        # offline Nelder-Mead retune of the noise parameters
├── camera_info_publisher.py  # publishes fixed CameraInfo for the ArUco detector
├── slam_params.yaml          # slam_toolbox configuration
├── requirements_ros.txt      # Python dependencies
└── results/                  # (gitignored) run outputs: NPZ + plots
```

## Setup

ROS 2 Humble, sourced. Install the ROS packages and Python deps once:

```bash
sudo apt install ros-humble-slam-toolbox ros-humble-aruco-opencv \
                 ros-humble-image-transport ros-humble-image-transport-plugins
pip install -r requirements_ros.txt
export TURTLEBOT3_MODEL=waffle_pi
```

The rosbags are **not** in this repo (they are several GB) — keep them locally and point
`ros2 bag play` at your own copy.

## Running a bag

Run every node with `use_sim_time:=true` and play the bag with `--clock`. Start the nodes
first, then play the bag last so no messages are missed.

**Bags that already contain `/aruco_detections`** need only three terminals:

```bash
# T1 — slam_toolbox: builds /map + the map→base_footprint ground-truth TF
ros2 run slam_toolbox async_slam_toolbox_node --ros-args --params-file slam_params.yaml

# T2 — the EKF SLAM node
python3 ekf_slam_node.py --ros-args -p use_sim_time:=true

# T3 — replay the bag ONCE with --clock; Ctrl-C T2 when it ends to write the outputs
ros2 bag play /path/to/bag --clock
```

**Raw-camera bags** (only `/image_raw/compressed`, no detections) need the ArUco pipeline in
front — add these before the node:

```bash
# decompress the camera stream
ros2 run image_transport republish compressed --ros-args \
  --remap in/compressed:=/image_raw/compressed \
  --remap out:=/image_raw/decompressed --param reliability:=best_effort

# publish the camera calibration on /camera_info_fixed
python3 camera_info_publisher.py

# ArUco detector → publishes /aruco_detections
ros2 run aruco_opencv aruco_tracker_autostart --ros-args \
  -p cam_base_topic:=/image_raw \
  --remap /image_raw:=/image_raw/decompressed \
  --remap /camera_info:=/camera_info_fixed \
  -p image_is_rectified:=false -p output_frame:=camera
```

On Ctrl-C the node writes `results/ekf_slam_run.npz` and `results/ekf_slam_ros_final.png`
(EKF vs. odometry vs. slam_toolbox paths + landmark map).

## Analysis

```bash
python3 evaluate_map.py            # Procrustes map alignment + RMSE; before/after and
                                   # ground-truth-frame plots → results/*.png
python3 plot_error_over_time.py    # trajectory ATE (EKF vs. slam_toolbox) over arc length
python3 tune_parameters.py         # offline Nelder-Mead retune of ALPHA1-4 + sigma_r/phi
```

`evaluate_map.py` matches the EKF and ground-truth landmark maps by marker ID, finds the
optimal similarity transform (scale + rotation + translation) that aligns them, and reports
the residual per-landmark RMSE — the map-accuracy metric. It writes:
- `results/procrustes_map_eval.png` — landmark map **before vs. after** alignment;
- `results/ekf_slam_aligned.png` — the full trajectory/landmark plot with the whole EKF
  estimate mapped into the ground-truth frame, overlaid on `slam_toolbox`.

## Configuration

All parameters live in `config.py`:

| Parameter | Effect |
|---|---|
| `ALPHA1`–`ALPHA4` | Motion (process) noise — increase if odometry drifts excessively |
| `MEAS_STD_RANGE` / `MEAS_STD_BEARING` | Measurement noise — increase to trust ArUco less |
| `MAHALANOBIS_THRESHOLD` | Outlier-rejection gate — lower is stricter |
| `MAX_RANGE` / `MAX_BEARING` | Sensor FOV limits — detections outside are discarded |
