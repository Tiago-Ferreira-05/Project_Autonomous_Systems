# EKF-SLAM — Final Version

Consolidated, code-only version of the ROS 2 EKF-SLAM project. Runs the experimental
rosbags through an Extended Kalman Filter (range–bearing ArUco landmarks + odometry motion
model) and produces trajectory/map plots and error analysis. Built from the graded Group-6
submission (`config.py` = Week-5 values, used as-is), with the two run/analysis scripts that
were missing from the submission folder grafted in.

## Layout

```
ros_real_robot/
├── ekf_slam_node.py          # main ROS 2 node: rosbag → EKF → plot/NPZ
├── config.py                 # all tunable parameters (Week-5 submission values)
├── ekf_core/                 # EKF engine (predict / update / motion & measurement models)
├── simulation/sensors_ros.py # ROS msg ↔ EKF converters (odom_to_u, aruco_to_observations)
├── visualization/plotting.py # live + final trajectory/map plots (EKF vs odom vs slam_toolbox)
├── evaluation/               # Procrustes landmark-map RMSE metrics
├── plot_error_over_time.py   # ATE-over-time analysis from results/ekf_slam_run.npz
├── tune_parameters.py        # offline Nelder-Mead retune of alpha/sigma params from the NPZ
├── camera_info_publisher.py  # publishes fixed CameraInfo at 20 Hz for the ArUco detector
├── slam_params.yaml          # slam_toolbox config (provides map→base_footprint ground truth)
├── requirements_ros.txt      # Python deps
├── ROS2_HUMBLE_TURTLEBOT3_REFERENCE.md  # TurtleBot3 / ROS 2 Humble command reference
├── docs/                     # aruco_detection_terminais-3.pdf — ArUco terminal-command guide
└── results/                  # (gitignored) output dir: ekf_slam_run.npz, *.png
```

> Note: the experimental rosbags are **not** tracked in git (too large). Point `ros2 bag play`
> at your local copies. Bags with a baked `/aruco_detections` topic need only slam_toolbox +
> the node + `ros2 bag play … --clock`; raw-camera bags (e.g. the elevator runs) need the full
> decompress → `camera_info_publisher.py` → `aruco_opencv` detector pipeline first.

## Setup

Requires ROS 2 Humble (with `slam_toolbox` and `aruco_opencv_msgs`). Source it first, then:

```bash
python3 -m venv ekf_ros_venv
source ekf_ros_venv/bin/activate
pip install -r requirements_ros.txt
```

## Run a bag (manual multi-terminal flow)

From this folder, with ROS 2 sourced. The node reads `/odom`, `/aruco_detections`, `/map`
and uses slam_toolbox's `map → base_footprint` TF as the ground-truth reference path.

```bash
# Terminal 1 — slam_toolbox (ground-truth path + occupancy map)
ros2 launch slam_toolbox online_async_launch.py params_file:=slam_params.yaml use_sim_time:=true

# Terminal 2 — only for ArUco bags: publish camera intrinsics
python3 camera_info_publisher.py

# Terminal 3 — the EKF SLAM node
python3 ekf_slam_node.py

# Terminal 4 — replay one recorded bag (use --clock for sim time)
ros2 bag play /path/to/bag --clock
```

Stop the node with Ctrl-C. It writes `results/ekf_slam_run.npz` and
`results/ekf_slam_ros_final.png` (EKF vs odometry vs slam_toolbox paths + landmark map).

The experimental rosbags are **not** tracked in git — keep them locally and point
`ros2 bag play` at your own copy.

## Full example: a raw-camera elevator run

A typical raw-camera run (e.g. the ~5.7 min TurtleBot3 elevator recording) carries topics
`/image_raw/compressed`, `/camera_info`, `/odom`, `/scan`, `/tf`, `/tf_static` — i.e. **raw camera,
no baked `/aruco_detections`**, so the ArUco detector runs live (see `docs/aruco_detection_terminais-3.pdf`).

Install once: `sudo apt install ros-humble-aruco-opencv ros-humble-image-transport \
ros-humble-image-transport-plugins ros-humble-slam-toolbox`.

Open 6 terminals, each first running `source /opt/ros/humble/setup.bash` and
`export TURTLEBOT3_MODEL=waffle_pi`, all from this folder. Start T1–T5, **then** play the bag (T6):

```bash
# T1 — slam_toolbox: builds /map + the map→base_footprint ground-truth TF
ros2 run slam_toolbox async_slam_toolbox_node --ros-args --params-file slam_params.yaml

# T2 — decompress the camera stream
ros2 run image_transport republish compressed --ros-args \
  --remap in/compressed:=/image_raw/compressed \
  --remap out:=/image_raw/decompressed --param reliability:=best_effort

# T3 — publish ArduCam calibration on /camera_info_fixed (20 Hz)
python3 camera_info_publisher.py

# T4 — ArUco detector → publishes /aruco_detections
ros2 run aruco_opencv aruco_tracker_autostart --ros-args \
  -p cam_base_topic:=/image_raw \
  --remap /image_raw:=/image_raw/decompressed \
  --remap /camera_info:=/camera_info_fixed \
  -p image_is_rectified:=false -p output_frame:=camera

# T5 — the EKF SLAM node (sim time so its TF lookups match slam_toolbox + the --clock bag)
python3 ekf_slam_node.py --ros-args -p use_sim_time:=true

# T6 — replay the bag ONCE with --clock; when it finishes, Ctrl-C T5 to write the outputs
ros2 bag play /path/to/elevator_run --clock
```

On Ctrl-C of T5 you get `results/ekf_slam_run.npz` + `results/ekf_slam_ros_final.png`.
Sanity-check with `ros2 topic echo /aruco_detections` (T4 should be producing detections once the
robot sees a marker) and `ros2 topic hz /map` (T1 up). If TF lookups error out on timing, make sure
every node was started with `use_sim_time:=true` and the bag with `--clock`.

> Bags that already carry a baked `/aruco_detections` topic skip T2–T4 — run only T1, T5, T6.

## Analyse

```bash
python3 plot_error_over_time.py     # ATE (EKF vs slam_toolbox) over arc length, from the NPZ
python3 tune_parameters.py          # replays the NPZ offline, Nelder-Mead over alpha1-4 + sigma_r/phi
                                    # → results/tuning_result.png
```

## Notes

- Motion noise uses the velocity-dependent model (`compute_R()` in `ekf_core/motion_model.py`);
  the four `ALPHA` knobs live in `config.py` §1. There is no static R matrix.
- Outliers are rejected by a Mahalanobis chi²(2, 0.99) gate (`MAHALANOBIS_THRESHOLD = 9.21`).
- The `evaluation/` package (Procrustes landmark-map RMSE) provides map-accuracy metrics beyond
  the ATE that `plot_error_over_time.py` gives.
