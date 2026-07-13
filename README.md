# Project Autonomous Systems — EKF-SLAM

EKF-SLAM (Extended Kalman Filter SLAM) for a TurtleBot3 Waffle Pi with range–bearing ArUco
landmarks and an odometry motion model. This repository holds two complementary versions of the
project plus the written report.

## Contents

| Path | What it is |
|---|---|
| [`report.pdf`](report.pdf) | The project report. |
| [`ros_real_robot/`](ros_real_robot/) | **Real-robot ROS 2 version.** Runs recorded rosbags through the EKF (live ArUco detection + slam_toolbox ground truth) and produces trajectory/map plots and error analysis. See its [README](ros_real_robot/README.md). |
| [`simulation_version/`](simulation_version/) | **Synthetic simulator.** Offline EKF-SLAM on a generated environment — no ROS or hardware needed. See its [README](simulation_version/README.md). |

Both versions share the same EKF core (predict / landmark-init / Mahalanobis-gated update,
velocity-dependent motion noise, Joseph-form covariance) and the same Procrustes/RMSE map
evaluation; they differ in how observations and ground truth are sourced (recorded ROS bags vs.
a synthetic environment).

## Note on rosbags

The experimental rosbags used by `ros_real_robot/` are **not** tracked here (they are several GB).
Keep them locally and point `ros2 bag play` at your own copy — see `ros_real_robot/README.md`.

## License

Released under the [MIT License](LICENSE).
