# EKF-SLAM — Simulation Version

Part of our [EKF-SLAM course project](../README.md). A self-contained **synthetic simulator** for
range–bearing EKF-SLAM that needs no ROS, hardware or rosbags. It generates a ground-truth world,
drives a robot along a path with noisy odometry and noisy landmark observations, and runs the
EKF live, then evaluates the resulting map.

This is the ideal way to inspect the filter in isolation: the ground truth is known exactly, so
mapping and localisation error can be measured directly.

## What it does

- **Simulates** noisy velocity odometry and range–bearing observations of point landmarks
  within a configurable field of view.
- **Runs the EKF** (`ekf_core/`): predict, landmark initialisation and update.
- **Animates** the run live (EKF path, estimated landmarks with covariance ellipses, ground
  truth) and saves a final summary figure.
- **Evaluates** the final landmark map against ground truth with **Procrustes/Umeyama
  alignment + RMSE**, and renders the alignment as a subplot.

## Layout

```
simulation_version/
├── run_simulation.py      # entry point: simulate → EKF → animate → evaluate
├── config.py              # all parameters (noise, FOV, map, animation, output)
├── simulation/            # environment + noisy odometry/observation generators
├── ekf_core/              # EKF engine
├── evaluation/            # Procrustes alignment + RMSE metrics
└── visualization/         # live animation and final plot (incl. alignment subplot)
```

## Run

```bash
pip install -r requirements.txt
python3 run_simulation.py
```

You'll be prompted to pick a map option at startup; all other parameters come from `config.py`.
The run produces a live animation, a final summary plot, and a printed Procrustes RMSE report.

## Relation to the real-robot version

`ekf_core/` is decoupled from the data source, so [`ros_real_robot/`](../ros_real_robot/) replaces
the simulated odometry and observations with ROS 2 topics in the same format. Its filter also adds
three things that this one does not have: motion noise that depends on the movement, a Mahalanobis
outlier gate, and the Joseph-form covariance update.
