# EKF-SLAM — Simulation Version

A self-contained **synthetic simulator** for the same range–bearing EKF-SLAM algorithm used in
the real-robot version — no ROS, no hardware, no rosbags. It generates a ground-truth world,
drives a robot along a path with noisy odometry and noisy landmark observations, and runs the
EKF live, then evaluates the resulting map.

This is the ideal way to inspect the filter in isolation: the ground truth is known exactly, so
mapping and localisation error can be measured directly.

## What it does

- **Simulates** noisy velocity odometry and range–bearing observations of point landmarks
  within a configurable field of view.
- **Runs the shared EKF core** (`ekf_core/`) — predict / landmark initialisation / update — the
  same engine as the real-robot version.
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
├── ekf_core/              # EKF engine (shared with the real-robot version)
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

The `ekf_core/` and `evaluation/` packages are deliberately decoupled from the data source.
The real-robot version (`../ros_real_robot/`) swaps the simulated odometry/observation steps for
ROS 2 topic callbacks producing the same data formats — the filter and evaluation are identical.
