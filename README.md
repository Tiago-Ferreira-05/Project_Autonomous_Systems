# EKF-SLAM on a TurtleBot3

A TurtleBot3 builds a map of printed ArUco markers and works out where it is on that map, using
its camera and wheel odometry. While markers were in view, its trajectory error was 0.11 m, against
0.50 m for wheel odometry alone.

<img src="docs/short_run_trajectory.png" width="620" alt="Top view of the short run. The EKF-SLAM path stays close to the reference path, while raw odometry drifts away from it.">

*Short run on the real robot. Blue is our estimate, dark red is the reference and dashed green is
raw odometry. Red stars are the markers we mapped and green diamonds are their reference positions.*

Course project by Matilde Silva, Tiago Ferreira, Pedro Condesso and Margarida Sebastião for
Autonomous Systems at Instituto Superior Técnico, 2025/26. The full write-up is in
[`report.pdf`](report.pdf).

## How it works

We use an Extended Kalman Filter (EKF) that estimates the robot's pose and the position of every
marker together.

1. As the robot moves, the filter updates the pose from wheel odometry, and the uncertainty grows.
2. When the camera detects a marker, the filter gets the distance and angle to it.
3. A marker seen for the first time is added to the map.
4. A marker already on the map corrects the robot's pose and the rest of the map. Detections that
   disagree too much with the prediction are rejected.

## Results

We recorded the robot's runs as rosbags and replayed them through the filter. The reference is ROS 2
SLAM Toolbox, which uses the robot's lidar. It is a good reference, but it is not perfect ground
truth.

| Run | EKF-SLAM error | Odometry error |
|---|---|---|
| Short run, while markers were in view | **0.11 m** | 0.50 m |
| Short run, complete | **0.19 m** | 0.45 m |
| Long run, few markers | 2.46 m | 2.46 m |
| Long run, ending at markers seen before | **2.50 m** | 2.79 m |

The error is the Absolute Trajectory Error (ATE) over the run.

### Where it falls short

- **Few markers.** On the long run without a return to known markers, the filter was no better than
  odometry.
- **No markers.** At the end of the short run no markers were visible, and the error grew from at
  most 0.22 m to 0.37 m.
- **Past path.** Seeing old markers again cut the final position error to 0.21 m, against 3.94 m for
  odometry, but the filter only corrects the current pose. The path already travelled keeps its
  drift, as the figure below shows.
- **Noise settings.** With measurement noise deliberately set too low, the error on the short run
  rose from 0.11 m to 0.62 m, which is worse than odometry.

<img src="docs/long_run_loop_closure.png" width="620" alt="Top view of the long run. The EKF-SLAM path drifts with odometry and jumps back to the reference when the robot sees its first markers again.">

*Long run. The blue path drifts with odometry, then jumps back to the reference near the top left,
when the robot sees its first markers again.*

## Try it without a robot

The simulator needs only Python, NumPy and Matplotlib. It draws the filter running live, then
compares the estimated map with the true one.

```bash
git clone https://github.com/Tiago-Ferreira-05/Project_Autonomous_Systems.git
cd Project_Autonomous_Systems/simulation_version
pip install -r requirements.txt
python3 run_simulation.py
```

## What is in the repository

| Path | Contents |
|---|---|
| [`simulation_version/`](simulation_version/) | The simulator, with a simpler version of the filter |
| [`ros_real_robot/`](ros_real_robot/) | The ROS 2 Humble node used for the results above, with the evaluation scripts |
| [`report.pdf`](report.pdf) | Method, calibration, experiments and conclusions |

The two versions use the same prediction and correction steps. The ROS version adds motion noise
that depends on how far the robot moved, a test that rejects outlier detections, and a more
numerically stable covariance update.

The rosbags are several GB, so they are not included. Reproducing the results table needs those
recordings.

## License

[MIT](LICENSE)
