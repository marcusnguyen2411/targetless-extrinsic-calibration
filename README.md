<h1 align="center">Targetless Extrinsic Calibration</h1>

<p align="center">
  <strong>Align one or more depth cameras with a LiDAR using a shared 3D scene.</strong><br>
  Estimate the rotation and translation that map each camera's points into LiDAR coordinates.
</p>

<p align="center">
  <a href="#quick-demo">Quick demo</a> ·
  <a href="#run-with-ros-2">ROS 2 quickstart</a> ·
  <a href="docs/ros2-submodule.md">Submodule guide</a> ·
  <a href="#documentation">Documentation</a> ·
  <a href="LICENSE">MIT License</a>
</p>

<p align="center">
  <a href="docs/calibration-preview.jpg">
    <img src="docs/calibration-preview.jpg" width="780" alt="Color-coded LiDAR and depth-camera point clouds overlaid around an indoor scene">
  </a>
  <br>
  <sub>Point-cloud overlay from a preliminary calibration.</sub>
</p>

## Quick demo

The demo runs the calibration solver on generated point clouds using Python and Open3D. It compares the estimated camera-to-LiDAR transform with the known one and prints the translation and rotation errors.

```bash
git clone https://github.com/marcusnguyen2411/targetless-extrinsic-calibration.git
cd targetless-extrinsic-calibration
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
OMP_NUM_THREADS=1 python -m examples.synthetic_registration
```

[Demo source](examples/synthetic_registration.py) · [Open3D wheels for Python 3.10–3.14](https://github.com/isl-org/Open3D/releases/tag/v0.20.0)

## Run with ROS 2

1. [Build the ROS 2 package](docs/ros2-calibration.md#install-and-build).
2. Copy the [single-camera profile](config/vehicle.yaml) to `my_rig.yaml` in the repository root. Set `lidar_topic`, `camera_names`, each camera's `cloud_topic`, and `extrinsics_file`. The [multi-camera profile](config/multi_camera_urdf.yaml) shows how to configure multiple cameras and optionally update an existing robot model.
3. Start your sensors or replay a ROS bag with overlapping, timestamped `PointCloud2` scans. Launch from the repository root.

```bash
ros2 launch lidar_camera_calibration calibrate.launch.py \
  config_file:="$(realpath my_rig.yaml)"
```

Calibration starts automatically when usable scans arrive. The node writes a 4 × 4 camera-to-LiDAR matrix with its source and target frame IDs for each accepted camera. [Read results and inspect the overlay in RViz](docs/ros2-calibration.md#read-a-result).

## Use in an existing workspace

Place the Git submodule under your ROS 2 workspace's `src/` directory. Your bringup package supplies the rig's YAML and includes the calibration launch file. [Add and build the submodule](docs/ros2-submodule.md).

## Documentation

- [ROS 2 calibration guide](docs/ros2-calibration.md) covers sensor requirements, filtering, RViz, URDF mount updates, and tests.
- [Foundations of Autonomous Sensing (PDF)](docs/FOUNDATIONS_OF_AUTONOMOUS_SENSING.pdf) explains timestamp pairing, coordinate frames, and point-cloud registration.
