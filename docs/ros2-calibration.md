# Calibrate a rig in ROS 2

Use this guide to install the package, prepare sensor inputs, and read a saved transform. [Workspace integration guide](ros2-submodule.md)

## Install and build

Source your ROS 2 installation in a fresh terminal. Use a virtual environment created with the same Python interpreter as ROS. Open3D 0.20 provides Python 3.10–3.14 wheels, including Linux x86-64 and ARM64 builds. [Open3D 0.20 release](https://github.com/isl-org/Open3D/releases/tag/v0.20.0)

Run from the repository root with `rosdep` initialized.

```bash
rosdep install --from-paths . --ignore-src -y
python3 -m venv --system-site-packages .venv-ros
source .venv-ros/bin/activate
python -m pip install -r requirements.txt
colcon build --packages-select lidar_camera_calibration \
  --cmake-args -DPython3_EXECUTABLE="$(command -v python3)"
source install/setup.bash
```

Copy the single-camera profile to `my_rig.yaml` at the repository root and set `lidar_topic`, the names in `camera_names`, each `cameras.<name>.cloud_topic`, and `extrinsics_file`. Add one entry under `cameras` for every camera in `camera_names`. For an existing robot model, the two-camera profile shows how to define each camera's crop and URDF joint. [Single-camera profile](../config/vehicle.yaml) · [Multi-camera URDF profile](../config/multi_camera_urdf.yaml)

Start the sensor drivers or replay a bag, then run the node with your profile.

```bash
ros2 launch lidar_camera_calibration calibrate.launch.py \
  config_file:="$(realpath my_rig.yaml)"
```

Calibration starts automatically when usable sensor data arrives. The optional `namespace` launch argument scopes relative topic and service names. Absolute names are global. Assign a distinct `extrinsics_file` per rig or run.

Calibration and RViz use `/tf` and `/tf_static` by default. If your rig publishes TF inside its namespace, pass `tf_topic:=tf tf_static_topic:=tf_static` alongside `namespace:=robot1`. These arguments set the TF topics for both processes.

### Sensor and scene requirements

- Publish camera depth clouds in a frame rigidly attached to each camera. The camera and LiDAR must see overlapping geometry at the same time. Depth images can be converted to `PointCloud2` by the camera driver or a ROS depth pipeline.
- Park the vehicle and capture structures with distinct 3D geometry at several depths. A single wall or a symmetric scene can produce several plausible alignments.
- Use a shared time base. `max_camera_time_difference_s` compares sensor header timestamps, while `max_cloud_age_s` checks how long the node has held a message. Each automatic confirmation requires a new scan from both sensors.
- For larger rigs, set `max_camera_lidar_distance_m` to a plausible upper bound on the physical sensor separation. Tune voxel sizes, overlap, and RMSE thresholds for the sensors and scene. Measure accuracy against a reference when evaluating the calibration.

### Crops and filters

The generic profile starts with full clouds and no auxiliary sensor requirements. Enabling a crop selects XYZ bounds in `reference_frame` for the LiDAR or `cameras.<name>.body_frame` for a camera. An empty frame setting uses the associated cloud's `header.frame_id`. Set `lidar_crop_enabled` and `lidar_box_min_m`/`lidar_box_max_m` for the LiDAR. Use `crop_enabled` and `box_min_m`/`box_max_m` under each camera. Bounds are in meters and follow the actual frame axes. An optical camera frame usually uses +Z for depth. Cropping preserves each cloud's original coordinates for registration.

- The optional wall filter uses +Z in an upright `reference_frame` and in each camera's upright `body_frame`. It can remove scene geometry that is useful for matching.
- The LiDAR ground filter uses `lidar_imu_topic` and TF into `reference_frame`. Place the reference origin near nominal ground height or set `lidar_ground_search_height_m` to cover the ground beneath it. Collect stationary IMU samples during calibration.
- The camera ground filter uses each configured `floor_plane_topic`. It expects a `PoseStamped` with the plane center as position, local +Z as the plane normal, and the same stamp and frame as the camera cloud. Cameras without a floor-plane topic skip this filter.

## How the solver works

1. Decode each sensor's XYZ points, drop invalid values, and apply the configured crops or filters. Compare the camera and LiDAR header timestamps before matching them.
2. Use **Fast Point Feature Histograms (FPFH)** to describe the shape around each point in a coarser cloud. Similar local shapes can suggest correspondences even when the sensors' mounting relationship is unknown.
3. Use **Random Sample Consensus (RANSAC)** to propose rigid transforms from a few correspondences and score each transform against the aligned geometry.
4. Refine the best estimate with **Iterative Closest Point (ICP)**. It alternates between pairing nearby points and updating the transform. For example, 40 matches out of 200 camera points give a fitness of 0.20. The inlier root mean square error (RMSE) measures the distances of those matches in meters.
5. Check overlap, error, and pose limits. The node can require agreement across multiple fresh cloud pairs before saving a pose. After acceptance, that pose can seed a later ICP pass, with the initial accepted pose limiting drift.

### Read a result

The node saves the session's accepted poses to `extrinsics_file`. Each entry has a camera `source_frame`, a LiDAR `target_frame`, and a `camera_to_lidar` matrix. The upper-left 3 × 3 rotates camera coordinates into LiDAR axes. The first three entries of the last column give the camera origin in LiDAR coordinates, in meters.

Multiply the matrix by the column `[x, y, z, 1]`, where the trailing `1` includes the translation. For example, with identity rotation and a translation of `[0.5, 0, 0]` m, the camera point `[2, 1, 0, 1]` becomes `[2.5, 1, 0, 1]` in the LiDAR frame.

### Optional RViz

With `rviz2` installed and a graphical session available, launch it alongside calibration.

```bash
ros2 launch lidar_camera_calibration calibrate.launch.py rviz:=true rviz_fixed_frame:=lidar_link
```

Set `rviz_fixed_frame` to your LiDAR cloud's `header.frame_id` or a TF frame connected to it. If your profile changes `output_topic_prefix`, pass the same value as `rviz_topic_prefix`. Both processes use the same launch namespace. [RViz preset](../rviz/calibration.rviz)

The preset shows the prepared LiDAR input and a colored overlay of accepted camera poses. The overlay uses `<output_topic_prefix>/registered_points` and is populated when the node has an accepted pose and a usable cloud pair. The separate `<output_topic_prefix>/calibration_input/<sensor>` topics carry the prepared clouds in their original sensor frames.

### Optional URDF and TF integration

Set `apply_urdf: true` to update a running `robot_state_publisher`. Configure `robot_name`, `robot_description_topic`, `robot_state_publisher_service`, and `output_urdf`. The supplied name must match the expanded URDF's `<robot name="...">`.

For each camera, set its `mount_joint` and `body_frame`. Set `parent_frame` if the joint parent differs from `reference_frame`. The joint must already exist and be `fixed` or `floating`. TF must supply the LiDAR-to-parent transform and the camera-body-to-camera-cloud transform independently of the mount being estimated. Apply the factors from right to left in this composition.

```text
parent_from_camera_body = parent_from_lidar @ lidar_from_camera_cloud @ camera_cloud_from_body
```

The resulting joint origin is applied through the parameter service, then an expanded URDF and the available cloud-to-cloud matrices are saved. With `restore_calibration_on_startup: true`, the node merges the saved accepted mounts into the current model. Run one calibration process per robot model so the parameter has a single writer.

## Read the code

- Start with the pair of NumPy arrays and the known transform. [Synthetic example](../examples/synthetic_registration.py)
- Follow shape matching, the initial pose, and ICP refinement. [algorithms.py](../lidar_camera_calibration/algorithms.py)
- See how ROS messages become XYZ points and how crops use frame transforms. [timing.py](../lidar_camera_calibration/timing.py) · [clouds.py](../lidar_camera_calibration/clouds.py)
- Trace a calibration pass from subscriptions to acceptance, then follow the YAML or URDF write. [node.py](../lidar_camera_calibration/node.py) · [mounts.py](../lidar_camera_calibration/mounts.py)

## Tests

```bash
colcon test --packages-select lidar_camera_calibration
colcon test-result --verbose
```

The ROS integration tests recover known transforms from two synthetic camera streams and verify that a saved mount can be restored through `robot_state_publisher`. For research on a real rig, use an independent reference transform and report translation error, rotation error, and repeatability across captures. [ROS integration tests](../test/test_portable_profile.py)

## Technical reference

*Foundations of Autonomous Sensing* follows sensor data from Ethernet transport and timestamp pairing through coordinate frames and registration. [Read the PDF](FOUNDATIONS_OF_AUTONOMOUS_SENSING.pdf)

<a href="FOUNDATIONS_OF_AUTONOMOUS_SENSING.pdf"><img src="foundations-of-autonomous-sensing-cover.png" width="148" alt="Cover of Foundations of Autonomous Sensing"></a>

## Key Takeaway

Each sensor measures the same geometry in its own coordinate frame. Registration estimates the transform that makes those measurements agree. Keep the frame IDs with each saved result so another application can apply it in the intended direction.
