# Use calibration as a Git submodule

The repository contains one ROS 2 package, `lidar_camera_calibration`. Put the submodule under the workspace's `src/` directory so `colcon` can discover it beside your other packages.

## Add and build

Run from the parent repository. If it contains a separate `ros2_ws/` directory, add the submodule at `ros2_ws/src/targetless-extrinsic-calibration` and run the build commands from `ros2_ws/`.

```bash
git submodule add https://github.com/marcusnguyen2411/targetless-extrinsic-calibration.git \
  src/targetless-extrinsic-calibration
```

Commit `.gitmodules` and the submodule path in the parent repository. Git records the calibration commit there, so everyone can build the same revision. After cloning a parent repository that already includes the submodule, initialize it with the following command. [Git submodule documentation](https://git-scm.com/docs/git-submodule)

```bash
git submodule update --init --recursive
```

Source your ROS 2 installation and use a Python environment based on the same interpreter as ROS. The requirements file supplies Open3D, and `rosdep` installs the ROS dependencies.

```bash
rosdep install --from-paths src --ignore-src -y
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r src/targetless-extrinsic-calibration/requirements.txt
colcon build --packages-up-to lidar_camera_calibration \
  --cmake-args -DPython3_EXECUTABLE="$(command -v python3)"
source install/setup.bash
```

## Configure your rig

Copy the [single-camera profile](../config/vehicle.yaml) into your parent project, for example `src/my_robot_bringup/config/calibration.yaml`. Set `lidar_topic`, `camera_names`, each camera's `cloud_topic`, and `extrinsics_file`. Relative sensor topics resolve under the node's ROS namespace. The sample's `/**/lidar_camera_registration` parameter key matches the node inside any namespace. The [multi-camera profile](../config/multi_camera_urdf.yaml) also shows optional URDF joint settings.

Start your sensor drivers and run the installed calibration launch file with that profile. Use a namespace that matches the drivers for relative topic names.

```bash
ros2 launch lidar_camera_calibration calibrate.launch.py \
  config_file:="$(realpath src/my_robot_bringup/config/calibration.yaml)" \
  namespace:=robot1
```

Calibration starts when usable LiDAR and depth-camera point clouds arrive. The default workflow saves camera-to-LiDAR matrices to YAML. RViz is available with `rviz:=true` and the appropriate `rviz_fixed_frame` when it is installed. [Output and RViz details](ros2-calibration.md#read-a-result)

If your drivers and `robot_state_publisher` publish to `/robot1/tf` and `/robot1/tf_static`, pass `tf_topic:=tf tf_static_topic:=tf_static` with `namespace:=robot1`. Use the same argument names in `launch_arguments` when including the launch file.

## Include calibration in your bringup

If your bringup package will launch calibration, add this dependency in its `package.xml`.

```xml
<exec_depend>lidar_camera_calibration</exec_depend>
```

Install your bringup package's profile and launch files under `share/my_robot_bringup`. This `ament_cmake` rule installs both directories.

```cmake
install(DIRECTORY config launch DESTINATION share/${PROJECT_NAME})
```

Put the following in `src/my_robot_bringup/launch/calibration.launch.py` or add the group to your existing launch description. The group scopes the arguments to the included launch file. Both paths resolve from the installed packages, so the launch works from any directory.

```python
from launch import LaunchDescription
from launch.actions import GroupAction, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    calibration_launch = PathJoinSubstitution([
        FindPackageShare("lidar_camera_calibration"), "launch", "calibrate.launch.py",
    ])
    robot_profile = PathJoinSubstitution([
        FindPackageShare("my_robot_bringup"), "config", "calibration.yaml",
    ])
    calibration = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(calibration_launch),
        launch_arguments={
            "config_file": robot_profile,
            "namespace": "robot1",
            "rviz": "false",
        }.items(),
    )
    return LaunchDescription([GroupAction(actions=[calibration])])
```

Build the bringup package and its dependencies from the workspace root, then launch from the overlay.

```bash
colcon build --packages-up-to my_robot_bringup \
  --cmake-args -DPython3_EXECUTABLE="$(command -v python3)"
source install/setup.bash
ros2 launch my_robot_bringup calibration.launch.py
```
