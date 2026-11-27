# Shared test fixtures for loading YAML profiles and mocking ROS nodes.
#
# Keeping these helpers in one module lets both unit tests (`test_calibration.py`)
# and portable integration tests (`test_portable_profile.py`) reuse the same
# four-camera configuration and parameter-loading shim without duplicating setup.

from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import yaml

from lidar_camera_calibration.config import CameraConfig, DEFAULT_CONFIG, load_registration_config
from lidar_camera_calibration.node import LidarCameraRegistration

REPO = Path(__file__).resolve().parents[1]


def load_profile(filename, overrides=None):
    # Load a YAML file from `config/` through `load_registration_config()` without ROS.
    #
    # Mimics ROS 2's parameter flattening (converting nested `cameras.<name>.<key>`
    # blocks into dotted keys) and applies optional `overrides` so tests can verify
    # validation rules against real profile files.
    parameters = next(iter(yaml.safe_load((REPO / "config" / filename).read_text()).values()))["ros__parameters"]
    flat = dict(parameters)
    for name, camera in flat.pop("cameras").items():
        flat.update({f"cameras.{name}.{key}": value for key, value in camera.items()})
    flat.update(overrides or {})
    node = Mock()
    node.declare_parameter.side_effect = lambda name, default, descriptor: SimpleNamespace(
        value=flat.get(name, default))
    return load_registration_config(node)


URDF_PROFILE = "multi_camera_urdf.yaml"
CAMERAS = ("front", "left", "rear", "right")

# Four-camera test profile enabling crops, ground filters, wall filter, and URDF
# mode so unit tests can exercise independent fits, per-camera failures, and
# saved mounts. Keep these crop bounds aligned with the synthetic test scenes.
TEST_CONFIG = DEFAULT_CONFIG._replace(
    lidar_topic="sensors/lidar/points",
    lidar_imu_topic="sensors/lidar/imu",
    lidar_crop_enabled=True,
    lidar_box_min_m=(-5.0, -5.0, -0.5),
    lidar_box_max_m=(5.0, 5.0, 3.5),
    reference_frame="base_link",
    ground_filter_enabled=True,
    lidar_ground_filter_enabled=True,
    wall_filter_enabled=True,
    apply_urdf=True,
    robot_name="example_rig",
    cameras={name: CameraConfig(
        cloud_topic=f"sensors/{name}/depth/points",
        body_frame=f"camera_{name}_link",
        parent_frame="base_link",
        mount_joint=f"camera_{name}_mount",
        floor_plane_topic=f"sensors/{name}/floor_plane",
        crop_enabled=True,
        box_min_m=(0.5, -2.0, -1.5),
        box_max_m=(3.5, 2.0, 1.5),
        rgb=color,
    ) for name, color in zip(CAMERAS, ((40, 160, 255), (50, 220, 80), (255, 160, 40), (240, 70, 210)))},
)


def bind_node_methods(node, *names):
    # Attach selected `LidarCameraRegistration` methods onto a lightweight mock node.
    #
    # Lets unit tests invoke real node helper methods (like `accept_camera_poses`
    # or `persist_live_calibration`) on a `SimpleNamespace` stub without needing
    # `rclpy.init()`.
    for name in names:
        setattr(node, name, MethodType(getattr(LidarCameraRegistration, name), node))
