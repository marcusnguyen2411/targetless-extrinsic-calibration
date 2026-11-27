# Test custom sensor layouts, generic cloud decoding, and end-to-end ROS output.
#
# While `test_calibration.py` focuses on mocked unit tests of each pipeline stage,
# this suite verifies portability: custom YAML profiles, arbitrary PointCloud2
# binary layouts, selective URDF mount saving, and a full live ROS 2 calibration
# run with two synthetic depth cameras and no TF tree or URDF.
import math
import os
import struct
import tempfile
import time
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from runpy import run_path
from unittest.mock import patch

import numpy as np
import open3d as o3d
import rclpy
import yaml
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs_py.point_cloud2 import create_cloud_xyz32
from std_msgs.msg import Header

from calibration_fixtures import REPO, load_profile
from lidar_camera_calibration.clouds import point_cloud_from_message
from lidar_camera_calibration.mounts import calibrated_camera_mounts, save_calibrated_urdf, update_camera_joints
from lidar_camera_calibration.node import LidarCameraRegistration


class PortableProfileTest(unittest.TestCase):
    def test_profile_requires_distinct_named_cloud_inputs(self):
        # Startup validation must reject reserved/duplicate camera names,
        # missing cloud topics, topic collisions, and incomplete URDF settings.
        for overrides, expected in (
            ({"camera_names": ["lidar"]}, "camera_names"),
            ({"camera_names": ["stereo", "stereo"]}, "camera_names"),
            ({"camera_names": ["unknown"]}, "cameras.unknown.cloud_topic"),
            ({"cameras.stereo.cloud_topic": "lidar/points"}, "distinct"),
            ({"apply_urdf": True}, "robot_name"),
        ):
            with self.subTest(overrides=overrides), self.assertRaisesRegex(ValueError, expected):
                load_profile("vehicle.yaml", overrides)

    def test_decoder_preserves_xyz_order_and_strides_for_organized_big_endian_input(self):
        # Craft a tricky PointCloud2: big-endian, mixed float64/float32/uint8
        # fields in non-standard order (intensity, z, x, y), row padding, and a
        # NaN point even though is_dense=True. The decoder must still recover
        # clean [x, y, z] rows without mutating the input bytes.
        fields = [PointField(name=name, offset=offset, datatype=datatype, count=1)
                  for name, offset, datatype in (
                      ("intensity", 0, PointField.UINT8), ("z", 3, PointField.FLOAT64),
                      ("x", 11, PointField.FLOAT32), ("y", 15, PointField.FLOAT32),
                  )]
        row_pad = b"padding"
        data = (struct.pack(">B2xdff", 7, 3.0, -1.0, 2.0) + row_pad
                + struct.pack(">B2xdff", 8, 6.0, 4.0, 5.0) + row_pad
                + struct.pack(">B2xdff", 9, 9.0, math.nan, 8.0) + row_pad)
        msg = PointCloud2(height=3, width=1, fields=fields, is_bigendian=True,
                          point_step=19, row_step=19 + len(row_pad), is_dense=True, data=list(data))
        np.testing.assert_array_equal(np.asarray(point_cloud_from_message(msg).points),
                                      [[-1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        self.assertEqual(bytes(msg.data), data)

    def test_saved_mounts_track_only_accepted_joints_on_a_rig_with_fixed_mounts(self):
        # On a rig where *all* camera joints start out as `fixed` (not `floating`),
        # saving after calibrating only `stereo` must leave `side` untouched and
        # mark only `stereo` in the saved URDF so startup restore does not adopt
        # the uncalibrated `side` joint.
        config = load_profile("vehicle.yaml", {
            "apply_urdf": True, "robot_name": "utility_rig", "reference_frame": "chassis",
            "camera_names": ["stereo", "side"],
            "cameras.stereo.body_frame": "stereo_housing", "cameras.stereo.parent_frame": "camera_bar",
            "cameras.stereo.mount_joint": "depth_attachment",
            "cameras.side.cloud_topic": "side/depth",
            "cameras.side.body_frame": "side_housing", "cameras.side.mount_joint": "side_attachment",
        })
        description = """<robot name="utility_rig">
            <link name="chassis"/><link name="camera_bar"/>
            <link name="stereo_housing"/><link name="side_housing"/>
            <joint name="bar_attachment" type="fixed"><parent link="chassis"/><child link="camera_bar"/></joint>
            <joint name="depth_attachment" type="fixed"><parent link="camera_bar"/>
                <child link="stereo_housing"/><origin xyz="0 0 0" rpy="0 0 0"/></joint>
            <joint name="side_attachment" type="fixed"><parent link="chassis"/>
                <child link="side_housing"/><origin xyz="0 1 0" rpy="0 0 0"/></joint>
        </robot>"""
        pose = np.eye(4)
        pose[:3, 3] = [0.42, -0.11, 0.63]
        updated = update_camera_joints(description, {"stereo": pose}, config)
        side = "./joint[@name='side_attachment']"
        self.assertEqual(ET.tostring(ET.fromstring(updated).find(side)),
                         ET.tostring(ET.fromstring(description).find(side)))
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "model.urdf"
            save_calibrated_urdf(updated, output, ("stereo",))
            saved = calibrated_camera_mounts(output.read_text(), config)
        self.assertEqual(set(saved), {"stereo"})
        np.testing.assert_allclose(saved["stereo"], pose)

    def test_two_cameras_calibrate_over_ros_without_a_robot_description_or_tf(self):
        # End-to-end ROS 2 integration test: publish one synthetic LiDAR cloud
        # and two differently posed camera clouds inside namespace `/rig` with
        # `apply_urdf: false`, then verify both poses converge, publish to the
        # RViz overlay, and save accurately to `extrinsics.yaml`.
        # Load the demo by path so a parent project's `examples` package cannot
        # shadow it when this repository is built as a Git submodule.
        example_path = REPO / "examples" / "synthetic_registration.py"
        example = run_path(str(example_path))
        scene = example["synthetic_scene"]()
        cameras = {}
        for name, yaw, translation in (("depth_main", 0.16, [0.19, -0.11, 0.13]),
                                       ("stereo_aux", -0.12, [-0.15, 0.10, 0.25])):
            expected = np.eye(4)
            expected[:3, :3] = [[math.cos(yaw), -math.sin(yaw), 0.0],
                                [math.sin(yaw), math.cos(yaw), 0.0], [0.0, 0.0, 1.0]]
            expected[:3, 3] = translation
            # Transform scene points into each camera's frame (row-vector inverse).
            points = (scene - translation) @ expected[:3, :3]
            cameras[name] = (expected, create_cloud_xyz32(Header(frame_id=name + "_optical"), points.tolist()))
        lidar = create_cloud_xyz32(Header(frame_id="reference_lidar"), scene.tolist())

        # Isolate DDS traffic to localhost on a dedicated domain ID so parallel
        # hosts or live robots on the LAN cannot interfere with the test.
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
            "ROS_DOMAIN_ID": "115", "ROS_LOCALHOST_ONLY": "1",
            "ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST", "ROS_STATIC_PEERS": "", "ROS_LOG_DIR": directory,
        }):
            directory = Path(directory)
            output = directory / "extrinsics.yaml"
            profile = directory / "rig.yaml"
            profile.write_text(yaml.safe_dump({"/**/lidar_camera_registration": {"ros__parameters": {
                "lidar_topic": "reference/cloud", "camera_names": list(cameras),
                "cameras": {name: {"cloud_topic": f"{name}/cloud"} for name in cameras},
                "calibration_interval_s": 0.1, "initial_pose_confirmations": 2,
                "icp_voxel_size_m": 0.04, "fpfh_voxel_size_m": 0.08, "min_points": 50,
                "cloud_diagnostics_enabled": False, "extrinsics_file": str(output),
            }}}))
            source = node = executor = None
            try:
                rclpy.init(args=["--ros-args", "--params-file", str(profile), "-r", "__ns:=/rig"])
                node = LidarCameraRegistration()
                source = Node("synthetic_clouds", namespace="/rig", use_global_arguments=False)
                executor = SingleThreadedExecutor()
                executor.add_node(source)
                executor.add_node(node)
                lidar_pub = source.create_publisher(PointCloud2, "reference/cloud", qos_profile_sensor_data)
                camera_pubs = {name: source.create_publisher(PointCloud2, f"{name}/cloud", qos_profile_sensor_data)
                               for name in cameras}
                overlays = []
                source.create_subscription(PointCloud2, "lidar_camera_calibration/registered_points",
                                           overlays.append, qos_profile_sensor_data)
                o3d.utility.random.seed(11)
                deadline = time.monotonic() + 10.0
                stamp = 100
                # Publish fresh, synchronized scan timestamps until both cameras
                # complete 2/2 confirmations and appear in the registered overlay.
                while time.monotonic() < deadline:
                    lidar.header.stamp.sec = stamp
                    lidar_pub.publish(lidar)
                    for name, (_, camera_message) in cameras.items():
                        camera_message.header.stamp.sec = stamp
                        camera_pubs[name].publish(camera_message)
                    stamp += 1
                    for _ in range(6):
                        executor.spin_once(timeout_sec=0.04)
                    if set(node.camera_poses) == set(cameras) and any(msg.width for msg in overlays):
                        break
                self.assertEqual(set(node.camera_poses), set(cameras))
                self.assertIsNone(node.description_client)
                self.assertTrue(any(msg.width and msg.header.frame_id == "reference_lidar" for msg in overlays))
                result = yaml.safe_load(output.read_text())
                self.assertEqual(result["translation_unit"], "m")
                self.assertEqual(set(result["cameras"]), set(cameras))
                for name, (expected, camera_message) in cameras.items():
                    accepted = result["cameras"][name]
                    self.assertEqual(accepted["source_frame"], camera_message.header.frame_id)
                    self.assertEqual(accepted["target_frame"], lidar.header.frame_id)
                    np.testing.assert_allclose(accepted["camera_to_lidar"], expected, atol=0.03)
            finally:
                if executor is not None:
                    executor.shutdown()
                for ros_node in (source, node):
                    if ros_node is not None:
                        ros_node.destroy_node()
                rclpy.try_shutdown()
