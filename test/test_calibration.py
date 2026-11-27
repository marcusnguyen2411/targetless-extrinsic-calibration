# Regression checks for cropped LiDAR and depth-camera calibration and URDF updates.
#
# Covers the full pipeline with deterministic synthetic clouds and mocked ROS
# interfaces: IMU-assisted LiDAR ground filtering, camera floor-plane removal,
# oriented wall filtering, frame-aware cropping, FPFH/RANSAC/ICP acceptance gates,
# multi-scan pose confirmation, drift anchoring, RViz overlay packing, and
# robot_state_publisher URDF updates and startup restoration.
import math
import os
import signal
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from collections import deque
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock, patch

# Open3D's small synthetic scenes run faster and reproducibly with one worker.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import yaml
from geometry_msgs.msg import PoseStamped, Transform
from sensor_msgs.msg import Imu, PointCloud2, PointField
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header


SOURCE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOURCE))
from lidar_camera_calibration import algorithms as algorithms
from lidar_camera_calibration import node as calibration
from calibration_fixtures import CAMERAS, TEST_CONFIG, URDF_PROFILE, bind_node_methods, load_profile

# Minimal expanded URDF used by URDF-mode unit tests: one fixed LiDAR mount
# plus two uncalibrated (`floating`) camera mount joints attached to base_link.
URDF = """<robot name="example_rig">
  <link name="base_link"/><link name="lidar_link"/>
  <joint name="lidar_mount" type="fixed"><parent link="base_link"/><child link="lidar_link"/>
    <origin xyz="0.015 -0.105 1.26" rpy="0 0.0698 0.215"/></joint>
  <link name="camera_front_link"/>
  <joint name="camera_front_mount" type="floating"><parent link="base_link"/>
    <child link="camera_front_link"/><origin xyz="0 0 0" rpy="0 0 0"/></joint>
  <link name="camera_left_link"/>
  <joint name="camera_left_mount" type="floating"><parent link="base_link"/>
    <child link="camera_left_link"/><origin xyz="0 0 0" rpy="0 0 0"/></joint>
</robot>"""


def rotation_from_rpy(roll, pitch, yaw):
    # Independent URDF Rz(yaw) @ Ry(pitch) @ Rx(roll) reconstruction for test verification.
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def message(frame="lidar_frame", stamp=100):
    # Create a minimal stamped PointCloud2 stub with no payload bytes.
    result = PointCloud2()
    result.header.frame_id = frame
    result.header.stamp.sec = stamp
    return result


def identity_tf_buffer():
    # Return a mock TF2 buffer whose lookups always return the identity transform.
    transform = Transform()
    transform.rotation.w = 1.0
    buffer = Mock()
    buffer.lookup_transform.return_value = SimpleNamespace(transform=transform)
    return buffer


def imu_sample(stamp_ns, acceleration=(0, 0, 9.80665), angular_velocity=(0, 0, 0), frame="imu_link"):
    # Build a synthetic stationary sensor_msgs/Imu reading at `stamp_ns` nanoseconds.
    msg = Imu()
    msg.header.frame_id = frame
    msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(stamp_ns, 1000000000)
    msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z = map(float, acceleration)
    msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z = map(float, angular_velocity)
    return msg


class CalibrationTest(unittest.TestCase):
    def test_lidar_imu_ground_filter_preserves_sensor_frame_and_removes_sloped_ground(self):
        rng = np.random.default_rng(2026)
        x, y = np.meshgrid(np.linspace(-3, 3, 80), np.linspace(-3, 3, 80))
        road_height = lambda x, y: 0.08 * x - 0.035 * y
        ground = np.column_stack((x.ravel(), y.ravel(),
                                  road_height(x.ravel(), y.ravel()) + rng.normal(0, 0.004, x.size)))
        obj_xy = rng.uniform(-2.5, 2.5, (500, 2))
        objects = np.column_stack((obj_xy, road_height(obj_xy[:, 0], obj_xy[:, 1])
                                   + rng.uniform(0.3, 1.5, len(obj_xy))))
        low = np.array([[0.5, 0.2, road_height(0.5, 0.2) + 0.04],
                        [0.5, 0.2, road_height(0.5, 0.2) - 0.20]])
        base_points = np.vstack((ground, objects, low))

        # Give the LiDAR and IMU different rotations, and the LiDAR a real mount height.
        lidar_angle, imu_angle = 0.25, -0.35
        lidar_rotation = rotation_from_rpy(0, lidar_angle, 0)
        imu_rotation = rotation_from_rpy(imu_angle, 0, 0)
        translation = np.array([0.2, -0.1, 1.26])
        lidar_points = (base_points - translation) @ lidar_rotation
        lidar_tf = Transform()
        lidar_tf.translation.x, lidar_tf.translation.y, lidar_tf.translation.z = translation
        lidar_tf.rotation.y = math.sin(lidar_angle / 2)
        lidar_tf.rotation.w = math.cos(lidar_angle / 2)
        imu_tf = Transform()
        imu_tf.rotation.x = math.sin(imu_angle / 2)
        imu_tf.rotation.w = math.cos(imu_angle / 2)
        buffer = Mock()
        buffer.lookup_transform.side_effect = lambda target, source, _: SimpleNamespace(
            transform={"lidar_frame": lidar_tf, "imu_link": imu_tf}[source])

        header = Header(frame_id="lidar_frame")
        header.stamp.sec = 100
        msg = point_cloud2.create_cloud_xyz32(header, lidar_points.tolist())
        original = bytes(msg.data)
        accel = imu_rotation.T @ np.array([0, 0, 9.80665])
        samples = deque((imu_sample(100000000000 + offset, accel), 100.0)
                        for offset in (-60000000, -30000000, 0, 30000000, 60000000))
        node = SimpleNamespace(
            config=TEST_CONFIG._replace(wall_filter_enabled=False, icp_voxel_size_m=0.05),
            tf_buffer=buffer, get_logger=Mock(), data_lock=Lock(), imu_samples=samples,
            input_pubs={"lidar": Mock()},
        )
        with patch.object(calibration.time, "monotonic", return_value=100.0):
            matching, display = calibration.LidarCameraRegistration.prepare_calibration_input(node, "lidar", msg)
        remaining = np.asarray(display.points) @ lidar_rotation.T + translation
        height_above_road = remaining[:, 2] - road_height(remaining[:, 0], remaining[:, 1])
        self.assertLess(np.count_nonzero(height_above_road < 0.1), 10)
        self.assertGreater(np.count_nonzero(height_above_road > 0.2), 490)
        self.assertGreater(len(matching.points), 0)
        self.assertEqual(bytes(msg.data), original)
        self.assertEqual(node.input_pubs["lidar"].publish.call_args.args[0].header, header)
        lines = " ".join(call.args[0] for call in node.get_logger.return_value.info.call_args_list)
        self.assertIn("LiDAR ground:", lines)
        self.assertIn("imu_samples=5", lines)

    def test_lidar_ground_requires_fresh_consistent_stationary_imu_samples(self):
        header = Header(frame_id="lidar_frame")
        header.stamp.sec = 100
        config = TEST_CONFIG
        valid = [(imu_sample(100000000000 + offset), 100.0)
                 for offset in (-10000000, 0, 10000000)]
        up, count = calibration.lidar_up_from_imu(valid, header, identity_tf_buffer(), 100.0, config)
        np.testing.assert_allclose(up, [0, 0, 1])
        self.assertEqual(count, 3)

        moving = [(imu_sample(100000000000 + offset, angular_velocity=(0, 0, 0.5)), 100.0)
                  for offset in (-10000000, 0, 10000000)]
        wrong_time = [(imu_sample(99000000000 + offset), 100.0)
                      for offset in (-10000000, 0, 10000000)]
        stale = [(msg, 90.0) for msg, _ in valid]
        for samples in ([], moving, wrong_time, stale, valid[:2], [valid[0]] * 3):
            with self.subTest(samples=samples), self.assertRaisesRegex(ValueError, "3 fresh, stationary"):
                calibration.lidar_up_from_imu(samples, header, identity_tf_buffer(), 100.0, config)
        different_frames = [valid[0], valid[1], (imu_sample(100010000000, frame="other_imu"), 100.0)]
        with self.assertRaisesRegex(ValueError, "different frames"):
            calibration.lidar_up_from_imu(different_frames, header, identity_tf_buffer(), 100.0, config)

    def test_lidar_ground_prefers_ground_height_over_a_larger_low_platform(self):
        x, y = np.meshgrid(np.linspace(-1, 1, 30), np.linspace(-1, 1, 30))
        ground = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
        x, y = np.meshgrid(np.linspace(-3, 3, 80), np.linspace(-3, 3, 80))
        platform = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, 0.25)))
        cloud = calibration.o3d.geometry.PointCloud()
        cloud.points = calibration.o3d.utility.Vector3dVector(np.vstack((ground, platform)))
        filtered, removed, _, height, _ = calibration.remove_lidar_ground(
            cloud, "base_link", identity_tf_buffer(), np.array([0, 0, 1]),
            TEST_CONFIG._replace(icp_voxel_size_m=0.05))
        self.assertAlmostEqual(height, 0.0, places=2)
        self.assertEqual(removed, len(ground))
        np.testing.assert_allclose(np.asarray(filtered.points), platform)

    def test_lidar_ground_and_wall_filters_both_apply_to_matching_and_display(self):
        rng = np.random.default_rng(12)
        x, y = np.meshgrid(np.linspace(-2, 2, 100), np.linspace(-2, 2, 100))
        ground = np.column_stack((x.ravel(), y.ravel(), rng.normal(0, 0.003, x.size)))
        y, z = np.meshgrid(np.linspace(-2, 2, 100), np.linspace(0, 2.5, 65))
        wall = np.column_stack((3 + rng.normal(0, 0.003, y.size), y.ravel(), z.ravel()))
        objects = rng.uniform([-0.4, -0.4, 0.4], [0.4, 0.4, 1.2], (1000, 3))
        header = Header(frame_id="base_link")
        header.stamp.sec = 100
        msg = point_cloud2.create_cloud_xyz32(header, np.vstack((ground, wall, objects)).tolist())
        samples = deque((imu_sample(100000000000 + offset, frame="base_link"), 100.0)
                        for offset in (-10000000, 0, 10000000))
        node = SimpleNamespace(
            config=TEST_CONFIG._replace(icp_voxel_size_m=0.05, fpfh_voxel_size_m=0.10),
            tf_buffer=identity_tf_buffer(), get_logger=Mock(), data_lock=Lock(), imu_samples=samples,
            input_pubs={"lidar": Mock()},
        )
        with patch.object(calibration.time, "monotonic", return_value=100.0):
            matching, display = calibration.LidarCameraRegistration.prepare_calibration_input(node, "lidar", msg)
        remaining = np.asarray(display.points)
        self.assertIs(display, matching)
        self.assertEqual(np.count_nonzero(np.abs(remaining[:, 2]) < 0.03), 0)
        self.assertLess(np.count_nonzero(np.abs(remaining[:, 0] - 3) < 0.02), 100)
        self.assertGreater(np.count_nonzero((np.abs(remaining[:, 0]) < 0.45) & (remaining[:, 2] > 0.4)), 700)
        self.assertEqual(node.input_pubs["lidar"].publish.call_args.args[0].width, len(matching.points))

    def test_lidar_ground_rejects_a_vertical_plane_and_missing_imu_skips_calibration(self):
        rng = np.random.default_rng(14)
        wall = np.column_stack((np.full(5000, 2.0), rng.uniform(-2, 2, 5000), rng.uniform(-0.3, 0.3, 5000)))
        cloud = calibration.o3d.geometry.PointCloud()
        cloud.points = calibration.o3d.utility.Vector3dVector(wall)
        with self.assertRaisesRegex(ValueError, "no reliable LiDAR ground plane"):
            calibration.remove_lidar_ground(cloud, "base_link", identity_tf_buffer(),
                                            np.array([0, 0, 1]), TEST_CONFIG)

        header = Header(frame_id="base_link")
        header.stamp.sec = 100
        lidar = point_cloud2.create_cloud_xyz32(header, wall.tolist())
        node = SimpleNamespace(
            config=TEST_CONFIG, tf_buffer=identity_tf_buffer(), get_logger=Mock(),
            data_lock=Lock(), state_lock=Lock(), imu_samples=deque(), next_calibration=0.0,
            latest_lidar=(lidar, 100.0), camera_clouds={}, robot_description=URDF,
            camera_poses={}, camera_mounts={}, retry_global=set(), update_in_flight=False,
            pending_update=None, update_started=0.0, calibrate=Mock(),
            input_pubs={name: Mock() for name in ("lidar", *CAMERAS)},
            publish_registered_inputs=Mock(),
        )
        node.prepare_calibration_input = lambda *args: (
            calibration.LidarCameraRegistration.prepare_calibration_input(node, *args))
        with patch.object(calibration.time, "monotonic", return_value=100.0):
            calibration.LidarCameraRegistration.calibration_tick(node)
        node.calibrate.assert_not_called()
        self.assertEqual(node.input_pubs["lidar"].publish.call_args.args[0].width, 0)
        self.assertIn("LiDAR IMU", node.get_logger.return_value.warning.call_args.args[0])

    def test_ground_filter_removes_each_camera_ground_before_downsampling(self):
        points = [[1.0, 0.0, -1.0], [1.2, 0.0, -0.97], [1.4, 0.0, -0.7],
                  [1.6, 0.0, 0.2]]
        for name in CAMERAS:
            with self.subTest(camera=name):
                header = Header(frame_id=f"camera_{name}_link")
                header.stamp.sec, header.stamp.nanosec = 100, 123
                msg = point_cloud2.create_cloud_xyz32(header, points)
                plane = PoseStamped(header=header)
                plane.pose.position.z = -1.0
                plane.pose.orientation.w = 1.0
                node = SimpleNamespace(
                    config=TEST_CONFIG._replace(wall_filter_enabled=False,
                                                               icp_voxel_size_m=0.01),
                    data_lock=Lock(), floor_planes={name: deque([plane], maxlen=64)},
                    tf_buffer=identity_tf_buffer(), get_logger=Mock(), input_pubs={name: Mock()},
                )
                original = bytes(msg.data)
                matching, display = calibration.LidarCameraRegistration.prepare_calibration_input(node, name, msg)
                self.assertEqual(len(matching.points), 2)
                np.testing.assert_allclose(np.asarray(display.points), points[2:], atol=1e-6)
                self.assertEqual(bytes(msg.data), original)
                self.assertIn('removed=2', node.get_logger.return_value.info.call_args_list[0].args[0])

    def test_ground_plane_requires_exact_camera_frame_and_stamp(self):
        cloud = calibration.o3d.geometry.PointCloud()
        cloud.points = calibration.o3d.utility.Vector3dVector(
            np.array([[1.0, 0.0, -1.0], [1.2, 0.0, -0.7]]))
        header = Header(frame_id="camera_front_left_camera_frame")
        header.stamp.sec, header.stamp.nanosec = 100, 123
        plane = PoseStamped()
        plane.header.frame_id = header.frame_id
        plane.header.stamp.sec, plane.header.stamp.nanosec = 100, 123
        plane.pose.position.z = -1.0
        plane.pose.orientation.w = 1.0
        with self.assertRaisesRegex(ValueError, 'no camera floor plane'):
            calibration.remove_camera_ground(cloud, header, None, 0.05)
        plane.header.stamp.nanosec = 124
        with self.assertRaisesRegex(ValueError, 'timestamp'):
            calibration.remove_camera_ground(cloud, header, plane, 0.05)
        plane.header.stamp.nanosec = 123
        plane.header.frame_id = "camera_rear_left_camera_frame"
        with self.assertRaisesRegex(ValueError, 'frame'):
            calibration.remove_camera_ground(cloud, header, plane, 0.05)
        plane.header.frame_id = header.frame_id
        plane.pose.orientation.w = 0.0
        with self.assertRaisesRegex(ValueError, 'invalid'):
            calibration.remove_camera_ground(cloud, header, plane, 0.05)

    def test_ground_distance_uses_the_sdk_plane_orientation_and_center(self):
        cloud = calibration.o3d.geometry.PointCloud()
        cloud.points = calibration.o3d.utility.Vector3dVector(
            np.array([[1.0, 1.0, -1.0], [1.03, 0.0, -1.0], [1.2, 0.0, -1.0]]))
        header = Header(frame_id="camera_front_left_camera_frame")
        header.stamp.sec = 100
        plane = PoseStamped(header=header)
        plane.pose.position.x, plane.pose.position.z = 1.0, -1.0
        plane.pose.orientation.y = math.sin(math.pi / 4)
        plane.pose.orientation.w = math.cos(math.pi / 4)
        filtered, removed = calibration.remove_camera_ground(cloud, header, plane, 0.05)
        self.assertEqual(removed, 2)
        np.testing.assert_allclose(np.asarray(filtered.points), [[1.2, 0.0, -1.0]])

    def test_missing_ground_plane_skips_only_that_camera(self):
        config = TEST_CONFIG._replace(wall_filter_enabled=False, lidar_ground_filter_enabled=False, min_points=3,
                                                       icp_voxel_size_m=0.01)
        points = [[1.0, 0.0, -1.0], [1.2, 0.0, 0.1], [1.4, 0.0, 0.2], [1.6, 0.0, 0.3]]
        lidar_header = Header(frame_id="base_link")
        lidar_header.stamp.sec = 100
        lidar = point_cloud2.create_cloud_xyz32(lidar_header, [[1.0, 0.0, -0.4], *points[1:]])
        cameras, planes = {}, {}
        for name in CAMERAS:
            header = Header(frame_id=f"camera_{name}_link")
            header.stamp.sec = 100
            cameras[name] = (point_cloud2.create_cloud_xyz32(header, points), 100.0)
            plane = PoseStamped(header=header)
            plane.pose.position.z = -1.0
            plane.pose.orientation.w = 1.0
            planes[name] = deque([] if name == 'rear' else [plane], maxlen=64)
        node = SimpleNamespace(
            config=config, tf_buffer=identity_tf_buffer(), get_logger=Mock(), data_lock=Lock(),
            state_lock=Lock(), floor_planes=planes, next_calibration=0.0,
            latest_lidar=(lidar, 100.0), camera_clouds=cameras, robot_description=URDF,
            camera_poses={}, camera_mounts={}, retry_global=set(), update_in_flight=False,
            pending_update=None, update_started=0.0, calibrate=Mock(), description_client=Mock(),
            input_pubs={name: Mock() for name in ("lidar", *CAMERAS)},
            publish_registered_inputs=Mock(),
        )
        node.description_client.service_is_ready.return_value = True
        def prepare_input(*args):
            # Later frames can evict a plane while another camera is processing.
            if args[0] == 'front':
                node.floor_planes['left'].clear()
            return calibration.LidarCameraRegistration.prepare_calibration_input(node, *args)
        node.prepare_calibration_input = prepare_input
        with patch.object(calibration.time, "monotonic", return_value=100.0):
            calibration.LidarCameraRegistration.calibration_tick(node)
        lidar_for_matching, _, camera_inputs = node.calibrate.call_args.args[:3]
        self.assertEqual(len(lidar_for_matching.points), 4)
        self.assertTrue(np.any(np.isclose(np.asarray(lidar_for_matching.points)[:, 2], -0.4)))
        self.assertEqual(set(camera_inputs), {'front', 'left', 'right'})
        for _, camera_cloud in camera_inputs.values():
            self.assertEqual(len(camera_cloud.points), 3)
            self.assertTrue(np.all(np.asarray(camera_cloud.points)[:, 2] > -0.95))
        self.assertEqual(node.input_pubs['rear'].publish.call_args.args[0].width, 0)

    def test_cloud_diagnostics_report_each_sensor_and_respect_the_switch(self):
        points = [[1.0, 0.0, 0.0], [1.01, 0.0, 0.0], [2.0, 1.0, 0.0],
                  [6.0, 0.0, 0.0], [float("nan"), 0.0, 0.0]]
        for name in ("lidar", *CAMERAS):
            with self.subTest(sensor=name):
                frame = "base_link" if name == "lidar" else f"camera_{name}_link"
                header = Header(frame_id=frame)
                header.stamp.sec, header.stamp.nanosec = 123, 456
                msg = point_cloud2.create_cloud_xyz32(header, points)
                original = bytes(msg.data)
                node = SimpleNamespace(
                    config=TEST_CONFIG._replace(wall_filter_enabled=False, ground_filter_enabled=False,
                                                               lidar_ground_filter_enabled=False,
                                                               icp_voxel_size_m=0.1),
                    tf_buffer=identity_tf_buffer(), get_logger=Mock(), input_pubs={name: Mock()},
                )
                matching, _ = calibration.LidarCameraRegistration.prepare_calibration_input(node, name, msg)
                line = node.get_logger.return_value.info.call_args.args[0]
                self.assertIn(f"Point cloud {name}: frame={frame}", line)
                self.assertIn("stamp=123.000000456", line)
                self.assertIn("raw=5, finite_xyz=4, cropped=3, voxel=2", line)
                self.assertIn("wall_filter=disabled, matching=2", line)
                self.assertIn("xyz_max_m=[2.00, 1.00, 0.00]", line)
                self.assertEqual(len(matching.points), 2)
                self.assertEqual(bytes(msg.data), original)

                node.config = node.config._replace(cloud_diagnostics_enabled=False)
                node.get_logger.return_value.info.reset_mock()
                calibration.LidarCameraRegistration.prepare_calibration_input(node, name, msg)
                node.get_logger.return_value.info.assert_not_called()

    def test_cloud_diagnostics_cover_empty_and_filtered_clouds(self):
        header = Header(frame_id="base_link")
        msg = point_cloud2.create_cloud_xyz32(header, [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
        empty = calibration.o3d.geometry.PointCloud()
        node = SimpleNamespace(config=TEST_CONFIG._replace(lidar_ground_filter_enabled=False),
                               tf_buffer=identity_tf_buffer(),
                               get_logger=Mock(), input_pubs={"lidar": Mock()})
        with patch.object(calibration, "remove_wall_patches", return_value=(empty, 1, 2)):
            calibration.LidarCameraRegistration.prepare_calibration_input(node, "lidar", msg)
        line = node.get_logger.return_value.info.call_args.args[0]
        self.assertIn("wall_filter=1 patches, 2 points removed, matching=0", line)
        self.assertIn("xyz_bounds=empty", line)

        node.tf_buffer.lookup_transform.side_effect = calibration.TransformException("missing TF")
        msg.header.frame_id = "lidar_frame"
        with self.assertRaises(calibration.TransformException):
            calibration.LidarCameraRegistration.prepare_calibration_input(node, "lidar", msg)
        line = node.get_logger.return_value.info.call_args.args[0]
        self.assertIn("raw=2, finite_xyz=2, processing failed: missing TF", line)

    def test_fpfh_diagnostics_report_real_descriptor_statistics(self):
        descriptors = np.tile([0.0, 2.0, 4.0, 6.0], (33, 1))
        descriptors[0, 3] = np.nan
        logger = Mock()
        calibration.log_fpfh_diagnostics(logger, "front", SimpleNamespace(data=descriptors))
        line = logger.info.call_args.args[0]
        self.assertIn("FPFH front: descriptors=4, finite=3, all_zero=1", line)
        self.assertIn("mean_bin_std=1.63", line)
        self.assertEqual(line.count("2.0"), 33)

        calibration.log_fpfh_diagnostics(logger, "front", None, "not computed: too few points")
        self.assertIn("not computed: too few points", logger.info.call_args.args[0])
        calibration.log_fpfh_diagnostics(logger, "front", SimpleNamespace(data=np.empty((0, 0))))
        self.assertIn("descriptor summary unavailable", logger.info.call_args.args[0])

    def test_camera_fpfh_is_reported_before_ransac_without_recomputation(self):
        cloud = Mock()
        features = SimpleNamespace(data=np.ones((33, 40)))
        result = SimpleNamespace(transformation=np.eye(4), fitness=0.8, correspondence_set=[0] * 40)
        report = Mock()

        def ransac(*args):
            report.assert_called_once_with(features, None)
            return result

        with patch.object(algorithms, "prepare_fpfh", return_value=(cloud, features)) as prepare, \
                patch.object(calibration.o3d.pipelines.registration,
                             "registration_ransac_based_on_feature_matching", side_effect=ransac):
            pose, reason = algorithms.estimate_initial_pose(
                cloud, (cloud, features), TEST_CONFIG, {}, report)
        self.assertIsNone(reason)
        np.testing.assert_array_equal(pose, np.eye(4))
        prepare.assert_called_once_with(cloud, TEST_CONFIG)

        report.reset_mock()
        with patch.object(algorithms, "prepare_fpfh") as prepare:
            algorithms.estimate_initial_pose(cloud, (None, None), TEST_CONFIG, {}, report)
        prepare.assert_not_called()
        self.assertIn("too few LiDAR points", report.call_args.args[1])

    def test_real_fpfh_and_registration_scores_are_logged_at_the_requested_level(self):
        rng = np.random.default_rng(7)
        lidar = calibration.o3d.geometry.PointCloud()
        lidar.points = calibration.o3d.utility.Vector3dVector(rng.uniform(-1, 1, (250, 3)))
        header = Header(frame_id="lidar_frame")
        camera_msg = message("camera_front_link")
        result = SimpleNamespace(transformation=np.eye(4), fitness=0.8,
                                 correspondence_set=[0] * 40, inlier_rmse=0.02)
        for enabled in (True, False):
            with self.subTest(diagnostics=enabled):
                camera = calibration.o3d.geometry.PointCloud(lidar)
                config = TEST_CONFIG._replace(
                    cloud_diagnostics_enabled=enabled, initial_pose_confirmation_enabled=False)
                node = SimpleNamespace(
                    config=config, state_lock=Lock(), pending_candidates={}, camera_anchors={},
                    camera_failures={}, retry_global=set(), camera_poses={}, camera_mounts={},
                    tf_buffer=Mock(), description_client=Mock(), get_logger=Mock(),
                    update_in_flight=False, pending_update=None, update_started=0.0,
                    description_update_done=Mock(),
                )
                reasons = {name: "no cloud" for name in CAMERAS}
                reasons["front"] = None
                with patch.object(calibration.o3d.pipelines.registration,
                                  "registration_ransac_based_on_feature_matching", return_value=result), \
                        patch.object(calibration.o3d.pipelines.registration,
                                     "registration_icp", return_value=result), \
                        patch.object(calibration, "camera_mount_matrix", return_value=np.eye(4)):
                    calibration.LidarCameraRegistration.calibrate(
                        node, lidar, header, {"front": (camera_msg, camera)}, reasons,
                        {}, {}, set(), URDF)
                logger = node.get_logger.return_value
                lines = "\n".join(call.args[0] for call in logger.info.call_args_list)
                if enabled:
                    self.assertIn("FPFH lidar: descriptors=", lines)
                    self.assertIn("FPFH front: descriptors=", lines)
                    self.assertIn("mean_histograms=", lines)
                    self.assertIn("RANSAC fitness 0.800", lines)
                    self.assertIn("ICP fitness 0.800", lines)
                    self.assertIn("RMSE 0.020 m", lines)
                else:
                    self.assertEqual(lines, "")
                    debug_lines = "\n".join(call.args[0] for call in logger.debug.call_args_list)
                    self.assertIn("RANSAC fitness 0.800", debug_lines)
                    self.assertIn("ICP fitness 0.800", debug_lines)
                node.description_client.call_async.assert_called_once()

    def test_cloud_summary_error_does_not_prevent_processing(self):
        header = Header(frame_id="base_link")
        msg = point_cloud2.create_cloud_xyz32(header, [[1.0, 0.0, 0.0]])
        node = SimpleNamespace(config=TEST_CONFIG._replace(wall_filter_enabled=False,
                                                                          lidar_ground_filter_enabled=False),
                               tf_buffer=identity_tf_buffer(), get_logger=Mock(), input_pubs={"lidar": Mock()})
        with patch.object(calibration, "cloud_diagnostics", side_effect=ValueError("statistics error")):
            matching, _ = calibration.LidarCameraRegistration.prepare_calibration_input(node, "lidar", msg)
        self.assertEqual(len(matching.points), 1)
        self.assertIn("diagnostic summary unavailable", node.get_logger.return_value.info.call_args.args[0])
        node.input_pubs["lidar"].publish.assert_called_once()

    def test_boxes_crop_in_reference_frames_and_keep_sensor_coordinates(self):
        config = TEST_CONFIG._replace(wall_filter_enabled=False, ground_filter_enabled=False,
                                                     lidar_ground_filter_enabled=False)
        lidar_transform = Transform()
        lidar_transform.translation.x, lidar_transform.translation.z = 0.2, 1.2
        lidar_transform.rotation.z = math.sin(math.pi / 4)
        lidar_transform.rotation.w = math.cos(math.pi / 4)
        camera_transform = Transform()  # Optical +Z forward, +X right, +Y down.
        camera_transform.translation.x, camera_transform.translation.y = 0.02, 0.06
        camera_transform.rotation.x, camera_transform.rotation.y = -0.5, 0.5
        camera_transform.rotation.z, camera_transform.rotation.w = -0.5, 0.5
        for name in ("lidar", *CAMERAS):
            with self.subTest(sensor=name):
                is_lidar = name == "lidar"
                transform = lidar_transform if is_lidar else camera_transform
                reference = "base_link" if is_lidar else f"camera_{name}_link"
                frame = "lidar_frame" if is_lidar else f"camera_{name}_left_camera_frame_optical"
                ref_points = (np.array([[0, 0, 1], [4.9, 4.9, 3.4], [5.1, 0, 1],
                                        [0, -5.1, 1], [0, 0, 3.6], [0, 0, -0.6]])
                              if is_lidar else
                              np.array([[0.6, 0, 0], [3.4, 1.9, 1.4], [0.4, 0, 0],
                                        [3.6, 0, 0], [1, 2.1, 0], [1, 0, -1.6], [-1, 0, 0]]))
                # Independent inverse of the known 90-degree LiDAR rotation or
                # the optical axes: camera body XYZ = [optical Z, -X, -Y].
                if is_lidar:
                    points = np.column_stack((ref_points[:, 1], 0.2 - ref_points[:, 0],
                                              ref_points[:, 2] - 1.2))
                else:
                    points = np.column_stack((0.06 - ref_points[:, 1], -ref_points[:, 2],
                                              ref_points[:, 0] - 0.02))
                header = Header(frame_id=frame)
                header.stamp.sec = 123
                msg = point_cloud2.create_cloud_xyz32(header, points.tolist())
                original = bytes(msg.data)
                buffer = Mock()
                buffer.lookup_transform.return_value = SimpleNamespace(transform=transform)
                node = SimpleNamespace(config=config, tf_buffer=buffer, get_logger=Mock(),
                                       input_pubs={name: Mock()})
                matching, display = calibration.LidarCameraRegistration.prepare_calibration_input(node, name, msg)
                output = node.input_pubs[name].publish.call_args.args[0]
                self.assertEqual(output.header, header)
                self.assertEqual(bytes(msg.data), original)
                self.assertEqual(len(matching.points), 2)
                np.testing.assert_allclose(np.asarray(display.points), points[:2], atol=1e-6)
                buffer.lookup_transform.assert_called_once()
                self.assertEqual(buffer.lookup_transform.call_args.args[:2], (reference, frame))

    def test_box_boundaries_empty_cloud_and_missing_tf(self):
        config = TEST_CONFIG
        cloud = calibration.o3d.geometry.PointCloud()
        cloud.points = calibration.o3d.utility.Vector3dVector(
            np.array([[0.5, -2, -1.5], [3.5, 2, 1.5], [0.49, 0, 0], [3.51, 0, 0]]))
        cropped = calibration.crop_calibration_cloud(cloud, Mock(), "camera", "camera",
                                                      config.cameras["front"].box_min_m, config.cameras["front"].box_max_m)
        np.testing.assert_array_equal(np.asarray(cropped.points), np.asarray(cloud.points)[:2])
        empty = calibration.crop_calibration_cloud(calibration.o3d.geometry.PointCloud(), Mock(),
                                                    "camera", "camera", config.cameras["front"].box_min_m,
                                                    config.cameras["front"].box_max_m)
        self.assertEqual(len(empty.points), 0)
        buffer = Mock()
        buffer.lookup_transform.side_effect = calibration.TransformException("missing TF")
        with self.assertRaises(calibration.TransformException):
            calibration.crop_calibration_cloud(cloud, buffer, "cloud", "camera",
                                               config.cameras["front"].box_min_m, config.cameras["front"].box_max_m)

    def test_box_settings_are_loaded_and_invalid_boxes_are_rejected(self):
        profile = load_profile(URDF_PROFILE)
        self.assertEqual(profile.lidar_box_min_m, (-8.0, -5.0, -0.5))
        self.assertEqual(profile.lidar_box_max_m, (8.0, 5.0, 4.0))
        self.assertEqual(profile.cameras["front"].box_min_m, (0.3, -2.0, -1.5))
        self.assertEqual(profile.cameras["front"].box_max_m, (5.0, 2.0, 1.5))
        for name, value in (("lidar_box_min_m", [0.0, 1.0]),
                            ("lidar_box_max_m", [float("nan"), 5.0, 3.0]),
                            ("cameras.front.box_max_m", [0.3, 2.0, 1.5])):
            with self.subTest(parameter=name), self.assertRaisesRegex(ValueError, name):
                load_profile(URDF_PROFILE, {name: value})

    def test_missing_camera_tf_skips_only_that_camera(self):
        points = np.column_stack((np.linspace(0.6, 3.4, 40), np.zeros(40), np.zeros(40))).tolist()

        def sample(frame):
            header = Header(frame_id=frame)
            header.stamp.sec = 100
            return point_cloud2.create_cloud_xyz32(header, points), 100.0

        transform = Transform()
        transform.rotation.w = 1.0
        buffer = Mock()

        def lookup(target, source, time):
            if target == "camera_front_link":
                raise calibration.TransformException("missing front TF")
            return SimpleNamespace(transform=transform)

        buffer.lookup_transform.side_effect = lookup
        node = SimpleNamespace(
            config=TEST_CONFIG._replace(wall_filter_enabled=False, ground_filter_enabled=False,
                                                       lidar_ground_filter_enabled=False,
                                                       min_points=3),
            tf_buffer=buffer, get_logger=Mock(), data_lock=Lock(), state_lock=Lock(),
            next_calibration=0.0, latest_lidar=sample("lidar_frame"),
            camera_clouds={name: sample(f"camera_{name}_left_camera_frame") for name in ("front", "left")},
            robot_description=URDF, camera_poses={}, camera_mounts={}, retry_global=set(),
            update_in_flight=False, pending_update=None, update_started=0.0,
            input_pubs={name: Mock() for name in ("lidar", *CAMERAS)},
            publish_registered_inputs=Mock(), calibrate=Mock(), description_client=Mock(),
        )
        node.description_client.service_is_ready.return_value = True
        node.prepare_calibration_input = lambda *args: (
            calibration.LidarCameraRegistration.prepare_calibration_input(node, *args))
        with patch.object(calibration.time, "monotonic", return_value=100.0):
            calibration.LidarCameraRegistration.calibration_tick(node)
        self.assertEqual(node.input_pubs["front"].publish.call_args.args[0].width, 0)
        self.assertGreater(node.input_pubs["left"].publish.call_args.args[0].width, 0)
        self.assertEqual(set(node.calibrate.call_args.args[2]), {"left"})

    def test_cropped_clouds_recover_a_pose_with_fpfh_ransac_and_icp(self):
        rng = np.random.default_rng(81)

        def ellipsoid(center, radius, count):
            points = rng.normal(size=(count, 3))
            points /= np.linalg.norm(points, axis=1)[:, None]
            return points * radius + center

        floor = np.column_stack((rng.uniform(0.6, 3.4, 1800), rng.uniform(-1.8, 1.8, 1800),
                                 np.full(1800, -1.0)))
        wall = np.column_stack((np.full(1200, 3.3), rng.uniform(-1.8, 1.8, 1200),
                                rng.uniform(-1.0, 1.2, 1200)))
        scene = np.vstack((floor, wall, ellipsoid([1.5, -0.7, -0.1], [0.35, 0.4, 0.75], 1500),
                           ellipsoid([2.6, 0.7, 0.2], [0.5, 0.35, 0.5], 1300)))
        expected = np.eye(4)
        expected[:3, :3] = rotation_from_rpy(0.02, -0.12, 0.4)
        expected[:3, 3] = [0.2, -0.1, 1.1]
        camera = scene[rng.choice(len(scene), int(0.7 * len(scene)), replace=False)]
        lidar = scene[rng.choice(len(scene), int(0.8 * len(scene)), replace=False)] @ expected[:3, :3].T + expected[:3, 3]
        camera += rng.normal(0, 0.002, camera.shape)
        lidar += rng.normal(0, 0.002, lidar.shape)
        camera = np.vstack((camera, [[-2, 0, 0], [5, 0, 0]]))
        lidar = np.vstack((lidar, [[15, 0, 0], [0, 15, 0]]))
        # This scene has dense overlap. Require a strong match at both resolutions.
        config = TEST_CONFIG._replace(
            ground_filter_enabled=False, lidar_ground_filter_enabled=False, wall_min_height_m=2.5,
            icp_voxel_size_m=0.05, fpfh_voxel_size_m=0.10, icp_max_distance_m=0.12,
            min_points=400, ransac_min_fitness=0.42, icp_min_fitness=0.42, icp_max_iterations=70,
        )
        node = SimpleNamespace(config=config, tf_buffer=Mock(), get_logger=Mock(),
                               input_pubs={"lidar": Mock(), "front": Mock()})

        def prepare(name, frame, points):
            msg = point_cloud2.create_cloud_xyz32(Header(frame_id=frame), points.tolist())
            return calibration.LidarCameraRegistration.prepare_calibration_input(node, name, msg)[0]

        lidar_cloud = prepare("lidar", "base_link", lidar)
        camera_cloud = prepare("front", "camera_front_link", camera)
        calibration.o3d.utility.random.seed(1)
        guess, reason = algorithms.estimate_initial_pose(
            camera_cloud, algorithms.prepare_fpfh(lidar_cloud, config), config)
        self.assertIsNone(reason)
        camera_points = np.asarray(camera_cloud.points).copy()
        pose, reason = algorithms.register_camera(camera_cloud, lidar_cloud, guess, config)
        self.assertIsNone(reason)
        np.testing.assert_allclose(pose, expected, atol=0.04)
        np.testing.assert_array_equal(np.asarray(camera_cloud.points), camera_points)

    def test_cloud_decode_ignores_invalid_xyz_but_not_packed_color(self):
        fields = [PointField(name=name, offset=offset, datatype=PointField.FLOAT32, count=1)
                  for name, offset in (("x", 0), ("y", 4), ("z", 8), ("rgb", 12))]
        msg = point_cloud2.create_cloud(Header(frame_id="camera"), fields,
                                        [[1.0, 2.0, 3.0, float("nan")],
                                         [float("nan"), 2.0, 3.0, 0.0],
                                         [1.0, float("inf"), 3.0, 0.0]])
        np.testing.assert_array_equal(np.asarray(calibration.point_cloud_from_message(msg).points),
                                      [[1.0, 2.0, 3.0]])

    def test_wall_patches_are_removed_in_sensor_coordinates_but_ground_is_kept(self):
        rng = np.random.default_rng(12)
        x, y = np.meshgrid(np.linspace(-2, 2, 100), np.linspace(-2, 2, 100))
        ground = np.column_stack((x.ravel(), y.ravel(), rng.normal(0, 0.003, x.size)))
        y, z = np.meshgrid(np.linspace(-2, 2, 100), np.linspace(0, 2.5, 65))
        wall = np.column_stack((3 + rng.normal(0, 0.003, y.size), y.ravel(), z.ravel()))
        objects = rng.uniform([-0.4, -0.4, 0.4], [0.4, 0.4, 1.2], (1000, 3))
        points = np.vstack((ground, wall, objects))
        config = TEST_CONFIG._replace(fpfh_voxel_size_m=0.10)

        # Rotate the entire scene and the up vector as a camera or LiDAR frame
        # would. Detection must work without assuming the cloud's Z axis is up.
        for angles in ((0, 0, 0), (0.4, -0.3, 0.8)):
            with self.subTest(angles=angles):
                rotation = calibration.o3d.geometry.get_rotation_matrix_from_xyz(angles)
                cloud = calibration.o3d.geometry.PointCloud()
                cloud.points = calibration.o3d.utility.Vector3dVector(points @ rotation.T)
                cloud = cloud.voxel_down_sample(0.05)
                before = np.asarray(cloud.points).copy()
                filtered, walls, removed = calibration.remove_wall_patches(
                    cloud, rotation @ [0, 0, 1], config)
                remaining = np.asarray(filtered.points) @ rotation
                original = before @ rotation
                self.assertGreaterEqual(walls, 1)
                self.assertGreater(removed, 0)
                self.assertLess(np.count_nonzero(np.abs(remaining[:, 0] - 3) < 0.02),
                                np.count_nonzero(np.abs(original[:, 0] - 3) < 0.02) * 0.05)
                self.assertGreater(np.count_nonzero(np.abs(remaining[:, 2]) < 0.02),
                                   np.count_nonzero(np.abs(original[:, 2]) < 0.02) * 0.95)
                self.assertGreater(np.count_nonzero((np.abs(remaining[:, 0]) < 0.45)
                                                    & (remaining[:, 2] > 0.4)), 800)
                np.testing.assert_array_equal(np.asarray(cloud.points), before)

    def test_up_vector_uses_the_internal_tf_in_the_correct_direction(self):
        transform = Transform()
        transform.rotation.x = math.sin(math.pi / 4)
        transform.rotation.w = math.cos(math.pi / 4)
        buffer = Mock()
        buffer.lookup_transform.return_value = SimpleNamespace(transform=transform)
        up = calibration.up_in_cloud_frame(buffer, "camera_front_optical", "camera_front_link")
        np.testing.assert_allclose(up, [0, -1, 0], atol=1e-12)
        self.assertEqual(buffer.lookup_transform.call_args.args[:2],
                         ("camera_front_optical", "camera_front_link"))

    def test_initial_pose_requires_distinct_scans_and_pairwise_agreement(self):
        pending = {}
        config = TEST_CONFIG
        frames = ("lidar_frame", "camera_front_left_camera_frame")

        def candidate(x, lidar_sec, camera_sec):
            pose = np.eye(4)
            pose[0, 3] = x
            lidar_stamp = SimpleNamespace(sec=lidar_sec, nanosec=0)
            camera_stamp = SimpleNamespace(sec=camera_sec, nanosec=0)
            return algorithms.confirm_initial_pose(
                pending, "front", frames, pose, lidar_stamp, camera_stamp, config)

        self.assertFalse(candidate(0.00, 1, 1)[0])
        self.assertFalse(candidate(0.00, 1, 2)[0])  # Reusing the LiDAR scan does not count.
        self.assertFalse(candidate(0.00, 2, 1)[0])  # Reusing the camera scan does not count either.
        self.assertEqual(len(pending["front"]["poses"]), 1)
        self.assertFalse(candidate(0.04, 2, 2)[0])
        accepted, reason = candidate(-0.04, 3, 3)  # 8 cm from the second candidate: reset.
        self.assertFalse(accepted)
        self.assertIn("restarting confirmations (1/3)", reason)
        self.assertEqual(len(pending["front"]["poses"]), 1)
        self.assertFalse(candidate(-0.03, 4, 4)[0])
        self.assertTrue(candidate(-0.02, 5, 5)[0])
        # The three confirmations survive until robot_state_publisher accepts
        # the URDF, so a failed service update can be retried using the same scan.
        self.assertEqual(len(pending["front"]["poses"]), 3)
        self.assertTrue(candidate(-0.02, 5, 5)[0])
        self.assertFalse(candidate(1.00, 5, 5)[0])
        self.assertEqual(len(pending["front"]["poses"]), 3)

    def test_camera_confirmation_counts_are_independent(self):
        pending = {}
        config = TEST_CONFIG

        def candidate(name, x, second):
            pose = np.eye(4)
            pose[0, 3] = x
            stamp = SimpleNamespace(sec=second, nanosec=0)
            return algorithms.confirm_initial_pose(
                pending, name, ("lidar_frame", name), pose, stamp, stamp, config)

        candidate("front", 0.0, 1)
        candidate("left", 0.0, 1)
        candidate("front", 0.0, 2)
        self.assertIn("restarting", candidate("left", 1.0, 2)[1])
        self.assertEqual(len(pending["left"]["poses"]), 1)
        self.assertEqual(len(pending["front"]["poses"]), 2)
        self.assertTrue(candidate("front", 0.0, 3)[0])
        self.assertEqual(len(pending["left"]["poses"]), 1)

    def test_new_quality_settings_reject_invalid_values(self):
        for name, value in (("icp_max_rmse_m", 0.0), ("max_camera_lidar_distance_m", 0.0),
                            ("initial_pose_confirmations", 0), ("pose_agreement_rotation_deg", 181.0),
                            ("initial_pose_confirmation_enabled", "false"),
                            ("wall_max_tilt_deg", 90.0), ("wall_distance_tolerance_m", 0.0),
                            ("lidar_ground_filter_enabled", "false"),
                            ("lidar_ground_distance_tolerance_m", 0.0),
                            ("lidar_ground_search_height_m", 0.0),
                            ("lidar_ground_max_tilt_deg", 90.0),
                            ("lidar_ground_min_inliers", 2),
                            ("lidar_ground_min_inliers", True),
                            ("lidar_imu_max_time_difference_s", 0.0),
                            ("visualization_voxel_size_m", -0.1)):
            with self.subTest(name=name):
                node = Mock()
                node.declare_parameter.side_effect = lambda key, default, descriptor: (
                    SimpleNamespace(value=value if key == name else default))
                with self.assertRaisesRegex(ValueError, name):
                    calibration.load_registration_config(node)

    def test_confirmation_setting_is_loaded_as_a_boolean(self):
        node = Mock()
        node.declare_parameter.side_effect = lambda name, default, descriptor: SimpleNamespace(
            value=False if name == "initial_pose_confirmation_enabled" else default)
        config = calibration.load_registration_config(node)
        self.assertFalse(config.initial_pose_confirmation_enabled)

    def test_icp_rejects_high_match_error(self):
        cloud = calibration.o3d.geometry.PointCloud()
        cloud.points = calibration.o3d.utility.Vector3dVector(np.ones((40, 3)))
        result = SimpleNamespace(transformation=np.eye(4), fitness=0.8,
                                 correspondence_set=[0] * 40, inlier_rmse=0.12)
        metrics = {}
        with patch.object(calibration.o3d.pipelines.registration, "registration_icp", return_value=result):
            pose, reason = algorithms.register_camera(
                cloud, cloud, np.eye(4),
                TEST_CONFIG._replace(initial_pose_confirmation_enabled=False), metrics)
        self.assertIsNone(pose)
        self.assertIn("match error too high", reason)
        self.assertEqual(metrics, {"fitness": 0.8, "rmse": 0.12, "matches": 40})

    def test_ransac_rejection_reports_the_active_threshold(self):
        cloud = calibration.o3d.geometry.PointCloud()
        cloud.points = calibration.o3d.utility.Vector3dVector(np.ones((40, 3)))
        result = SimpleNamespace(transformation=np.eye(4), fitness=0.10, correspondence_set=[0] * 40)
        config = TEST_CONFIG._replace(ransac_min_fitness=0.80)
        metrics = {}
        with patch.object(algorithms, "prepare_fpfh", return_value=(cloud, Mock())), \
                patch.object(calibration.o3d.pipelines.registration,
                             "registration_ransac_based_on_feature_matching", return_value=result):
            pose, reason = algorithms.estimate_initial_pose(cloud, (cloud, Mock()), config, metrics)
        self.assertIsNone(pose)
        self.assertIn("fitness 0.10, minimum 0.80", reason)
        self.assertEqual(metrics, {"fitness": 0.10, "matches": 40})

    def test_missing_lidar_features_skip_camera_feature_computation(self):
        with patch.object(algorithms, "prepare_fpfh") as prepare:
            pose, reason = algorithms.estimate_initial_pose(Mock(), (None, None), TEST_CONFIG)
        self.assertIsNone(pose)
        self.assertEqual(reason, "too few points for FPFH")
        prepare.assert_not_called()

    def test_ransac_and_icp_keep_their_overlap_thresholds(self):
        cloud = calibration.o3d.geometry.PointCloud()
        cloud.points = calibration.o3d.utility.Vector3dVector(np.ones((40, 3)))
        config = TEST_CONFIG._replace(ransac_min_fitness=0.2, icp_min_fitness=0.1)
        for fitness, matches, ransac_ok, icp_ok in ((0.2, 30, True, True), (0.1, 30, False, True),
                                                     (0.09, 40, False, False), (0.8, 29, False, False),
                                                     (float("nan"), 40, False, False)):
            with self.subTest(fitness=fitness, matches=matches):
                result = SimpleNamespace(transformation=np.eye(4), fitness=fitness,
                                         correspondence_set=[0] * matches, inlier_rmse=0.02)
                with patch.object(algorithms, "prepare_fpfh", return_value=(cloud, Mock())), \
                        patch.object(calibration.o3d.pipelines.registration,
                                     "registration_ransac_based_on_feature_matching", return_value=result), \
                        patch.object(calibration.o3d.pipelines.registration, "registration_icp", return_value=result):
                    pose, ransac_reason = algorithms.estimate_initial_pose(cloud, (cloud, Mock()), config)
                    icp_pose, icp_reason = algorithms.register_camera(cloud, cloud, np.eye(4), config)
                self.assertEqual(pose is not None, ransac_ok)
                self.assertEqual(icp_pose is not None, icp_ok)
                if not ransac_ok:
                    self.assertIn("insufficient RANSAC overlap", ransac_reason)
                if not icp_ok:
                    self.assertIn("insufficient ICP overlap", icp_reason)

    def test_icp_rejects_a_camera_outside_the_vehicle_even_with_small_correction(self):
        cloud = calibration.o3d.geometry.PointCloud()
        cloud.points = calibration.o3d.utility.Vector3dVector(np.ones((40, 3)))
        wrong_pose = np.eye(4)
        wrong_pose[0, 3] = 4.0
        result = SimpleNamespace(transformation=wrong_pose, fitness=0.8,
                                 correspondence_set=[0] * 40, inlier_rmse=0.02)
        with patch.object(calibration.o3d.pipelines.registration, "registration_icp", return_value=result):
            pose, reason = algorithms.register_camera(
                cloud, cloud, wrong_pose,
                TEST_CONFIG._replace(initial_pose_confirmation_enabled=False))
        self.assertIsNone(pose)
        self.assertIn("camera-to-LiDAR distance too large", reason)

    def test_filtered_lidar_and_camera_are_used_for_both_fpfh_and_icp(self):
        config = TEST_CONFIG._replace(initial_pose_confirmations=1, ground_filter_enabled=False,
                                                     lidar_ground_filter_enabled=False)

        def cloud(offset):
            result = calibration.o3d.geometry.PointCloud()
            result.points = calibration.o3d.utility.Vector3dVector(
                np.arange(120, dtype=float).reshape(40, 3) + offset)
            return result

        lidar, camera = cloud(0), cloud(10)
        lidar_filtered, camera_filtered = cloud(20), cloud(30)
        lidar_msg = message("lidar_frame")
        camera_msg = message("camera_front_left_camera_frame")
        node = SimpleNamespace(
            config=config, tf_buffer=Mock(), state_lock=Lock(), data_lock=Lock(), pending_candidates={},
            camera_anchors={}, camera_failures={}, retry_global=set(), get_logger=Mock(),
            description_client=Mock(), update_in_flight=False, pending_update=None, update_started=0.0,
            description_update_done=Mock(), next_calibration=0.0, latest_lidar=(lidar_msg, 100.0),
            camera_clouds={"front": (camera_msg, 100.0)}, camera_poses={}, camera_mounts={},
            robot_description=URDF, registered_pub=Mock(),
            input_pubs={name: Mock() for name in ("lidar", *CAMERAS)},
        )
        node.description_client.service_is_ready.return_value = True
        node.prepare_calibration_input = lambda *args: (
            calibration.LidarCameraRegistration.prepare_calibration_input(node, *args))
        node.publish_registered_inputs = lambda *args: (
            calibration.LidarCameraRegistration.publish_registered_inputs(node, *args))
        node.calibrate = lambda *args: calibration.LidarCameraRegistration.calibrate(node, *args)
        features = (lidar_filtered, Mock())
        with patch.object(calibration, "up_in_cloud_frame", return_value=np.array([0, 0, 1])) as up, \
                patch.object(calibration, "remove_wall_patches", side_effect=[
                    (lidar_filtered, 1, 10), (camera_filtered, 1, 10)]) as remove, \
                patch.object(calibration, "crop_calibration_cloud", side_effect=lambda cloud, *_: cloud), \
                patch.object(calibration, "point_cloud_from_message", side_effect=[lidar, camera]), \
                patch.object(calibration, "prepare_fpfh", return_value=features) as fpfh, \
                patch.object(calibration, "estimate_initial_pose", return_value=(np.eye(4), None)) as ransac, \
                patch.object(calibration, "register_camera", return_value=(np.eye(4), None)) as icp, \
                patch.object(calibration, "camera_mount_matrix", return_value=np.eye(4)), \
                patch.object(calibration.time, "monotonic", return_value=100.0):
            calibration.LidarCameraRegistration.calibration_tick(node)

        self.assertEqual(remove.call_count, 2)
        self.assertEqual(up.call_args_list[0].args[1:], ("lidar_frame", "base_link"))
        self.assertEqual(up.call_args_list[1].args[1:],
                         ("camera_front_left_camera_frame", "camera_front_link"))
        fpfh.assert_called_once_with(lidar_filtered, config)
        self.assertIs(ransac.call_args.args[0], camera_filtered)
        self.assertIs(ransac.call_args.args[1], features)
        self.assertIs(icp.call_args.args[0], camera_filtered)
        self.assertIs(icp.call_args.args[1], lidar_filtered)
        node.description_client.call_async.assert_called_once()
        # Inspectable inputs are the same clouds, with original frames, before
        # the first pose is accepted or the robot description is updated.
        for name, expected, frame in (("lidar", lidar_filtered, "lidar_frame"),
                                      ("front", camera_filtered, camera_msg.header.frame_id)):
            output = node.input_pubs[name].publish.call_args.args[0]
            self.assertEqual(output.header.frame_id, frame)
            xyz = point_cloud2.read_points(output, field_names=("x", "y", "z"))
            np.testing.assert_allclose(np.column_stack([xyz[axis] for axis in "xyz"]),
                                       np.asarray(expected.points))
        self.assertEqual(node.registered_pub.publish.call_args.args[0].width, 0)

    def test_missing_lidar_tf_skips_calibration_instead_of_using_walls(self):
        lidar = message()
        cloud = calibration.o3d.geometry.PointCloud()
        cloud.points = calibration.o3d.utility.Vector3dVector(np.arange(120).reshape(40, 3))
        buffer = Mock()
        buffer.lookup_transform.side_effect = calibration.TransformException("missing TF")
        node = SimpleNamespace(config=TEST_CONFIG._replace(lidar_ground_filter_enabled=False),
                               tf_buffer=buffer, get_logger=Mock(),
                               data_lock=Lock(), state_lock=Lock(), next_calibration=0.0,
                               latest_lidar=(lidar, 100.0), camera_clouds={}, robot_description=URDF,
                               camera_poses={}, camera_mounts={}, retry_global=set(), update_in_flight=False,
                               pending_update=None, update_started=0.0, calibrate=Mock(),
                               input_pubs={name: Mock() for name in ("lidar", *CAMERAS)},
                               publish_registered_inputs=Mock())
        node.prepare_calibration_input = lambda *args: (
            calibration.LidarCameraRegistration.prepare_calibration_input(node, *args))
        with patch.object(calibration, "remove_wall_patches") as remove, \
                patch.object(calibration, "point_cloud_from_message", return_value=cloud), \
                patch.object(calibration.time, "monotonic", return_value=100.0):
            calibration.LidarCameraRegistration.calibration_tick(node)
        node.calibrate.assert_not_called()
        remove.assert_not_called()
        self.assertEqual(node.input_pubs["lidar"].publish.call_args.args[0].width, 0)
        self.assertIn("calibration input failed", node.get_logger.return_value.warning.call_args_list[0].args[0])

    def test_filtered_lidar_is_visible_without_cameras_or_urdf(self):
        rng = np.random.default_rng(12)
        y, z = np.meshgrid(np.linspace(-2, 2, 100), np.linspace(0, 2.5, 65))
        wall = np.column_stack((3 + rng.normal(0, 0.003, y.size), y.ravel(), z.ravel()))
        x, y = np.meshgrid(np.linspace(-2, 2, 100), np.linspace(-2, 2, 100))
        ground = np.column_stack((x.ravel(), y.ravel(), rng.normal(0, 0.003, x.size)))
        header = Header(frame_id="lidar_frame")
        header.stamp.sec = 100
        lidar = point_cloud2.create_cloud_xyz32(header, np.vstack((wall, ground)).tolist())
        original = bytes(lidar.data)
        node = SimpleNamespace(
            config=TEST_CONFIG._replace(icp_voxel_size_m=0.05, fpfh_voxel_size_m=0.10,
                                                       lidar_ground_filter_enabled=False),
            tf_buffer=identity_tf_buffer(), get_logger=Mock(), data_lock=Lock(), state_lock=Lock(),
            next_calibration=0.0, latest_lidar=(lidar, 100.0), camera_clouds={},
            robot_description=None, camera_poses={}, camera_mounts={}, retry_global=set(),
            update_in_flight=False, pending_update=None, update_started=0.0,
            registered_pub=Mock(), calibrate=Mock(),
            input_pubs={name: Mock() for name in ("lidar", *CAMERAS)},
        )
        node.prepare_calibration_input = lambda *args: (
            calibration.LidarCameraRegistration.prepare_calibration_input(node, *args))
        node.publish_registered_inputs = lambda *args: (
            calibration.LidarCameraRegistration.publish_registered_inputs(node, *args))
        with patch.object(calibration, "up_in_cloud_frame", return_value=np.array([0, 0, 1])), \
                patch.object(calibration.time, "monotonic", return_value=100.0):
            calibration.LidarCameraRegistration.calibration_tick(node)

        output = node.input_pubs["lidar"].publish.call_args.args[0]
        xyz = point_cloud2.read_points(output, field_names=("x", "y", "z"))
        self.assertEqual(output.header, header)
        self.assertLess(np.count_nonzero(np.abs(xyz["x"] - 3) < 0.02), 100)
        self.assertGreater(np.count_nonzero(np.abs(xyz["z"]) < 0.02), 5000)
        self.assertEqual(bytes(lidar.data), original)
        self.assertEqual(node.registered_pub.publish.call_args.args[0].width, 0)
        node.calibrate.assert_not_called()

    def test_camera_input_is_visible_without_a_lidar_pair(self):
        header = Header(frame_id="camera_front_left_camera_frame")
        header.stamp.sec = 100
        camera = point_cloud2.create_cloud_xyz32(header, np.arange(120).reshape(40, 3).tolist())
        filtered = calibration.o3d.geometry.PointCloud()
        filtered.points = calibration.o3d.utility.Vector3dVector(np.arange(60).reshape(20, 3))
        node = SimpleNamespace(
            config=TEST_CONFIG._replace(ground_filter_enabled=False), tf_buffer=identity_tf_buffer(),
            get_logger=Mock(), data_lock=Lock(), state_lock=Lock(), next_calibration=0.0,
            latest_lidar=None, camera_clouds={"front": (camera, 100.0)}, robot_description=None,
            camera_poses={}, camera_mounts={}, retry_global=set(), update_in_flight=False,
            pending_update=None, update_started=0.0, calibrate=Mock(),
            input_pubs={name: Mock() for name in ("lidar", *CAMERAS)},
        )
        node.prepare_calibration_input = lambda *args: (
            calibration.LidarCameraRegistration.prepare_calibration_input(node, *args))
        with patch.object(calibration.time, "monotonic", return_value=100.0), \
                patch.object(calibration, "up_in_cloud_frame", return_value=np.array([0, 0, 1])) as up, \
                patch.object(calibration, "remove_wall_patches", return_value=(filtered, 1, 20)):
            calibration.LidarCameraRegistration.calibration_tick(node)
        output = node.input_pubs["front"].publish.call_args.args[0]
        self.assertEqual(output.header, header)
        self.assertEqual(output.width, 20)
        self.assertEqual(up.call_args.args[1:], (header.frame_id, "camera_front_link"))
        node.calibrate.assert_not_called()

    def test_filter_disabled_displays_cropped_clouds_but_matches_downsampled_copies(self):
        lidar_header = Header(frame_id="lidar_frame")
        camera_header = Header(frame_id="camera_front_left_camera_frame")
        lidar_header.stamp.sec = camera_header.stamp.sec = 100
        points = [[1.0, 0.0, 0.0], [1.001, 0.0, 0.0], [6.0, 0.0, 0.0],
                  [float("nan"), 0.0, 0.0]]
        lidar = point_cloud2.create_cloud_xyz32(lidar_header, points)
        camera = point_cloud2.create_cloud_xyz32(camera_header, points)
        config = TEST_CONFIG._replace(wall_filter_enabled=False, ground_filter_enabled=False,
                                                      lidar_ground_filter_enabled=False,
                                                      min_points=1)
        pose = np.eye(4)
        node = SimpleNamespace(
            config=config, tf_buffer=identity_tf_buffer(), get_logger=Mock(), data_lock=Lock(), state_lock=Lock(),
            next_calibration=0.0, latest_lidar=(lidar, 100.0), camera_clouds={"front": (camera, 100.0)},
            robot_description=URDF, camera_poses={"front": ("lidar_frame", camera_header.frame_id, pose)},
            camera_mounts={}, retry_global=set(), update_in_flight=False, pending_update=None,
            update_started=0.0, registered_pub=Mock(), calibrate=Mock(), description_client=Mock(),
            input_pubs={name: Mock() for name in ("lidar", *CAMERAS)},
        )
        node.description_client.service_is_ready.return_value = True
        node.prepare_calibration_input = lambda *args: (
            calibration.LidarCameraRegistration.prepare_calibration_input(node, *args))
        node.publish_registered_inputs = lambda *args: (
            calibration.LidarCameraRegistration.publish_registered_inputs(node, *args))
        with patch.object(calibration.time, "monotonic", return_value=100.0), \
                patch.object(calibration, "remove_wall_patches") as remove:
            calibration.LidarCameraRegistration.calibration_tick(node)

        remove.assert_not_called()
        self.assertEqual(node.input_pubs["lidar"].publish.call_args.args[0].width, 2)
        self.assertEqual(node.input_pubs["front"].publish.call_args.args[0].width, 2)
        self.assertEqual(node.registered_pub.publish.call_args.args[0].width, 4)
        lidar_for_matching, _, cameras_for_matching = node.calibrate.call_args.args[:3]
        self.assertEqual(len(lidar_for_matching.points), 1)
        self.assertEqual(len(cameras_for_matching["front"][1].points), 1)

    def test_only_confirmed_global_poses_update_urdf_and_later_drift_is_rejected(self):
        header = Header(frame_id="lidar_frame")
        camera = message("camera_front_left_camera_frame")
        config = TEST_CONFIG._replace(wall_filter_enabled=False)
        source = Mock()
        source.voxel_down_sample.return_value = source
        future = Mock()
        future.result.return_value.results = [SimpleNamespace(successful=True, reason="")]
        with tempfile.TemporaryDirectory() as directory:
            node = SimpleNamespace(
                config=config, state_lock=Lock(), pending_candidates={}, camera_anchors={},
                camera_failures={}, retry_global=set(), camera_poses={}, camera_mounts={},
                tf_buffer=Mock(), description_client=Mock(), get_logger=Mock(),
                update_in_flight=False, pending_update=None, update_started=0.0,
                robot_description=URDF, output_urdf=Path(directory) / "calibrated.urdf",
                output_extrinsics=Path(directory) / "extrinsics.yaml",
            )
            bind_node_methods(node, "accept_camera_poses", "persist_live_calibration")
            node.description_client.call_async.return_value = future
            node.description_update_done = lambda *args: (
                calibration.LidarCameraRegistration.description_update_done(node, *args))
            pose = np.eye(4)

            def good_icp(camera_cloud, lidar_cloud, initial, settings, metrics):
                metrics.update(fitness=0.8, rmse=0.02, matches=40)
                return pose.copy(), None

            reasons = {name: "no cloud" for name in CAMERAS}
            reasons["front"] = None
            with patch.object(calibration, "point_cloud_from_message", return_value=source), \
                    patch.object(calibration, "prepare_fpfh", return_value=(source, Mock())), \
                    patch.object(calibration, "estimate_initial_pose", return_value=(np.eye(4), None)) as ransac, \
                    patch.object(calibration, "register_camera", side_effect=good_icp), \
                    patch.object(calibration, "camera_mount_matrix", return_value=np.eye(4)):
                for second in (100, 101):
                    header.stamp.sec = camera.header.stamp.sec = second
                    calibration.LidarCameraRegistration.calibrate(
                        node, source, header, {"front": (camera, source)}, reasons,
                        node.camera_poses, node.camera_mounts, node.retry_global, URDF)
                    node.description_client.call_async.assert_not_called()
                header.stamp.sec = camera.header.stamp.sec = 102
                calibration.LidarCameraRegistration.calibrate(
                    node, source, header, {"front": (camera, source)}, reasons,
                    node.camera_poses, node.camera_mounts, node.retry_global, URDF)
                node.description_client.call_async.assert_called_once()
                callback = future.add_done_callback.call_args.args[0]
                callback(future)
                self.assertIn("front", node.camera_anchors)
                node.description_client.call_async.reset_mock()
                self.assertEqual(ransac.call_count, 3)

                # Each update starts close to the cached pose, but the anchor
                # prevents a 6 cm total drift from being published.
                pose[0, 3] = 0.06
                for second in (103, 104, 105):
                    header.stamp.sec = camera.header.stamp.sec = second
                    calibration.LidarCameraRegistration.calibrate(
                        node, source, header, {"front": (camera, source)}, reasons,
                        node.camera_poses, node.camera_mounts, node.retry_global, URDF)
                node.description_client.call_async.assert_not_called()
                self.assertIn("front", node.retry_global)
                np.testing.assert_allclose(node.camera_poses["front"][2], np.eye(4))
                self.assertEqual(ransac.call_count, 3)  # Cached ICP did not rerun RANSAC.
                pose[0, 3] = 0.0
                header.stamp.sec = camera.header.stamp.sec = 106
                calibration.LidarCameraRegistration.calibrate(
                    node, source, header, {"front": (camera, source)}, reasons,
                    node.camera_poses, node.camera_mounts, node.retry_global, URDF)
                self.assertEqual(ransac.call_count, 4)  # Three ICP failures triggered RANSAC.
                self.assertEqual(len(node.pending_candidates["front"]["poses"]), 1)

    def test_failed_search_keeps_a_cameras_confirmations_and_does_not_block_another(self):
        header = Header(frame_id="lidar_frame")
        front = message("camera_front_left_camera_frame")
        left = message("camera_left_left_camera_frame")
        front_cloud, left_cloud, lidar = Mock(), Mock(), Mock()
        config = TEST_CONFIG._replace(wall_filter_enabled=False)
        node = SimpleNamespace(
            config=config, state_lock=Lock(), pending_candidates={}, camera_anchors={},
            camera_failures={}, retry_global=set(), camera_poses={}, camera_mounts={}, tf_buffer=Mock(),
            description_client=Mock(), get_logger=Mock(), update_in_flight=False,
            pending_update=None, update_started=0.0, description_update_done=Mock(),
        )
        reasons = {name: "no cloud" for name in CAMERAS}
        reasons.update(front=None, left=None)
        cameras = {"front": (front, front_cloud), "left": (left, left_cloud)}

        def ransac(cloud, features, settings, metrics, report_features=None):
            if cloud is front_cloud and header.stamp.sec == 101:
                return None, "insufficient RANSAC overlap"
            return np.eye(4), None

        def icp(cloud, target, initial, settings, metrics):
            if cloud is left_cloud:
                return None, "camera-to-LiDAR distance too large (4.30 m)"
            if header.stamp.sec == 102:
                return None, "insufficient ICP overlap"
            return np.eye(4), None

        with patch.object(calibration, "prepare_fpfh", return_value=(lidar, Mock())), \
                patch.object(calibration, "estimate_initial_pose", side_effect=ransac), \
                patch.object(calibration, "register_camera", side_effect=icp), \
                patch.object(calibration, "camera_mount_matrix", return_value=np.eye(4)), \
                patch.object(calibration, "update_camera_joints", wraps=calibration.update_camera_joints) as update:
            for second, expected in ((100, 1), (101, 1), (102, 1), (103, 2), (104, 3)):
                header.stamp.sec = front.header.stamp.sec = left.header.stamp.sec = second
                calibration.LidarCameraRegistration.calibrate(
                    node, lidar, header, cameras, reasons, node.camera_poses,
                    node.camera_mounts, node.retry_global, URDF)
                self.assertEqual(len(node.pending_candidates["front"]["poses"]), expected)
            node.description_client.call_async.assert_called_once()
            self.assertEqual(set(update.call_args.args[1]), {"front"})
            self.assertNotIn("left", node.pending_candidates)
        warnings = " ".join(call.args[0] for call in node.get_logger.return_value.warning.call_args_list)
        self.assertIn("keeping 1/3 confirmations", warnings)
        self.assertIn("camera-to-LiDAR distance too large (4.30 m)", warnings)

    def test_single_estimate_mode_still_requires_a_valid_ransac_and_icp_result(self):
        header = Header(frame_id="lidar_frame")
        camera = message("camera_front_left_camera_frame")
        source, lidar = Mock(), Mock()
        reasons = {name: "no cloud" for name in CAMERAS}
        reasons["front"] = None
        config = TEST_CONFIG._replace(initial_pose_confirmation_enabled=False)

        for outcome in ("accepted", "ransac_failed", "icp_failed"):
            with self.subTest(outcome=outcome):
                node = SimpleNamespace(
                    config=config, state_lock=Lock(), pending_candidates={}, camera_anchors={},
                    camera_failures={}, retry_global=set(), camera_poses={}, camera_mounts={}, tf_buffer=Mock(),
                    description_client=Mock(), get_logger=Mock(), update_in_flight=False,
                    pending_update=None, update_started=0.0, description_update_done=Mock(),
                )
                ransac_result = ((None, "insufficient RANSAC overlap") if outcome == "ransac_failed"
                                 else (np.eye(4), None))
                icp_result = ((None, "ICP match error too high") if outcome == "icp_failed"
                              else (np.eye(4), None))
                with patch.object(calibration, "prepare_fpfh", return_value=(lidar, Mock())), \
                        patch.object(calibration, "estimate_initial_pose", return_value=ransac_result), \
                        patch.object(calibration, "register_camera", return_value=icp_result), \
                        patch.object(calibration, "confirm_initial_pose") as confirm, \
                        patch.object(calibration, "camera_mount_matrix", return_value=np.eye(4)):
                    calibration.LidarCameraRegistration.calibrate(
                        node, lidar, header, {"front": (camera, source)}, reasons,
                        {}, {}, set(), URDF)
                confirm.assert_not_called()
                self.assertEqual(node.description_client.call_async.call_count, int(outcome == "accepted"))
                self.assertNotIn("front", node.pending_candidates)
                warnings = node.get_logger.return_value.warning
                if outcome == "accepted":
                    warnings.assert_not_called()  # Cameras that were never started are not failures.
                else:
                    warnings.assert_called_once()
                    self.assertNotIn("rear: no cloud", warnings.call_args.args[0])
                    self.assertEqual(warnings.call_args.kwargs["throttle_duration_sec"], 30.0)

    def test_cloud_frame_change_invalidates_only_that_cameras_pending_estimates(self):
        pending = {
            "front": {"frames": ("lidar_frame", "old_front"), "poses": [np.eye(4)], "observations": []},
            "left": {"frames": ("lidar_frame", "left"), "poses": [np.eye(4)], "observations": []},
        }
        node = SimpleNamespace(
            config=TEST_CONFIG, state_lock=Lock(), pending_candidates=pending,
            camera_failures={}, retry_global=set(), get_logger=Mock(),
        )
        reasons = {name: "no cloud" for name in CAMERAS}
        reasons["front"] = None
        with patch.object(calibration, "prepare_fpfh", return_value=(Mock(), Mock())), \
                patch.object(calibration, "estimate_initial_pose", return_value=(None, "no match")):
            calibration.LidarCameraRegistration.calibrate(
                node, Mock(), Header(frame_id="lidar_frame"), {"front": (message("new_front"), Mock())},
                reasons, {}, {}, set(), URDF)
        self.assertNotIn("front", pending)
        self.assertIn("left", pending)

    def test_registered_display_requires_a_usable_camera_and_preserves_lidar(self):
        lidar_header = Header(frame_id="lidar_frame")
        lidar_header.stamp.sec = 100
        lidar = point_cloud2.create_cloud_xyz32(lidar_header, [[1, 2, 3], [1.001, 2, 3], [4, 5, 6]])
        original_lidar = bytes(lidar.data)
        camera_header = Header(frame_id="camera_front_left_camera_frame")
        camera_header.stamp.sec = 100
        camera = point_cloud2.create_cloud_xyz32(camera_header, [[0.25, -0.5, 1], [0.251, -0.5, 1]])
        node = SimpleNamespace(config=TEST_CONFIG, registered_pub=Mock())
        lidar_input = calibration.point_cloud_from_message(lidar)
        camera_input = calibration.point_cloud_from_message(camera)
        cameras = {"front": (camera, camera_input)}
        reasons = {"front": None}

        # A received camera is not a registered camera until its pose is accepted.
        calibration.LidarCameraRegistration.publish_registered_inputs(
            node, lidar_header, lidar_input, cameras, reasons, {})
        output = node.registered_pub.publish.call_args.args[0]
        self.assertEqual(output.width, 0)
        self.assertEqual(output.header.frame_id, "lidar_frame")

        pose = np.eye(4)
        pose[0, 3] = 2.0
        poses = {"front": ("lidar_frame", camera_header.frame_id, pose)}
        calibration.LidarCameraRegistration.publish_registered_inputs(
            node, lidar_header, lidar_input, cameras, reasons, poses)
        output = node.registered_pub.publish.call_args.args[0]
        points = point_cloud2.read_points(output, field_names=("x", "y", "z", "rgb"))
        lidar_color = (230 << 16) | (230 << 8) | 230
        camera_color = (40 << 16) | (160 << 8) | 255
        lidar_points = points[points["rgb"] == lidar_color]
        camera_points = points[points["rgb"] == camera_color]
        # The already-filtered input is used directly; the camera is transformed
        # in a copy, preserving its original points for calibration.
        self.assertEqual(len(lidar_points), 3)
        np.testing.assert_allclose(np.sort(lidar_points["x"]), [1, 1.001, 4], atol=1e-6)
        self.assertEqual(len(camera_points), 2)
        np.testing.assert_allclose(np.sort(camera_points["x"]), [2.25, 2.251], atol=1e-6)
        np.testing.assert_allclose(camera_points["y"], [-0.5, -0.5])
        np.testing.assert_allclose(camera_points["z"], [1, 1])
        self.assertEqual(bytes(lidar.data), original_lidar)
        np.testing.assert_allclose(np.asarray(camera_input.points)[:, 0], [0.25, 0.251])

        # A stale camera must clear the previously displayed result.
        calibration.LidarCameraRegistration.publish_registered_inputs(
            node, lidar_header, lidar_input, cameras, {"front": "camera cloud is stale"}, poses)
        self.assertEqual(node.registered_pub.publish.call_args.args[0].width, 0)

    def test_compose_lidar_and_camera_internal_frames_in_correct_direction(self):
        base_from_lidar = Transform()
        base_from_lidar.translation.x = 1.0
        base_from_lidar.translation.y = 2.0
        base_from_lidar.translation.z = 3.0
        base_from_lidar.rotation.z = math.sin(math.pi / 4)
        base_from_lidar.rotation.w = math.cos(math.pi / 4)
        camera_from_body = Transform()
        camera_from_body.translation.x = -1.0
        camera_from_body.rotation.x = math.sin(math.pi / 4)
        camera_from_body.rotation.w = math.cos(math.pi / 4)
        buffer = Mock()
        buffer.lookup_transform.side_effect = [SimpleNamespace(transform=base_from_lidar),
                                                SimpleNamespace(transform=camera_from_body)]
        camera_to_lidar = np.eye(4)
        camera_to_lidar[:3, 3] = [4, 5, 6]
        mount = calibration.camera_mount_matrix(buffer, "lidar_frame", "camera_front_optical",
                                                   TEST_CONFIG.cameras["front"], camera_to_lidar)
        # Body point -> rotate about X and offset -> camera-to-LiDAR -> rotate about Z and offset.
        np.testing.assert_allclose(mount @ [0, 1, 0, 1], [-4, 5, 10, 1], atol=1e-12)
        self.assertEqual(buffer.lookup_transform.call_args_list[0].args[:2], ("base_link", "lidar_frame"))
        self.assertEqual(buffer.lookup_transform.call_args_list[1].args[:2],
                         ("camera_front_optical", "camera_front_link"))

    def test_urdf_joint_update_preserves_lidar_and_unmatched_cameras(self):
        pose = np.eye(4)
        pose[:3, 3] = [1.2, -0.2, 1.1]
        pose[:3, :3] = rotation_from_rpy(0.3, -0.4, 0.7)
        root = ET.fromstring(calibration.update_camera_joints(URDF, {"front": pose}, TEST_CONFIG))
        front = root.find("./joint[@name='camera_front_mount']")
        self.assertEqual(front.get("type"), "fixed")
        origin = front.find("origin")
        np.testing.assert_allclose([float(v) for v in origin.get("xyz").split()], pose[:3, 3])
        np.testing.assert_allclose(rotation_from_rpy(*[float(v) for v in origin.get("rpy").split()]),
                                   pose[:3, :3], atol=1e-10)
        self.assertEqual(root.find("./joint[@name='camera_left_mount']").get("type"), "floating")
        lidar = root.find("./joint[@name='lidar_mount']/origin")
        self.assertEqual(lidar.get("xyz"), "0.015 -0.105 1.26")
        self.assertEqual(lidar.get("rpy"), "0 0.0698 0.215")

    def test_urdf_rotation_handles_both_gimbal_lock_directions(self):
        for pitch in (math.pi / 2, -math.pi / 2):
            with self.subTest(pitch=pitch):
                pose = np.eye(4)
                pose[:3, :3] = rotation_from_rpy(0.3, pitch, 0.7)
                root = ET.fromstring(calibration.update_camera_joints(URDF, {"front": pose}, TEST_CONFIG))
                rpy = root.find("./joint[@name='camera_front_mount']/origin").get("rpy")
                np.testing.assert_allclose(rotation_from_rpy(*map(float, rpy.split())),
                                           pose[:3, :3], atol=1e-10)

    def test_invalid_mount_or_wrong_urdf_is_rejected(self):
        invalid = np.eye(4)
        invalid[0, 0] = 2
        for description, pose in ((URDF, invalid), (URDF.replace("example_rig", "other"), np.eye(4))):
            with self.assertRaises(ValueError):
                calibration.update_camera_joints(description, {"front": pose}, TEST_CONFIG)

    def test_pair_rejects_stale_and_unsynchronized_sensor_messages(self):
        lidar, camera = message(), message("camera_front_optical")
        config = TEST_CONFIG
        self.assertIsNone(calibration.pair_error(lidar, (camera, 10.0), 10.5, config))
        self.assertEqual(calibration.pair_error(lidar, (camera, 10.0), 13.0, config), "camera cloud is stale")
        camera.header.stamp.sec = 102
        self.assertIn("timestamp difference", calibration.pair_error(lidar, (camera, 10.0), 10.5, config))

    def test_urdf_acceptance_commits_poses_and_failure_does_not(self):
        for successful in (True, False):
            with self.subTest(successful=successful), tempfile.TemporaryDirectory() as directory:
                future = Mock()
                future.result.return_value.results = [SimpleNamespace(successful=successful, reason="rejected")]
                node = SimpleNamespace(
                    pending_update=future, state_lock=Lock(), robot_description=URDF,
                    camera_poses={}, camera_anchors={}, camera_mounts={}, camera_failures={"front": 1},
                    retry_global={"front"}, update_in_flight=True, pending_candidates={"front": "confirmed"},
                    output_urdf=Path(directory) / "calibrated.urdf", get_logger=Mock(),
                    output_extrinsics=Path(directory) / "extrinsics.yaml",
                )
                bind_node_methods(node, "accept_camera_poses", "persist_live_calibration")
                updated = {"front": ("lidar_frame", "camera_front_optical", np.eye(4))}
                description = calibration.update_camera_joints(URDF, {"front": np.eye(4)}, TEST_CONFIG)
                calibration.LidarCameraRegistration.description_update_done(
                    node, future, description, updated, {"front": np.eye(4)}, {"front"})
                self.assertFalse(node.update_in_flight)
                self.assertEqual("front" in node.camera_poses, successful)
                self.assertEqual("front" in node.camera_anchors, successful)
                self.assertEqual("front" in node.pending_candidates, not successful)
                self.assertEqual(node.output_urdf.exists(), successful)
                self.assertEqual(node.output_extrinsics.exists(), successful)
                if successful:
                    mounts = calibration.calibrated_camera_mounts(node.output_urdf.read_text(), TEST_CONFIG)
                    np.testing.assert_array_equal(mounts["front"], np.eye(4))
                    self.assertNotIn("front", node.retry_global)

    def test_success_is_logged_for_new_global_pose_but_not_periodic_icp(self):
        with tempfile.TemporaryDirectory() as directory:
            node = SimpleNamespace(
                pending_update=None, state_lock=Lock(), robot_description=URDF,
                camera_poses={}, camera_anchors={}, camera_mounts={}, camera_failures={},
                retry_global=set(), update_in_flight=True, pending_candidates={},
                output_urdf=Path(directory) / "calibrated.urdf", get_logger=Mock(),
                output_extrinsics=Path(directory) / "extrinsics.yaml",
            )
            bind_node_methods(node, "accept_camera_poses", "persist_live_calibration")
            updated = {"front": ("lidar_frame", "camera_front_optical", np.eye(4))}
            description = calibration.update_camera_joints(URDF, {"front": np.eye(4)}, TEST_CONFIG)
            for confirmed in ({"front"}, set(), {"front"}):
                future = Mock()
                future.result.return_value.results = [SimpleNamespace(successful=True)]
                node.pending_update = future
                calibration.LidarCameraRegistration.description_update_done(
                    node, future, description, updated, {"front": np.eye(4)}, confirmed)
            logger = node.get_logger.return_value
            self.assertEqual(logger.info.call_count, 2)  # Initial calibration and global retry.
            self.assertEqual(logger.debug.call_count, 3)  # Pose details remain available at DEBUG.

    def test_first_attempt_is_immediate_and_next_attempt_waits_ten_seconds(self):
        lidar, camera = message(), message("camera_front_optical")
        node = SimpleNamespace(
            next_calibration=0.0, config=TEST_CONFIG._replace(ground_filter_enabled=False),
            data_lock=Lock(), state_lock=Lock(), latest_lidar=(lidar, 100.0),
            camera_clouds={"front": (camera, 100.0)}, robot_description=URDF,
            camera_poses={}, camera_mounts={}, retry_global=set(),
            update_in_flight=False, pending_update=None, update_started=0.0,
            description_client=Mock(), get_logger=Mock(), calibrate=Mock(),
            prepare_calibration_input=Mock(), publish_registered_inputs=Mock(),
        )
        node.description_client.service_is_ready.return_value = True
        cloud = Mock()
        cloud.points = np.ones((40, 3))
        node.prepare_calibration_input.return_value = (cloud, cloud)
        with patch.object(calibration.time, "monotonic", return_value=100.0):
            calibration.LidarCameraRegistration.calibration_tick(node)
        self.assertEqual(node.calibrate.call_count, 1)
        self.assertEqual(node.next_calibration, 110.0)
        with patch.object(calibration.time, "monotonic", return_value=105.0):
            calibration.LidarCameraRegistration.calibration_tick(node)
        self.assertEqual(node.calibrate.call_count, 1)
        node.latest_lidar = (lidar, 110.0)
        node.camera_clouds = {"front": (camera, 110.0)}
        with patch.object(calibration.time, "monotonic", return_value=110.0):
            calibration.LidarCameraRegistration.calibration_tick(node)
        self.assertEqual(node.calibrate.call_count, 2)


class SavedCalibrationTest(unittest.TestCase):
    def make_node(self):
        mount = np.eye(4)
        mount[:3, :3] = rotation_from_rpy(0.2, -0.1, 0.7)
        mount[:3, 3] = [1.1, -0.3, 0.8]
        node = SimpleNamespace(
            config=TEST_CONFIG, state_lock=Lock(), data_lock=Lock(), robot_description=URDF,
            saved_camera_mounts={"front": mount}, restored_cameras=set(),
            restore_retry_at=0.0, update_in_flight=False, pending_update=None,
            update_started=0.0, next_calibration=0.0, description_client=Mock(),
            camera_mounts={}, camera_poses={}, camera_anchors={},
            get_logger=Mock(),
            latest_lidar=(message(), 100.0), tf_buffer=Mock(),
        )
        node.description_client.service_is_ready.return_value = True
        node.restore_update_done = lambda *args: calibration.LidarCameraRegistration.restore_update_done(node, *args)
        return node

    def complete(self, node, successful):
        future = node.pending_update
        future.result.return_value.results = [SimpleNamespace(successful=successful, reason="rejected")]
        future.add_done_callback.call_args.args[0](future)

    def test_saved_mount_roundtrip_recovers_rotation_translation_and_partial_state(self):
        for angles in ((0.2, -0.1, 0.7), (0.4, math.pi / 2, 0.8)):
            with self.subTest(angles=angles):
                mount = np.eye(4)
                mount[:3, :3] = rotation_from_rpy(*angles)
                mount[:3, 3] = [1.1, -0.3, 0.8]
                saved = calibration.update_camera_joints(URDF, {"front": mount}, TEST_CONFIG)
                restored = calibration.calibrated_camera_mounts(saved, TEST_CONFIG)
                self.assertEqual(set(restored), {"front"})
                np.testing.assert_allclose(restored["front"], mount, atol=1e-10)

    def test_invalid_saved_model_joint_and_nonfinite_origin_are_rejected(self):
        saved = calibration.update_camera_joints(URDF, {"front": np.eye(4)}, TEST_CONFIG)
        invalid = (saved.replace('name="example_rig"', 'name="other"'),
                   saved.replace('child link="camera_front_link"', 'child link="wrong"'),
                   saved.replace('xyz="0 0 0"', 'xyz="nan 0 0"', 1),
                   saved.replace('xyz="0 0 0"', 'xyz="0 0"', 1),
                   '<truncated')
        for description in invalid:
            with self.subTest(description=description), self.assertRaises((ValueError, ET.ParseError)):
                calibration.calibrated_camera_mounts(description, TEST_CONFIG)

    def test_failed_atomic_save_preserves_previous_calibration_and_cleans_temporary_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "calibrated.urdf"
            calibration.save_calibrated_urdf(URDF, path, ())
            previous = path.read_text()
            with patch.object(os, "replace", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    calibration.save_calibrated_urdf(URDF, path, ("front",))
            self.assertEqual(path.read_text(), previous)
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_restore_merges_current_model_and_commits_only_after_service_success(self):
        node = self.make_node()
        node.robot_description = URDF.replace('xyz="0.015 -0.105 1.26"', 'xyz="0.2 0.3 1.5"')
        calibration.LidarCameraRegistration.restore_saved_calibration(node)
        self.assertFalse(node.camera_mounts)
        self.assertTrue(node.update_in_flight)
        request = node.description_client.call_async.call_args.args[0]
        description = request.parameters[0].value.string_value
        self.assertIn('xyz="0.2 0.3 1.5"', description)
        self.complete(node, True)
        self.assertEqual(set(node.camera_mounts), {"front"})
        self.assertEqual(node.restored_cameras, {"front"})
        self.assertFalse(node.saved_camera_mounts)
        self.assertFalse(node.update_in_flight)
        self.assertEqual(set(calibration.calibrated_camera_mounts(node.robot_description, TEST_CONFIG)), {"front"})

    def test_restore_waits_for_service_serializes_requests_and_retries_rejection(self):
        node = self.make_node()
        node.description_client.service_is_ready.return_value = False
        calibration.LidarCameraRegistration.restore_saved_calibration(node)
        node.description_client.call_async.assert_not_called()
        node.description_client.service_is_ready.return_value = True
        with patch.object(calibration.time, "monotonic", return_value=100.0):
            calibration.LidarCameraRegistration.restore_saved_calibration(node)
            calibration.LidarCameraRegistration.restore_saved_calibration(node)
            self.assertEqual(node.description_client.call_async.call_count, 1)
            self.complete(node, False)
            self.assertFalse(node.camera_mounts)
            self.assertIn("front", node.saved_camera_mounts)
            calibration.LidarCameraRegistration.restore_saved_calibration(node)
            self.assertEqual(node.description_client.call_async.call_count, 1)
        with patch.object(calibration.time, "monotonic", return_value=103.0):
            calibration.LidarCameraRegistration.restore_saved_calibration(node)
        self.assertEqual(node.description_client.call_async.call_count, 2)
        self.complete(node, True)
        self.assertEqual(set(node.camera_mounts), {"front"})

    def test_restore_runs_before_a_new_calibration_pass(self):
        node = self.make_node()
        node.restore_saved_calibration = Mock()
        calibration.LidarCameraRegistration.calibration_tick(node)
        node.restore_saved_calibration.assert_called_once_with()

    def test_robot_state_publisher_restart_reapplies_accepted_mounts(self):
        node = self.make_node()
        expected = node.saved_camera_mounts['front'].copy()
        calibration.LidarCameraRegistration.restore_saved_calibration(node)
        self.complete(node, True)

        # A restarted publisher announces the original model with a floating mount.
        calibration.LidarCameraRegistration.description_callback(node, SimpleNamespace(data=URDF))
        self.assertIn('front', node.saved_camera_mounts)
        calibration.LidarCameraRegistration.restore_saved_calibration(node)
        self.complete(node, True)

        mounted = calibration.calibrated_camera_mounts(node.robot_description, TEST_CONFIG)
        np.testing.assert_allclose(mounted['front'], expected, atol=1e-10)
        self.assertFalse(node.saved_camera_mounts)

    def test_restored_cloud_pose_uses_current_lidar_and_camera_internal_frames(self):
        node = self.make_node()
        node.camera_mounts = node.saved_camera_mounts.copy()
        lidar = Transform()
        lidar.translation.x, lidar.translation.z = 0.2, 1.3
        lidar.rotation.y, lidar.rotation.w = math.sin(0.1), math.cos(0.1)
        camera = Transform()
        camera.translation.x = 0.12
        camera.rotation.z, camera.rotation.w = math.sin(math.pi / 4), math.cos(math.pi / 4)
        node.tf_buffer.lookup_transform.side_effect = [SimpleNamespace(transform=lidar),
                                                      SimpleNamespace(transform=camera)]
        with patch.object(calibration, "estimate_initial_pose") as ransac, \
                patch.object(calibration, "register_camera") as icp:
            calibration.LidarCameraRegistration.seed_restored_pose(node, "front", message("camera_front_optical"))
            ransac.assert_not_called()
            icp.assert_not_called()
        expected = (np.linalg.inv(calibration.transform_matrix(lidar)) @ node.camera_mounts["front"]
                    @ np.linalg.inv(calibration.transform_matrix(camera)))
        frames = node.camera_poses["front"]
        self.assertEqual(frames[:2], ("lidar_frame", "camera_front_optical"))
        np.testing.assert_allclose(frames[2], expected)
        np.testing.assert_allclose(node.camera_anchors["front"][2], expected)

    def test_restored_pose_waits_for_internal_transforms(self):
        node = self.make_node()
        node.camera_mounts = node.saved_camera_mounts.copy()
        node.tf_buffer.lookup_transform.side_effect = calibration.TransformException("not available yet")
        calibration.LidarCameraRegistration.seed_restored_pose(node, "front", message("camera_front_optical"))
        self.assertFalse(node.camera_poses)
        node.tf_buffer.lookup_transform.side_effect = None
        invalid = Transform()
        invalid.rotation.w = 0.0
        node.tf_buffer.lookup_transform.return_value = SimpleNamespace(transform=invalid)
        calibration.LidarCameraRegistration.seed_restored_pose(node, "front", message("camera_front_optical"))
        self.assertFalse(node.camera_poses)

    def test_real_vehicle_publisher_restores_saved_mount_without_sensor_clouds(self):
        from ament_index_python.packages import PackageNotFoundError, get_package_prefix
        from rcl_interfaces.srv import GetParameters
        from rclpy.executors import SingleThreadedExecutor

        try:
            prefix = Path(get_package_prefix('robot_state_publisher'))
        except PackageNotFoundError:
            self.skipTest('requires robot_state_publisher')
        executable = prefix / 'lib/robot_state_publisher/robot_state_publisher'
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
            'ROS_DOMAIN_ID': '113', 'ROS_LOCALHOST_ONLY': '1',
            'ROS_AUTOMATIC_DISCOVERY_RANGE': 'LOCALHOST', 'ROS_STATIC_PEERS': '', 'ROS_LOG_DIR': directory,
        }):
            os.environ.pop('FASTRTPS_DEFAULT_PROFILES_FILE', None)
            home = Path(directory)
            mount = np.eye(4)
            mount[:3, :3] = rotation_from_rpy(0.2, -0.1, 0.7)
            mount[:3, 3] = [1.1, -0.3, 0.8]
            path = home / '.ros/lidar_camera_calibration/saved_mounts.urdf'
            # Legacy saved URDFs use fixed camera joints without an accepted-mount marker.
            path.parent.mkdir(parents=True)
            saved = calibration.update_camera_joints(URDF, {'front': mount}, TEST_CONFIG)
            path.write_text(saved)
            parameters = home / 'vehicle.yaml'
            parameters.write_text(yaml.safe_dump({'robot_state_publisher': {
                'ros__parameters': {'robot_description': URDF}}}))
            process = subprocess.Popen(
                [str(executable), '--ros-args', '--params-file', str(parameters)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            node, executor = None, None
            try:
                calibration.rclpy.init(args=[
                    '--ros-args', '--params-file', str(SOURCE / 'config' / URDF_PROFILE),
                    '-p', f'output_urdf:={path}',
                ])
                node = calibration.LidarCameraRegistration()
                executor = SingleThreadedExecutor()
                executor.add_node(node)
                deadline = calibration.time.monotonic() + 12.0
                while node.restored_cameras != {'front'} and calibration.time.monotonic() < deadline:
                    executor.spin_once(timeout_sec=0.1)
                self.assertEqual(node.restored_cameras, {'front'}, 'saved calibration did not restore')
                self.assertFalse(node.camera_clouds)
                self.assertIsNone(node.latest_lidar)
                client = node.create_client(GetParameters, '/robot_state_publisher/get_parameters')
                self.assertTrue(client.wait_for_service(timeout_sec=3.0))
                request = client.call_async(GetParameters.Request(names=['robot_description']))
                executor.spin_until_future_complete(request, timeout_sec=3.0)
                self.assertTrue(request.done())
                restored = calibration.calibrated_camera_mounts(request.result().values[0].string_value, TEST_CONFIG)
                np.testing.assert_allclose(restored['front'], mount, atol=1e-10)
                self.assertEqual(path.read_text(), saved)
            finally:
                if executor is not None:
                    executor.shutdown()
                if node is not None:
                    node.destroy_node()
                calibration.rclpy.try_shutdown()
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
