# Connect ROS sensor streams to the registration solver and its outputs.
#
# This module orchestrates the full live calibration loop in ROS 2:
#   1. Subscribe to LiDAR clouds, one or more depth camera clouds, plus optional
#      IMU, camera floor-plane, and `robot_description` topics.
#   2. On a periodic timer (`calibration_tick`), snapshot the latest messages,
#      check freshness and timestamp sync, decode/crop/filter each cloud, and
#      publish colored RViz inspection clouds.
#   3. For each usable camera (`calibrate`), run either:
#        - Global search (FPFH + RANSAC + ICP + multi-scan confirmation) when no
#          accepted pose exists yet, frames changed, or ICP failed repeatedly; or
#        - Cached ICP refinement seeded by the accepted pose and bounded against
#          long-term drift using `camera_anchors`.
#   4. Commit accepted poses atomically to `extrinsics_file` YAML, and (when
#      `apply_urdf: true`) push updated joint origins to `robot_state_publisher`
#      and save `output_urdf` so future runs can restore them on startup.

# Author: Khoa Nguyen
# Email: minhkhoa.ee@outlook.com
# Copyright: 2021, Nova UTD
# License: MIT License

import time
import xml.etree.ElementTree as ET
from collections import deque
from pathlib import Path
from threading import Lock

import numpy as np
import open3d as o3d
import rclpy
from geometry_msgs.msg import PoseStamped
from rcl_interfaces.srv import SetParameters
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Imu, PointCloud2
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener

from .algorithms import (
    confirm_initial_pose, estimate_initial_pose, pose_difference, prepare_fpfh,
    register_camera,
)
from .clouds import (
    crop_calibration_cloud, lidar_up_from_imu, pack_registered_cloud,
    point_cloud_from_message, remove_lidar_ground, remove_wall_patches,
    remove_camera_ground, up_in_cloud_frame,
)
from .config import load_registration_config
from .diagnostics import (
    cloud_diagnostics, cloud_processing_failure_diagnostics,
    cloud_summary_unavailable_diagnostics, icp_quality_diagnostics,
    lidar_ground_diagnostics, log_fpfh_diagnostics, log_fpfh_preparation_started,
    log_lidar_fpfh_preparation_time, ransac_quality_diagnostics,
    wall_filter_diagnostics, camera_ground_diagnostics,
)
from .mounts import (
    calibrated_camera_mounts, camera_mount_matrix, mount_frame_transforms,
    save_calibrated_urdf, save_extrinsics, update_camera_joints,
)
from .timing import matching_floor_plane, pair_error
from .transforms import transform_matrix

# Sentinel distinguishing "caller did not pass a pre-snapshotted floor plane"
# from "a snapshot lookup happened and returned None (no matching plane yet)".
_FLOOR_PLANE_UNSET = object()


class LidarCameraRegistration(Node):
    # Prepare synchronized cloud pairs and commit accepted camera poses.

    def __init__(self):
        super().__init__("lidar_camera_registration")
        # Load and strictly validate the entire ROS parameter profile upfront
        # before opening any subscriptions or publishers.
        self.config = load_registration_config(self)

        # Put sensor callbacks, URDF updates, and the heavy registration timer
        # into separate MutuallyExclusiveCallbackGroups so the MultiThreadedExecutor
        # keeps receiving fresh LiDAR/camera/IMU messages while a slow FPFH/RANSAC
        # pass runs—while guaranteeing at most one calibration pass runs at a time.
        self.camera_group = MutuallyExclusiveCallbackGroup()
        self.lidar_group = MutuallyExclusiveCallbackGroup()
        self.calibration_group = MutuallyExclusiveCallbackGroup()
        self.description_group = MutuallyExclusiveCallbackGroup()

        # Lock discipline: grab a lock only long enough to copy references or
        # update dicts, then release it before running Open3D math or ROS I/O.
        self.data_lock = Lock()  # Protects incoming sensor messages and receipt times.
        self.state_lock = Lock()  # Protects poses, confirmations, failure counters, and URDF state.

        # Latest sensor snapshots buffered by subscriber callbacks.
        self.latest_lidar = None  # (PointCloud2 message, local monotonic receipt time)
        self.imu_samples = deque(maxlen=512)  # Short history of (Imu message, receipt time) for stationary gravity.
        self.camera_clouds = {}  # camera_name -> (PointCloud2 message, local receipt time)
        # Small ring buffer per camera so floor-plane and depth-cloud messages
        # arriving slightly out of order can still be matched by exact stamp.
        self.floor_planes = {name: deque(maxlen=64) for name in self.config.cameras}

        # Per-camera calibration lifecycle state:
        #   pending_candidates -> (N consistent global scans) -> camera_poses & camera_anchors
        #   -> periodic ICP -> (max_icp_failures) -> retry_global -> fresh global search
        self.camera_poses = {}  # name -> (lidar_frame, camera_frame, 4x4 camera_to_lidar)
        self.camera_anchors = {}  # First accepted global pose per camera; bounds long-term ICP drift.
        self.pending_candidates = {}  # Global estimates awaiting N/N multi-scan confirmation.
        self.camera_mounts = {}  # name -> 4x4 camera-body-to-URDF-parent matrix (URDF mode).
        self.camera_failures = {}  # Consecutive periodic ICP failures per camera.
        self.retry_global = set()  # Cameras flagged to drop cached ICP and rerun FPFH/RANSAC.

        # Live URDF parameter-update tracking (only one SetParameters request
        # may be in flight at a time so an older reply cannot clobber a newer fit).
        self.robot_description = None
        self.update_in_flight = False
        self.pending_update = None
        self.update_started = 0.0
        self.next_calibration = 0.0

        self.output_extrinsics = Path(self.config.extrinsics_file).expanduser()
        self.output_urdf = Path(self.config.output_urdf).expanduser() if self.config.apply_urdf else None
        self.saved_camera_mounts = {}  # Mounts loaded from disk (or needing re-apply after RSP restart).
        self.restored_cameras = set()  # Cameras whose mounts were restored and should seed cached poses.
        self.restore_retry_at = 0.0
        if self.config.restore_calibration_on_startup:
            try:
                self.saved_camera_mounts = calibrated_camera_mounts(
                    self.output_urdf.read_text(encoding="utf-8"), self.config)
            except FileNotFoundError:
                pass  # Normal on the very first calibration run for this profile.
            except (OSError, ValueError, ET.ParseError) as exc:
                self.get_logger().error(f"Could not load saved calibration {self.output_urdf}: {exc}")

        # Sensor QoS: depth=1 drops old queued scans so we always calibrate on
        # the freshest geometry. BEST_EFFORT is compatible with both best-effort
        # and reliable sensor drivers in ROS 2.
        latest_scan = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        # Latched QoS for robot_description so this node receives the current
        # URDF immediately even if robot_state_publisher started earlier.
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)

        # Build RViz output topics and verify that after ROS namespace/remapping
        # resolution, no input topic aliases another input or our own outputs
        # (which would create a self-subscription feedback loop).
        prefix = self.config.output_topic_prefix
        overlay_topic = f"{prefix}/registered_points"
        display_topics = {
            name: f"{prefix}/calibration_input/{name}"
            for name in ("lidar", *self.config.cameras)
        }
        input_topics = (self.config.lidar_topic, *(camera.cloud_topic for camera in self.config.cameras.values()))
        resolved_inputs = {self.resolve_topic_name(topic) for topic in input_topics}
        if len(resolved_inputs) != len(input_topics):
            raise ValueError("LiDAR and camera inputs must resolve to distinct cloud topics")
        output_topics = [overlay_topic, *display_topics.values()]
        if resolved_inputs.intersection(self.resolve_topic_name(topic) for topic in output_topics):
            raise ValueError("Cloud input topics must differ from calibration display topics")

        self.registered_pub = self.create_publisher(PointCloud2, overlay_topic, latest_scan)
        self.input_pubs = {name: self.create_publisher(PointCloud2, topic, latest_scan)
                           for name, topic in display_topics.items()}

        # Subscribe to LiDAR (and optional IMU when LiDAR ground filtering is enabled).
        self.create_subscription(
            PointCloud2, self.config.lidar_topic, self.lidar_callback, latest_scan,
            callback_group=self.lidar_group,
        )
        if self.config.lidar_ground_filter_enabled:
            # IMUs typically run at 100-400 Hz; depth=100 avoids dropping samples
            # between callbacks while we collect >= 3 stationary readings.
            imu_qos = QoSProfile(depth=100, reliability=ReliabilityPolicy.BEST_EFFORT)
            self.create_subscription(
                Imu, self.config.lidar_imu_topic, self.imu_callback, imu_qos,
                callback_group=self.lidar_group,
            )

        # Subscribe to each configured camera's depth cloud and optional floor plane.
        floor_qos = QoSProfile(depth=64, reliability=ReliabilityPolicy.BEST_EFFORT)
        for name, camera in self.config.cameras.items():
            self.create_subscription(
                PointCloud2, camera.cloud_topic, lambda msg, n=name: self.camera_callback(n, msg),
                latest_scan, callback_group=self.camera_group,
            )
            if self.config.ground_filter_enabled and camera.floor_plane_topic:
                self.create_subscription(
                    PoseStamped, camera.floor_plane_topic,
                    lambda msg, n=name: self.floor_callback(n, msg), floor_qos,
                    callback_group=self.camera_group,
                )

        # In URDF mode, watch `robot_description` and connect to
        # `robot_state_publisher/set_parameters` to push calibrated joint origins.
        self.description_client = None
        if self.config.apply_urdf:
            self.create_subscription(
                String, self.config.robot_description_topic, self.description_callback, latched,
                callback_group=self.description_group,
            )
            self.description_client = self.create_client(
                SetParameters, self.config.robot_state_publisher_service,
                callback_group=self.description_group,
            )

        # TF supplies known internal frame relationships (e.g., lidar -> base_link,
        # optical -> body_frame) for crops, filters, and URDF mount composition.
        # `spin_thread=False` lets our existing MultiThreadedExecutor drive TF callbacks.
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self, spin_thread=False)

        # Wake every 0.5 s so startup restore and URDF timeout checks stay
        # responsive; `calibration_tick` still enforces `calibration_interval_s`.
        self.create_timer(0.5, self.calibration_tick, callback_group=self.calibration_group)
        self.get_logger().info(
            f"LiDAR and camera registration started for {', '.join(self.config.cameras)}. "
            f"Camera floor filter: {self.config.ground_filter_enabled}, "
            f"LiDAR ground filter: {self.config.lidar_ground_filter_enabled}, "
            f"wall filter: {self.config.wall_filter_enabled}, "
            f"min fitness (RANSAC {self.config.ransac_min_fitness:.2f}, "
            f"ICP {self.config.icp_min_fitness:.2f}), "
            f"RANSAC max distance: {self.config.ransac_max_distance_m:.2f} m, "
            f"pose confirmation: {self.config.initial_pose_confirmation_enabled}.")

    def description_callback(self, msg):
        # Cache the latest live URDF and detect if robot_state_publisher reset it.
        #
        # If `robot_state_publisher` crashes and restarts with its uncalibrated
        # base URDF, this callback notices that our accepted `camera_mounts` are
        # no longer present in `msg.data` and queues them for automatic restore.
        # msg: std_msgs/String whose .data holds the expanded robot_description XML.
        with self.state_lock:
            self.robot_description = msg.data
            if self.camera_mounts and not self.update_in_flight:
                try:
                    current = calibrated_camera_mounts(msg.data, self.config, names=self.camera_mounts)
                except (ValueError, ET.ParseError):
                    return  # The normal update path will report an invalid live model.
                # Queue any accepted mount that disappeared or reverted to a different pose.
                missing = {name: mount.copy() for name, mount in self.camera_mounts.items()
                           if name not in current or not np.allclose(mount, current[name], atol=1e-8)}
                if missing:
                    self.saved_camera_mounts.update(missing)
                    self.restore_retry_at = 0.0

    def restore_saved_calibration(self):
        # Merge saved camera mounts into the live URDF on `robot_state_publisher`.
        #
        # Runs before new calibration passes whenever `saved_camera_mounts` is
        # non-empty (either right after startup with `restore_calibration_on_startup`,
        # or after `robot_state_publisher` restarts with an uncalibrated URDF).
        now = time.monotonic()
        with self.state_lock:
            if not self.saved_camera_mounts or self.update_in_flight or now < self.restore_retry_at:
                return
            description = self.robot_description
            if not description or not self.description_client.service_is_ready():
                self.get_logger().warning("Waiting for vehicle robot_description to restore saved calibration.",
                                          throttle_duration_sec=30.0)
                return
            mounts = {name: matrix.copy() for name, matrix in self.saved_camera_mounts.items()}
            # Space retries 2 s apart if the service rejects or errors out.
            self.restore_retry_at = now + 2.0
            self.update_in_flight = True
            self.update_started = now
        try:
            # Rewrite only the saved camera joints in the current live URDF.
            description = update_camera_joints(description, mounts, self.config)
            request = SetParameters.Request()
            request.parameters = [Parameter("robot_description", Parameter.Type.STRING,
                                            description).to_parameter_msg()]
            future = self.description_client.call_async(request)
            with self.state_lock:
                self.pending_update = future
            future.add_done_callback(lambda result: self.restore_update_done(result, description, mounts))
        except Exception as exc:
            with self.state_lock:
                self.update_in_flight = False
                self.pending_update = None
            self.get_logger().error(f"Could not restore saved calibration; will retry: {exc}")

    def restore_update_done(self, future, description, mounts):
        # Handle `robot_state_publisher`'s reply to a calibration restore request.
        with self.state_lock:
            if self.pending_update is not future:
                return  # Ignore stale/timed-out responses.
        try:
            result = future.result()
            if len(result.results) != 1 or not result.results[0].successful:
                reason = result.results[0].reason if result.results else "no parameter result"
                raise RuntimeError(reason)
            with self.state_lock:
                self.robot_description = description
                self.camera_mounts.update(mounts)
                # Mark these cameras so `camera_callback` can seed their cached
                # cloud-to-cloud poses as soon as sensor clouds and TFs arrive.
                self.restored_cameras.update(mounts)
                self.saved_camera_mounts.clear()
                self.next_calibration = 0.0  # Allow immediate calibration/overlay refresh.
            self.get_logger().info("Restored saved camera calibration: " + ", ".join(mounts))
        except Exception as exc:
            self.get_logger().error(f"Vehicle rejected saved calibration; will retry: {exc}")
        finally:
            with self.state_lock:
                self.pending_update = None
                self.update_in_flight = False

    def seed_restored_pose(self, name, msg):
        # Recover the cloud-to-cloud pose from a restored URDF body-to-parent mount.
        #
        # When a saved URDF mount is restored at startup, we know `parent_from_body`
        # but still need `lidar_from_camera_cloud` to seed ICP and draw the RViz
        # overlay without running a full FPFH/RANSAC global search. Inverting the
        # two known internal TF links recovers it as soon as both clouds exist.
        with self.data_lock:
            lidar = self.latest_lidar
        if lidar is None:
            return
        frames = (lidar[0].header.frame_id, msg.header.frame_id)
        with self.state_lock:
            cached = self.camera_poses.get(name)
            mount = self.camera_mounts.get(name)
            if mount is None or (cached is not None and cached[:2] == frames):
                return
            mount = mount.copy()
        try:
            parent_from_lidar, camera_cloud_from_body = mount_frame_transforms(
                self.tf_buffer, *frames, self.config.cameras[name])
            # Exact inverse of `camera_mount_matrix`:
            #   mount = parent_from_lidar @ pose @ camera_cloud_from_body
            #   pose  = inv(parent_from_lidar) @ mount @ inv(camera_cloud_from_body)
            # Read right to left: camera cloud -> body -> joint parent -> LiDAR cloud.
            pose = np.linalg.inv(parent_from_lidar) @ mount @ np.linalg.inv(camera_cloud_from_body)
        except TransformException:
            return  # Sensor drivers may still be bringing up their internal static TFs.
        except (ValueError, np.linalg.LinAlgError) as exc:
            self.get_logger().warning(f"Could not restore {name} cloud transform: {exc}",
                                      throttle_duration_sec=30.0)
            return
        with self.state_lock:
            # Guard against a race: only seed if no newer calibration replaced `mount`.
            if np.array_equal(self.camera_mounts.get(name), mount):
                self.camera_poses[name] = (*frames, pose)
                self.camera_anchors[name] = (*frames, pose.copy())

    def camera_callback(self, camera_name, cloud_message):
        # Store the newest depth cloud for `camera_name` with local receipt time.
        with self.data_lock:
            self.camera_clouds[camera_name] = (cloud_message, time.monotonic())
        # For cameras restored from a saved URDF, seed their cloud-to-cloud pose
        # once both camera and LiDAR frames are known.
        if camera_name in getattr(self, "restored_cameras", ()):
            self.seed_restored_pose(camera_name, cloud_message)

    def floor_callback(self, camera_name, floor_plane_message):
        # Append a camera floor-plane estimate to its timestamp-matched ring buffer.
        with self.data_lock:
            self.floor_planes[camera_name].append(floor_plane_message)

    def lidar_callback(self, lidar_message):
        # Store the newest LiDAR PointCloud2 with its local receipt timestamp.
        with self.data_lock:
            self.latest_lidar = (lidar_message, time.monotonic())

    def imu_callback(self, imu_message):
        # Append a LiDAR IMU packet to the bounded history for stationary gravity estimation.
        with self.data_lock:
            self.imu_samples.append((imu_message, time.monotonic()))

    def prepare_calibration_input(self, sensor_name, cloud_message, floor_plane=_FLOOR_PLANE_UNSET):
        # Convert one raw PointCloud2 into a `(matching_cloud, display_cloud)` pair.
        #
        # Preprocessing pipeline for one sensor:
        #   1. Decode finite XYZ points in the message's native frame.
        #   2. Optional axis-aligned crop in `reference_frame` (LiDAR) or `body_frame` (camera).
        #   3. Optional ground removal (IMU-assisted plane fit for LiDAR; driver
        #      floor-plane PoseStamped for cameras).
        #   4. Voxel downsample at `icp_voxel_size_m` to produce `matching_cloud`.
        #   5. Optional tall vertical wall-patch removal on `matching_cloud`.
        #   6. Publish `<prefix>/calibration_input/<sensor_name>` for RViz debugging.
        #
        # Both returned clouds stay in the original sensor frame. When wall
        # filtering is off, `display_cloud` keeps full pre-voxel point detail.
        started_monotonic_s = time.monotonic()
        imu_samples = ()
        if sensor_name == "lidar" and self.config.lidar_ground_filter_enabled:
            with self.data_lock:
                imu_samples = tuple(self.imu_samples)

        full_resolution_cloud = point_cloud_from_message(cloud_message)
        valid_count = len(full_resolution_cloud.points)
        cloud_frame = cloud_message.header.frame_id
        camera = self.config.cameras.get(sensor_name)

        # Select the crop frame and bounds for either LiDAR or this specific camera.
        # Empty reference/body frames fall back to the cloud's own `header.frame_id`.
        if camera is None:
            crop_reference_frame = self.config.reference_frame or cloud_frame
            crop_enabled = self.config.lidar_crop_enabled
            crop_min_m, crop_max_m = self.config.lidar_box_min_m, self.config.lidar_box_max_m
        else:
            crop_reference_frame = camera.body_frame or cloud_frame
            crop_enabled = camera.crop_enabled
            crop_min_m, crop_max_m = camera.box_min_m, camera.box_max_m

        try:
            if not cloud_frame:
                raise ValueError("cloud is missing a frame ID")
            if crop_enabled:
                full_resolution_cloud = crop_calibration_cloud(
                    full_resolution_cloud, self.tf_buffer, cloud_frame,
                    crop_reference_frame, crop_min_m, crop_max_m,
                )
            cropped_count = len(full_resolution_cloud.points)

            # Ground filtering runs BEFORE voxel downsampling so the full point
            # density helps separate road/floor points cleanly from low objects.
            if sensor_name == "lidar" and self.config.lidar_ground_filter_enabled:
                up_in_reference, imu_sample_count = lidar_up_from_imu(
                    imu_samples, cloud_message.header, self.tf_buffer, started_monotonic_s, self.config,
                )
                (
                    full_resolution_cloud, ground_points_removed, ground_plane_inlier_count,
                    ground_height_m, ground_tilt_deg,
                ) = remove_lidar_ground(
                    full_resolution_cloud, cloud_message.header.frame_id,
                    self.tf_buffer, up_in_reference, self.config,
                )
                if self.config.cloud_diagnostics_enabled:
                    self.get_logger().info(lidar_ground_diagnostics(
                        cropped_count, ground_points_removed, len(full_resolution_cloud.points),
                        ground_plane_inlier_count, ground_height_m, ground_tilt_deg,
                        imu_sample_count, self.config.lidar_ground_distance_tolerance_m))
            elif camera is not None and self.config.ground_filter_enabled and camera.floor_plane_topic:
                if floor_plane is _FLOOR_PLANE_UNSET:
                    with self.data_lock:
                        floor_plane = matching_floor_plane(
                            self.floor_planes[sensor_name], cloud_message.header.stamp,
                        )
                full_resolution_cloud, ground_points_removed = remove_camera_ground(
                    full_resolution_cloud, cloud_message.header, floor_plane, self.config.ground_distance_tolerance_m)
                if self.config.cloud_diagnostics_enabled:
                    self.get_logger().info(camera_ground_diagnostics(
                        sensor_name, cropped_count, ground_points_removed, len(full_resolution_cloud.points),
                        self.config.ground_distance_tolerance_m))

            # Downsample to ICP resolution; wall detection runs on this cloud
            # because planar-patch detection is much faster and cleaner on uniform voxels.
            matching_cloud = full_resolution_cloud.voxel_down_sample(self.config.icp_voxel_size_m)
            voxel_count = len(matching_cloud.points)
            wall_count, wall_points_removed = None, 0
            if self.config.wall_filter_enabled:
                up_in_sensor_frame = up_in_cloud_frame(
                    self.tf_buffer, cloud_message.header.frame_id, crop_reference_frame,
                )
                matching_cloud, wall_count, wall_points_removed = remove_wall_patches(
                    matching_cloud, up_in_sensor_frame, self.config,
                )
                self.get_logger().debug(wall_filter_diagnostics(
                    sensor_name, wall_count, wall_points_removed, len(matching_cloud.points),
                    time.monotonic() - started_monotonic_s))
        except Exception as exc:
            if self.config.cloud_diagnostics_enabled:
                self.get_logger().info(cloud_processing_failure_diagnostics(sensor_name, cloud_message, valid_count, exc))
            raise

        if self.config.cloud_diagnostics_enabled:
            try:
                self.get_logger().info(cloud_diagnostics(
                    sensor_name, cloud_message, valid_count, cropped_count, voxel_count,
                    matching_cloud, wall_count, wall_points_removed))
            except Exception as exc:
                self.get_logger().info(cloud_summary_unavailable_diagnostics(sensor_name, exc))

        # Publish the sensor's prepared cloud in its own native frame so operators
        # can inspect crops and filters in RViz even before any pose is accepted.
        display_cloud = matching_cloud if self.config.wall_filter_enabled else full_resolution_cloud
        self.input_pubs[sensor_name].publish(
            pack_registered_cloud([(sensor_name, display_cloud)], cloud_message.header, self.config),
        )
        return matching_cloud, display_cloud

    def publish_registered_inputs(self, header, lidar, cameras, reasons, poses):
        # Publish the combined LiDAR + accepted-camera overlay in the LiDAR frame.
        #
        # Only cameras with a usable current cloud AND an already-accepted pose
        # for the exact `(lidar_frame, camera_frame)` pair are included. When no
        # camera qualifies (e.g., before acceptance or when a stream goes stale),
        # an empty cloud is published to clear old points from RViz.
        registered = []
        if lidar is not None:
            for name, (msg, cloud) in cameras.items():
                cached = poses.get(name)
                if reasons.get(name) or cached is None or cached[:2] != (header.frame_id, msg.header.frame_id):
                    continue
                # Transform a copy so the original camera display cloud stays untouched.
                camera = o3d.geometry.PointCloud(cloud)
                camera.transform(cached[2])
                registered.append((name, camera))
        clouds = [("lidar", lidar), *registered] if registered else []
        if self.config.visualization_voxel_size_m > 0:
            clouds = [(name, cloud.voxel_down_sample(self.config.visualization_voxel_size_m))
                      for name, cloud in clouds]
        self.registered_pub.publish(pack_registered_cloud(clouds, header, self.config))

    def calibration_tick(self):
        # Periodic timer entrypoint: snapshot sensors, preprocess, visualize, and calibrate.
        # Finish restoring saved URDF mounts (or recovering from a
        # robot_state_publisher restart) before fitting any new poses.
        if getattr(self, "saved_camera_mounts", None):
            self.restore_saved_calibration()
            return

        # Enforce `calibration_interval_s` even though the timer wakes every 0.5 s.
        now_monotonic_s = time.monotonic()
        if now_monotonic_s < self.next_calibration:
            return
        self.next_calibration = now_monotonic_s + self.config.calibration_interval_s

        # Snapshot incoming message references and calibration state under short
        # locks, then release both locks so live callbacks keep updating while
        # Open3D runs.
        with self.data_lock:
            lidar_sample = self.latest_lidar
            # Each snapshot entry is (PointCloud2 message, local monotonic receipt time).
            camera_samples = self.camera_clouds.copy()
            # Pair each camera snapshot with its exact-timestamp floor plane now,
            # before newer incoming frames can evict it from the 64-entry deque.
            floor_planes_by_camera = {}
            if self.config.ground_filter_enabled:
                for camera_name, (camera_message, _) in camera_samples.items():
                    if self.config.cameras[camera_name].floor_plane_topic:
                        floor_planes_by_camera[camera_name] = matching_floor_plane(
                            self.floor_planes[camera_name], camera_message.header.stamp,
                        )
        with self.state_lock:
            robot_description = self.robot_description
            cached_camera_poses = self.camera_poses.copy()
            accepted_camera_mounts = self.camera_mounts.copy()
            cameras_needing_global_search = self.retry_global.copy()
            urdf_update_in_flight = self.update_in_flight
            pending_urdf_update = self.pending_update
            urdf_update_started_s = self.update_started

        lidar_message = lidar_sample[0] if lidar_sample else None
        lidar_matching_cloud = None
        lidar_display_cloud = None
        prepared_camera_clouds = {}
        camera_displays = {}
        input_errors_by_camera = {}
        lidar_input_failed = False

        # Step 1: Prepare the LiDAR cloud if fresh (`lidar_sample[1]` is local
        # receipt time in seconds). Publishing an empty display cloud on failure
        # or staleness prevents frozen ghost geometry from lingering in RViz.
        if lidar_sample and now_monotonic_s - lidar_sample[1] <= self.config.max_cloud_age_s:
            try:
                lidar_matching_cloud, lidar_display_cloud = self.prepare_calibration_input(
                    "lidar", lidar_message,
                )
            except Exception as exc:
                self.input_pubs["lidar"].publish(pack_registered_cloud([], lidar_message.header, self.config))
                lidar_input_failed = True
                self.get_logger().warning(f"LiDAR calibration input failed: {exc}",
                                          throttle_duration_sec=30.0)
        elif lidar_message:
            self.input_pubs["lidar"].publish(pack_registered_cloud([], lidar_message.header, self.config))

        # Step 2: Prepare every fresh camera cloud before running RANSAC so all
        # camera RViz inspection topics update promptly even if one camera's
        # global search takes several seconds.
        for camera_name, camera_sample in camera_samples.items():
            camera_message, received_monotonic_s = camera_sample
            if now_monotonic_s - received_monotonic_s > self.config.max_cloud_age_s:
                self.input_pubs[camera_name].publish(pack_registered_cloud([], camera_message.header, self.config))
                continue
            try:
                camera_matching_cloud, camera_display_cloud = self.prepare_calibration_input(
                    camera_name, camera_message, floor_planes_by_camera.get(camera_name),
                )
                prepared_camera_clouds[camera_name] = (camera_message, camera_matching_cloud)
                camera_displays[camera_name] = (camera_message, camera_display_cloud)
            except Exception as exc:
                self.input_pubs[camera_name].publish(pack_registered_cloud([], camera_message.header, self.config))
                input_errors_by_camera[camera_name] = f"calibration input failed: {exc}"

        # Step 3: Validate each camera independently against the LiDAR scan
        # (freshness, timestamp sync, preprocessing success, and min_points).
        # One stale or occluded camera never blocks calibration of the others.
        rejection_reasons = {
            camera_name: pair_error(
                lidar_message, camera_samples.get(camera_name), now_monotonic_s, self.config,
            ) if lidar_matching_cloud is not None else "no usable LiDAR cloud"
            for camera_name in self.config.cameras
        }
        rejection_reasons.update(input_errors_by_camera)
        for camera_name, (_, camera_matching_cloud) in prepared_camera_clouds.items():
            if not rejection_reasons[camera_name] and len(camera_matching_cloud.points) < self.config.min_points:
                rejection_reasons[camera_name] = (
                    f"too few camera points after filtering ({len(camera_matching_cloud.points)})"
                )
        usable_camera_clouds = {
            camera_name: prepared_camera_clouds[camera_name]
            for camera_name in prepared_camera_clouds if not rejection_reasons[camera_name]
        }

        # Step 4: Refresh the combined RViz overlay using previously accepted poses.
        if lidar_message:
            try:
                self.publish_registered_inputs(
                    lidar_message.header, lidar_display_cloud, camera_displays,
                    rejection_reasons, cached_camera_poses,
                )
            except Exception as exc:
                self.get_logger().error(f"Could not publish registration overlay: {exc}")

        # Step 5: Never overlap URDF SetParameters requests; wait for the
        # in-flight request to finish or expire (30 s or 3x interval) before starting another.
        if urdf_update_in_flight:
            if now_monotonic_s - urdf_update_started_s <= max(30.0, 3 * self.config.calibration_interval_s):
                return

            # Recheck under state_lock in case the response completed just now.
            expired = False
            with self.state_lock:
                if self.update_in_flight and self.pending_update is pending_urdf_update:
                    self.pending_update = None
                    self.update_in_flight = False
                    expired = True
            if expired:
                if pending_urdf_update is not None:
                    pending_urdf_update.cancel()
                self.get_logger().warning("URDF update timed out waiting for robot_state_publisher; will retry on the next pass.")
            return

        # Step 6: Check global prerequisites before calling the registration solver.
        if lidar_matching_cloud is None:
            if not lidar_input_failed:
                self.get_logger().warning(f"Waiting for a fresh LiDAR point cloud on {self.config.lidar_topic}.",
                                          throttle_duration_sec=30.0)
            return
        if len(lidar_matching_cloud.points) < self.config.min_points:
            self.get_logger().warning(f"Too few LiDAR points after filtering ({len(lidar_matching_cloud.points)} remaining) — skipping calibration pass.",
                                      throttle_duration_sec=30.0)
            return
        if not usable_camera_clouds:
            details = "; ".join(
                f"{camera_name}: {rejection_reasons[camera_name]}"
                for camera_name in self.config.cameras if rejection_reasons[camera_name] != "no cloud"
            )
            message = "Waiting for camera clouds" + (f": {details}" if details else "")
            self.get_logger().warning(message, throttle_duration_sec=30.0)
            return

        # In URDF mode, wait until we have the current robot_description XML
        # and robot_state_publisher's parameter service is reachable.
        if (self.config.apply_urdf
                and (not robot_description or not self.description_client.service_is_ready())):
            self.get_logger().warning("Waiting for robot_description and robot state publisher parameter service.",
                                      throttle_duration_sec=30.0)
            return

        try:
            self.calibrate(
                lidar_matching_cloud, lidar_message.header, usable_camera_clouds,
                rejection_reasons, cached_camera_poses, accepted_camera_mounts,
                cameras_needing_global_search, robot_description,
            )
        except Exception as exc:
            # Log and continue; a later timer tick will try again on fresh clouds.
            self.get_logger().error(f"Calibration failed: {exc}")

    def calibrate(self, lidar, header, cameras, reasons, poses, previous_mounts, retry_global, description):
        # Estimate, validate, confirm, and commit poses for all usable cameras.
        #
        # Parameters:
        #   lidar: fixed, downsampled reference Open3D PointCloud.
        #   header: ROS Header of the LiDAR scan (provides target frame_id and stamp).
        #   cameras: dict of `name -> (camera_PointCloud2, prepared_Open3D_cloud)`.
        #   reasons: per-camera rejection reasons from earlier checks.
        #   poses: snapshot of accepted `name -> (lidar_frame, camera_frame, 4x4 matrix)`.
        #   previous_mounts: snapshot of accepted URDF mounts (preserved across updates).
        #   retry_global: cameras flagged to run a fresh FPFH/RANSAC global search.
        #   description: current expanded URDF XML string (used when `apply_urdf: true`).
        lidar_features = None  # Lazily computed once and shared across all global-search cameras.
        updated = {}
        mounts = {}
        confirmed_names = set()
        skipped = []
        log_quality = (self.get_logger().info if self.config.cloud_diagnostics_enabled
                       else self.get_logger().debug)

        def global_failure(name, frames, reason):
            # A failed global search is *not* a conflicting pose; keep any valid
            # confirmations already collected so a brief occlusion does not erase 1/3.
            with self.state_lock:
                previous = self.pending_candidates.get(name)
                count = (len(previous["poses"])
                         if previous is not None and previous["frames"] == frames else 0)
            if count:
                reason += f"; keeping {count}/{self.config.initial_pose_confirmations} confirmations"
            return reason

        for name in self.config.cameras:
            if name not in cameras:
                # Don't spam warnings for cameras that haven't published at all yet.
                if reasons[name] != "no cloud":
                    skipped.append(f"{name}: {reasons[name]}")
                continue
            msg, camera = cameras[name]
            frames = (header.frame_id, msg.header.frame_id)
            cached = poses.get(name)
            try:
                # Choose between blind global search (first calibration, changed
                # frame IDs, or recovery after repeated ICP failures) vs fast
                # local ICP seeded from the last accepted pose.
                global_search = cached is None or cached[:2] != frames or name in retry_global
                if global_search:
                    # If either sensor switched frame_id, discard any pending
                    # confirmations computed for the old frame pair.
                    with self.state_lock:
                        previous = self.pending_candidates.get(name)
                        if previous is not None and previous["frames"] != frames:
                            self.pending_candidates.pop(name)
                    # Compute LiDAR FPFH descriptors once and reuse for all cameras in this pass.
                    if lidar_features is None:
                        started = time.monotonic()
                        log_fpfh_preparation_started(self.get_logger(), "lidar")
                        lidar_features = prepare_fpfh(lidar, self.config)
                        if self.config.cloud_diagnostics_enabled:
                            reason = ("not computed: too few points after FPFH downsampling"
                                      if lidar_features[0] is None else None)
                            log_fpfh_diagnostics(self.get_logger(), "lidar", lidar_features[1], reason)
                        log_lidar_fpfh_preparation_time(self.get_logger(), time.monotonic() - started)
                    # Purely targetless/prior-free: no URDF guess enters FPFH/RANSAC.
                    metrics = {}
                    started = time.monotonic()
                    log_fpfh_preparation_started(self.get_logger(), name)
                    report_features = None
                    if self.config.cloud_diagnostics_enabled:
                        report_features = lambda features, why: log_fpfh_diagnostics(
                            self.get_logger(), name, features, why)
                    initial_pose, reason = estimate_initial_pose(
                        camera, lidar_features, self.config, metrics, report_features)
                    if metrics:
                        log_quality(ransac_quality_diagnostics(
                            name, metrics, self.config, time.monotonic() - started))
                    if initial_pose is None:
                        skipped.append(f"{name}: {global_failure(name, frames, reason)}")
                        continue
                else:
                    # Already calibrated for these frames: seed ICP with the cached pose.
                    initial_pose = cached[2]

                # Refine the guess with fine-voxel ICP and check fitness/RMSE/bounds.
                metrics = {}
                pose, reason = register_camera(camera, lidar, initial_pose, self.config, metrics)
                if metrics:
                    log_quality(icp_quality_diagnostics(name, metrics, self.config))

                # Drift anchor check (periodic ICP mode only): even if every
                # single ICP step is tiny (e.g., +1 cm per pass), comparing
                # against the original accepted global anchor prevents gradual
                # walk-off over hours of runtime.
                if pose is not None and not global_search:
                    with self.state_lock:
                        anchor = self.camera_anchors.get(name)
                    if anchor is not None and anchor[:2] == frames:
                        translation, angle = pose_difference(pose, anchor[2])
                        if (translation > self.config.pose_agreement_translation_m
                                or angle > self.config.pose_agreement_rotation_deg):
                            pose = None
                            reason = f"ICP drift from confirmed pose too large ({translation:.2f} m, {angle:.1f} deg)"

                if pose is None:
                    if global_search:
                        reason = global_failure(name, frames, reason)
                    else:
                        # Count consecutive periodic ICP failures; once they hit
                        # `max_icp_failures`, trigger a fresh global FPFH/RANSAC search.
                        with self.state_lock:
                            failures = self.camera_failures.get(name, 0) + 1
                            self.camera_failures[name] = failures
                            if failures >= self.config.max_icp_failures:
                                self.retry_global.add(name)
                                reason += "; next attempt will retry FPFH/RANSAC"
                    skipped.append(f"{name}: {reason}")
                    continue

                if global_search and self.config.initial_pose_confirmation_enabled:
                    # RANSAC is randomized: require N fresh, distinct scan pairs
                    # to agree before accepting and publishing a new global pose.
                    with self.state_lock:
                        confirmed, reason = confirm_initial_pose(
                            self.pending_candidates, name, frames, pose,
                            header.stamp, msg.header.stamp, self.config)
                    if not confirmed:
                        skipped.append(f"{name}: {reason}")
                        continue

                with self.state_lock:
                    self.camera_failures.pop(name, None)  # ICP succeeded; reset failure streak.

                if self.config.apply_urdf:
                    # Compose internal sensor TFs to get body-to-URDF-parent mount.
                    mounts[name] = camera_mount_matrix(self.tf_buffer, *frames, self.config.cameras[name], pose)
                updated[name] = (*frames, pose)
                if global_search:
                    confirmed_names.add(name)
            except (TransformException, ValueError) as exc:
                skipped.append(f"{name}: {exc}")
            except Exception as exc:
                skipped.append(f"{name}: registration error: {exc}")

        if skipped:
            self.get_logger().warning("Skipped camera clouds: " + "; ".join(skipped),
                                      throttle_duration_sec=30.0)
        if not updated:
            return

        # Standalone YAML mode: write extrinsics atomically and commit immediately.
        if not self.config.apply_urdf:
            self.save_and_accept_cloud_poses(updated, confirmed_names)
            if confirmed_names:
                self.get_logger().info("Calibrated cameras: " + ", ".join(sorted(confirmed_names)))
            return

        # URDF mode: merge newly updated mounts with all previously accepted
        # mounts so no calibrated camera is lost if the description topic lagged.
        try:
            new_description = update_camera_joints(description, {**previous_mounts, **mounts}, self.config)
        except (ET.ParseError, ValueError) as exc:
            self.get_logger().error(f"Could not update camera joints in robot_description: {exc}")
            return

        request = SetParameters.Request()
        request.parameters = [Parameter("robot_description", Parameter.Type.STRING,
                                        new_description).to_parameter_msg()]
        with self.state_lock:
            self.update_in_flight = True
            self.update_started = time.monotonic()
        try:
            future = self.description_client.call_async(request)
            with self.state_lock:
                self.pending_update = future
            future.add_done_callback(
                lambda result: self.description_update_done(result, new_description, updated, mounts, confirmed_names))
        except Exception as exc:
            with self.state_lock:
                self.update_in_flight = False
                self.pending_update = None
            self.get_logger().error(f"Could not request URDF update: {exc}")

    def accept_camera_poses(self, updated, mounts, confirmed_names):
        # Commit accepted poses/mounts to in-memory state (caller must hold `state_lock`).
        #
        # Updates `camera_poses` and `camera_mounts`, sets `camera_anchors` for
        # newly confirmed global poses (so future ICP stays anchored to them), and
        # clears failure counters, retry flags, and confirmation history.
        self.camera_poses.update(updated)
        self.camera_mounts.update(mounts)
        calibrated = []
        for name, (lidar_frame, camera_frame, pose) in updated.items():
            if name in confirmed_names or name not in self.camera_anchors:
                self.camera_anchors[name] = (lidar_frame, camera_frame, pose.copy())
                calibrated.append(name)
            self.camera_failures.pop(name, None)
            self.retry_global.discard(name)
            self.pending_candidates.pop(name, None)
        return calibrated

    def save_and_accept_cloud_poses(self, updated, confirmed_names):
        # Write the complete YAML extrinsics file *before* marking poses accepted.
        #
        # Saving first ensures that if disk I/O fails, the poses stay unaccepted
        # and will be retried cleanly on the next calibration tick.
        with self.state_lock:
            poses = {**self.camera_poses, **updated}
        save_extrinsics(poses, self.output_extrinsics)
        with self.state_lock:
            self.accept_camera_poses(updated, {}, confirmed_names)

    def persist_live_calibration(self, description):
        # Write both `output_urdf` and `extrinsics_file` after a live URDF update.
        #
        # Because TF is already live on `robot_state_publisher`, each file is saved
        # independently so a permission/path error on one never blocks the other.
        with self.state_lock:
            names = tuple(self.camera_mounts)
            poses = self.camera_poses.copy()
        errors = []
        for path, save, args in (
            (self.output_urdf, save_calibrated_urdf, (description, self.output_urdf, names)),
            (self.output_extrinsics, save_extrinsics, (poses, self.output_extrinsics)),
        ):
            try:
                save(*args)
            except (OSError, ValueError) as exc:
                errors.append(f"{path}: {exc}")
                self.get_logger().error(f"Live URDF updated but could not save {errors[-1]}")
        return ", ".join(errors)

    def description_update_done(self, future, description, updated, mounts, confirmed_names):
        # Finalize a URDF update once `robot_state_publisher` responds.
        # future: pending robot_state_publisher SetParameters response.
        # description: proposed expanded URDF XML string.
        # updated: camera names -> (lidar_frame, camera_frame, camera_to_lidar matrix).
        # mounts: camera names -> proposed camera-body-to-joint-parent matrices.
        # confirmed_names: cameras whose new global pose becomes the drift anchor.
        with self.state_lock:
            if future is not self.pending_update:
                return  # A timed-out request must not overwrite a newer estimate.
        try:
            result = future.result()
            if len(result.results) != 1 or not result.results[0].successful:
                reason = result.results[0].reason if result.results else "no parameter result"
                raise RuntimeError(reason)
            # Only commit the poses for RViz overlay and future ICP seeding
            # AFTER robot_state_publisher confirms it accepted the new URDF.
            with self.state_lock:
                if future is not self.pending_update:
                    return
                self.robot_description = description
                calibrated = self.accept_camera_poses(updated, mounts, confirmed_names)
            self.persist_live_calibration(description)
            if calibrated:
                self.get_logger().info("Calibrated cameras: " + ", ".join(calibrated))
            for name, (lidar_frame, camera_frame, pose) in updated.items():
                self.get_logger().debug(f"{name}: {camera_frame} -> {lidar_frame} camera-to-LiDAR pose:\n"
                                        f"{np.array2string(pose, precision=4)}")
        except Exception as exc:
            self.get_logger().error(f"Vehicle robot_state_publisher rejected calibration: {exc}")
        finally:
            with self.state_lock:
                if self.pending_update is future:
                    self.pending_update = None
                    self.update_in_flight = False


def main(args=None):
    # Entrypoint for the `lidar_camera_registration` ROS 2 executable.
    # args: optional ROS command-line arguments (e.g., --ros-args --params-file ...).
    rclpy.init(args=args)  # Initialize ROS before creating the node.
    node = None
    executor = None
    try:
        node = LidarCameraRegistration()
        # 4 worker threads match the 4 callback groups (camera, LiDAR, URDF,
        # calibration timer) so sensor streams keep updating during slow FPFH/RANSAC.
        executor = MultiThreadedExecutor(num_threads=4)
        executor.add_node(node)
        executor.spin()  # Process sensor messages and timer ticks until shutdown.
    except (KeyboardInterrupt, ExternalShutdownException):
        pass  # Ctrl-C or ROS shutdown should exit cleanly without a traceback.
    finally:
        # Stop executor threads before destroying the node and ROS context.
        if executor is not None:
            executor.shutdown()
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
