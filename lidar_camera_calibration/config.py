# Declare startup parameters and check that a sensor profile is consistent.
#
# In the calibration pipeline, this module is the single source of truth for
# defaults, ROS 2 parameter loading, and startup validation. Catching bad topics,
# frame names, crop boxes, or thresholds here prevents the node from running a
# long 3D registration pass only to fail or write an invalid transform later.

# Author: Khoa Nguyen
# Email: minhkhoa.ee@outlook.com
# Copyright: 2021, Nova UTD
# License: MIT License

import re
from pathlib import Path
from types import MappingProxyType
from typing import Mapping, NamedTuple


class CameraConfig(NamedTuple):
    # Settings for one depth camera and its optional URDF mount.
    #
    # Each entry under `cameras.<name>` in a YAML profile becomes one CameraConfig.
    # The node calibrates every configured camera independently against the shared
    # LiDAR cloud, so a missing or poorly placed camera never blocks the others.
    #
    # `body_frame` selects the crop axes and the child link of a URDF mount.
    # With an empty `body_frame`, cropping falls back to the cloud message's own
    # `header.frame_id` axes.

    # ROS PointCloud2 topic carrying this camera's 3D depth points in meters.
    # Relative names resolve under the launch namespace (e.g., "front/depth/points"
    # becomes "/robot1/front/depth/points"); leading "/" makes the topic global.
    cloud_topic: str = ""

    # Rigidly attached upright link for this camera housing (no leading "/").
    # Used for: (1) axis-aligned cropping in human-friendly axes (+X forward,
    # +Y left, +Z up), (2) defining "up" for the wall filter, and (3) serving as
    # the URDF joint's child link when apply_urdf is True.
    # Example: "camera_front_link". Leave empty if you have no TF tree or URDF.
    body_frame: str = ""

    # URDF link that the camera mount joint attaches to (the joint's parent).
    # If left empty, load_registration_config() defaults this to reference_frame.
    # Example: "base_link" or a sensor-mast link like "camera_bar".
    parent_frame: str = ""

    # Name of an existing fixed or floating joint in the URDF connecting
    # parent_frame -> body_frame. Only required when apply_urdf is True.
    # Once calibrated, the node updates this joint's <origin xyz rpy> and marks
    # it "fixed" so robot_state_publisher broadcasts the new TF.
    # Example: "camera_front_mount".
    mount_joint: str = ""

    # Optional PoseStamped topic describing the ground/floor plane detected by
    # this camera's driver/SDK (position = plane center, local +Z = plane normal,
    # with the exact same header stamp and frame_id as the camera cloud).
    # Used only when ground_filter_enabled is True; leave empty to skip floor
    # removal for this camera. Example: "sensors/front/floor_plane".
    floor_plane_topic: str = ""

    # When True, discard camera points outside [box_min_m, box_max_m] before
    # registration. Helps remove noisy far depth readings or the vehicle's own
    # hood/bumper while preserving original sensor coordinates for matching.
    crop_enabled: bool = False

    # Inclusive lower (x_min, y_min, z_min) corner of the crop box in meters,
    # expressed in body_frame (or the cloud's header.frame_id if body_frame is
    # empty). Note: an optical frame usually uses +Z for forward depth, whereas
    # a ROS body frame uses +X forward.
    # Example (body frame, +X forward): (0.3, -2.0, -1.5)
    # Example (optical frame, +Z forward): (-2.0, -1.5, 0.3)
    box_min_m: tuple = (-5.0, -5.0, -5.0)

    # Inclusive upper (x_max, y_max, z_max) corner of the crop box in meters,
    # in the same frame as box_min_m. Every axis must satisfy min < max.
    # Example (body frame, +X forward): (5.0, 2.0, 1.5)
    box_max_m: tuple = (5.0, 5.0, 5.0)

    # Display color (red, green, blue) with integers 0..255 used when packing
    # this camera's points into the RViz overlay and calibration_input topics.
    # Giving each camera a distinct color makes visual alignment checks obvious
    # in RViz. Example: (40, 160, 255) = sky blue, (50, 220, 80) = green.
    rgb: tuple = (40, 160, 255)


class RegistrationConfig(NamedTuple):
    # Defaults for the ROS node and the standalone registration solver.
    #
    # Because this is an immutable NamedTuple, configuration is loaded and checked
    # once at startup (or overridden via `_replace(...)` in tests and examples)
    # and can be safely read across callback threads without locking.

    # -------------------------------------------------------------------------
    # ROS inputs, result paths, and optional robot model (URDF/TF) integration
    # -------------------------------------------------------------------------

    # ROS PointCloud2 topic for the reference LiDAR scan (XYZ in meters).
    # All cameras are aligned into this LiDAR cloud's coordinate frame.
    # Example: "lidar/points" or "sensors/lidar/points".
    lidar_topic: str = "lidar/points"

    # Optional sensor_msgs/Imu topic rigidly attached to the LiDAR or vehicle.
    # Only needed when lidar_ground_filter_enabled is True: stationary 1 g
    # accelerometer readings tell the ground filter which direction is "up"
    # even on a sloped road. Example: "sensors/lidar/imu".
    lidar_imu_topic: str = ""

    # Upright vehicle TF frame (no leading "/"), typically with +Z pointing up
    # and origin near nominal ground level (e.g., "base_link").
    # Used for: (1) LiDAR crop box axes, (2) default parent_frame for camera
    # URDF joints, (3) LiDAR ground-plane height search around Z = 0, and
    # (4) the "up" axis for the LiDAR wall filter. Leave empty for TF-free use.
    reference_frame: str = ""

    # Base prefix for all RViz visualization topics published by this node:
    #   - <prefix>/registered_points         (LiDAR + accepted cameras overlaid)
    #   - <prefix>/calibration_input/<name>  (filtered input in its native frame)
    # If you customize this, pass the same value as rviz_topic_prefix in launch.
    output_topic_prefix: str = "lidar_camera_calibration"

    # Filesystem path ("~" is expanded) where accepted camera-to-LiDAR 4x4
    # transforms and their source/target frame IDs are atomically saved as YAML.
    # Give each rig or experiment its own file so runs do not overwrite each other.
    # Example: "~/.ros/lidar_camera_calibration/my_rig_extrinsics.yaml".
    extrinsics_file: str = "~/.ros/lidar_camera_calibration/extrinsics.yaml"

    # When False (default), the node only saves camera-to-LiDAR matrices to
    # extrinsics_file and needs no URDF or TF tree.
    # When True, it also composes each result with TF into a body-to-parent
    # joint origin, pushes the updated URDF to robot_state_publisher, and saves
    # the expanded URDF to output_urdf.
    apply_urdf: bool = False

    # Expected <robot name="..."> attribute in the live robot_description XML.
    # Required when apply_urdf is True; prevents accidentally overwriting a
    # different robot's URDF on a shared ROS graph. Example: "example_rig".
    robot_name: str = ""

    # Latched (TRANSIENT_LOCAL) std_msgs/String topic where robot_state_publisher
    # publishes the current expanded URDF XML. Used when apply_urdf is True.
    robot_description_topic: str = "robot_description"

    # SetParameters service on robot_state_publisher used to push the updated
    # "robot_description" XML string so calibrated camera TFs go live immediately.
    robot_state_publisher_service: str = "robot_state_publisher/set_parameters"

    # Filesystem path ("~" is expanded) where the calibrated URDF XML is saved
    # alongside a marker comment listing which camera joints were accepted.
    # Must be a different file from extrinsics_file. Only used if apply_urdf is True.
    output_urdf: str = "~/.ros/lidar_camera_calibration/calibrated.urdf"

    # Minimum time in seconds between automatic calibration passes.
    # Smaller values (e.g., 2.0-5.0 s) collect confirmations faster while parked;
    # larger values (e.g., 10.0 s) reduce CPU load during continuous operation.
    calibration_interval_s: float = 10.0

    # Maximum local age (in seconds, measured with a monotonic clock since this
    # node received a message) before a LiDAR, camera, or IMU message is treated
    # as stale. Prevents calibrating on frozen data if a sensor driver stalls.
    # Example: 2.0 s drops clouds that stopped updating over 2 seconds ago.
    max_cloud_age_s: float = 2.0

    # When True, log per-pass point-survival funnels (raw -> finite -> cropped ->
    # voxel -> matching), FPFH descriptor stats, and RANSAC/ICP scores at INFO
    # level. Helpful when tuning crops and thresholds; set False for quieter logs.
    cloud_diagnostics_enabled: bool = True

    # When True (requires apply_urdf: True), load previously accepted camera
    # mounts from output_urdf on startup and re-apply them to robot_state_publisher
    # so the rig starts calibrated immediately and skips global search until needed.
    restore_calibration_on_startup: bool = False

    # -------------------------------------------------------------------------
    # Cloud preparation: cropping, voxel downsampling, and plane filters
    # -------------------------------------------------------------------------
    # These settings sculpt the raw sensor scans into clean, comparable 3D
    # geometry before registration. A visualization_voxel_size_m of 0.0 keeps
    # all display points passed to the RViz overlay publisher.

    # When True, keep only LiDAR points inside [lidar_box_min_m, lidar_box_max_m]
    # expressed in reference_frame (or the LiDAR's header.frame_id if empty).
    # Focuses matching on the shared region both sensors actually see.
    lidar_crop_enabled: bool = False

    # Inclusive lower (x, y, z) corner in meters for the LiDAR crop box.
    # Example: (-8.0, -5.0, -0.5) keeps up to 8 m behind, 5 m right, 0.5 m below.
    lidar_box_min_m: tuple = (-5.0, -5.0, -5.0)

    # Inclusive upper (x, y, z) corner in meters for the LiDAR crop box.
    # Example: (8.0, 5.0, 4.0) keeps up to 8 m ahead, 5 m left, 4 m above.
    lidar_box_max_m: tuple = (5.0, 5.0, 5.0)

    # Voxel cube edge length (meters) for the fine matching cloud used by ICP
    # (and the optional wall filter). One representative point is kept per cube.
    # Smaller (e.g., 0.05 m) preserves finer detail for higher accuracy; larger
    # (e.g., 0.10 m) runs faster and smooths dense near-range camera noise.
    icp_voxel_size_m: float = 0.10

    # Voxel cube edge length (meters) for the coarser cloud used to compute FPFH
    # shape descriptors and run RANSAC global search. Usually 2x icp_voxel_size_m
    # (e.g., 0.10-0.20 m) so global matching stays fast and captures macro shapes.
    fpfh_voxel_size_m: float = 0.20

    # Optional voxel size (meters) applied only to the RViz registered_points
    # overlay to save bandwidth/GPU. 0.0 disables extra downsampling for display.
    # Example: 0.05 thins a dense overlay to 5 cm cubes without affecting math.
    visualization_voxel_size_m: float = 0.0

    # When True, remove points belonging to each camera's reported floor plane
    # (from cameras.<name>.floor_plane_topic) before voxelization. Removing a
    # large flat floor stops the solver from sliding/spinning along it.
    # Cameras with an empty floor_plane_topic simply skip this step.
    ground_filter_enabled: bool = False

    # Distance threshold (meters) on either side of a camera's floor plane:
    # any camera point within ±ground_distance_tolerance_m is dropped as ground.
    # Example: 0.05 removes points within 5 cm of the detected floor plane.
    ground_distance_tolerance_m: float = 0.05

    # When True, fit the road/ground plane in the LiDAR cloud using IMU gravity
    # as an "up" hint and drop all points on or below that plane. Requires both
    # reference_frame and lidar_imu_topic to be configured.
    lidar_ground_filter_enabled: bool = False

    # Thickness margin (meters) above the fitted LiDAR ground plane: points at
    # signed height <= +tolerance are removed so noisy road returns disappear too.
    # Example: 0.08 clears road points plus up to 8 cm of grazing LiDAR noise.
    lidar_ground_distance_tolerance_m: float = 0.08

    # Vertical search band (±meters around reference_frame Z = 0) used to look
    # for the LiDAR ground plane. Must be large enough to cover the real ground
    # under reference_frame (e.g., 0.30 m if base_link sits near ground level,
    # or 1.50 m if base_link sits 1.2 m above the road).
    lidar_ground_search_height_m: float = 0.30

    # Maximum angle (degrees, < 90) a candidate LiDAR ground plane's normal may
    # tilt away from the IMU-derived up vector. Rejects vertical walls or steep
    # ramps masquerading as ground. Example: 25.0 allows hills up to ~25 deg.
    lidar_ground_max_tilt_deg: float = 25.0

    # Minimum number of voxelized LiDAR points that must lie on a candidate
    # plane before it counts as a reliable ground plane (integer >= 3).
    lidar_ground_min_inliers: int = 50

    # Maximum header-timestamp gap (seconds) between the LiDAR scan and IMU
    # samples used to average the stationary "up" vector.
    # Example: 0.30 uses IMU packets within ±300 ms of the LiDAR scan stamp.
    lidar_imu_max_time_difference_s: float = 0.30

    # When True, detect and remove tall, near-vertical planar wall patches from
    # both LiDAR and camera matching clouds before registration. Requires an
    # upright reference_frame and upright cameras.<name>.body_frame so "vertical"
    # is well-defined. Caution: can remove helpful corner geometry if tuned too
    # aggressively.
    wall_filter_enabled: bool = False

    # Minimum vertical span (meters) of a planar patch before the wall filter
    # treats it as a wall instead of a small object (like a box or bumper).
    # Example: 0.75 removes walls at least 75 cm tall while keeping shorter props.
    wall_min_height_m: float = 0.75

    # Maximum tilt from perfectly vertical (degrees, < 90) for a planar patch to
    # be classified as a wall. A 0-degree wall has its normal perpendicular to
    # "up"; 30.0 allows slightly slanted walls while ignoring floors.
    wall_max_tilt_deg: float = 30.0

    # Minimum half-thickness (meters) along the wall normal used when removing
    # points belonging to a detected wall patch, catching noisy surface points.
    # Example: 0.03 removes points within at least ±3 cm of the wall plane.
    wall_distance_tolerance_m: float = 0.03

    # Extra padding (meters) added around the in-plane edges of each detected
    # wall patch to trim ragged border points where walls meet other surfaces.
    # 0.0 removes only points inside the detected patch box itself.
    wall_edge_margin_m: float = 0.0

    # -------------------------------------------------------------------------
    # Stage 1: Global search (FPFH descriptors + RANSAC)
    # -------------------------------------------------------------------------
    # Global search finds an initial camera-to-LiDAR pose with zero prior guess.
    # Radii and matching distances scale with fpfh_voxel_size_m so changing the
    # coarse voxel size keeps neighborhood proportions consistent.

    # Multiplier for surface normal estimation radius:
    #   fpfh_normal_radius_m = fpfh_voxel_size_m * fpfh_normal_radius_multiplier
    # Example: with fpfh_voxel_size_m = 0.20 and multiplier 2.0, normals fit
    # neighbors within 0.40 m (2 voxels) of each point.
    fpfh_normal_radius_multiplier: float = 2.0

    # Multiplier for the FPFH shape-descriptor neighborhood radius:
    #   fpfh_feature_radius_m = fpfh_voxel_size_m * fpfh_feature_radius_multiplier
    # Must be larger than the normal radius so each histogram captures surrounding
    # surface curvature. Example: 0.20 * 5.0 = 1.00 m neighborhood.
    fpfh_feature_radius_multiplier: float = 5.0

    # Multiplier for the maximum point-to-point distance allowed during RANSAC:
    #   ransac_max_distance_m = fpfh_voxel_size_m * ransac_max_distance_multiplier
    # Example: 0.20 * 1.5 = 0.30 m tolerance when scoring coarse RANSAC poses.
    ransac_max_distance_multiplier: float = 1.5

    # Upper bound on how many 3-point hypotheses RANSAC may test before stopping.
    # Higher values explore more combinations on cluttered scenes at extra CPU cost.
    ransac_max_iterations: int = 100000

    # Early-stopping probability target (0.0 < confidence <= 1.0) for RANSAC.
    # 0.999 lets RANSAC finish early once it is 99.9% confident it has sampled
    # an outlier-free triple of matching points.
    ransac_confidence: float = 0.999

    # Minimum RANSAC fitness (0.0..1.0): fraction of coarse camera points that
    # land within ransac_max_distance_m of a LiDAR point.
    # Example: 0.10 requires at least 10% of the camera's FPFH points to overlap.
    ransac_min_fitness: float = 0.10

    # -------------------------------------------------------------------------
    # Stage 2: Local refinement (ICP) and physical/quality acceptance gates
    # -------------------------------------------------------------------------
    # ICP starts from either the RANSAC guess (first fit) or the previously
    # accepted pose (periodic refinement) and pulls nearby surfaces tightly
    # together. Translation limits are in meters; rotation limits are in degrees.

    # Maximum search distance (meters) when ICP pairs each camera point to its
    # nearest LiDAR point. Should cover the residual error left by RANSAC without
    # pulling unrelated background objects together. Example: 0.12-0.15 m.
    icp_max_distance_m: float = 0.15

    # Maximum number of pair-and-update iterations ICP may run per pass.
    # Example: 20 is usually plenty when RANSAC or a cached pose is already close.
    icp_max_iterations: int = 20

    # Minimum point count required in a prepared cloud AND minimum absolute
    # correspondence count required to accept RANSAC or ICP (must be >= 3,
    # since 3 non-collinear points are the geometric minimum for a 3D rigid pose).
    min_points: int = 30

    # Minimum ICP fitness (0.0..1.0): fraction of fine camera points matched to
    # the LiDAR cloud. Example: 40 matches out of 200 camera points = 0.20.
    icp_min_fitness: float = 0.10

    # Maximum allowed inlier Root Mean Square Error (meters) among ICP's matched
    # point pairs. Lower RMSE means tighter surface alignment.
    # Example: 0.08 rejects fits whose average matched separation exceeds 8 cm.
    icp_max_rmse_m: float = 0.08

    # Plausible physical upper bound (meters) on the distance between the camera
    # origin and the LiDAR origin. Catches wildly wrong matches that align the
    # camera onto a distant look-alike structure.
    # Example: 3.0 m for a car/cart; raise this for large trucks or multi-mast rigs.
    max_camera_lidar_distance_m: float = 3.0

    # Maximum translation jump (meters) ICP is allowed to make relative to its
    # starting guess in a single pass. Guards against ICP snapping onto a nearby
    # wrong surface. Example: 0.50 m rejects a jump from x = 1.0 m to x = 1.6 m.
    icp_max_translation_m: float = 0.50

    # Maximum rotation change (degrees, 0..180) ICP is allowed to make relative
    # to its starting guess in a single pass. Example: 15.0 deg.
    icp_max_rotation_deg: float = 15.0

    # -------------------------------------------------------------------------
    # Multi-scan confirmation, drift protection, synchronization, and cameras
    # -------------------------------------------------------------------------

    # When True, a newly discovered global (RANSAC + ICP) pose is not saved or
    # applied immediately; it must be independently reproduced across multiple
    # fresh scan pairs first, filtering out lucky one-off false matches.
    initial_pose_confirmation_enabled: bool = True

    # Number of fresh, distinct (LiDAR, camera) scan pairs whose global estimates
    # must all agree pairwise before the node commits the initial pose.
    # Example: 3 means scans 1, 2, and 3 must all fall within the agreement limits.
    initial_pose_confirmations: int = 3

    # Maximum translation difference (meters) allowed:
    #   (1) between every pair of pending global estimates during confirmation, AND
    #   (2) between a later periodic ICP refinement and the accepted anchor pose.
    # Example: 0.05 keeps both confirmation spread and long-term drift <= 5 cm.
    pose_agreement_translation_m: float = 0.05

    # Maximum rotation difference (degrees, 0..180) allowed for confirmation
    # agreement and long-term ICP drift relative to the accepted anchor pose.
    # Example: 3.0 deg keeps orientation consistent within 3 degrees.
    pose_agreement_rotation_deg: float = 3.0

    # Number of consecutive periodic ICP failures for an already-calibrated camera
    # before the node flags it to re-run a fresh FPFH/RANSAC global search
    # (for example, if a mount bumped or the scene changed dramatically).
    max_icp_failures: int = 3

    # Maximum allowed difference (seconds) between the LiDAR and camera message
    # header timestamps when pairing scans. Keeps moving objects or host clock
    # skew from misaligning the two views. Example: 0.10-0.30 s.
    max_camera_time_difference_s: float = 0.30

    # Display color (red, green, blue; 0..255) for LiDAR points in RViz topics.
    # Default light gray (230, 230, 230) contrasts well against colored cameras.
    lidar_rgb: tuple = (230, 230, 230)

    # Read-only mapping of camera name -> CameraConfig.
    # Every camera name must also be listed in the ROS `camera_names` parameter.
    # Example: {"front": CameraConfig(...), "left": CameraConfig(...)}.
    cameras: Mapping[str, CameraConfig] = MappingProxyType({"camera": CameraConfig(cloud_topic="camera/depth/points")})

    @property
    def fpfh_normal_radius_m(self):
        # Radius (m) for surface normal estimation in FPFH and wall detection.
        return self.fpfh_voxel_size_m * self.fpfh_normal_radius_multiplier

    @property
    def fpfh_feature_radius_m(self):
        # Neighborhood radius (m) summarized by each 33-bin FPFH descriptor.
        return self.fpfh_voxel_size_m * self.fpfh_feature_radius_multiplier

    @property
    def ransac_max_distance_m(self):
        # Inlier distance threshold (m) used by RANSAC on the coarse cloud.
        return self.fpfh_voxel_size_m * self.ransac_max_distance_multiplier


DEFAULT_CONFIG = RegistrationConfig()


def _read_parameter(node, name, default):
    # Declare one read-only ROS 2 parameter and return its typed value.
    #
    # Marking parameters read_only=True documents that the profile is fixed for
    # the lifetime of the node (subscriptions, topics, and validation depend on
    # it). Tuples are converted to lists for ROS 2 and back to tuples so the
    # resulting config stays immutable.
    from rcl_interfaces.msg import ParameterDescriptor

    is_array = isinstance(default, tuple)
    value = node.declare_parameter(
        name, list(default) if is_array else default, ParameterDescriptor(read_only=True),
    ).value
    return tuple(value) if is_array else value


def load_registration_config(node):
    # Read a profile once and check it before subscribing to the sensors.
    #
    # Translates flat ROS 2 YAML parameters (including per-camera namespaces like
    # `cameras.front.cloud_topic`) into a validated RegistrationConfig.
    # ROS parameter files flatten nested keys, for example cameras.front.cloud_topic.
    names = _read_parameter(node, "camera_names", tuple(DEFAULT_CONFIG.cameras))
    # Camera names are used in ROS topic paths (`calibration_input/<name>`) and
    # YAML output keys, so they must be valid identifiers and cannot collide with
    # the reserved "lidar" sensor name.
    if (not names or len(set(names)) != len(names)
            or any(name == "lidar" or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) for name in names)):
        raise ValueError("camera_names must contain unique ROS names and cannot include 'lidar'")

    # Read all top-level scalar/tuple parameters from RegistrationConfig.
    values = {name: _read_parameter(node, name, getattr(DEFAULT_CONFIG, name))
              for name in DEFAULT_CONFIG._fields if name != "cameras"}

    # Read each camera's sub-parameters under `cameras.<name>.*`.
    cameras = {}
    for name in names:
        defaults = DEFAULT_CONFIG.cameras.get(name, CameraConfig())
        settings = {key: _read_parameter(node, f"cameras.{name}.{key}", getattr(defaults, key))
                    for key in defaults._fields}
        # If a camera doesn't specify its own URDF parent link, inherit the
        # global reference_frame (e.g., "base_link").
        settings["parent_frame"] = settings["parent_frame"] or values["reference_frame"]
        cameras[name] = CameraConfig(**settings)

    config = RegistrationConfig(**values, cameras=MappingProxyType(cameras))
    _validate_registration_config(config)
    return config


def _validate_registration_config(config):
    # Fail fast at startup if any topic, frame, bound, or threshold is invalid.
    #
    # Checking every cross-parameter rule upfront (for example, that URDF mode
    # has unique joints, or that ground/wall filters have the frames and topics
    # they depend on) gives a clear error message immediately on launch.
    import numpy as np
    from rclpy.validate_topic_name import validate_topic_name

    def validate_bounds(label, lower, upper):
        # A valid 3D crop box needs 3 finite numbers per corner with min < max on X, Y, Z.
        if (len(lower) != 3 or len(upper) != 3 or not np.isfinite(lower).all()
                or not np.isfinite(upper).all() or np.any(np.asarray(lower) >= np.asarray(upper))):
            raise ValueError(f"{label}box_min_m and {label}box_max_m must be finite XYZ bounds with min < max")

    def validate_color(label, color):
        # Use exact `type(channel) is not int` because in Python `isinstance(True, int)` is True.
        if len(color) != 3 or any(type(channel) is not int or not 0 <= channel <= 255 for channel in color):
            raise ValueError(f"{label} must contain three integers between 0 and 255")

    def validate_frame(label, frame):
        # ROS 2 TF2 forbids leading "/" and whitespace in frame IDs (use "base_link", not "/base_link").
        if frame.startswith("/") or any(char.isspace() for char in frame):
            raise ValueError(f"{label} must be a TF frame ID without a leading slash or whitespace")

    # Guard against YAML strings like "false" slipping into boolean fields.
    for name in config._fields:
        if isinstance(getattr(DEFAULT_CONFIG, name), bool) and not isinstance(getattr(config, name), bool):
            raise ValueError(f"{name} must be true or false")

    # Validate global topics, frames, and output paths.
    validate_topic_name(config.lidar_topic)
    validate_topic_name(config.output_topic_prefix)
    validate_frame("reference_frame", config.reference_frame)
    if not config.extrinsics_file.strip():
        raise ValueError("extrinsics_file must be a path to the output YAML")

    # Startup restore reads saved joints from output_urdf and applies them via
    # robot_state_publisher, so it only makes sense when apply_urdf is enabled.
    if config.restore_calibration_on_startup and not config.apply_urdf:
        raise ValueError("restore_calibration_on_startup requires apply_urdf")
    if config.apply_urdf:
        if not config.robot_name.strip() or not config.output_urdf.strip():
            raise ValueError("apply_urdf requires robot_name and output_urdf")
        # Both files are saved independently; pointing them to the same path
        # would cause the YAML write and URDF write to overwrite each other.
        if Path(config.output_urdf).expanduser().resolve() == Path(config.extrinsics_file).expanduser().resolve():
            raise ValueError("output_urdf and extrinsics_file must point to different files")
        validate_topic_name(config.robot_description_topic)
        validate_topic_name(config.robot_state_publisher_service, is_service=True)

    # Check prerequisites for optional LiDAR ground and wall filters.
    if config.lidar_ground_filter_enabled:
        if not config.reference_frame or not config.lidar_imu_topic:
            raise ValueError("lidar_ground_filter_enabled requires reference_frame and lidar_imu_topic")
        validate_topic_name(config.lidar_imu_topic)
    if config.wall_filter_enabled and not config.reference_frame:
        raise ValueError("wall_filter_enabled requires an upright reference_frame")

    validate_bounds("lidar_", config.lidar_box_min_m, config.lidar_box_max_m)
    validate_color("lidar_rgb", config.lidar_rgb)

    # Validate every camera profile and ensure no two sensors share a cloud
    # topic, URDF mount joint, or body frame.
    cloud_topics = {config.lidar_topic}
    joints, body_frames = set(), set()
    for name, camera in config.cameras.items():
        label = f"cameras.{name}."
        if not camera.cloud_topic:
            raise ValueError(f"{label}cloud_topic is required")
        validate_topic_name(camera.cloud_topic)
        if camera.cloud_topic in cloud_topics:
            raise ValueError(f"{label}cloud_topic must be distinct from the other cloud topics")
        cloud_topics.add(camera.cloud_topic)
        if camera.floor_plane_topic:
            validate_topic_name(camera.floor_plane_topic)
        if not isinstance(camera.crop_enabled, bool):
            raise ValueError(f"{label}crop_enabled must be true or false")
        validate_frame(f"{label}body_frame", camera.body_frame)
        validate_frame(f"{label}parent_frame", camera.parent_frame)
        validate_bounds(label, camera.box_min_m, camera.box_max_m)
        validate_color(f"{label}rgb", camera.rgb)
        if config.wall_filter_enabled and not camera.body_frame:
            raise ValueError(f"wall_filter_enabled requires an upright {label}body_frame")
        if config.apply_urdf:
            if not camera.mount_joint or not camera.parent_frame or not camera.body_frame:
                raise ValueError(f"apply_urdf requires {label}mount_joint, parent_frame and body_frame")
            if camera.body_frame == camera.parent_frame or camera.mount_joint in joints or camera.body_frame in body_frames:
                raise ValueError(f"{label}mount_joint and body_frame must identify a unique mount")
            joints.add(camera.mount_joint)
            body_frames.add(camera.body_frame)

    # Validate numeric ranges: strictly positive distances/radii/intervals.
    positive_parameter_names = (
        "icp_voxel_size_m", "fpfh_voxel_size_m", "fpfh_normal_radius_multiplier", "icp_max_rmse_m",
        "max_camera_lidar_distance_m",
        "fpfh_feature_radius_multiplier", "ransac_max_distance_multiplier", "icp_max_distance_m",
        "calibration_interval_s", "max_cloud_age_s", "wall_min_height_m", "wall_distance_tolerance_m",
        "ground_distance_tolerance_m", "lidar_ground_distance_tolerance_m",
        "lidar_ground_search_height_m", "lidar_imu_max_time_difference_s",
    )
    for parameter_name in positive_parameter_names:
        if not np.isfinite(getattr(config, parameter_name)) or getattr(config, parameter_name) <= 0:
            raise ValueError(f"{parameter_name} must be finite and greater than zero")

    # Counts that must be at least 1 (iterations, retry/confirmation counts).
    for parameter_name in ("ransac_max_iterations", "icp_max_iterations", "max_icp_failures", "initial_pose_confirmations"):
        if getattr(config, parameter_name) < 1:
            raise ValueError(f"{parameter_name} must be at least 1")

    # 3 non-collinear points are the geometric minimum to define a 3D plane or rigid pose.
    if config.min_points < 3:
        raise ValueError("min_points must be at least 3")
    if (not isinstance(config.lidar_ground_min_inliers, int)
            or isinstance(config.lidar_ground_min_inliers, bool) or config.lidar_ground_min_inliers < 3):
        raise ValueError("lidar_ground_min_inliers must be an integer of at least 3")

    # Fitness fractions lie in [0.0, 1.0]; RANSAC confidence lies in (0.0, 1.0].
    for parameter_name in ("ransac_min_fitness", "icp_min_fitness"):
        if not np.isfinite(getattr(config, parameter_name)) or not 0.0 <= getattr(config, parameter_name) <= 1.0:
            raise ValueError(f"{parameter_name} must be between 0.0 and 1.0")
    if not np.isfinite(config.ransac_confidence) or not 0.0 < config.ransac_confidence <= 1.0:
        raise ValueError("ransac_confidence must be greater than 0.0 and at most 1.0")

    # Non-negative tolerances and limits (0.0 is allowed, e.g., 0 m margin or 0 m display voxel).
    for parameter_name in (
        "icp_max_translation_m", "icp_max_rotation_deg", "max_camera_time_difference_s",
        "pose_agreement_translation_m", "pose_agreement_rotation_deg", "wall_max_tilt_deg",
        "wall_edge_margin_m", "visualization_voxel_size_m", "lidar_ground_max_tilt_deg",
    ):
        if not np.isfinite(getattr(config, parameter_name)) or getattr(config, parameter_name) < 0:
            raise ValueError(f"{parameter_name} must be finite and at least zero")

    # Angular upper bounds: 3D rotation differences are at most 180 deg, while
    # wall/ground tilt thresholds must stay strictly below 90 deg so horizontal
    # floors and vertical walls remain distinguishable.
    if config.icp_max_rotation_deg > 180.0:
        raise ValueError("icp_max_rotation_deg must be at most 180.0")
    if config.pose_agreement_rotation_deg > 180.0:
        raise ValueError("pose_agreement_rotation_deg must be at most 180.0")
    if config.wall_max_tilt_deg >= 90.0:
        raise ValueError("wall_max_tilt_deg must be less than 90.0")
    if config.lidar_ground_max_tilt_deg >= 90.0:
        raise ValueError("lidar_ground_max_tilt_deg must be less than 90.0")
