# Decode ROS point clouds and select geometry for matching and display.
#
# In the calibration pipeline, this module sits between raw ROS sensor messages
# and the Open3D registration solver (`algorithms.py`):
#   1. Decode `sensor_msgs/PointCloud2` bytes into clean Open3D XYZ clouds.
#   2. Optionally crop to a region of interest in a convenient upright frame
#      while *preserving* each point's original sensor coordinates.
#   3. Optionally strip large flat planes (ground via camera floor-plane or
#      LiDAR+IMU, and tall vertical walls) that otherwise cause ambiguous fits.
#   4. Pack prepared or registered clouds with RGB colors for RViz inspection.

# Author: Khoa Nguyen
# Email: minhkhoa.ee@outlook.com
# Copyright: 2021, Nova UTD
# License: MIT License

import math

import numpy as np
import open3d as o3d
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs_py import point_cloud2

from .timing import stamp_key
from .transforms import transform_matrix


def point_cloud_from_message(cloud_message):
    # Read finite XYZ positions in meters in the message's coordinate frame.
    #
    # Supports arbitrary field layouts (extra intensity/RGB/ring fields, any
    # endianness, and organized 2D clouds with row padding) without modifying
    # the incoming ROS message buffer.
    cloud = o3d.geometry.PointCloud()
    if not cloud_message.width or not cloud_message.height:
        return cloud

    # Locate the scalar x, y, z fields regardless of where the driver put them
    # in each point record (e.g., [intensity, z, x, y] or [x, y, z, rgb]).
    axes = ("x", "y", "z")
    fields = [field for field in cloud_message.fields if field.name in axes]
    if (len(fields) != 3 or {field.name for field in fields} != set(axes)
            or any(field.count != 1 for field in fields)):
        raise ValueError("PointCloud2 must contain one scalar field for each of x, y, and z")

    # Sanity-check byte strides before creating a zero-copy NumPy view so a
    # truncated or malformed message raises ValueError instead of crashing.
    point_step, row_step = cloud_message.point_step, cloud_message.row_step
    if (not point_step or row_step < cloud_message.width * point_step
            or len(cloud_message.data) < cloud_message.height * row_step):
        raise ValueError("Invalid PointCloud2 point or row size")

    # PointCloud2 stores points as raw bytes. `point_step` is the byte distance
    # between consecutive points and `row_step` is the byte distance between
    # rows (which may include trailing padding on organized depth images).
    # Reading X, Y, and Z by field name lets other fields sit at any offset.
    dtype = point_cloud2.dtype_from_fields(fields, point_step=point_step)
    dtype = dtype.newbyteorder(">" if cloud_message.is_bigendian else "<")
    records = np.ndarray((cloud_message.height, cloud_message.width), dtype=dtype,
                         buffer=cloud_message.data, strides=(row_step, point_step))

    # Open3D expects an N × 3 float64 array. Always drop NaN and +/-Inf points
    # even when the driver sets `is_dense = True` (invalid depth pixels or
    # LiDAR sky returns would otherwise break normal estimation and ICP).
    points = np.column_stack([records[axis].ravel() for axis in axes]).astype(np.float64, copy=False)
    cloud.points = o3d.utility.Vector3dVector(points[np.isfinite(points).all(axis=1)])
    return cloud


def remove_wall_patches(matching_cloud, up_direction_in_cloud, config):
    # Remove tall, near-vertical planar patches before registration.
    #
    # Why this helps: large featureless walls dominate point counts and let ICP
    # or RANSAC slide a cloud sideways along the wall with low error, producing
    # ambiguous poses. Filtering them leaves 3D objects, corners, and edges.
    #
    # Both the downsampled cloud and its three-component `up_direction_in_cloud`
    # vector are expressed in the sensor's native frame, so this works even when
    # the sensor is tilted or uses optical axes. Returns `(kept_cloud, wall_count,
    # removed_point_count)`.
    if len(matching_cloud.points) < config.min_points:
        return matching_cloud, 0, 0
    up_direction_in_cloud = np.asarray(up_direction_in_cloud, dtype=float)
    if (up_direction_in_cloud.shape != (3,) or not np.isfinite(up_direction_in_cloud).all()
            or np.linalg.norm(up_direction_in_cloud) < 1e-9):
        raise ValueError("wall filter needs a valid up direction")
    # Normalize `up` to unit length so `dot(normal, up)` equals cos(angle).
    up_direction_in_cloud = up_direction_in_cloud / np.linalg.norm(up_direction_in_cloud)

    # Estimate normals on a copy so we do not mutate the caller's input cloud.
    detection_cloud = o3d.geometry.PointCloud(matching_cloud)
    detection_cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(
        radius=config.fpfh_normal_radius_m, max_nn=30))
    # Open3D groups coplanar points with consistent normals into oriented
    # bounding boxes (each box tightly wraps one candidate flat surface).
    patch_boxes = detection_cloud.detect_planar_patches(
        normal_variance_threshold_deg=40, coplanarity_deg=70, outlier_ratio=0.75,
        min_plane_edge_length=config.wall_min_height_m, min_num_points=config.min_points,
        search_param=o3d.geometry.KDTreeSearchParamKNN(knn=20))

    cloud_points_m = np.asarray(matching_cloud.points)
    # Boolean mask: True marks a point in `cloud_points_m` as part of a wall.
    wall_point_mask = np.zeros(len(cloud_points_m), dtype=bool)
    wall_count = 0
    for patch_box in patch_boxes:
        # The patch box's axes 0 and 1 lie along the surface. Axis 2 is the
        # normal. `patch_box.extent` holds the three full box lengths in meters.
        #
        # `patch_box.R` stores each patch axis as a column in the cloud's XYZ frame:
        #                  axis 0  axis 1  axis 2
        #       R =       [[ 1,      0,      0],   # X components
        #                  [ 0,      0,     -1],   # Y components
        #                  [ 0,      1,      0]]   # Z components
        # Axis 0 = [1, 0, 0], axis 1 = [0, 0, 1], axis 2 = [0, -1, 0].
        # A vertical wall's normal is perpendicular to `up`, so |dot(n, up)| is
        # near 0 (<= sin(max_tilt)). A flat floor has |dot(n, up)| near 1 and
        # is skipped here so walls and floors are handled independently.
        patch_normal_in_cloud = patch_box.R[:, 2]
        if (abs(np.dot(patch_normal_in_cloud, up_direction_in_cloud))
                > math.sin(math.radians(config.wall_max_tilt_deg))):
            continue

        # `R.T` puts the patch axes in rows, so `R.T @ up` takes one dot product
        # per axis, giving meters of vertical rise per meter along each axis.
        # Example: for `up = [0, 0, 1]`, the box above gives `[0, 1, 0]`, and
        # extents `[2.0, 3.0, 0.1]` m yield `0*2.0 + 1*3.0 = 3.0` m of vertical
        # height across the two in-plane axes. Short vertical faces (like boxes)
        # below `wall_min_height_m` are preserved for matching.
        wall_height_m = np.dot(
            np.abs((patch_box.R.T @ up_direction_in_cloud)[:2]), patch_box.extent[:2],
        )
        if wall_height_m < config.wall_min_height_m:
            continue

        wall_count += 1
        # Expand the in-plane footprint (axes 0 and 1) by `wall_edge_margin_m`.
        # Ensure the normal half-thickness (axis 2) is at least the tolerance so
        # noisy points just off the ideal plane are removed too.
        patch_half_bounds_m = patch_box.extent / 2.0
        patch_half_bounds_m[:2] += config.wall_edge_margin_m
        patch_half_bounds_m[2] = max(patch_half_bounds_m[2], config.wall_distance_tolerance_m)
        # Express every cloud point in the patch box's local axes and mark all
        # points that fall inside the expanded box.
        points_in_patch_frame_m = (cloud_points_m - patch_box.center) @ patch_box.R
        wall_point_mask |= np.all(np.abs(points_in_patch_frame_m) <= patch_half_bounds_m, axis=1)

    removed_point_count = int(np.count_nonzero(wall_point_mask))
    if not removed_point_count:
        return matching_cloud, wall_count, 0
    # Return only the non-wall points, still in the original sensor coordinates.
    return (
        matching_cloud.select_by_index(np.flatnonzero(~wall_point_mask).tolist()),
        wall_count, removed_point_count,
    )


def pack_registered_cloud(clouds_in_output_frame, output_header, config):
    # Pack named clouds already in the output frame as an RViz XYZRGB cloud.
    #
    # Assigns each sensor its configured RGB tint (e.g., light gray for LiDAR,
    # blue/green for cameras) so you can visually verify in RViz whether edges
    # and objects from both sensors overlap cleanly.
    total_point_count = sum(len(cloud.points) for _, cloud in clouds_in_output_frame)
    # RViz's RGB8 PointCloud2 convention packs each point into 16 little-endian
    # bytes: three float32 coordinates (x, y, z) + one uint32 color (0x00RRGGBB).
    packed_points = np.empty(
        total_point_count, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<u4")],
    )
    start_index = 0
    for sensor_name, cloud in clouds_in_output_frame:
        xyz = np.asarray(cloud.points)
        end_index = start_index + len(xyz)
        (
            packed_points["x"][start_index:end_index],
            packed_points["y"][start_index:end_index],
            packed_points["z"][start_index:end_index],
        ) = xyz.T
        red, green, blue = config.lidar_rgb if sensor_name == "lidar" else config.cameras[sensor_name].rgb
        # Pack (R, G, B) bytes into a single 32-bit integer: 0x00RRGGBB.
        # Example: (40, 160, 255) -> (40 << 16) | (160 << 8) | 255 = 0x0028A0FF.
        packed_points["rgb"][start_index:end_index] = (red << 16) | (green << 8) | blue
        start_index = end_index

    output_message = PointCloud2()
    output_message.header = output_header
    output_message.height = 1  # Unorganized flat list of points.
    output_message.width = total_point_count
    output_message.fields = [
        PointField(name=field_name, offset=offset, datatype=datatype, count=1)
        for field_name, offset, datatype in (
            ("x", 0, PointField.FLOAT32), ("y", 4, PointField.FLOAT32),
            ("z", 8, PointField.FLOAT32), ("rgb", 12, PointField.UINT32),
        )
    ]
    output_message.is_bigendian = False
    output_message.point_step = 16  # 4 bytes each for x, y, z, rgb.
    output_message.row_step = 16 * total_point_count
    output_message.is_dense = True  # All points were already filtered to finite XYZ.
    output_message.data = packed_points.tobytes()
    return output_message


def remove_camera_ground(camera_cloud, camera_header, floor_plane_message, tolerance_m):
    # Drop camera points within `tolerance_m` of a driver-supplied floor plane.
    #
    # Why this helps: like walls, a large flat ground surface has no distinctive
    # horizontal features and can let ICP slide or spin freely across the floor.
    #
    # The plane message is a `geometry_msgs/PoseStamped` where `pose.position` is
    # a point on the floor and the pose's local +Z axis is the floor normal.
    # Both `stamp` and `frame_id` must match the camera cloud exactly so a plane
    # from another camera or capture cannot slice through real scene objects.
    if floor_plane_message is None:
        raise ValueError("no camera floor plane for this cloud timestamp")
    if (stamp_key(floor_plane_message.header.stamp) != stamp_key(camera_header.stamp)
            or not any(stamp_key(camera_header.stamp))):
        raise ValueError("camera floor plane timestamp does not match the camera cloud")
    if not camera_header.frame_id or floor_plane_message.header.frame_id != camera_header.frame_id:
        raise ValueError("camera floor plane frame does not match the camera cloud")

    plane_position, plane_orientation = (
        floor_plane_message.pose.position, floor_plane_message.pose.orientation,
    )
    plane_center_m = np.array([plane_position.x, plane_position.y, plane_position.z], dtype=float)
    plane_quaternion_xyzw = np.array(
        [plane_orientation.x, plane_orientation.y, plane_orientation.z, plane_orientation.w],
        dtype=float,
    )
    quaternion_length = np.linalg.norm(plane_quaternion_xyzw)
    if not np.isfinite(plane_center_m).all() or not np.isfinite(quaternion_length) or quaternion_length < 1e-12:
        raise ValueError("camera floor plane contains an invalid center or orientation")

    # Normalize (x, y, z, w) and extract the 3rd column of its rotation matrix
    # (which is where the pose's local +Z axis [0, 0, 1] points in camera axes).
    # Example: identity quaternion (0, 0, 0, 1) gives normal [0, 0, 1].
    x, y, z, w = plane_quaternion_xyzw / quaternion_length
    plane_normal_in_camera = np.array([2 * (x*z + w*y), 2 * (y*z - w*x), 1 - 2 * (x*x + y*y)])
    camera_points_m = np.asarray(camera_cloud.points)

    # Signed perpendicular distance from each point to the plane is:
    #   d = (point - plane_center) · plane_normal
    # Taking `abs(d) <= tolerance_m` removes noisy points on both sides of the floor.
    floor_point_mask = np.abs((camera_points_m - plane_center_m) @ plane_normal_in_camera) <= tolerance_m
    return (
        camera_cloud.select_by_index(np.flatnonzero(~floor_point_mask).tolist()),
        int(np.count_nonzero(floor_point_mask)),
    )


def crop_calibration_cloud(sensor_cloud, tf_buffer, cloud_frame_id, box_frame_id, box_min_m, box_max_m):
    # Select points inside an axis-aligned box, keeping original sensor coordinates.
    #
    # Key design detail: points are temporarily transformed into `box_frame_id`
    # (such as an upright `base_link` or `camera_front_link`) *only* to test
    # whether they fall inside `[box_min_m, box_max_m]`. The returned cloud keeps
    # its original coordinates in `cloud_frame_id` so registration still solves
    # directly for the true cloud-to-cloud `camera_to_lidar` transform.
    #
    # Example: with `box_frame_id = "camera_front_link"` (+X forward), X limits
    # of `[0.5, 3.5]` keep objects between 0.5 m and 3.5 m in front of the camera
    # even if the underlying depth cloud is published in an optical (+Z forward)
    # frame.
    box_from_cloud = (np.eye(4) if cloud_frame_id == box_frame_id else transform_matrix(
        tf_buffer.lookup_transform(box_frame_id, cloud_frame_id, Time()).transform))
    cloud_points_m = np.asarray(sensor_cloud.points)
    # Apply the rigid transform to all N points in row-vector form:
    #   (R @ p_col + t)^T  ==  p_row @ R^T + t
    points_in_box_frame_m = cloud_points_m @ box_from_cloud[:3, :3].T + box_from_cloud[:3, 3]
    inside_box_mask = np.all((points_in_box_frame_m >= box_min_m) & (points_in_box_frame_m <= box_max_m), axis=1)
    # Index into the *original* sensor_cloud so output stays in cloud_frame_id.
    return sensor_cloud.select_by_index(np.flatnonzero(inside_box_mask).tolist())


def lidar_up_from_imu(imu_samples, lidar_header, tf_buffer, now_monotonic_s, config):
    # Estimate a unit "up" direction in `reference_frame` from an IMU at rest.
    #
    # Why this helps: on a sloped driveway or tilted suspension, `reference_frame`
    # +Z is not perfectly perpendicular to the ground. Averaging stationary 1 g
    # IMU readings tells `remove_lidar_ground()` which way gravity actually pulls,
    # helping it distinguish a tilted road from a vertical wall.
    #
    # Each entry in `imu_samples` is `(Imu message, local receipt time in s)`.
    # Header stamps match readings near the LiDAR scan; receipt times bound age.
    lidar_stamp = stamp_key(lidar_header.stamp)
    lidar_stamp_ns = lidar_stamp[0] * 1000000000 + lidar_stamp[1]
    if not lidar_stamp_ns:
        raise ValueError("LiDAR cloud has no timestamp for IMU matching")
    max_stamp_difference_ns = int(config.lidar_imu_max_time_difference_s * 1000000000)

    stationary_accelerations, imu_frame_ids, used_imu_stamps_ns = [], set(), set()
    for imu_message, received_monotonic_s in imu_samples:
        seconds, nanoseconds = stamp_key(imu_message.header.stamp)
        imu_stamp_ns = seconds * 1000000000 + nanoseconds
        # Skip duplicate stamps, missing frames, out-of-window stamps, or stale samples.
        if (not imu_stamp_ns or imu_stamp_ns in used_imu_stamps_ns or not imu_message.header.frame_id
                or abs(imu_stamp_ns - lidar_stamp_ns) > max_stamp_difference_ns
                or now_monotonic_s - received_monotonic_s > config.max_cloud_age_s):
            continue
        # Per ROS sensor_msgs/Imu convention, covariance[0] == -1 means that
        # measurement field is not provided by the driver.
        if imu_message.linear_acceleration_covariance[0] == -1 or imu_message.angular_velocity_covariance[0] == -1:
            continue
        acceleration = np.array([imu_message.linear_acceleration.x, imu_message.linear_acceleration.y,
                                 imu_message.linear_acceleration.z], dtype=float)
        angular_velocity = np.array([imu_message.angular_velocity.x, imu_message.angular_velocity.y,
                                     imu_message.angular_velocity.z], dtype=float)
        # Accept only stationary readings: total specific force near 1 g
        # (~9.81 m/s², allowed band 8.0..11.5 m/s²) and low rotation rate
        # (<= 0.20 rad/s, ~11.5 deg/s). At rest, an accelerometer measures the
        # upward normal force opposing gravity, so the vector points *up*.
        if (not np.isfinite(acceleration).all() or not np.isfinite(angular_velocity).all()
                or not 8.0 <= np.linalg.norm(acceleration) <= 11.5
                or np.linalg.norm(angular_velocity) > 0.20):
            continue
        stationary_accelerations.append(acceleration)
        imu_frame_ids.add(imu_message.header.frame_id)
        used_imu_stamps_ns.add(imu_stamp_ns)

    # Require at least 3 distinct stationary samples from one consistent IMU frame.
    if len(stationary_accelerations) < 3:
        raise ValueError("need at least 3 fresh, stationary LiDAR IMU samples near the LiDAR timestamp")
    if len(imu_frame_ids) != 1:
        raise ValueError("matched LiDAR IMU samples have different frames")

    mean_acceleration = np.mean(stationary_accelerations, axis=0)
    acceleration_magnitude = np.linalg.norm(mean_acceleration)
    # If samples pointed in opposite directions and canceled out, the mean norm
    # drops below 8.0 m/s² — reject instead of normalizing noise.
    if not np.isfinite(acceleration_magnitude) or acceleration_magnitude < 8.0:
        raise ValueError("matched LiDAR IMU accelerations do not give a consistent up direction")

    imu_frame_id = imu_frame_ids.pop()
    if imu_frame_id != config.reference_frame:
        # "Up" is a pure direction vector, so rotate it with the upper-left 3 × 3
        # only. The translation offset between the IMU and reference origins has
        # no effect on direction.
        reference_from_imu_transform = tf_buffer.lookup_transform(config.reference_frame, imu_frame_id, Time()).transform
        mean_acceleration = transform_matrix(reference_from_imu_transform)[:3, :3] @ mean_acceleration
    return mean_acceleration / np.linalg.norm(mean_acceleration), len(stationary_accelerations)


def remove_lidar_ground(lidar_cloud, lidar_cloud_frame, tf_buffer, up_in_reference, config):
    # Fit the ground plane near `reference_frame` Z = 0 and keep points above it.
    #
    # `up_in_reference` is the IMU-derived unit up vector in `reference_frame`
    # axes. It rejects steep ramps or walls while still allowing mildly sloped
    # roads. Returns `(kept_cloud_in_lidar_frame, removed_count, plane_inliers,
    # plane_height_at_origin_m, plane_tilt_deg)`.
    if not lidar_cloud_frame:
        raise ValueError("LiDAR cloud has no frame ID")
    # Transform LiDAR points temporarily into `reference_frame` so Z = 0 sits
    # near nominal ground level and matches `up_in_reference`.
    reference_from_cloud = (np.eye(4) if lidar_cloud_frame == config.reference_frame else transform_matrix(
        tf_buffer.lookup_transform(config.reference_frame, lidar_cloud_frame, Time()).transform))
    lidar_points_m = np.asarray(lidar_cloud.points)
    points_in_reference_m = lidar_points_m @ reference_from_cloud[:3, :3].T + reference_from_cloud[:3, 3]

    # Restrict plane search to points within ±lidar_ground_search_height_m of
    # Z = 0 and downsample to ICP voxel size so RANSAC plane fitting stays fast.
    near_ground_height_mask = np.abs(points_in_reference_m[:, 2]) <= config.lidar_ground_search_height_m
    ground_search_cloud = o3d.geometry.PointCloud()
    ground_search_cloud.points = o3d.utility.Vector3dVector(points_in_reference_m[near_ground_height_mask])
    ground_search_cloud = ground_search_cloud.voxel_down_sample(config.icp_voxel_size_m)
    minimum_inliers = config.lidar_ground_min_inliers
    min_normal_alignment = math.cos(math.radians(config.lidar_ground_max_tilt_deg))

    # A wall or a wide low platform can be the single largest plane in the band.
    # Peel off up to 4 candidate planes sequentially and pick the valid one
    # whose height at (x=0, y=0) is closest to the reference origin's Z = 0
    # (breaking ties by larger inlier count).
    best_plane = None
    for _ in range(4):
        if len(ground_search_cloud.points) < minimum_inliers:
            break
        # Open3D fits ax + by + cz + d = 0 with 3-point RANSAC.
        plane_coefficients, plane_inlier_indices = ground_search_cloud.segment_plane(
            distance_threshold=config.lidar_ground_distance_tolerance_m,
            ransac_n=3, num_iterations=500)
        if len(plane_inlier_indices) < minimum_inliers:
            break
        normal_in_reference = np.asarray(plane_coefficients[:3], dtype=float)
        normal_length = np.linalg.norm(normal_in_reference)
        if np.isfinite(normal_length) and normal_length > 1e-9 and np.isfinite(plane_coefficients[3]):
            normal_in_reference /= normal_length
            plane_offset_m = plane_coefficients[3] / normal_length
            # Flip the plane sign if needed so the normal points upward (same
            # hemisphere as `up_in_reference`), making signed height positive above ground.
            if np.dot(normal_in_reference, up_in_reference) < 0:
                normal_in_reference, plane_offset_m = -normal_in_reference, -plane_offset_m
            normal_alignment = float(np.clip(np.dot(normal_in_reference, up_in_reference), -1.0, 1.0))
            # Solve a*0 + b*0 + c*z + d = 0 -> z = -d / c for the ground height
            # directly beneath the reference origin.
            plane_height_at_origin_m = (
                -plane_offset_m / normal_in_reference[2]
                if abs(normal_in_reference[2]) > 1e-9 else float("inf")
            )
            if (normal_alignment >= min_normal_alignment
                    and abs(plane_height_at_origin_m) <= config.lidar_ground_search_height_m):
                # Smaller tuple wins: prefer height closest to 0, then more inliers.
                plane_score = (abs(plane_height_at_origin_m), -len(plane_inlier_indices))
                if best_plane is None or plane_score < best_plane[0]:
                    best_plane = (
                        plane_score, normal_in_reference, plane_offset_m, len(plane_inlier_indices),
                        plane_height_at_origin_m, math.degrees(math.acos(normal_alignment)),
                    )
        # Remove this candidate's inliers so the next iteration can find another plane.
        ground_search_cloud = ground_search_cloud.select_by_index(plane_inlier_indices, invert=True)

    if best_plane is None:
        raise ValueError(f"no reliable LiDAR ground plane near {config.reference_frame}")
    _, normal_in_reference, plane_offset_m, ground_inlier_count, plane_height_at_origin_m, plane_tilt_deg = best_plane

    # Remove the estimated road surface AND anything below it (e.g., multipath
    # reflections). Using `<= +tolerance` also strips noisy grazing returns
    # just above the road. Indexing `lidar_cloud` preserves original LiDAR axes.
    ground_point_mask = (
        points_in_reference_m @ normal_in_reference + plane_offset_m
    ) <= config.lidar_ground_distance_tolerance_m
    return (
        lidar_cloud.select_by_index(np.flatnonzero(~ground_point_mask).tolist()),
        int(np.count_nonzero(ground_point_mask)), ground_inlier_count, plane_height_at_origin_m, plane_tilt_deg,
    )


def up_in_cloud_frame(tf_buffer, cloud_frame_id, upright_frame_id):
    # Express the upright frame's +Z direction using the cloud frame's axes.
    #
    # Used by the wall filter so it knows which way is "vertical" inside any
    # sensor frame. For example, in a standard ROS optical frame (+Z forward,
    # +X right, +Y down), an upright body frame's +Z axis maps to `[0, -1, 0]`.
    if cloud_frame_id == upright_frame_id:
        return np.array([0.0, 0.0, 1.0])
    cloud_from_upright = tf_buffer.lookup_transform(cloud_frame_id, upright_frame_id, Time())
    # The third column of the rotation matrix is `R @ [0, 0, 1]`, i.e., where
    # the upright frame's +Z unit vector points in `cloud_frame_id`.
    return transform_matrix(cloud_from_upright.transform)[:3, 2]
