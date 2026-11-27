# Use sensor stamps for pairing and local receipt times for freshness.
#
# Targetless calibration compares 3D geometry seen by two independent sensors.
# This module guards two different timing failure modes:
#   1. Stale/disconnected streams: checked via the local monotonic clock (immune
#      to NTP or wall-clock jumps) against `max_cloud_age_s`.
#   2. Unsynchronized captures: checked via the sensors' `header.stamp` fields
#      against `max_camera_time_difference_s`, so a camera frame is only paired
#      with a LiDAR scan captured at nearly the same instant.

# Author: Khoa Nguyen
# Email: minhkhoa.ee@outlook.com
# Copyright: 2021, Nova UTD
# License: MIT License


def stamp_seconds(stamp):
    # Convert ROS (sec, nanosec) header fields to floating-point seconds.
    #
    # Used for computing approximate time differences (e.g., checking whether
    # two scans are within 0.10 s of each other).
    # Example: sec=100, nanosec=250_000_000 -> 100.25 seconds.
    return stamp.sec + stamp.nanosec * 1e-9


def stamp_key(stamp):
    # Return exact integer (sec, nanosec) tuple for strict equality checks.
    #
    # Unix timestamps around 1.7e9 seconds lose sub-microsecond precision if
    # converted to float64, so exact lookups (like matching a camera cloud with
    # its SDK floor plane or deduplicating scans) compare integer pairs instead.
    return stamp.sec, stamp.nanosec


def matching_floor_plane(floor_plane_messages, cloud_header_stamp):
    # Find the most recent floor plane produced for this exact camera capture.
    #
    # Camera drivers often publish the depth cloud and its floor-plane PoseStamped
    # on separate topics that arrive slightly out of order. Scanning the bounded
    # history in reverse finds the plane whose stamp matches the cloud exactly,
    # returning None if it has not arrived yet (or was evicted).
    cloud_stamp_key = stamp_key(cloud_header_stamp)
    return next(
        (floor_plane_message for floor_plane_message in reversed(floor_plane_messages)
         if stamp_key(floor_plane_message.header.stamp) == cloud_stamp_key),
        None,
    )


def pair_error(lidar_message, camera_sample, now_monotonic_s, config):
    # Check whether one LiDAR cloud and one camera sample are safe to match.
    #
    # `camera_sample` is `(PointCloud2 message, local receipt time in seconds)`
    # or None if no cloud has ever arrived for this camera. Returns a human-
    # readable rejection reason, or None when the pair is ready for registration.
    if camera_sample is None:
        return "no cloud"
    camera_message, received_monotonic_s = camera_sample

    # Check freshness using the local monotonic clock so an NTP/system clock
    # jump cannot suddenly make a fresh scan look hours old (or vice versa).
    # Example: if received at 10.0 s and now is 13.0 s with max_cloud_age_s=2.0,
    # the camera stream has likely stalled and is rejected as stale.
    if now_monotonic_s - received_monotonic_s > config.max_cloud_age_s:
        return "camera cloud is stale"

    # Both sensors must populate valid non-zero capture timestamps and frame IDs.
    # Header stamps are directly comparable when both hosts share a time base
    # (such as PTP/NTP or a single machine clock).
    lidar_header_time_s = stamp_seconds(lidar_message.header.stamp)
    camera_header_time_s = stamp_seconds(camera_message.header.stamp)
    if not lidar_header_time_s or not camera_header_time_s:
        return "missing timestamp"
    if not lidar_message.header.frame_id or not camera_message.header.frame_id:
        return "missing frame ID"

    # Reject pairs captured too far apart in time so moving people, vehicles,
    # or platform sway do not distort the shared scene between the two views.
    stamp_difference_s = abs(lidar_header_time_s - camera_header_time_s)
    if stamp_difference_s > config.max_camera_time_difference_s:
        return f"timestamp difference {stamp_difference_s:.2f}s"
    return None
