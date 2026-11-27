# Convert accepted transforms to URDF joints or save them as YAML.
#
# How this module fits into the whole picture:
#   - The registration solver (`algorithms.py`) produces a *cloud-to-cloud*
#     transform: `camera_cloud_frame -> lidar_cloud_frame`.
#   - In standalone mode (`apply_urdf: false`), `save_extrinsics()` writes that
#     4 × 4 matrix directly to YAML alongside both frame IDs.
#   - In URDF/TF mode (`apply_urdf: true`), a robot's URDF joint usually connects
#     different frames—for example `base_link -> camera_front_link`, whereas the
#     depth points come from `camera_front_optical` and LiDAR points come from
#     `lidar_link`. This module composes the known internal TF links on both ends,
#     converts the resulting 4 × 4 mount into URDF `xyz` + `rpy`, updates the XML,
#     and persists files atomically so startup restore can reload only accepted joints.

# Author: Khoa Nguyen
# Email: minhkhoa.ee@outlook.com
# Copyright: 2021, Nova UTD
# License: MIT License

import math
import os
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
import yaml
from rclpy.time import Time

from .transforms import transform_matrix

# XML comment prefix embedded at the top of saved calibrated URDF files, e.g.:
#   <!--lidar_camera_calibration accepted mounts front left-->
# Recording the calibrated camera names explicitly lets startup restore distinguish
# joints this tool actually calibrated from pre-existing fixed joints in the base URDF.
_SAVED_MOUNTS_PREFIX = "lidar_camera_calibration accepted mounts "


def mount_frame_transforms(tf_buffer, lidar_cloud_frame, camera_cloud_frame, camera):
    # Look up the two known TF links on either side of the estimated pose.
    #
    # Both lookups must exist in TF independently of the camera mount joint being
    # calibrated (otherwise you would create a circular dependency):
    #   1. `parent_from_lidar`: maps LiDAR cloud points into the camera joint's
    #      parent link (e.g., `lidar_link -> base_link`).
    #   2. `camera_cloud_from_body`: maps camera housing points into the camera's
    #      published cloud frame (e.g., `camera_front_link -> camera_front_optical`).
    # TF2 `lookup_transform(target_frame, source_frame, time)` returns the
    # transform that maps coordinates *from* source *to* target. Skip the lookup
    # when both frame names are already identical.
    parent_from_lidar = (np.eye(4) if lidar_cloud_frame == camera.parent_frame else transform_matrix(
        tf_buffer.lookup_transform(camera.parent_frame, lidar_cloud_frame, Time()).transform))
    camera_cloud_from_body = (np.eye(4) if camera_cloud_frame == camera.body_frame else transform_matrix(
        tf_buffer.lookup_transform(camera_cloud_frame, camera.body_frame, Time()).transform))
    return parent_from_lidar, camera_cloud_from_body


def camera_mount_matrix(tf_buffer, lidar_cloud_frame, camera_cloud_frame, camera, camera_to_lidar):
    # Convert a cloud-to-cloud result into a camera-body-to-joint-parent pose.
    #
    # Read the matrix chain right to left (acting on a column point `p_body`):
    #   p_parent = parent_from_lidar @ camera_to_lidar @ camera_cloud_from_body @ p_body
    #              <---- step 3 ----   <--- step 2 ---   <------ step 1 -------
    #   1. Camera body link  -> camera cloud frame (handles optical axis rotation & lens offset).
    #   2. Camera cloud frame -> LiDAR cloud frame (the transform estimated by ICP).
    #   3. LiDAR cloud frame  -> URDF joint parent (e.g., `base_link`).
    parent_from_lidar, camera_cloud_from_body = mount_frame_transforms(
        tf_buffer, lidar_cloud_frame, camera_cloud_frame, camera)
    return parent_from_lidar @ camera_to_lidar @ camera_cloud_from_body


def _robot_joints(description, robot_name, *, keep_comments=False):
    # Parse an expanded URDF string, verify `<robot name=...>`, and index joints.
    # `insert_comments=True` is enabled when reading a saved URDF so we can find
    # the `_SAVED_MOUNTS_PREFIX` marker comment.
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=keep_comments))
    robot = ET.fromstring(description, parser=parser)
    if robot.tag != "robot" or robot.get("name") != robot_name:
        raise ValueError(f"Expected a URDF for robot {robot_name!r}")
    joints = {}
    for joint in robot.findall("joint"):
        name = joint.get("name")
        if name in joints:
            raise ValueError(f"Duplicate URDF joint {name!r}")
        joints[name] = joint
    return robot, joints


def _check_camera_joint(name, joint, camera):
    # Verify the target URDF joint exists, matches parent/child, and is rigid-updatable.
    #
    # Only `fixed` or `floating` joints may be rewritten—never a revolute/continuous
    # joint such as a wheel or steering link.
    parent, child = (joint.find("parent"), joint.find("child")) if joint is not None else (None, None)
    if (parent is None or child is None or parent.get("link") != camera.parent_frame
            or child.get("link") != camera.body_frame or joint.get("type") not in ("fixed", "floating")):
        raise ValueError(f"{name}: expected fixed or floating joint {camera.mount_joint!r} "
                         f"from {camera.parent_frame!r} to {camera.body_frame!r}")


def _rigid_matrix(name, matrix):
    # Validate that `matrix` is a proper 4 × 4 SE(3) rigid-body transform.
    #
    # Checks all three mathematical properties of a valid rigid transform before
    # writing YAML or URDF:
    #   1. Orthogonal rotation (`R^T @ R == I`): no scaling or shear.
    #   2. Proper rotation (`det(R) == +1`): rules out mirror reflections (`det = -1`).
    #   3. Homogeneous bottom row (`[0, 0, 0, 1]`).
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError(f"{name}: invalid rigid transform")
    rotation = matrix[:3, :3]
    if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4)
            or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-4)
            or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-6)):
        raise ValueError(f"{name}: invalid rigid transform")
    return matrix


def update_camera_joints(description, mounts, config):
    # Return expanded URDF XML with the supplied camera mount joints updated.
    #
    # Each value in `mounts` is a 4 × 4 matrix from a camera body link to its
    # URDF joint parent frame. Unmentioned joints (such as the LiDAR mount or
    # not-yet-calibrated cameras) are left completely untouched.
    robot, joints = _robot_joints(description, config.robot_name)
    for name, matrix in mounts.items():
        matrix = _rigid_matrix(name, matrix)
        rotation = matrix[:3, :3]
        camera = config.cameras[name]
        joint = joints.get(camera.mount_joint)
        _check_camera_joint(name, joint, camera)

        # URDF `<origin rpy="roll pitch yaw"/>` uses extrinsic XYZ (equivalently
        # intrinsic ZYX) Euler angles in radians: R = Rz(yaw) @ Ry(pitch) @ Rx(roll).
        # The first column of R is [cos(yaw)*cos(pitch), sin(yaw)*cos(pitch), -sin(pitch)],
        # so `hypot(R[0,0], R[1,0])` equals |cos(pitch)| and `-R[2,0]` equals sin(pitch).
        horizontal = math.hypot(rotation[0, 0], rotation[1, 0])
        pitch = math.atan2(-rotation[2, 0], horizontal)

        # Handle gimbal lock at pitch = ±90 deg (where |cos(pitch)| ≈ 0 and
        # roll/yaw rotate about the same vertical axis) by setting yaw = 0 and
        # solving a valid equivalent roll.
        if horizontal < 1e-9:
            roll = math.atan2(-rotation[1, 2], rotation[1, 1])
            yaw = 0.0
        else:
            # Away from gimbal lock, atan2 recovers both roll and yaw in the
            # exact quadrant. Example: a pure +90-degree rotation about +Z gives
            # roll = 0, pitch = 0, yaw = pi/2 (~1.5708 rad).
            roll = math.atan2(rotation[2, 1], rotation[2, 2])
            yaw = math.atan2(rotation[1, 0], rotation[0, 0])

        # Update the joint's <origin> element, creating one if the base URDF omitted it.
        origin = joint.find("origin")
        if origin is None:
            origin = ET.SubElement(joint, "origin")
        # Translation (meters): camera body origin expressed in parent_frame.
        # Example: [1, 2, 3] meters becomes xyz="1 2 3".
        origin.set("xyz", " ".join(f"{v:.12g}" for v in matrix[:3, 3]))
        # Rotation (radians) in roll, pitch, yaw order.
        # Example: (0, 0, pi/2) becomes rpy="0 0 1.57079632679".
        origin.set("rpy", " ".join(f"{v:.12g}" for v in (roll, pitch, yaw)))
        # Switching a "floating" placeholder joint to "fixed" tells
        # robot_state_publisher to start broadcasting this static TF immediately.
        joint.set("type", "fixed")
    return ET.tostring(robot, encoding="unicode")


def calibrated_camera_mounts(description, config, *, names=None):
    # Read camera-body-to-joint-parent 4 × 4 matrices back from expanded URDF XML.
    #
    # Used in two places:
    #   1. At startup (`names=None`): loads previously saved mounts from `output_urdf`,
    #      respecting the `_SAVED_MOUNTS_PREFIX` marker comment when present.
    #   2. Live monitoring (`names=self.camera_mounts`): inspects incoming
    #      `robot_description` messages to detect if `robot_state_publisher`
    #      restarted with its uncalibrated base URDF and needs mounts re-applied.
    robot, joints = _robot_joints(description, config.robot_name, keep_comments=names is None)
    saved_names = None
    if names is None:
        # Look for our marker comment listing which cameras were calibrated.
        for element in robot:
            if element.tag is ET.Comment and (element.text or "").startswith(_SAVED_MOUNTS_PREFIX):
                if saved_names is not None:
                    raise ValueError("Duplicate accepted-mount markers in the saved URDF")
                saved_names = set(element.text.removeprefix(_SAVED_MOUNTS_PREFIX).split())
        # Legacy fallback: older saved files without the marker represented
        # uncalibrated cameras as `floating` joints, so we inspect all configured
        # cameras and keep only those whose joints are `fixed`.
        names = (name for name in config.cameras if saved_names is None or name in saved_names)

    mounts = {}
    for name in names:
        camera = config.cameras[name]
        joint = joints.get(camera.mount_joint)
        if joint is None:
            if saved_names is not None:
                raise ValueError(f"{name}: missing accepted camera joint")
            continue  # Older saved models may contain only a subset of cameras.
        _check_camera_joint(name, joint, camera)
        if joint.get("type") == "floating":
            if saved_names is not None:
                raise ValueError(f"{name}: accepted camera joint must be fixed")
            continue  # A floating joint has never been calibrated yet.
        origin = joint.find("origin")
        if origin is None and saved_names is not None:
            raise ValueError(f"{name}: missing saved camera origin")

        # Parse `xyz` (meters) and `rpy` (radians), defaulting to zero per URDF spec.
        attributes = {} if origin is None else origin.attrib
        xyz = np.array([float(value) for value in attributes.get("xyz", "0 0 0").split()])
        rpy = np.array([float(value) for value in attributes.get("rpy", "0 0 0").split()])
        if xyz.shape != (3,) or rpy.shape != (3,) or not np.isfinite([xyz, rpy]).all():
            raise ValueError(f"{name}: invalid saved camera origin")

        # Reconstruct R = Rz(yaw) @ Ry(pitch) @ Rx(roll) from the URDF angles.
        # cr/sr = cos/sin(roll), cp/sp = cos/sin(pitch), cy/sy = cos/sin(yaw).
        roll, pitch, yaw = rpy
        cr, sr, cp, sp, cy, sy = (math.cos(roll), math.sin(roll), math.cos(pitch),
                                  math.sin(pitch), math.cos(yaw), math.sin(yaw))
        mount = np.eye(4)
        mount[:3, :3] = [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                         [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                         [-sp, cp * sr, cp * cr]]
        mount[:3, 3] = xyz
        mounts[name] = mount
    return mounts


def save_calibrated_urdf(urdf_xml, output_path, accepted_names):
    # Save the full URDF XML with a top-level marker listing calibrated cameras.
    robot = ET.fromstring(urdf_xml)
    robot.insert(0, ET.Comment(_SAVED_MOUNTS_PREFIX + " ".join(sorted(accepted_names))))
    _save_text(ET.tostring(robot, encoding="unicode"), output_path)


def save_extrinsics(poses, output_path):
    # Save each accepted camera-to-LiDAR 4 × 4 matrix with both cloud frame IDs.
    #
    # Keeping `source_frame` and `target_frame` alongside the matrix ensures any
    # downstream consumer knows the exact transform direction:
    #   point_in_target = camera_to_lidar @ [x_source, y_source, z_source, 1]
    cameras = {}
    for name, (lidar_frame, cloud_frame, pose) in poses.items():
        if not lidar_frame or not cloud_frame:
            raise ValueError(f"{name}: missing camera or LiDAR frame")
        cameras[name] = {
            "source_frame": cloud_frame,
            "target_frame": lidar_frame,
            "camera_to_lidar": _rigid_matrix(name, pose).tolist(),
        }
    document = {"version": 1, "translation_unit": "m", "cameras": cameras}
    _save_text(yaml.safe_dump(document, sort_keys=False), output_path)


def _save_text(contents, output_path):
    # Atomically write text to disk so readers never see a half-written file.
    #
    # Writes into a sibling temporary file, flushes it to storage (`fsync`),
    # atomically swaps it onto `output_path` (`os.replace`), and fsyncs the parent
    # directory so the rename survives a sudden power loss or crash.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output_path.parent,
                                         prefix=".calibration-", delete=False) as stream:
            temporary_path = stream.name
            stream.write(contents)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, output_path)
        # Fsync the parent directory entry so the atomic rename is durable on disk.
        directory_fd = os.open(output_path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        # Clean up any leftover temp file if writing or replacing raised an error.
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)
