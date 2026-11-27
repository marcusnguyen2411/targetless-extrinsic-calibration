# Convert ROS TF messages to the 4 × 4 homogeneous matrix form used by Open3D.
#
# Throughout the calibration pipeline, ROS TF2 supplies known rigid links as
# translation + quaternion messages (used for cropping in upright frames,
# rotating IMU gravity into the reference frame, and composing URDF mounts).
# Converting them into NumPy 4 × 4 matrices lets the rest of the codebase chain
# transforms with standard `@` matrix multiplication.

import numpy as np


def transform_matrix(transform):
    # Build a 4 × 4 matrix that maps points from a TF source to its target.
    #
    # ROS supplies a translation in meters and a quaternion in (x, y, z, w)
    # order (note: w is the scalar part, listed last in ROS messages).
    # Examples:
    #   - Zero rotation (identity):         (0, 0, 0, 1)
    #   - +90-degree turn about the +Z axis: (0, 0, 0.7071, 0.7071)
    q = transform.rotation
    x, y, z, w = np.asarray([q.x, q.y, q.z, q.w], dtype=float)

    # Convert the quaternion to unit length so small floating-point drift from
    # serialization cannot introduce scaling or shear into the rotation matrix.
    # A zero-length quaternion (e.g., an uninitialized message) cannot rotate.
    length = np.linalg.norm([x, y, z, w])
    if not np.isfinite(length) or length < 1e-12:
        raise ValueError("TF contains an invalid quaternion")
    x, y, z, w = np.asarray([x, y, z, w]) / length

    # The upper-left 3 × 3 rotates a point. The last column translates it.
    # Writing points as [x, y, z, 1] lets one matrix multiply do both:
    #   target_point = matrix @ [x, y, z, 1]
    matrix = np.eye(4)

    # Convert unit quaternion (x, y, z, w) to a 3 × 3 rotation matrix.
    # The three columns describe where the source's +X, +Y, and +Z unit axes
    # point in the target frame. For example, a +90-degree +Z rotation sends
    # source +X [1, 0, 0] to target +Y [0, 1, 0].
    matrix[:3, :3] = [
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
    ]
    # Place the translation vector (source origin in target coordinates, meters)
    # in the top three entries of the last column. For example, with identity
    # rotation, translation [1, 0, 0] m maps [2, 3, 4] to [3, 3, 4].
    t = transform.translation
    matrix[:3, 3] = [t.x, t.y, t.z]

    # Reject NaN or Inf translations before they propagate into registration.
    if not np.isfinite(matrix).all():
        raise ValueError("TF contains a non-finite transform")
    return matrix
