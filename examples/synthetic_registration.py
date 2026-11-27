# Recover a known camera-to-LiDAR transform using just NumPy and Open3D.
#
# This standalone demo exercises the exact same FPFH + RANSAC + ICP solver used
# by the live ROS 2 node (`lidar_camera_calibration.node`), without needing ROS,
# sensors, or bags. Run it from the repository root:
#   OMP_NUM_THREADS=1 python -m examples.synthetic_registration

import numpy as np
import open3d as o3d

from lidar_camera_calibration.algorithms import (
    estimate_initial_pose, pose_difference, prepare_fpfh, register_camera,
)
from lidar_camera_calibration.config import DEFAULT_CONFIG


def synthetic_scene():
    # Return an N × 3 array of XYZ points in meters in the LiDAR frame.
    #
    # Builds an asymmetric 3D scene of three differently shaped ellipsoids so
    # there is only one unique rigid alignment between two views (a symmetric
    # box or bare wall would allow multiple ambiguous solutions).
    rng = np.random.default_rng(54)
    surfaces = []
    # Sample 800 unit-sphere directions per ellipsoid, then stretch by (rx, ry, rz)
    # and shift to `center` to get 2,400 total surface points in meters.
    for center, radii in (((1.0, -0.3, 1.2), (0.4, 0.6, 0.15)),
                          ((2.0, 0.5, 0.7), (0.34, 0.2, 0.6)),
                          ((0.8, 0.4, 1.5), (0.17, 0.25, 0.19))):
        directions = rng.normal(size=(800, 3))
        directions /= np.linalg.norm(directions, axis=1)[:, None]
        surfaces.append(directions * radii + center)
    return np.vstack(surfaces)


def main():
    # Step 1: Define a known ground-truth camera-to-LiDAR transform so we can
    # simulate what the camera sees and measure the solver's accuracy afterward.
    # Here the camera is yawed +12 deg about +Z and offset by [0.25, -0.12, 0.18] m
    # in LiDAR coordinates. A camera point maps to LiDAR via `R @ p_cam + t`.
    yaw_rad = np.deg2rad(12.0)
    cosine, sine = np.cos(yaw_rad), np.sin(yaw_rad)
    rotation = np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])
    translation_m = np.array([0.25, -0.12, 0.18])
    expected_camera_to_lidar = np.eye(4)
    expected_camera_to_lidar[:3, :3] = rotation
    expected_camera_to_lidar[:3, 3] = translation_m

    # Step 2: Generate the simulated camera view by inverting the ground-truth
    # transform: `p_cam = R^T @ (p_lidar - t)`. Because `lidar_xyz_m` stores
    # points as rows (N × 3), `(lidar_xyz_m - t) @ R` computes that inverse.
    lidar_xyz_m = synthetic_scene()
    camera_xyz_m = (lidar_xyz_m - translation_m) @ rotation
    rng = np.random.default_rng(21)
    # Keep 1,800 of the 2,400 points (75% overlap) and add ~2 mm Gaussian depth noise.
    sample_indices = rng.choice(len(camera_xyz_m), size=1800, replace=False)
    camera_xyz_m = camera_xyz_m[sample_indices]
    camera_xyz_m += rng.normal(0.0, 0.002, size=camera_xyz_m.shape)

    # Step 3: Build Open3D clouds and downsample to the ICP voxel size (4 cm),
    # mirroring what `prepare_calibration_input()` does in the ROS node.
    settings = DEFAULT_CONFIG._replace(icp_voxel_size_m=0.04, fpfh_voxel_size_m=0.08, min_points=50)
    lidar = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(lidar_xyz_m))
    camera = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(camera_xyz_m))
    lidar = lidar.voxel_down_sample(settings.icp_voxel_size_m)
    camera = camera.voxel_down_sample(settings.icp_voxel_size_m)

    # Step 4: Run the two-stage targetless solver (blind to `expected_camera_to_lidar`):
    #   - Stage 1 (FPFH + RANSAC): match local 3D shapes to find a rough pose.
    #   - Stage 2 (ICP): pair nearby points to refine that pose to millimeter scale.
    # Seeding Open3D makes the randomized RANSAC draw reproducible across runs.
    o3d.utility.random.seed(11)
    initial_pose, reason = estimate_initial_pose(camera, prepare_fpfh(lidar, settings), settings)
    if initial_pose is None:
        raise SystemExit(f"Initial registration failed ({reason})")
    metrics = {}
    estimated_camera_to_lidar, reason = register_camera(camera, lidar, initial_pose, settings, metrics)
    if estimated_camera_to_lidar is None:
        raise SystemExit(f"ICP failed ({reason})")

    # Step 5: Compare the recovered 4 × 4 transform against the hidden ground truth.
    translation_error_m, rotation_error_deg = pose_difference(estimated_camera_to_lidar, expected_camera_to_lidar)
    print("Known camera-to-LiDAR transform")
    print(np.array2string(expected_camera_to_lidar, precision=4, suppress_small=True))
    print("Estimated camera-to-LiDAR transform")
    print(np.array2string(estimated_camera_to_lidar, precision=4, suppress_small=True))
    print(f"ICP fitness {metrics['fitness']:.3f} and inlier RMSE {metrics['rmse']:.4f} m")
    print(f"Translation error {translation_error_m:.4f} m and rotation error {rotation_error_deg:.3f} degrees")


if __name__ == "__main__":
    main()
