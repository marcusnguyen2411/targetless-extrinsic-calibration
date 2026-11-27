# Align 3D camera points to a LiDAR reference using Open3D.
#
# This module is the pure-geometry heart of the package (no ROS dependency, so
# it runs identically inside the live ROS node and in `examples/synthetic_registration.py`).
#
# Both clouds contain XYZ positions in meters in their own sensor frames.
# Calibration runs in two stages:
#   1. Global search (`prepare_fpfh` + `estimate_initial_pose`): finds a rough
#      camera-to-LiDAR transform from scratch using FPFH shape descriptors and
#      RANSAC, with zero prior mounting guess.
#   2. Local refinement (`register_camera`): polishes that rough pose (or an
#      already-accepted pose on later ticks) using point-to-point ICP and checks
#      overlap, RMSE, physical distance, and step-size limits.
#   3. Multi-scan confirmation (`confirm_initial_pose`): verifies that several
#      fresh, independent scan pairs agree before a new global pose is committed.

# Author: Khoa Nguyen
# Email: minhkhoa.ee@outlook.com
# Copyright: 2021, Nova UTD
# License: MIT License

import numpy as np
import open3d as o3d


def prepare_fpfh(sensor_cloud, config):
    # Return a coarse cloud and one 33-bin shape descriptor per retained point.
    #
    # A Fast Point Feature Histogram (FPFH) encodes the local 3D geometry (angles
    # between surface normals) around each point. Because these angles depend on
    # shape rather than coordinate axes, similar structures—like a pillar, corner,
    # or bumper—produce matching descriptors across the LiDAR and camera views
    # even when their relative orientation is completely unknown.
    # Downsample into cubes of size `fpfh_voxel_size_m`, replacing each cube's
    # points with their centroid. This speeds up global search and equalizes
    # density between a dense near-range depth camera and a sparser LiDAR.
    feature_cloud = sensor_cloud.voxel_down_sample(config.fpfh_voxel_size_m)
    if len(feature_cloud.points) < config.min_points:
        return None, None  # Too little geometry remains to find a reliable match.

    # Estimate the surface normal at every coarse point using neighbors within
    # `fpfh_normal_radius_m` (capped at 30 neighbors). Orienting all normals
    # toward `[0, 0, 0]` (the sensor's own origin) ensures front-facing surfaces
    # have consistent normal signs instead of flipping randomly ±180 deg, which
    # would otherwise ruin FPFH histogram matching.
    feature_cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(
        radius=config.fpfh_normal_radius_m, max_nn=30,
    ))
    feature_cloud.orient_normals_towards_camera_location(np.zeros(3))

    # Compute a 33-value descriptor (three 11-bin angular histograms) for each
    # point using neighbors inside `fpfh_feature_radius_m` (up to 100 neighbors).
    # The resulting `data` matrix has shape (33, N) for N retained points.
    fpfh_descriptors = o3d.pipelines.registration.compute_fpfh_feature(
        feature_cloud, o3d.geometry.KDTreeSearchParamHybrid(radius=config.fpfh_feature_radius_m, max_nn=100),
    )
    return feature_cloud, fpfh_descriptors


def overlap_rejection(registration_result, stage, min_fitness, min_points):
    # Require both an absolute match count and a fraction of the source cloud.
    #
    # Checking both prevents two edge-case false positives:
    #   - High fitness on a tiny cloud (e.g., 10/10 = 1.00 fitness, but only 10 points).
    #   - Many matches on a huge cloud that barely overlaps (e.g., 35/1000 = 0.035 fitness).
    # Returns a human-readable rejection reason, or None if the overlap passes.
    match_count = len(registration_result.correspondence_set)
    if (not np.isfinite(registration_result.fitness)
            or match_count < min_points or registration_result.fitness < min_fitness):
        return (f"insufficient {stage} overlap (fitness {registration_result.fitness:.2f}, "
                f"minimum {min_fitness:.2f}; matches {match_count}, minimum {min_points})")
    return None


def estimate_initial_pose(camera_cloud, lidar_feature_pair, config, metrics=None, report_features=None):
    # Find a rough camera-to-LiDAR transform from FPFH matches with RANSAC.
    #
    # `lidar_feature_pair` is the precomputed `(cloud, descriptors)` tuple from
    # `prepare_fpfh()` so multi-camera rigs compute LiDAR features only once per
    # pass. Optional `metrics` dict and `report_features` callback expose scores
    # and descriptor stats for diagnostics.
    # Returns `(4x4 matrix, None)` on success or `(None, rejection reason)`.
    lidar_feature_cloud, lidar_descriptors = lidar_feature_pair
    # Skip camera feature computation when the LiDAR cloud itself is too sparse.
    if lidar_feature_cloud is None:
        if report_features is not None:
            report_features(None, "not computed: too few LiDAR points after FPFH downsampling")
        return None, "too few points for FPFH"

    camera_feature_cloud, camera_descriptors = prepare_fpfh(camera_cloud, config)
    if report_features is not None:
        rejection_reason = (
            "not computed: too few points after FPFH downsampling" if camera_feature_cloud is None else None
        )
        report_features(camera_descriptors, rejection_reason)
    if camera_feature_cloud is None:
        return None, "too few points for FPFH"

    registration = o3d.pipelines.registration
    # Random Sample Consensus (RANSAC) picks 3 feature-matched point pairs at a
    # time, solves the unique rigid 3D transform that aligns those 3 points, and
    # scores how well that transform aligns the entire rest of the cloud.
    ransac_result = registration.registration_ransac_based_on_feature_matching(
        camera_feature_cloud, lidar_feature_cloud, camera_descriptors, lidar_descriptors,
        True,  # Mutual filter: keep pairs where A is B's closest feature AND B is A's.
        config.ransac_max_distance_m,
        registration.TransformationEstimationPointToPoint(False),  # Rigid only (with_scaling=False).
        3,  # Minimum sample size (3 non-collinear points define a 3D rigid pose).
        [
            # Fast pre-checks that discard impossible 3-point samples before full scoring:
            # 1) Rigid motion preserves distances between points. If two camera points
            #    are 1.0 m apart but their proposed LiDAR matches are 0.7 m apart,
            #    0.7 / 1.0 < 0.9 fails immediately.
            registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
            # 2) Transformed correspondences must land within ransac_max_distance_m.
            registration.CorrespondenceCheckerBasedOnDistance(config.ransac_max_distance_m),
        ],
        registration.RANSACConvergenceCriteria(config.ransac_max_iterations, config.ransac_confidence),
    )
    if metrics is not None:
        metrics.update(fitness=float(ransac_result.fitness), matches=len(ransac_result.correspondence_set))

    # RANSAC's 4 × 4 matrix maps homogeneous points from the camera cloud frame to LiDAR:
    #
    #                     [ r00  r01  r02  tx ]
    #   camera_to_lidar = [ r10  r11  r12  ty ]
    #                     [ r20  r21  r22  tz ]
    #                     [  0    0    0    1 ]
    #
    # The top-left 3 × 3 rotates coordinates into LiDAR axes. The last column
    # `[tx, ty, tz]` is the camera origin in LiDAR coordinates (meters).
    # Example: identity rotation + translation `[1, 0, 0]` maps camera point
    # `[2, 3, 4, 1]` to LiDAR point `[3, 3, 4, 1]`.
    camera_to_lidar = np.asarray(ransac_result.transformation)
    if camera_to_lidar.shape != (4, 4) or not np.isfinite(camera_to_lidar).all():
        return None, "invalid RANSAC transform"
    # Reject weak global hypotheses before spending time asking ICP to refine them.
    rejection_reason = overlap_rejection(ransac_result, "RANSAC", config.ransac_min_fitness, config.min_points)
    if rejection_reason:
        return None, rejection_reason
    return camera_to_lidar.copy(), None


def pose_difference(camera_to_lidar, reference_camera_to_lidar):
    # Compare two 4 × 4 transforms for the same frames in meters and degrees.
    #
    # Used in four places across the pipeline:
    #   - Bounding ICP's single-step jump from its initial guess.
    #   - Checking pairwise agreement across multi-scan confirmations.
    #   - Preventing long-term ICP drift away from the accepted anchor pose.
    #   - Scoring estimation error against ground truth in tests and examples.
    # Euclidean distance between the two camera origins in LiDAR coordinates.
    # Example: [1.00, 0, 0] and [1.03, 0, 0] are 0.03 m apart.
    translation_difference_m = np.linalg.norm(camera_to_lidar[:3, 3] - reference_camera_to_lidar[:3, 3])

    # Because a rotation matrix's transpose is its inverse, `R_est @ R_ref.T`
    # yields the relative rotation between them. Any 3D rotation by angle theta
    # has trace(R) = 1 + 2*cos(theta), so cos(theta) = (trace - 1) / 2.
    # Examples: identical rotations -> trace=3 -> cos=1 -> 0 deg;
    #           90-degree turn      -> trace=1 -> cos=0 -> 90 deg.
    relative_rotation = camera_to_lidar[:3, :3] @ reference_camera_to_lidar[:3, :3].T
    # Clamp to [-1, 1] so tiny floating-point overshoot (e.g., 1.0000000002) cannot yield NaN.
    rotation_difference_deg = np.degrees(np.arccos(np.clip((np.trace(relative_rotation) - 1) / 2, -1, 1)))
    return float(translation_difference_m), float(rotation_difference_deg)


def confirm_initial_pose(
    pending_by_camera, camera_name, cloud_frame_ids, camera_to_lidar,
    lidar_stamp, camera_stamp, config,
):
    # Track pairwise agreement across distinct scan pairs for one camera.
    #
    # Why this helps: RANSAC is randomized, so a single scan pair can occasionally
    # latch onto a plausible-looking wrong alignment. Requiring N independent
    # estimates from fresh scans to all agree within `pose_agreement_translation_m`
    # and `pose_agreement_rotation_deg` filters out lucky false matches before the
    # node writes YAML or updates the live URDF.
    #
    # Updates `pending_by_camera` in place and returns `(confirmed, status_reason)`.
    # `cloud_frame_ids` is `(lidar_frame_id, camera_frame_id)`.
    scan_stamp_pair = ((lidar_stamp.sec, lidar_stamp.nanosec),
                       (camera_stamp.sec, camera_stamp.nanosec))
    previous_candidate = pending_by_camera.get(camera_name)
    saved_poses, saved_scan_pairs = [], []
    reset_reason = None

    # Only compare against prior pending estimates if both sensors are still
    # publishing in the exact same coordinate frames.
    if previous_candidate is not None and previous_candidate["frames"] == cloud_frame_ids:
        # `saved_poses[i]` was estimated from the scan pair `saved_scan_pairs[i]`.
        saved_poses = previous_candidate["poses"]
        saved_scan_pairs = previous_candidate["observations"]

        # Reject duplicate captures: BOTH the LiDAR scan and camera scan must be
        # new (not seen in any earlier confirmation) to count as a new vote.
        # Example: if LiDAR stalled on t=100 while camera moved to t=101, that
        # shares LiDAR t=100 and does NOT add a new confirmation.
        if any(
            scan_stamp_pair[0] == earlier_scan_pair[0] or scan_stamp_pair[1] == earlier_scan_pair[1]
            for earlier_scan_pair in saved_scan_pairs
        ):
            # Edge case: if this camera already reached N/N confirmations but
            # the previous URDF/YAML commit failed and is retrying on the same
            # scan, allow it through as long as the recomputed pose still agrees.
            if len(saved_poses) >= config.initial_pose_confirmations and all(
                    translation_difference_m <= config.pose_agreement_translation_m
                    and rotation_difference_deg <= config.pose_agreement_rotation_deg
                    for translation_difference_m, rotation_difference_deg in (
                        pose_difference(camera_to_lidar, earlier_pose) for earlier_pose in saved_poses
                    )):
                return True, f"{len(saved_poses)} independent estimates agree"
            return False, f"waiting for new LiDAR and camera scans ({len(saved_poses)}/{config.initial_pose_confirmations})"

        # Check agreement against EVERY stored pose, not just the most recent one.
        # Pairwise checking stops a "staircase" drift (e.g., 0.00 m -> +0.04 m -> +0.08 m
        # where consecutive steps look <= 0.05 m apart, yet first and last disagree by 0.08 m).
        for earlier_pose in saved_poses:
            translation_difference_m, rotation_difference_deg = pose_difference(camera_to_lidar, earlier_pose)
            if (translation_difference_m > config.pose_agreement_translation_m
                    or rotation_difference_deg > config.pose_agreement_rotation_deg):
                saved_poses, saved_scan_pairs = [], []  # Restart confirmation window from this new pose.
                reset_reason = (f"estimate changed {translation_difference_m:.2f} m, {rotation_difference_deg:.1f} deg; "
                                "restarting confirmations")
                break

    # Append a copy of the new pose and keep at most `initial_pose_confirmations` entries.
    saved_poses = [*saved_poses, camera_to_lidar.copy()][-config.initial_pose_confirmations:]
    saved_scan_pairs = [*saved_scan_pairs, scan_stamp_pair][-config.initial_pose_confirmations:]
    # Keep confirmations until the caller actually commits the pose (in
    # `accept_camera_poses`), so a delayed TF lookup or failed URDF service call
    # can retry without throwing away its confirmation history.
    pending_by_camera[camera_name] = {
        "frames": cloud_frame_ids, "poses": saved_poses, "observations": saved_scan_pairs,
    }
    if len(saved_poses) >= config.initial_pose_confirmations:
        return True, f"{len(saved_poses)} independent estimates agree"
    reason = reset_reason or "waiting for consistent estimates"
    return False, f"{reason} ({len(saved_poses)}/{config.initial_pose_confirmations})"


def register_camera(camera_cloud, lidar_cloud, initial_camera_to_lidar, config, metrics=None):
    # Refine a camera-to-LiDAR guess with Iterative Closest Point (ICP).
    #
    # ICP alternates between pairing each transformed camera point with its
    # nearest LiDAR point (within `icp_max_distance_m`) and solving the rigid
    # transform that minimizes squared distances. `initial_camera_to_lidar` is
    # either a fresh RANSAC estimate or an already-accepted cached pose.
    # Returns `(4x4 matrix, None)` on acceptance or `(None, rejection reason)`.
    if len(camera_cloud.points) < config.min_points or len(lidar_cloud.points) < config.min_points:
        return None, "too few points"

    # The camera cloud is the moving source; the LiDAR cloud stays fixed as target.
    icp_result = o3d.pipelines.registration.registration_icp(
        camera_cloud,
        lidar_cloud,
        config.icp_max_distance_m,  # Ignore candidate pairs farther apart than this (meters).
        initial_camera_to_lidar,  # Starting 4 × 4 guess (from RANSAC or cached pose).
        o3d.pipelines.registration.TransformationEstimationPointToPoint(),  # Minimize 3D point distances.
        # Stop early on convergence or cap runtime at `icp_max_iterations`.
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=config.icp_max_iterations),
    )
    # ICP returns a *full* camera-to-LiDAR matrix (not a delta). For example,
    # if the initial guess was x = 1.00 m and ICP nudges it by +0.05 m, the
    # returned matrix has translation x = 1.05 m.
    camera_to_lidar = np.asarray(icp_result.transformation)
    if camera_to_lidar.shape != (4, 4) or not np.isfinite(camera_to_lidar).all():
        return None, "invalid ICP transform"  # Never publish a non-finite pose.
    if metrics is not None:
        metrics.update(fitness=float(icp_result.fitness), rmse=float(icp_result.inlier_rmse),
                       matches=len(icp_result.correspondence_set))

    # Gate 1 — Overlap: require both sufficient fraction (fitness) and count.
    # Example: 40 matches out of 200 camera points gives fitness = 0.20.
    rejection_reason = overlap_rejection(icp_result, "ICP", config.icp_min_fitness, config.min_points)
    if rejection_reason:
        return None, rejection_reason

    # Gate 2 — Tightness: inlier RMSE is the root-mean-square distance (meters)
    # across the matched point pairs. High RMSE means surfaces do not sit flush.
    if not np.isfinite(icp_result.inlier_rmse) or icp_result.inlier_rmse > config.icp_max_rmse_m:
        return None, f"ICP match error too high (RMSE {icp_result.inlier_rmse:.3f} m)"

    # Gate 3 — Physical plausibility: `camera_to_lidar[:3, 3]` is the camera
    # origin in LiDAR coordinates. Reject poses that place the camera farther
    # from the LiDAR than physically possible on this vehicle/rig.
    camera_distance_m = np.linalg.norm(camera_to_lidar[:3, 3])
    if camera_distance_m > config.max_camera_lidar_distance_m:
        return None, (f"camera-to-LiDAR distance too large ({camera_distance_m:.2f} m, "
                      f"maximum {config.max_camera_lidar_distance_m:.2f} m)")

    # Gate 4 — Step size: verify ICP only refined the starting guess rather than
    # jumping wildly onto a different structure in the scene.
    # Example: moving x from 1.0 m to 1.6 m (0.6 m jump) exceeds the 0.5 m default.
    correction_distance_m, correction_angle_deg = pose_difference(camera_to_lidar, initial_camera_to_lidar)
    if correction_distance_m > config.icp_max_translation_m or correction_angle_deg > config.icp_max_rotation_deg:
        return None, f"ICP correction too large ({correction_distance_m:.2f} m, {correction_angle_deg:.1f} deg)"
    return camera_to_lidar.copy(), None  # Input `camera_cloud` is never mutated in place.
