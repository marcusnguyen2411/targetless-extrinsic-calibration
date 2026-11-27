# Diagnostic summaries for LiDAR-camera calibration.
#
# When targetless registration rejects a pose (or refuses to start), knowing
# *where* in the pipeline points disappeared or quality dropped saves hours of
# guessing. This module formats already-computed numbers from each stage—cloud
# filtering, ground/wall removal, FPFH descriptors, RANSAC, and ICP—into concise
# log lines without running any extra registration math.

import numpy as np


def cloud_diagnostics(name, msg, valid_count, cropped_count, voxel_count, cloud, walls, removed):
    # Format a point-survival funnel and bounding box for one prepared cloud.
    #
    # Reading the counts left to right (`raw -> finite_xyz -> cropped -> voxel ->
    # matching`) shows exactly which preprocessing step trimmed points. The XYZ
    # min/max/centroid are in the message's original sensor frame, making it easy
    # to spot a misconfigured crop box or an empty depth stream.
    points = np.asarray(cloud.points)
    if len(points):
        def vector(values):
            return "[" + ", ".join(f"{value:.2f}" for value in values) + "]"

        geometry = (f"xyz_min_m={vector(points.min(axis=0))}, "
                    f"xyz_max_m={vector(points.max(axis=0))}, "
                    f"centroid_m={vector(points.mean(axis=0))}")
    else:
        geometry = "xyz_bounds=empty"
    wall_summary = "disabled" if walls is None else f"{walls} patches, {removed} points removed"
    stamp = msg.header.stamp
    return (f"Point cloud {name}: frame={msg.header.frame_id}, "
            f"stamp={stamp.sec}.{stamp.nanosec:09d}, raw={msg.width * msg.height}, "
            f"finite_xyz={valid_count}, cropped={cropped_count}, voxel={voxel_count}, "
            f"wall_filter={wall_summary}, matching={len(points)}, {geometry}")


def log_fpfh_diagnostics(logger, name, features, reason=None):
    # Log summary statistics for the 33-bin FPFH descriptors used in global search.
    #
    # Open3D stores FPFH descriptors as a (33, N) matrix: one column per coarse
    # point, divided into three 11-bin angular histograms describing local shape.
    # Useful debugging clues from this log:
    #   - High `all_zero` count: points are too isolated for `fpfh_feature_radius_m`
    #     (try increasing `fpfh_voxel_size_m` or `fpfh_feature_radius_multiplier`).
    #   - Very low `mean_bin_std`: the scene is mostly flat/featureless geometry.
    if reason:
        logger.info(f"FPFH {name}: {reason}")
        return
    try:
        descriptors = np.asarray(features.data)
        if descriptors.ndim != 2 or descriptors.shape[0] != 33:
            raise ValueError("expected a 33-by-N descriptor matrix")
        # Keep only columns where all 33 bins are finite numbers.
        finite = np.isfinite(descriptors).all(axis=0)
        valid = descriptors[:, finite]
        # An all-zero descriptor usually means no neighbors fell inside the
        # feature search radius around that point.
        zero_count = int(np.count_nonzero(np.all(valid == 0, axis=0)))
        summary = (f"descriptors={descriptors.shape[1]}, finite={valid.shape[1]}, "
                   f"all_zero={zero_count}")
        if valid.shape[1]:
            mean = np.mean(valid, axis=1)
            spread = float(np.mean(np.std(valid, axis=1)))
            # Display the mean descriptor split into its three 11-bin sub-histograms.
            groups = ["[" + ", ".join(f"{value:.1f}" for value in mean[start:start + 11]) + "]"
                      for start in (0, 11, 22)]
            summary += f", mean_bin_std={spread:.2f}, mean_histograms=" + " ".join(groups)
        logger.info(f"FPFH {name}: {summary}")
    except Exception as exc:
        # Diagnostics must never stop a registration attempt.
        logger.info(f"FPFH {name}: descriptor summary unavailable ({exc})")


def lidar_ground_diagnostics(cropped, removed, remaining, inliers, height, tilt, imu_count, tolerance):
    # Summarize the IMU-assisted LiDAR ground plane fit for tuning.
    #
    # `height` (meters) is where the fitted plane crosses Z under the reference
    # origin; `tilt` (degrees) is the plane normal's angle from IMU-derived up.
    return (f"LiDAR ground: cropped={cropped}, removed={removed}, "
            f"remaining={remaining}, plane_inliers={inliers}, "
            f"height_at_reference={height:.3f} m, tilt_from_up={tilt:.1f} deg, "
            f"imu_samples={imu_count}, tolerance={tolerance:.3f} m")


def camera_ground_diagnostics(name, cropped, removed, remaining, tolerance):
    # Summarize how many points the camera floor-plane filter removed.
    return (f"Camera ground {name}: cropped={cropped}, removed={removed}, "
            f"remaining={remaining}, tolerance={tolerance:.3f} m")


def wall_filter_diagnostics(name, walls, removed, remaining, elapsed):
    # Summarize wall-patch removal counts and runtime for one sensor.
    return (f"Wall filter {name}: {walls} patches, {removed} points removed, "
            f"{remaining} remain, {elapsed:.2f}s")


def cloud_processing_failure_diagnostics(name, msg, valid_count, exc):
    # Report which sensor cloud failed preprocessing (e.g., missing TF or IMU).
    return (f"Point cloud {name}: frame={msg.header.frame_id}, raw={msg.width * msg.height}, "
            f"finite_xyz={valid_count}, processing failed: {exc}")


def cloud_summary_unavailable_diagnostics(name, exc):
    # Fallback message when computing optional cloud stats raises an error.
    return f"Point cloud {name}: diagnostic summary unavailable ({exc})"


def log_fpfh_preparation_started(logger, name):
    # Log DEBUG timing markers before starting slow FPFH/RANSAC work.
    if name == "lidar":
        logger.debug("Calibration quality: preparing LiDAR FPFH")
    else:
        logger.debug(f"Calibration quality {name}: starting FPFH/RANSAC")


def log_lidar_fpfh_preparation_time(logger, elapsed):
    # Log how long the shared LiDAR FPFH descriptor computation took.
    logger.debug(f"Calibration quality: LiDAR FPFH took {elapsed:.2f}s")


def ransac_quality_diagnostics(name, metrics, config, elapsed):
    # Show RANSAC overlap vs active minimums so operators can tune thresholds.
    return (f"Calibration quality {name}: RANSAC fitness {metrics['fitness']:.3f} "
            f"(minimum {config.ransac_min_fitness:.3f}), "
            f"{metrics['matches']} matches (minimum {config.min_points}), "
            f"{elapsed:.2f}s")


def icp_quality_diagnostics(name, metrics, config):
    # Show ICP overlap and RMSE vs active limits for pose quality inspection.
    return (f"Calibration quality {name}: ICP fitness {metrics['fitness']:.3f} "
            f"(minimum {config.icp_min_fitness:.3f}), "
            f"RMSE {metrics['rmse']:.3f} m (maximum {config.icp_max_rmse_m:.3f} m), "
            f"{metrics['matches']} matches (minimum {config.min_points})")
