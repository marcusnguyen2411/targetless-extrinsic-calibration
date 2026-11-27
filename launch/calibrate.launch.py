# Launch the targetless LiDAR-camera calibration node and optional RViz view.
#
# Run with a custom vehicle profile:
# ros2 launch lidar_camera_calibration calibrate.launch.py \
#     config_file:=/path/to/my_vehicle.yaml
#
# Run inside a namespace with the preconfigured RViz display:
# ros2 launch lidar_camera_calibration calibrate.launch.py \
#     config_file:=/path/to/my_vehicle.yaml \
#     namespace:=robot1 rviz:=true rviz_fixed_frame:=lidar_link

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    package_share = FindPackageShare("lidar_camera_calibration")
    namespace = LaunchConfiguration("namespace")
    rviz_topic_prefix = LaunchConfiguration("rviz_topic_prefix")
    # TF listeners normally subscribe to absolute names. Share the same
    # remaps between calibration and RViz when a rig publishes namespaced TF.
    tf_remappings = [
        ("/tf", LaunchConfiguration("tf_topic")),
        ("/tf_static", LaunchConfiguration("tf_static_topic")),
    ]
    return LaunchDescription([
        # Path to the ROS parameter YAML (defaults to the single-camera sample).
        DeclareLaunchArgument(
            "config_file",
            default_value=PathJoinSubstitution([
                package_share, "config", "vehicle.yaml",
            ]),
            description="Path to a vehicle's ROS parameter YAML file.",
        ),
        # Scopes relative sensor, output, and URDF topics for both nodes.
        # Absolute topic names (starting with "/") ignore the namespace.
        DeclareLaunchArgument("namespace", default_value="", description="ROS namespace for calibration and RViz."),
        DeclareLaunchArgument(
            "tf_topic", default_value="/tf",
            description="Dynamic TF topic. Use tf to resolve it within the launch namespace.",
        ),
        DeclareLaunchArgument(
            "tf_static_topic", default_value="/tf_static",
            description="Static TF topic. Use tf_static to resolve it within the launch namespace.",
        ),
        # Set rviz:=true on a desktop session to inspect prepared inputs and overlays.
        DeclareLaunchArgument("rviz", default_value="false", description="Open RViz with the calibration displays."),
        # Must match the LiDAR cloud's header.frame_id (or any TF frame linked to it)
        # so RViz can render the registered_points overlay in LiDAR coordinates.
        DeclareLaunchArgument("rviz_fixed_frame", default_value="lidar_link",
                              description="LiDAR cloud frame or a TF frame connected to it."),
        # If your YAML overrides output_topic_prefix, pass the same prefix here
        # so RViz subscribes to the renamed visualization topics.
        DeclareLaunchArgument("rviz_topic_prefix", default_value="lidar_camera_calibration",
                              description="Match output_topic_prefix in the calibration profile."),
        # Main targetless calibration node.
        Node(
            package="lidar_camera_calibration",
            executable="lidar_camera_registration",
            name="lidar_camera_registration",
            namespace=namespace,
            parameters=[LaunchConfiguration("config_file")],
            remappings=tf_remappings,
            output="screen",
        ),
        # Optional RViz window preloaded with rviz/calibration.rviz.
        Node(
            package="rviz2",
            executable="rviz2",
            namespace=namespace,
            condition=IfCondition(LaunchConfiguration("rviz")),
            arguments=["-d", PathJoinSubstitution([package_share, "rviz", "calibration.rviz"]),
                       "-f", LaunchConfiguration("rviz_fixed_frame")],
            # The preset file hardcodes the default "lidar_camera_calibration/..."
            # topic names; remapping rewires them if `rviz_topic_prefix` changed.
            remappings=[
                *tf_remappings,
                ("lidar_camera_calibration/calibration_input/lidar", [rviz_topic_prefix, "/calibration_input/lidar"]),
                ("lidar_camera_calibration/registered_points", [rviz_topic_prefix, "/registered_points"]),
            ],
            output="screen",
        ),
    ])
