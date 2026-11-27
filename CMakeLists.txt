cmake_minimum_required(VERSION 3.10)
# Pure-Python ROS 2 package installed via ament_cmake_python (no C/C++ compiler needed).
project(lidar_camera_calibration NONE)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)

# Install the `lidar_camera_calibration` Python package into the workspace overlay.
ament_python_install_package(${PROJECT_NAME})
# Install the ROS 2 node executable shim so `ros2 run` / `ros2 launch` can find it.
install(PROGRAMS scripts/lidar_camera_registration DESTINATION lib/${PROJECT_NAME})
# Install sample YAML profiles, launch files, and the RViz preset into package share.
install(DIRECTORY config launch rviz DESTINATION share/${PROJECT_NAME})
install(FILES LICENSE DESTINATION share/${PROJECT_NAME})

# Register the unit and ROS integration pytest suite for `colcon test`.
if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(calibration test
    APPEND_ENV "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}"
    TIMEOUT 90
  )
endif()

ament_package()
