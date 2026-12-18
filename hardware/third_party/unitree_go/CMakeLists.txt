cmake_minimum_required(VERSION 3.8)
project(unitree_go)
find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/BmsState.msg"
  "msg/IMUState.msg"
  "msg/LowState.msg"
  "msg/MotorState.msg"
  "msg/SportModeState.msg"
  "msg/TimeSpec.msg"

)
ament_export_dependencies(rosidl_default_runtime)
ament_package()
