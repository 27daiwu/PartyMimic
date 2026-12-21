# DEV PC only (never shipped): the loopback robot simulator for the exit-path checks, DDS / log stress, C++ golden actions for the packager parity check, the full logic regression check.




add_executable(sim_robot sim_robot.cpp)
target_link_libraries(sim_robot PRIVATE pm_robot)


add_executable(dds_stress dds_stress.cpp)
target_link_libraries(dds_stress PRIVATE pm_robot)
add_executable(golden_actions golden_actions.cpp)
target_link_libraries(golden_actions PRIVATE pm_policy)

add_executable(audio_test audio_test.cpp)
target_link_libraries(audio_test PRIVATE pm_robot)
