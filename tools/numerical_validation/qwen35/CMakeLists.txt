# 构建独立观测探针，调用正式模型实现；不链接测试，也不依赖测试开关。
add_executable(lab_qwen35_probe probe.cpp)
target_include_directories(lab_qwen35_probe PRIVATE "${PROJECT_SOURCE_DIR}/third_party/nlohmann/include")
target_link_libraries(lab_qwen35_probe PRIVATE lab_model lab_compute lab_resources)
target_compile_options(lab_qwen35_probe PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(lab_qwen35_probe PROPERTIES BUILD_RPATH "${LAB_MLX_ROOT}/lib")

add_executable(lab_qwen35_interpret interpret.cpp)
target_include_directories(lab_qwen35_interpret PRIVATE "${PROJECT_SOURCE_DIR}/third_party/nlohmann/include")
target_link_libraries(lab_qwen35_interpret PRIVATE lab_model lab_compute lab_resources)
target_compile_options(lab_qwen35_interpret PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(lab_qwen35_interpret PROPERTIES BUILD_RPATH "${LAB_MLX_ROOT}/lib")

add_executable(lab_qwen35_benchmark benchmark.cpp)
target_include_directories(lab_qwen35_benchmark PRIVATE "${PROJECT_SOURCE_DIR}/third_party/nlohmann/include")
target_link_libraries(lab_qwen35_benchmark PRIVATE lab_model lab_compute lab_resources)
target_compile_options(lab_qwen35_benchmark PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(lab_qwen35_benchmark PROPERTIES BUILD_RPATH "${LAB_MLX_ROOT}/lib")
