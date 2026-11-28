add_library(lab_model STATIC qwen35.cpp qwen35_config.cpp qwen35_loader.cpp qwen35_state.cpp qwen35_adapter.cpp)
target_include_directories(lab_model PUBLIC "${PROJECT_SOURCE_DIR}/src"
  PRIVATE "${PROJECT_SOURCE_DIR}/third_party/nlohmann/include")
target_link_libraries(lab_model PUBLIC lab_compute PRIVATE lab_storage)
target_compile_options(lab_model PRIVATE -Wall -Wextra -Wpedantic)
