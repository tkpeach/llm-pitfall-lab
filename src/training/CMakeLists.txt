add_library(lab_training STATIC qwen35.cpp checkpoint.cpp)
target_include_directories(lab_training PUBLIC "${PROJECT_SOURCE_DIR}/src"
  PRIVATE "${PROJECT_SOURCE_DIR}/third_party/nlohmann/include")
target_link_libraries(lab_training PUBLIC lab_model lab_checkpoint PRIVATE lab_storage)
target_compile_options(lab_training PRIVATE -Wall -Wextra -Wpedantic)
