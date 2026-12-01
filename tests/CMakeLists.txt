# 测试可执行文件和 CTest 注册；仅由根 BUILD_TESTING 选项控制。
find_program(LAB_UV_EXECUTABLE uv REQUIRED)
add_executable(lab_checkpoint_store checkpoint/store.cpp)
target_include_directories(lab_checkpoint_store PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(lab_checkpoint_store PRIVATE lab_checkpoint)
target_compile_options(lab_checkpoint_store PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME checkpoint.store COMMAND "$<TARGET_FILE:lab_checkpoint_store>")
set_tests_properties(checkpoint.store PROPERTIES LABELS "host")
add_executable(lab_resources_writer resources/writer.cpp)
target_include_directories(lab_resources_writer PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(lab_resources_writer PRIVATE lab_resources)
target_compile_options(lab_resources_writer PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME resources.writer COMMAND "$<TARGET_FILE:lab_resources_writer>")
set_tests_properties(resources.writer PROPERTIES LABELS "host")
add_test(NAME checkpoint.transactions COMMAND "${Python3_EXECUTABLE}"
  "${PROJECT_SOURCE_DIR}/tests/test_checkpoint_cli.py" --binary "$<TARGET_FILE:pitfall-lab>")
set_tests_properties(checkpoint.transactions PROPERTIES LABELS "host")
add_executable(lab_resources_preflight resources/preflight.cpp)
target_include_directories(lab_resources_preflight PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(lab_resources_preflight PRIVATE lab_resources)
target_compile_options(lab_resources_preflight PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME resources.preflight COMMAND "$<TARGET_FILE:lab_resources_preflight>")
set_tests_properties(resources.preflight PROPERTIES LABELS "host")
add_test(NAME resources.cli COMMAND "${Python3_EXECUTABLE}"
  "${PROJECT_SOURCE_DIR}/tests/test_resources_cli.py" --binary "$<TARGET_FILE:pitfall-lab>")
set_tests_properties(resources.cli PROPERTIES LABELS "host")
# 原生用例隔离校验/计分契约，CLI 用例验证文件到报告的完整链路；两者均不需要 GPU。
add_executable(lab_task_contract task/contract.cpp)
target_include_directories(lab_task_contract PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(lab_task_contract PRIVATE lab_task)
target_compile_options(lab_task_contract PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME task.contract COMMAND "$<TARGET_FILE:lab_task_contract>")
set_tests_properties(task.contract PROPERTIES LABELS "host")
add_test(NAME task.evaluate COMMAND "${Python3_EXECUTABLE}"
  "${PROJECT_SOURCE_DIR}/tests/test_evaluate.py" --binary "$<TARGET_FILE:pitfall-lab>"
  --fixtures "${PROJECT_SOURCE_DIR}/fixtures/task_contract.json")
set_tests_properties(task.evaluate PROPERTIES LABELS "host")
add_test(NAME task.dataset COMMAND "${Python3_EXECUTABLE}"
  "${PROJECT_SOURCE_DIR}/tests/checks/check_dataset.py"
  --root "${PROJECT_SOURCE_DIR}/fixtures/order-evaluation/v1" --binary "$<TARGET_FILE:pitfall-lab>")
add_test(NAME checks.dataset_failure_cases COMMAND "${Python3_EXECUTABLE}"
  "${PROJECT_SOURCE_DIR}/tests/checks/test_dataset.py"
  --root "${PROJECT_SOURCE_DIR}/fixtures/order-evaluation/v1")
set_tests_properties(task.dataset checks.dataset_failure_cases PROPERTIES LABELS "host")
add_executable(lab_gpu_smoke integration/gpu_smoke.cpp)
target_include_directories(lab_gpu_smoke PRIVATE "${PROJECT_BINARY_DIR}/generated")
target_link_libraries(lab_gpu_smoke PRIVATE lab_compute)
target_compile_options(lab_gpu_smoke PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(lab_gpu_smoke PROPERTIES
  BUILD_RPATH "${LAB_MLX_ROOT}/lib"
  RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
add_test(NAME project.docs COMMAND "${Python3_EXECUTABLE}"
  "${PROJECT_SOURCE_DIR}/tests/checks/check_project.py" docs --root "${PROJECT_SOURCE_DIR}")
add_test(NAME project.evidence COMMAND "${Python3_EXECUTABLE}"
  "${PROJECT_SOURCE_DIR}/tests/checks/check_project.py" evidence --root "${PROJECT_SOURCE_DIR}")
add_test(NAME project.build_boundary COMMAND "${Python3_EXECUTABLE}"
  "${PROJECT_SOURCE_DIR}/tests/checks/check_project.py" build --root "${PROJECT_SOURCE_DIR}"
  --build "${PROJECT_BINARY_DIR}" --binary "$<TARGET_FILE:pitfall-lab>"
  --gpu-binary "$<TARGET_FILE:lab_gpu_smoke>")
add_test(NAME dependencies.sdk COMMAND "${Python3_EXECUTABLE}"
  "${PROJECT_SOURCE_DIR}/cmake/mlx/locate_sdk.py" --root "${LAB_MLX_ROOT}")
add_test(NAME dependencies.lock COMMAND "${LAB_UV_EXECUTABLE}" lock --offline --check
  --project "${PROJECT_SOURCE_DIR}")
set_tests_properties(dependencies.lock PROPERTIES
  ENVIRONMENT "UV_CACHE_DIR=${PROJECT_SOURCE_DIR}/.cache/uv;UV_NO_PROGRESS=1")
add_test(NAME checks.failure_cases COMMAND "${Python3_EXECUTABLE}"
  "${PROJECT_SOURCE_DIR}/tests/checks/test_checks.py")
add_test(NAME cli.contract COMMAND "${Python3_EXECUTABLE}"
  "${PROJECT_SOURCE_DIR}/tests/test_cli.py" --binary "$<TARGET_FILE:pitfall-lab>")
file(MAKE_DIRECTORY "${PROJECT_BINARY_DIR}/test-work/gpu")
add_test(NAME gpu.smoke COMMAND "$<TARGET_FILE:lab_gpu_smoke>")
set_tests_properties(gpu.smoke PROPERTIES LABELS "gpu" RUN_SERIAL TRUE
  WORKING_DIRECTORY "${PROJECT_BINARY_DIR}/test-work/gpu")
add_executable(lab_runner_control runner/control.cpp)
target_include_directories(lab_runner_control PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(lab_runner_control PRIVATE lab_runner)
target_compile_options(lab_runner_control PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME runner.control COMMAND "$<TARGET_FILE:lab_runner_control>")
set_tests_properties(runner.control PROPERTIES LABELS "host")
add_executable(lab_training_lifecycle integration/training_lifecycle.cpp)
target_include_directories(lab_training_lifecycle PRIVATE
  "${PROJECT_SOURCE_DIR}/src" "${PROJECT_SOURCE_DIR}/third_party/nlohmann/include"
  "${PROJECT_BINARY_DIR}/generated")
target_link_libraries(lab_training_lifecycle PRIVATE lab_compute lab_checkpoint lab_runner)
target_compile_options(lab_training_lifecycle PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(lab_training_lifecycle PROPERTIES BUILD_RPATH "${LAB_MLX_ROOT}/lib")
file(MAKE_DIRECTORY "${PROJECT_BINARY_DIR}/test-work/training-lifecycle")
add_test(NAME training.lifecycle COMMAND "${Python3_EXECUTABLE}"
  "${PROJECT_SOURCE_DIR}/tests/test_training_lifecycle.py"
  --binary "$<TARGET_FILE:lab_training_lifecycle>")
set_tests_properties(training.lifecycle PROPERTIES LABELS "gpu" RUN_SERIAL TRUE
  WORKING_DIRECTORY "${PROJECT_BINARY_DIR}/test-work/training-lifecycle")
set_tests_properties(project.docs project.evidence project.build_boundary dependencies.sdk dependencies.lock
  checks.failure_cases cli.contract PROPERTIES LABELS "host")
get_property(lab_tests DIRECTORY PROPERTY TESTS)
set_tests_properties(${lab_tests} PROPERTIES TIMEOUT 60)

add_test(NAME training.driver_cleanup COMMAND "${Python3_EXECUTABLE}"
  "${PROJECT_SOURCE_DIR}/tests/test_training_lifecycle_driver.py")
set_tests_properties(training.driver_cleanup PROPERTIES LABELS "host" TIMEOUT 15)
# 让驱动超时先发生，以验证驱动自身能终止并回收失控 worker。
set_tests_properties(training.lifecycle PROPERTIES TIMEOUT 120)

add_executable(lab_gated_delta integration/gated_delta.cpp)
target_link_libraries(lab_gated_delta PRIVATE lab_compute)
target_compile_options(lab_gated_delta PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(lab_gated_delta PROPERTIES BUILD_RPATH "${LAB_MLX_ROOT}/lib")
add_test(NAME compute.gated_delta COMMAND "$<TARGET_FILE:lab_gated_delta>")
set_tests_properties(compute.gated_delta PROPERTIES LABELS "gpu" RUN_SERIAL TRUE TIMEOUT 60)

add_executable(lab_compute_tensor integration/compute_tensor.cpp)
target_include_directories(lab_compute_tensor PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(lab_compute_tensor PRIVATE lab_compute)
target_compile_options(lab_compute_tensor PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(lab_compute_tensor PROPERTIES BUILD_RPATH "${LAB_MLX_ROOT}/lib")
add_test(NAME compute.tensor COMMAND "$<TARGET_FILE:lab_compute_tensor>")
set_tests_properties(compute.tensor PROPERTIES LABELS "gpu" RUN_SERIAL TRUE TIMEOUT 60)

add_executable(lab_compute_public_headers integration/public_headers.cpp)
target_include_directories(lab_compute_public_headers PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(lab_compute_public_headers PRIVATE lab_training)
target_compile_options(lab_compute_public_headers PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME compute.public_headers COMMAND "$<TARGET_FILE:lab_compute_public_headers>")
set_tests_properties(compute.public_headers PROPERTIES LABELS "host")

add_executable(lab_qwen35_config model/config.cpp)
target_include_directories(lab_qwen35_config PRIVATE "${PROJECT_SOURCE_DIR}/third_party/nlohmann/include")
target_link_libraries(lab_qwen35_config PRIVATE lab_model)
set_target_properties(lab_qwen35_config PROPERTIES BUILD_RPATH "${LAB_MLX_ROOT}/lib")
add_test(NAME model.config COMMAND "$<TARGET_FILE:lab_qwen35_config>"
  "${PROJECT_SOURCE_DIR}/fixtures/qwen35-4b/config.json")
set_tests_properties(model.config PROPERTIES LABELS "host" TIMEOUT 30)

add_executable(lab_qwen35_state model/state.cpp)
target_include_directories(lab_qwen35_state PRIVATE
  "${PROJECT_SOURCE_DIR}/src" "${PROJECT_SOURCE_DIR}/third_party/nlohmann/include")
target_link_libraries(lab_qwen35_state PRIVATE lab_model)
target_compile_options(lab_qwen35_state PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(lab_qwen35_state PROPERTIES BUILD_RPATH "${LAB_MLX_ROOT}/lib")
add_test(NAME model.state COMMAND "$<TARGET_FILE:lab_qwen35_state>"
  "${PROJECT_SOURCE_DIR}/fixtures/qwen35-4b/config.json")
set_tests_properties(model.state PROPERTIES LABELS "gpu" RUN_SERIAL TRUE TIMEOUT 60)

add_test(NAME checks.model_preparation COMMAND "${Python3_EXECUTABLE}"
  "${PROJECT_SOURCE_DIR}/tests/checks/test_model_preparation.py")
set_tests_properties(checks.model_preparation PROPERTIES LABELS "host" TIMEOUT 30)

add_test(NAME checks.benchmark COMMAND "${Python3_EXECUTABLE}"
  "${PROJECT_SOURCE_DIR}/tests/model/test_benchmark.py")
set_tests_properties(checks.benchmark PROPERTIES LABELS "host" TIMEOUT 30)

# 大型固定制品必须显式准备；CTest 不负责下载，也不隐式占用大量磁盘。
set(LAB_QWEN35_ARTIFACT "" CACHE PATH "Verified Qwen3.5-4B language artifact for D4 reference acceptance")
if(LAB_QWEN35_ARTIFACT)
  if(NOT EXISTS "${LAB_QWEN35_ARTIFACT}/artifact.json")
    message(FATAL_ERROR "LAB_QWEN35_ARTIFACT requires a complete artifact.json; prepare the pinned model first")
  endif()
  add_test(NAME model.reference COMMAND "${Python3_EXECUTABLE}"
    "${PROJECT_SOURCE_DIR}/tests/model/test_qwen35_comparison.py"
    --root "${PROJECT_SOURCE_DIR}" --artifact "${LAB_QWEN35_ARTIFACT}"
    --binary "$<TARGET_FILE:lab_qwen35_probe>" --resource-binary "$<TARGET_FILE:pitfall-lab>"
    --report "${PROJECT_BINARY_DIR}/model-reference.json")
  set_tests_properties(model.reference PROPERTIES LABELS "gpu" RUN_SERIAL TRUE TIMEOUT 900)
  add_executable(lab_qwen35_diagnostics model/diagnostics.cpp)
  target_link_libraries(lab_qwen35_diagnostics PRIVATE lab_model)
  target_compile_options(lab_qwen35_diagnostics PRIVATE -Wall -Wextra -Wpedantic)
  set_target_properties(lab_qwen35_diagnostics PROPERTIES BUILD_RPATH "${LAB_MLX_ROOT}/lib")
  add_test(NAME model.diagnostics COMMAND "$<TARGET_FILE:lab_qwen35_diagnostics>" "${LAB_QWEN35_ARTIFACT}")
  set_tests_properties(model.diagnostics PROPERTIES LABELS "gpu" RUN_SERIAL TRUE TIMEOUT 180)
endif()

add_test(NAME conversion.rules COMMAND "${Python3_EXECUTABLE}"
  "${PROJECT_SOURCE_DIR}/tests/checks/test_qwen35_conversion.py")
set_tests_properties(conversion.rules PROPERTIES LABELS "gpu" RUN_SERIAL TRUE TIMEOUT 60)

add_executable(lab_training_contracts training/contracts.cpp)
target_link_libraries(lab_training_contracts PRIVATE lab_training)
target_compile_options(lab_training_contracts PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME training.contracts COMMAND lab_training_contracts "${PROJECT_SOURCE_DIR}/fixtures/qwen35-4b/config.json")
set_tests_properties(training.contracts PROPERTIES LABELS "host" TIMEOUT 30)

add_executable(lab_training_loss training/loss.cpp)
target_link_libraries(lab_training_loss PRIVATE lab_compute)
target_compile_options(lab_training_loss PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME training.loss COMMAND lab_training_loss)
set_tests_properties(training.loss PROPERTIES LABELS "gpu" RUN_SERIAL TRUE TIMEOUT 60)

add_test(NAME training.scratch_cleanup COMMAND "${Python3_EXECUTABLE}"
  "${PROJECT_SOURCE_DIR}/tests/training/test_scratch.py")
set_tests_properties(training.scratch_cleanup PROPERTIES LABELS "host" TIMEOUT 15)
add_test(NAME training.validation_guards COMMAND "${Python3_EXECUTABLE}" -O
  "${PROJECT_SOURCE_DIR}/tests/training/test_validation_guards.py")
set_tests_properties(training.validation_guards PROPERTIES LABELS "host" TIMEOUT 30)

add_test(NAME training.worker_lease COMMAND "${Python3_EXECUTABLE}"
  "${PROJECT_SOURCE_DIR}/tests/training/test_lease.py" --binary "$<TARGET_FILE:lab_qwen35_training_probe>")
set_tests_properties(training.worker_lease PROPERTIES LABELS "host" TIMEOUT 15)
add_test(NAME compute.gated_delta_reference COMMAND "${Python3_EXECUTABLE}"
  "${PROJECT_SOURCE_DIR}/tools/numerical_validation/qwen35/gdn_backward.py"
  --root "${PROJECT_SOURCE_DIR}" --binary "$<TARGET_FILE:lab_gdn_backward_probe>"
  --report "${PROJECT_BINARY_DIR}/gdn-backward-reference.json")
set_tests_properties(compute.gated_delta_reference PROPERTIES LABELS "gpu" RUN_SERIAL TRUE TIMEOUT 120)
if(LAB_QWEN35_ARTIFACT)
  add_test(NAME training.target COMMAND "${Python3_EXECUTABLE}"
    "${PROJECT_SOURCE_DIR}/tests/training/test_target.py"
    --artifact "${LAB_QWEN35_ARTIFACT}" --binary "$<TARGET_FILE:lab_qwen35_training_probe>"
    --report "${PROJECT_BINARY_DIR}/d5-target.json")
  set_tests_properties(training.target PROPERTIES LABELS "gpu" RUN_SERIAL TRUE TIMEOUT 900)
endif()
