cmake_minimum_required(VERSION 3.22)
project(aicplus LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_library(aicplus_adreno STATIC
  backends/adreno/cl_api.cpp
  backends/adreno/kernels_src.cpp
  backends/adreno/adreno_executor.cpp)
target_link_libraries(aicplus_adreno PUBLIC aicplus_core ${CMAKE_DL_LIBS})
target_compile_options(aicplus_adreno PRIVATE -Wall -Wextra)

# High-level engine (train / generate / classify with events and pause/cancel) and its C API.
add_library(aicplus_engine STATIC
  engine/runner.cpp
  engine/train.cpp
  engine/generate.cpp
  engine/capi.cpp)
target_link_libraries(aicplus_engine PUBLIC aicplus_adreno)
target_compile_options(aicplus_engine PRIVATE -Wall -Wextra)
# libaicplus.so: what the Android app loads (JNI wraps engine/capi.h). Build with -DAICPLUS_BUILD_SHARED=ON.
option(AICPLUS_BUILD_SHARED "Build libaicplus.so with the C API" OFF)
if(AICPLUS_BUILD_SHARED)
  add_library(aicplus SHARED engine/capi_export.cpp)
  target_link_libraries(aicplus PRIVATE -Wl,--whole-archive aicplus_engine -Wl,--no-whole-archive)
endif()

option(AICPLUS_BUILD_TESTS "Build tests" ON)

add_library(aicplus_core STATIC
  core/tensor.cpp
  core/graph.cpp
  backends/cpu/ops.cpp
  backends/cpu/kernels.cpp
  compiler/autodiff.cpp
  compiler/memory_planner.cpp
  runtime/executor.cpp
  runtime/thermal.cpp
  train/optimizer.cpp
  nn/llama.cpp
  nn/lora_io.cpp
  io/json.cpp
  io/safetensors.cpp
  io/tokenizer.cpp
  io/unigram.cpp)
target_include_directories(aicplus_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(aicplus_core PRIVATE -Wall -Wextra -Wpedantic)

if(AICPLUS_BUILD_TESTS)
  enable_testing()
  add_executable(test_ops tests/test_ops.cpp)
  target_link_libraries(test_ops PRIVATE aicplus_core)
  add_test(NAME ops COMMAND test_ops)
  add_executable(test_graph tests/test_graph.cpp)
  target_link_libraries(test_graph PRIVATE aicplus_core)
  add_test(NAME graph COMMAND test_graph)
  add_executable(test_io tests/test_io.cpp)
  target_link_libraries(test_io PRIVATE aicplus_core)
  add_test(NAME io COMMAND test_io)
  add_executable(test_thermal tests/test_thermal.cpp)
  target_link_libraries(test_thermal PRIVATE aicplus_core)
  add_test(NAME thermal COMMAND test_thermal)
  add_executable(test_llama tests/test_llama.cpp)
  target_link_libraries(test_llama PRIVATE aicplus_adreno)
  add_test(NAME llama COMMAND test_llama)
  add_executable(test_engine tests/test_engine.cpp)
  target_link_libraries(test_engine PRIVATE aicplus_engine)
  add_test(NAME engine COMMAND test_engine)
  add_executable(test_gpu tests/test_gpu.cpp)
  target_link_libraries(test_gpu PRIVATE aicplus_adreno)
  add_test(NAME gpu COMMAND test_gpu)
endif()
