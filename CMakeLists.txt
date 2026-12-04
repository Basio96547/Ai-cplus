cmake_minimum_required(VERSION 3.22)
project(aicplus LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(AICPLUS_BUILD_TESTS "Build tests" ON)

add_library(aicplus_core STATIC
  core/tensor.cpp
  core/graph.cpp
  backends/cpu/ops.cpp
  backends/cpu/kernels.cpp
  compiler/autodiff.cpp
  compiler/memory_planner.cpp
  runtime/executor.cpp
  train/optimizer.cpp)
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
endif()
