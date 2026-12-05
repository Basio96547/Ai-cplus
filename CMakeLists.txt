cmake_minimum_required(VERSION 3.22)
project(aicplus LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Sources are discovered by directory (the same rule as scripts/sources.sh): a new .cpp needs no edit here.
file(GLOB ADRENO_SRC CONFIGURE_DEPENDS backends/adreno/*.cpp)
add_library(aicplus_adreno STATIC ${ADRENO_SRC})
target_link_libraries(aicplus_adreno PUBLIC aicplus_core ${CMAKE_DL_LIBS})
target_compile_options(aicplus_adreno PRIVATE -Wall -Wextra)

# High-level engine (train / generate / classify with events and pause/cancel) and its C API.
file(GLOB ENGINE_SRC CONFIGURE_DEPENDS engine/*.cpp)
list(REMOVE_ITEM ENGINE_SRC ${CMAKE_CURRENT_SOURCE_DIR}/engine/capi_export.cpp)
add_library(aicplus_engine STATIC ${ENGINE_SRC})
target_link_libraries(aicplus_engine PUBLIC aicplus_adreno)
target_compile_options(aicplus_engine PRIVATE -Wall -Wextra)
# libaicplus.so: what the Android app loads (JNI wraps engine/capi.h). Build with -DAICPLUS_BUILD_SHARED=ON.
option(AICPLUS_BUILD_SHARED "Build libaicplus.so with the C API" OFF)
if(AICPLUS_BUILD_SHARED)
  add_library(aicplus SHARED engine/capi_export.cpp)
  target_link_libraries(aicplus PRIVATE -Wl,--whole-archive aicplus_engine -Wl,--no-whole-archive)
endif()

option(AICPLUS_BUILD_TESTS "Build tests" ON)

file(GLOB CORE_SRC CONFIGURE_DEPENDS core/*.cpp backends/cpu/*.cpp compiler/*.cpp runtime/*.cpp train/*.cpp nn/*.cpp io/*.cpp)
add_library(aicplus_core STATIC ${CORE_SRC})
target_include_directories(aicplus_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(aicplus_core PRIVATE -Wall -Wextra -Wpedantic)

if(AICPLUS_BUILD_TESTS)
  enable_testing()
  # every tests/test_*.cpp is a test; the "aic:gpu" marker (first lines) links the OpenCL backend and engine
  file(GLOB TEST_SRC CONFIGURE_DEPENDS tests/test_*.cpp)
  foreach(src ${TEST_SRC})
    get_filename_component(name ${src} NAME_WE)
    file(STRINGS ${src} head LIMIT_COUNT 3)
    add_executable(${name} ${src})
    if("${head}" MATCHES "aic:gpu")
      target_link_libraries(${name} PRIVATE aicplus_engine)
    else()
      target_link_libraries(${name} PRIVATE aicplus_core)
      # CPU-only engine files (marked aic:cpu-only) are linked into the CPU tests directly
      foreach(e ${ENGINE_SRC})
        file(STRINGS ${e} ehead LIMIT_COUNT 3)
        if("${ehead}" MATCHES "aic:cpu-only")
          target_sources(${name} PRIVATE ${e})
        endif()
      endforeach()
    endif()
    add_test(NAME ${name} COMMAND ${name})
  endforeach()
endif()
