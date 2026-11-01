cmake_minimum_required(VERSION 3.24)

project(SharedAtlas VERSION 0.5.0 LANGUAGES CXX)

include(FetchContent)
include(CTest)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(SHAREDATLAS_BUILD_TESTS "Build SharedAtlas tests" ON)

# Dependencies are pinned so that the metric harness is reproducible.
FetchContent_Declare(
  eigen
  GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
  GIT_TAG 3.4.0
  GIT_SHALLOW TRUE
)
set(EIGEN_BUILD_DOC OFF CACHE BOOL "" FORCE)
set(BUILD_TESTING_PREVIOUS ${BUILD_TESTING})
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(eigen)
set(BUILD_TESTING ${BUILD_TESTING_PREVIOUS} CACHE BOOL "" FORCE)

FetchContent_Declare(
  nlohmann_json
  GIT_REPOSITORY https://github.com/nlohmann/json.git
  GIT_TAG v3.11.3
  GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(nlohmann_json)

FetchContent_Declare(
  xatlas_source
  GIT_REPOSITORY https://github.com/jpcy/xatlas.git
  GIT_TAG f700c7790aaa030e794b52ba7791a05c085faf0c
)
FetchContent_GetProperties(xatlas_source)
if(NOT xatlas_source_POPULATED)
  FetchContent_Populate(xatlas_source)
endif()

# The FastAtlas authors released the compute-shader stages but not their host
# application. Pin that official archive and validate the exact packing-stage
# sources used as the conformance oracle for our deterministic CPU port. An
# explicit directory supports reproducible offline builds.
set(SHAREDATLAS_FASTATLAS_SHADER_DIR "" CACHE PATH
    "Directory containing the official FastAtlas shader text files")
if(SHAREDATLAS_FASTATLAS_SHADER_DIR)
  set(FASTATLAS_SHADER_DIR "${SHAREDATLAS_FASTATLAS_SHADER_DIR}")
else()
  FetchContent_Declare(
    fastatlas_shader_release_v1
    URL https://www.cs.ubc.ca/labs/imager/tr/2025/fastatlas/data/shaders.zip
    URL_HASH SHA256=00CE31F745A65D85867DD1D695FDBADEDF82A63C124B3D1CACF5C16433CBE43A
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  )
  FetchContent_MakeAvailable(fastatlas_shader_release_v1)
  FetchContent_GetProperties(fastatlas_shader_release_v1)
  # CMake's archive extractor may either preserve the archive's top-level
  # directory or flatten it, depending on the archive/layout combination.
  if(EXISTS "${fastatlas_shader_release_v1_SOURCE_DIR}/foldCharts.txt")
    set(FASTATLAS_SHADER_DIR "${fastatlas_shader_release_v1_SOURCE_DIR}")
  else()
    set(FASTATLAS_SHADER_DIR
        "${fastatlas_shader_release_v1_SOURCE_DIR}/FastAtlas Shaders")
  endif()
endif()
foreach(shader_file foldCharts.txt computeOverFillFactor.txt pushCharts.txt)
  if(NOT EXISTS "${FASTATLAS_SHADER_DIR}/${shader_file}")
    message(FATAL_ERROR "Official FastAtlas shader missing: ${shader_file}")
  endif()
endforeach()
file(SHA256 "${FASTATLAS_SHADER_DIR}/foldCharts.txt" FASTATLAS_FOLD_SHA256)
file(SHA256 "${FASTATLAS_SHADER_DIR}/computeOverFillFactor.txt"
     FASTATLAS_OVERFILL_SHA256)
file(SHA256 "${FASTATLAS_SHADER_DIR}/pushCharts.txt" FASTATLAS_PUSH_SHA256)
if(NOT FASTATLAS_FOLD_SHA256 STREQUAL
       "fc5e8e94f41b17a9e03c9737cd14c62e32d7014508520442f689c683a6024452" OR
   NOT FASTATLAS_OVERFILL_SHA256 STREQUAL
       "9cfe7ee25214b675e7e952da452683819e4f8d01cac2be36202c2c0612c5e2ac" OR
   NOT FASTATLAS_PUSH_SHA256 STREQUAL
       "68635fc72b1c1e597d1365a533ecdd8a488512dc4269ab73290347b3a1a9d705")
  message(FATAL_ERROR "Official FastAtlas packing shader checksum mismatch")
endif()
file(READ "${FASTATLAS_SHADER_DIR}/foldCharts.txt" FASTATLAS_FOLD_SOURCE)
file(READ "${FASTATLAS_SHADER_DIR}/computeOverFillFactor.txt"
     FASTATLAS_OVERFILL_SOURCE)
file(READ "${FASTATLAS_SHADER_DIR}/pushCharts.txt" FASTATLAS_PUSH_SOURCE)
string(FIND "${FASTATLAS_FOLD_SOURCE}" "prefixSum[chartIdx]"
       FASTATLAS_PREFIX_SUM_TOKEN)
string(FIND "${FASTATLAS_OVERFILL_SOURCE}" "newOverFillFactor"
       FASTATLAS_OVERFILL_TOKEN)
string(FIND "${FASTATLAS_PUSH_SOURCE}" "i % 3 != 2"
       FASTATLAS_DIRECTION_TOKEN)
if(FASTATLAS_PREFIX_SUM_TOKEN EQUAL -1 OR
   FASTATLAS_OVERFILL_TOKEN EQUAL -1 OR
   FASTATLAS_DIRECTION_TOKEN EQUAL -1)
  message(FATAL_ERROR "Official FastAtlas shader semantics changed")
endif()
configure_file(
  cpp/include/sharedatlas/fastatlas_shader_provenance.hpp.in
  generated/sharedatlas/fastatlas_shader_provenance.hpp
  @ONLY
)

add_library(xatlas STATIC
  ${xatlas_source_SOURCE_DIR}/source/xatlas/xatlas.cpp
)
target_include_directories(xatlas PUBLIC
  ${xatlas_source_SOURCE_DIR}/source/xatlas
)
target_compile_features(xatlas PUBLIC cxx_std_11)

add_library(sharedatlas_core
  cpp/src/mesh.cpp
  cpp/src/topology.cpp
  cpp/src/distortion.cpp
  cpp/src/correspondence.cpp
  cpp/src/reuse.cpp
  cpp/src/orbit_graph.cpp
  cpp/src/parameterization.cpp
  cpp/src/synchronized_merge.cpp
  cpp/src/search.cpp
  cpp/src/beam_search.cpp
  cpp/src/self_overlap.cpp
  cpp/src/raster_validator.cpp
  cpp/src/fastatlas_shader_port.cpp
  cpp/src/xatlas_packer.cpp
  cpp/src/metrics.cpp
  cpp/src/serialization.cpp
)
target_include_directories(sharedatlas_core PUBLIC
  cpp/include
  "${CMAKE_CURRENT_BINARY_DIR}/generated"
)
target_link_libraries(sharedatlas_core
  PUBLIC Eigen3::Eigen nlohmann_json::nlohmann_json
  PRIVATE xatlas
)
target_compile_features(sharedatlas_core PUBLIC cxx_std_20)

if(MSVC)
  target_compile_options(sharedatlas_core PRIVATE /W4 /permissive-)
else()
  target_compile_options(sharedatlas_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(WIN32)
  target_link_libraries(sharedatlas_core PRIVATE psapi)
endif()

add_executable(sharedatlas_eval cpp/src/cli_main.cpp)
target_link_libraries(sharedatlas_eval PRIVATE sharedatlas_core)

if(SHAREDATLAS_BUILD_TESTS)
  set(BUILD_TESTING ON CACHE BOOL "" FORCE)
  FetchContent_Declare(
    Catch2
    GIT_REPOSITORY https://github.com/catchorg/Catch2.git
    GIT_TAG v3.8.1
    GIT_SHALLOW TRUE
  )
  FetchContent_MakeAvailable(Catch2)

  add_executable(sharedatlas_tests
    cpp/tests/test_distortion.cpp
    cpp/tests/test_correspondence.cpp
    cpp/tests/test_reuse_transfer.cpp
    cpp/tests/test_orbit_graph.cpp
    cpp/tests/test_synchronized_merge.cpp
    cpp/tests/test_local_search.cpp
    cpp/tests/test_beam_search.cpp
    cpp/tests/test_raster_validator.cpp
    cpp/tests/test_self_overlap.cpp
    cpp/tests/test_scale_search.cpp
    cpp/tests/test_obj_and_topology.cpp
    cpp/tests/test_serialization.cpp
  )
  target_link_libraries(sharedatlas_tests PRIVATE sharedatlas_core Catch2::Catch2WithMain)
  target_compile_definitions(sharedatlas_tests PRIVATE
    SHAREDATLAS_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
  )
  list(APPEND CMAKE_MODULE_PATH ${catch2_SOURCE_DIR}/extras)
  include(Catch)
  catch_discover_tests(sharedatlas_tests)

  find_package(Python3 COMPONENTS Interpreter)
  if(Python3_Interpreter_FOUND)
    add_test(
      NAME "M5 Python dataset statistics and plot tests"
      COMMAND ${CMAKE_COMMAND} -E env
              "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/python"
              ${Python3_EXECUTABLE} -m unittest discover
              -s ${CMAKE_CURRENT_SOURCE_DIR}/python/tests
              -p test_*.py
    )
  endif()
endif()
