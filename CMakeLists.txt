cmake_minimum_required(VERSION 3.12)
project(emotionai)

option(BUILD_TESTS "Build tests" ON)
option(BUILD_BENCHMARKS "Build benchmarks" ON)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Debug)
endif()

# Find system dependencies
find_package(OpenCV REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(spdlog REQUIRED)
find_package(fmt REQUIRED)
find_package(nlohmann_json REQUIRED)
find_package(CURL REQUIRED)
find_package(curlpp QUIET)
find_package(OpenSSL REQUIRED)
find_package(ZLIB REQUIRED)
find_package(pugixml REQUIRED)

# Find FFTW3 for mel spectrogram computation (without PkgConfig)
find_path(FFTW3_INCLUDE_DIR
    NAMES fftw3.h
    PATHS /usr/include /usr/local/include /usr/include/x86_64-linux-gnu
)

find_library(FFTW3_LIBRARY
    NAMES fftw3 fftw3-3
    PATHS /usr/lib /usr/local/lib /usr/lib/x86_64-linux-gnu
)

find_library(FFTW3F_LIBRARY
    NAMES fftw3f fftw3f-3
    PATHS /usr/lib /usr/local/lib /usr/lib/x86_64-linux-gnu
)

# Check if FFTW3 was found
if(FFTW3_INCLUDE_DIR AND FFTW3_LIBRARY AND FFTW3F_LIBRARY)
    set(FFTW3_FOUND TRUE)
    set(FFTW3_INCLUDE_DIRS ${FFTW3_INCLUDE_DIR})
    set(FFTW3_LIBRARIES ${FFTW3_LIBRARY} ${FFTW3F_LIBRARY})
    message(STATUS "FFTW3 found:")
    message(STATUS "  Include dir: ${FFTW3_INCLUDE_DIRS}")
    message(STATUS "  Libraries: ${FFTW3_LIBRARIES}")
else()
    set(FFTW3_FOUND FALSE)
    message(WARNING "FFTW3 not found - mel spectrogram computation will not work")
endif()

find_path(HIREDIS_INCLUDE_DIR hiredis/hiredis.h)
find_library(HIREDIS_LIBRARY NAMES hiredis)

find_path(AVCODEC_INCLUDE_DIR
    NAMES libavcodec/avcodec.h
    PATHS /usr/include /usr/local/include /usr/include/x86_64-linux-gnu
)

find_path(AVFORMAT_INCLUDE_DIR
    NAMES libavformat/avformat.h
    PATHS /usr/include /usr/local/include /usr/include/x86_64-linux-gnu
)

find_path(AVUTIL_INCLUDE_DIR
    NAMES libavutil/avutil.h
    PATHS /usr/include /usr/local/include /usr/include/x86_64-linux-gnu
)

find_path(SWRESAMPLE_INCLUDE_DIR
    NAMES libswresample/swresample.h
    PATHS /usr/include /usr/local/include /usr/include/x86_64-linux-gnu
)

find_library(AVCODEC_LIBRARY NAMES avcodec)
find_library(AVFORMAT_LIBRARY NAMES avformat)
find_library(AVUTIL_LIBRARY NAMES avutil)
find_library(SWRESAMPLE_LIBRARY NAMES swresample)

# Check if FFmpeg was found and set variables
if(AVCODEC_INCLUDE_DIR AND AVFORMAT_INCLUDE_DIR AND AVUTIL_INCLUDE_DIR AND 
   SWRESAMPLE_INCLUDE_DIR AND AVCODEC_LIBRARY AND AVFORMAT_LIBRARY AND 
   AVUTIL_LIBRARY AND SWRESAMPLE_LIBRARY)
    set(FFMPEG_FOUND TRUE)
    set(FFMPEG_INCLUDE_DIRS 
        ${AVCODEC_INCLUDE_DIR}
        ${AVFORMAT_INCLUDE_DIR}
        ${AVUTIL_INCLUDE_DIR}
        ${SWRESAMPLE_INCLUDE_DIR}
    )
    set(FFMPEG_LIBRARIES 
        ${AVCODEC_LIBRARY}
        ${AVFORMAT_LIBRARY}
        ${AVUTIL_LIBRARY}
        ${SWRESAMPLE_LIBRARY}
    )
    message(STATUS "FFmpeg found:")
    message(STATUS "  Include dirs: ${FFMPEG_INCLUDE_DIRS}")
    message(STATUS "  Libraries: ${FFMPEG_LIBRARIES}")
    add_definitions(-DHAVE_FFMPEG)
else()
    set(FFMPEG_FOUND FALSE)
    message(WARNING "FFmpeg not found - audio processing will be limited to WAV files only")
endif()

set(WITH_TORCH "${CMAKE_CURRENT_SOURCE_DIR}/contrib/libtorch" CACHE PATH "Path to LibTorch")
set(WITH_ONNX "${CMAKE_CURRENT_SOURCE_DIR}/contrib/onnxruntime" CACHE PATH "Path to onnxruntime")

# contrib/emotiefflib uses WITH_TORCH/WITH_ONNX as *booleans* (`if (WITH_ONNX)`),
# and a non-empty path is truthy even when the directory is absent — that made
# it require ONNX Runtime on machines where only LibTorch was installed. Shadow
# an absent backend with OFF for the subdirectory and the checks below.
if(NOT EXISTS "${WITH_TORCH}")
    set(WITH_TORCH OFF)
endif()
if(NOT EXISTS "${WITH_ONNX}")
    set(WITH_ONNX OFF)
endif()

# contrib/emotiefflib calls FetchContent without setting CMP0135, which emits
# a developer warning on every configure. Default the policy to NEW here (we
# cannot edit the submodule) so extracted deps get current timestamps.
set(CMAKE_POLICY_DEFAULT_CMP0135 NEW)

# The emotiefflib subproject reuses the BUILD_TESTS variable name, so the
# top-level default (ON) would build its own gtest suite. That is not wanted —
# and its gtest_discover_tests step fails on CI without the runtime libs on the
# loader path. Disable it for the contrib tree only, then restore the value for
# the project's own tests below.
set(_project_build_tests ${BUILD_TESTS})
set(BUILD_TESTS OFF)
add_subdirectory(contrib)
set(BUILD_TESTS ${_project_build_tests})

if(EXISTS ${WITH_TORCH})
    find_package(Torch REQUIRED PATHS ${WITH_TORCH})
    message(STATUS "LibTorch found at: ${WITH_TORCH}")
    add_definitions(-DHAVE_TORCH)
endif()
if(EXISTS ${WITH_ONNX})
    find_package(ONNXRuntime REQUIRED PATHS ${WITH_ONNX})
    message(STATUS "ONNX Runtime found at: ${WITH_ONNX}")
    add_definitions(-DHAVE_ONNX)
endif()

# Local speech-to-text (whisper.cpp). The checkout lives in contrib/whisper.cpp
# (fetched by install_deps into the gitignored contrib directory). Build it as
# a static library and link it into emotionai_lib when present.
set(WHISPER_AVAILABLE FALSE)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/contrib/whisper.cpp/CMakeLists.txt")
    set(WHISPER_AVAILABLE TRUE)
    set(WHISPER_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(WHISPER_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(WHISPER_BUILD_SERVER OFF CACHE BOOL "" FORCE)
    set(WHISPER_BUILD_IS_DEV OFF CACHE BOOL "" FORCE)
    set(WHISPER_ALL_WARNINGS OFF CACHE BOOL "" FORCE)
    set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
    # Do not compile ggml with -march=native: the binary is deployed to a VM
    # with a different CPU, and host-specific ISA extensions (e.g. AVX-VNNI on
    # a Raptor Lake laptop that an Icelake VM lacks) crash with SIGILL during
    # transcription. Off keeps a portable AVX2/FMA baseline and runtime paths.
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    # x86-64 portable baseline (supported by both the build host and the VM).
    # Explicit FORCE avoids a stale cache from an earlier GGML_NATIVE=ON build
    # leaving AVX2/FMA disabled and making inference ~100x slower.
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
        set(GGML_SSE42 ON CACHE BOOL "" FORCE)
        set(GGML_AVX ON CACHE BOOL "" FORCE)
        set(GGML_AVX2 ON CACHE BOOL "" FORCE)
        set(GGML_BMI2 ON CACHE BOOL "" FORCE)
        set(GGML_FMA ON CACHE BOOL "" FORCE)
        set(GGML_F16C ON CACHE BOOL "" FORCE)
    endif()
    set(GGML_AVX_VNNI OFF CACHE BOOL "" FORCE)
    set(GGML_AVX512 OFF CACHE BOOL "" FORCE)
    # The project's default build type is Debug; whisper/ggml CPU inference is
    # unusably slow without optimization, so build only this subtree as Release.
    set(_saved_build_type ${CMAKE_BUILD_TYPE})
    set(BUILD_TYPE_SAVED "${CMAKE_BUILD_TYPE}")
    set(CMAKE_BUILD_TYPE Release)
    add_subdirectory(contrib/whisper.cpp EXCLUDE_FROM_ALL)
    set(CMAKE_BUILD_TYPE ${_saved_build_type})
    add_definitions(-DHAVE_WHISPER)
    message(STATUS "whisper.cpp found at: contrib/whisper.cpp")
else()
    message(WARNING "whisper.cpp not found in contrib/ - speech-to-text for audio/video will be disabled")
endif()

# Collect source files
set(SRC_DIRS
    ${CMAKE_CURRENT_SOURCE_DIR}/src/audio
    ${CMAKE_CURRENT_SOURCE_DIR}/src/analytics
    ${CMAKE_CURRENT_SOURCE_DIR}/src/client
    ${CMAKE_CURRENT_SOURCE_DIR}/src/cluster
    ${CMAKE_CURRENT_SOURCE_DIR}/src/common
    ${CMAKE_CURRENT_SOURCE_DIR}/src/config
    ${CMAKE_CURRENT_SOURCE_DIR}/src/db
    ${CMAKE_CURRENT_SOURCE_DIR}/src/emotionai
    ${CMAKE_CURRENT_SOURCE_DIR}/src/focus
    ${CMAKE_CURRENT_SOURCE_DIR}/src/ai
    ${CMAKE_CURRENT_SOURCE_DIR}/src/logging
    ${CMAKE_CURRENT_SOURCE_DIR}/src/metrics
    ${CMAKE_CURRENT_SOURCE_DIR}/src/mtcnn
    ${CMAKE_CURRENT_SOURCE_DIR}/src/server
    ${CMAKE_CURRENT_SOURCE_DIR}/src/storage
    ${CMAKE_CURRENT_SOURCE_DIR}/contrib/minio-cpp/src
)
set(src_headers)
set(src_sources)
foreach(DIR ${SRC_DIRS})
    file(GLOB HEADERS "${DIR}/*.h" "${DIR}/*.hpp")
    file(GLOB SOURCES "${DIR}/*.cc" "${DIR}/*.cpp")
    list(APPEND src_headers ${HEADERS})
    list(APPEND src_sources ${SOURCES})
endforeach()

# Create a library with all common code for reuse in tests/benchmarks
add_library(emotionai_lib STATIC ${src_sources})
target_include_directories(emotionai_lib PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/contrib/whisper.cpp/include
    ${EMOTIEFFLIB_INCLUDE_DIRS}
    ${HIREDIS_INCLUDE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/contrib/minio-cpp/include
    ${FFMPEG_INCLUDE_DIRS}
    ${FFTW3_INCLUDE_DIRS}  # Add FFTW3 include
)

target_link_libraries(emotionai_lib PUBLIC
    ${OpenCV_LIBS}
    yaml-cpp
    spdlog::spdlog
    fmt::fmt
    nlohmann_json::nlohmann_json
    emotiefflib
    ${HIREDIS_LIBRARY}
    ${FFMPEG_LIBRARIES}
    ${FFTW3_LIBRARIES}  # Add FFTW3 libraries

    # Add minio-cpp dependencies
    OpenSSL::SSL
    OpenSSL::Crypto
    CURL::libcurl
    ZLIB::ZLIB
    pugixml::pugixml
    ${INIH_LIBRARY}
    ${INIREADER_LIBRARY}
)

# Handle curlpp conditionally
if(curlpp_FOUND)
    target_link_libraries(emotionai_lib PUBLIC curlpp)
else()
    find_library(CURLPP_LIB curlpp)
    if(CURLPP_LIB)
        target_link_libraries(emotionai_lib PUBLIC ${CURLPP_LIB})
        message(STATUS "Found and linked curlpp via fallback: ${CURLPP_LIB}")
    else()
        message(WARNING "curlpp not found, continuing without it")
    endif()
endif()

if(WHISPER_AVAILABLE)
    target_link_libraries(emotionai_lib PUBLIC whisper)
endif()

target_compile_definitions(emotionai_lib PUBLIC
    SPDLOG_COMPILED_LIB
    FMT_HEADER_ONLY=0
)

# Add FFTW3 definitions if found
if(FFTW3_FOUND)
    target_compile_definitions(emotionai_lib PUBLIC HAVE_FFTW3)
endif()

add_executable(${PROJECT_NAME} main.cpp)
target_link_libraries(${PROJECT_NAME} PRIVATE emotionai_lib)

enable_testing()

# Tests need GoogleTest (unit tests, and integration/e2e behind an option).
# tests/CMakeLists.txt degrades to a warning when GTest is missing.
if(BUILD_TESTS)
    add_subdirectory(tests)
endif()

# The offline burnout benchmark has no external benchmark dependency; the
# Google Benchmark micro-benchmarks are only added when the package is found.
if(BUILD_BENCHMARKS)
    find_package(benchmark QUIET)
    add_subdirectory(tests/benchmark)
endif()