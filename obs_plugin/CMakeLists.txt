cmake_minimum_required(VERSION 3.22)
project(obs-music-remover VERSION 1.0.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(FetchContent)

option(MR_ENABLE_DIRECTML "Enable ONNX Runtime DirectML GPU acceleration on Windows" ON)
set(ORT_VERSION "1.20.1" CACHE STRING "ONNX Runtime NuGet package version")

# ----------------------------------------------------------------------------
# 1. Locate OBS Studio SDK (libobs)
#    Either pass -DOBS_INCLUDE_DIR=... -DOBS_LIB_FILE=...
#    OR pass -DCMAKE_PREFIX_PATH=<path-to-obs-sdk> (uses find_package(libobs))
# ----------------------------------------------------------------------------
set(OBS_INCLUDE_DIR "" CACHE PATH "Path to libobs include directory")
set(OBS_LIB_FILE "" CACHE FILEPATH "Path to obs.lib import library")

if(OBS_INCLUDE_DIR AND OBS_LIB_FILE)
    add_library(OBS::libobs UNKNOWN IMPORTED)
    set_target_properties(OBS::libobs PROPERTIES
        IMPORTED_LOCATION "${OBS_LIB_FILE}"
        INTERFACE_INCLUDE_DIRECTORIES "${OBS_INCLUDE_DIR}"
    )
else()
    find_package(libobs REQUIRED)
endif()

# ----------------------------------------------------------------------------
# 2. Fetch ONNX Runtime (DirectML on Windows, CPU elsewhere)
# ----------------------------------------------------------------------------
if(WIN32 AND MR_ENABLE_DIRECTML)
    FetchContent_Declare(
        onnxruntime_pkg
        URL "https://www.nuget.org/api/v2/package/Microsoft.ML.OnnxRuntime.DirectML/${ORT_VERSION}"
        DOWNLOAD_NAME "onnxruntime-directml-${ORT_VERSION}.zip"
    )
    FetchContent_MakeAvailable(onnxruntime_pkg)

    set(ORT_INCLUDE_DIR "${onnxruntime_pkg_SOURCE_DIR}/build/native/include")
    set(ORT_LIB_FILE "${onnxruntime_pkg_SOURCE_DIR}/runtimes/win-x64/native/onnxruntime.lib")
    set(ORT_DLL_FILE "${onnxruntime_pkg_SOURCE_DIR}/runtimes/win-x64/native/onnxruntime.dll")

    # Fetch DirectML redistributable DLL alongside ORT DirectML
    FetchContent_Declare(
        directml_pkg
        URL "https://www.nuget.org/api/v2/package/Microsoft.AI.DirectML/1.15.2"
        DOWNLOAD_NAME "directml-1.15.2.zip"
    )
    FetchContent_MakeAvailable(directml_pkg)
    set(DML_DLL_FILE "${directml_pkg_SOURCE_DIR}/bin/x64-win/DirectML.dll")
elseif(WIN32)
    FetchContent_Declare(
        onnxruntime_pkg
        URL "https://www.nuget.org/api/v2/package/Microsoft.ML.OnnxRuntime/${ORT_VERSION}"
        DOWNLOAD_NAME "onnxruntime-cpu-${ORT_VERSION}.zip"
    )
    FetchContent_MakeAvailable(onnxruntime_pkg)

    set(ORT_INCLUDE_DIR "${onnxruntime_pkg_SOURCE_DIR}/build/native/include")
    set(ORT_LIB_FILE "${onnxruntime_pkg_SOURCE_DIR}/runtimes/win-x64/native/onnxruntime.lib")
    set(ORT_DLL_FILE "${onnxruntime_pkg_SOURCE_DIR}/runtimes/win-x64/native/onnxruntime.dll")
else()
    find_path(ORT_INCLUDE_DIR onnxruntime_cxx_api.h REQUIRED)
    find_library(ORT_LIB_FILE onnxruntime REQUIRED)
endif()

# ----------------------------------------------------------------------------
# 3. Build OBS Plugin Shared Library
# ----------------------------------------------------------------------------
add_library(obs-music-remover MODULE
    src/plugin_main.cpp
    src/onnx_engine.cpp
    src/audio_filter.cpp
    src/video_sync_filter.cpp
    src/audio_sync_filter.cpp
)

target_include_directories(obs-music-remover PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${ORT_INCLUDE_DIR}"
)

target_link_libraries(obs-music-remover PRIVATE
    OBS::libobs
    "${ORT_LIB_FILE}"
)

if(WIN32)
    target_compile_definitions(obs-music-remover PRIVATE
        NOMINMAX
        WIN32_LEAN_AND_MEAN
        _CRT_SECURE_NO_WARNINGS
    )
    if(MR_ENABLE_DIRECTML)
        target_compile_definitions(obs-music-remover PRIVATE MR_ENABLE_DIRECTML=1)
    endif()
    set_target_properties(obs-music-remover PROPERTIES
        PREFIX ""
        OUTPUT_NAME "obs-music-remover"
    )
endif()

# ----------------------------------------------------------------------------
# 4. Stage ready-to-install OBS plugin bundle under dist/obs-music-remover/
# ----------------------------------------------------------------------------
set(PLUGIN_DIST_DIR "${CMAKE_CURRENT_BINARY_DIR}/dist/obs-music-remover")

add_custom_command(TARGET obs-music-remover POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "${PLUGIN_DIST_DIR}/bin/64bit"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${PLUGIN_DIST_DIR}/data/models"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:obs-music-remover>" "${PLUGIN_DIST_DIR}/bin/64bit/"
)

if(WIN32 AND DEFINED ORT_DLL_FILE)
    add_custom_command(TARGET obs-music-remover POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${ORT_DLL_FILE}" "${PLUGIN_DIST_DIR}/bin/64bit/"
    )
endif()

if(WIN32 AND MR_ENABLE_DIRECTML AND DEFINED DML_DLL_FILE)
    add_custom_command(TARGET obs-music-remover POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${DML_DLL_FILE}" "${PLUGIN_DIST_DIR}/bin/64bit/"
    )
endif()

# Copy local ONNX models if present in ../web/models/
set(REPO_MODELS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../web/models")
if(EXISTS "${REPO_MODELS_DIR}/gtcrn_simple.onnx")
    add_custom_command(TARGET obs-music-remover POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${REPO_MODELS_DIR}/gtcrn_simple.onnx"
            "${PLUGIN_DIST_DIR}/data/models/gtcrn_simple.onnx"
    )
endif()
if(EXISTS "${REPO_MODELS_DIR}/Kim_Vocal_2_fp16.onnx")
    add_custom_command(TARGET obs-music-remover POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${REPO_MODELS_DIR}/Kim_Vocal_2_fp16.onnx"
            "${PLUGIN_DIST_DIR}/data/models/Kim_Vocal_2_fp16.onnx"
    )
endif()
