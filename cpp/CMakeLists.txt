cmake_minimum_required(VERSION 3.16)
project(draw_chess_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Locate repo root and python venv onnxruntime / runtime libs
get_filename_component(REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
set(ORT_HEADER_DIR "${REPO_ROOT}/.cache/ort_headers" CACHE PATH "Directory containing ONNX Runtime C/C++ headers")

if(WIN32)
    set(VENV_SITE "${REPO_ROOT}/.venv/Lib/site-packages" CACHE PATH "Python venv site-packages directory")
    set(ORT_CAPI_DIR "${VENV_SITE}/onnxruntime/capi")
    set(ORT_WIN_LIB_DIR "${REPO_ROOT}/.cache/ort_win/lib" CACHE PATH "Directory containing onnxruntime.lib on Windows")
    find_library(ORT_LIB
        NAMES onnxruntime
        PATHS "${ORT_WIN_LIB_DIR}"
        NO_DEFAULT_PATH
    )
    if(NOT ORT_LIB)
        message(FATAL_ERROR "Could not find onnxruntime.lib in ${ORT_WIN_LIB_DIR}")
    endif()
else()
    set(VENV_SITE "${REPO_ROOT}/.venv/lib/python3.12/site-packages" CACHE PATH "Python venv site-packages directory")
    set(ORT_CAPI_DIR "${VENV_SITE}/onnxruntime/capi")
    find_library(ORT_LIB
        NAMES onnxruntime libonnxruntime.so.1.32.0
        PATHS "${ORT_CAPI_DIR}"
        NO_DEFAULT_PATH
    )
    if(NOT ORT_LIB)
        file(GLOB ORT_SO_CANDIDATES "${ORT_CAPI_DIR}/libonnxruntime.so*")
        if(ORT_SO_CANDIDATES)
            list(GET ORT_SO_CANDIDATES 0 ORT_LIB)
        else()
            message(FATAL_ERROR "Could not find libonnxruntime.so in ${ORT_CAPI_DIR}")
        endif()
    endif()
endif()
message(STATUS "Using ONNX Runtime library: ${ORT_LIB}")
message(STATUS "Using ONNX Runtime headers: ${ORT_HEADER_DIR}")

if(NOT WIN32)
    # Collect runtime RPATHs so CUDA / cuDNN / cuBLAS libs resolve without LD_LIBRARY_PATH
    set(EXTRA_RPATHS "${CMAKE_CURRENT_BINARY_DIR};${ORT_CAPI_DIR}")
    file(GLOB NVIDIA_LIB_DIRS "${VENV_SITE}/nvidia/*/lib")
    foreach(dir ${NVIDIA_LIB_DIRS})
        if(IS_DIRECTORY "${dir}")
            list(APPEND EXTRA_RPATHS "${dir}")
        endif()
    endforeach()
    message(STATUS "Runtime RPATHs: ${EXTRA_RPATHS}")

    # Create SONAME + provider symlinks inside build dir so we do not mutate the Python venv
    execute_process(
        COMMAND "${CMAKE_COMMAND}" -E create_symlink "${ORT_LIB}" "${CMAKE_CURRENT_BINARY_DIR}/libonnxruntime.so.1"
        COMMAND "${CMAKE_COMMAND}" -E create_symlink "${ORT_CAPI_DIR}/libonnxruntime_providers_shared.so" "${CMAKE_CURRENT_BINARY_DIR}/libonnxruntime_providers_shared.so"
        COMMAND "${CMAKE_COMMAND}" -E create_symlink "${ORT_CAPI_DIR}/libonnxruntime_providers_cuda.so" "${CMAKE_CURRENT_BINARY_DIR}/libonnxruntime_providers_cuda.so"
        COMMAND "${CMAKE_COMMAND}" -E create_symlink "${ORT_CAPI_DIR}/libonnxruntime_providers_tensorrt.so" "${CMAKE_CURRENT_BINARY_DIR}/libonnxruntime_providers_tensorrt.so"
    )
endif()

add_executable(draw-chess-cpp
    src/bitboard.cpp
    src/encoder.cpp
    src/ort_eval.cpp
    src/search.cpp
    src/main.cpp
)

target_include_directories(draw-chess-cpp PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${ORT_HEADER_DIR}"
)

if(MSVC)
    target_compile_options(draw-chess-cpp PRIVATE
        /O2
        /W3
        /EHsc
        /D_CRT_SECURE_NO_WARNINGS
    )
    target_link_libraries(draw-chess-cpp PRIVATE "${ORT_LIB}")
    add_custom_command(TARGET draw-chess-cpp POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${ORT_CAPI_DIR}/onnxruntime.dll" "$<TARGET_FILE_DIR:draw-chess-cpp>"
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${ORT_CAPI_DIR}/onnxruntime_providers_shared.dll" "$<TARGET_FILE_DIR:draw-chess-cpp>"
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${ORT_CAPI_DIR}/onnxruntime_providers_openvino.dll" "$<TARGET_FILE_DIR:draw-chess-cpp>"
    )
else()
    target_compile_options(draw-chess-cpp PRIVATE
        -O3
        -march=native
        -Wall
        -Wextra
    )
    target_link_libraries(draw-chess-cpp PRIVATE
        "${ORT_LIB}"
        pthread
        dl
    )
    set_target_properties(draw-chess-cpp PROPERTIES
        BUILD_RPATH "${EXTRA_RPATHS}"
        INSTALL_RPATH "${EXTRA_RPATHS}"
        BUILD_RPATH_USE_ORIGIN FALSE
    )
endif()
