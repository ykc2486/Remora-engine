cmake_minimum_required(VERSION 3.16)
project(remora LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()

# "native" is fastest on the machine that builds it; use e.g. x86-64-v3 for a binary to share.
set(REMORA_ARCH "native" CACHE STRING "GCC/Clang -march value (MSVC always targets AVX2)")
option(REMORA_SANITIZE "Build with address and undefined-behaviour sanitizers" OFF)

find_package(Threads REQUIRED)

add_library(remora_core STATIC src/bitboard.cpp src/position.cpp src/movegen.cpp src/eval.cpp src/search.cpp)
target_link_libraries(remora_core PUBLIC Threads::Threads)
if(MSVC)
    target_compile_options(remora_core PUBLIC /W4 /arch:AVX2 /utf-8)
else()
    target_compile_options(remora_core PUBLIC -Wall -Wextra -Wpedantic -march=${REMORA_ARCH})
    if(CMAKE_BUILD_TYPE STREQUAL "Release")
        target_compile_options(remora_core PUBLIC -O3)
    endif()
    if(REMORA_SANITIZE)
        target_compile_options(remora_core PUBLIC -g -fsanitize=address,undefined)
        target_link_options(remora_core PUBLIC -fsanitize=address,undefined)
    endif()
endif()

target_sources(remora_core PRIVATE src/movepick.cpp)

add_executable(remora src/uci.cpp)
target_link_libraries(remora PRIVATE remora_core)

enable_testing()
foreach(name core search)
    add_executable(test_${name} tests/test_${name}.cpp)
    target_link_libraries(test_${name} PRIVATE remora_core)
    add_test(NAME ${name} COMMAND test_${name})
endforeach()
