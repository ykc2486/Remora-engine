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

# Engine-vs-engine match runner (match/); it spawns processes the POSIX way.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_library(match_lib STATIC match/engine.cpp match/game.cpp match/runner.cpp)
    target_link_libraries(match_lib PUBLIC remora_core)
    target_include_directories(match_lib PUBLIC src)
    add_executable(match match/match.cpp)
    target_link_libraries(match PRIVATE match_lib)
    add_executable(test_match match/test_match.cpp)
    target_link_libraries(test_match PRIVATE match_lib)
    add_test(NAME match COMMAND test_match ${CMAKE_CURRENT_SOURCE_DIR}/match/fake_engine.sh)
    set_tests_properties(match PROPERTIES TIMEOUT 60)
endif()

# Network evaluation. nets/remora.rnn becomes part of the binary if it exists; the build notices when it
# appears, changes or goes away.
file(GLOB REMORA_NETWORK CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/nets/remora.rnn)
set(EMBEDDED_NETWORK ${CMAKE_CURRENT_BINARY_DIR}/embedded_network.cpp)
add_custom_command(
    OUTPUT ${EMBEDDED_NETWORK}
    COMMAND ${CMAKE_COMMAND} -DNET=${REMORA_NETWORK} -DOUT=${EMBEDDED_NETWORK}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/nets/embed.cmake
    DEPENDS ${REMORA_NETWORK} nets/embed.cmake
    VERBATIM)
target_sources(remora_core PRIVATE src/nnue.cpp ${EMBEDDED_NETWORK})
add_executable(test_nnue tests/test_nnue.cpp)
target_link_libraries(test_nnue PRIVATE remora_core)
add_test(NAME nnue COMMAND test_nnue)
# An unusable REMORA_NET must end the engine with an error, not fall back to another evaluation.
add_test(NAME bad_network_exit_code COMMAND remora bench 1)
add_test(NAME bad_network_message COMMAND remora bench 1)
set_tests_properties(bad_network_exit_code bad_network_message PROPERTIES
    ENVIRONMENT "REMORA_NET=${CMAKE_CURRENT_SOURCE_DIR}/CMakeLists.txt")
set_tests_properties(bad_network_exit_code PROPERTIES WILL_FAIL TRUE)
set_tests_properties(bad_network_message PROPERTIES PASS_REGULAR_EXPRESSION "cannot use REMORA_NET")

# Self-play data generator and network trainer.
add_library(remora_train STATIC train/record.cpp train/selfplay.cpp train/network.cpp train/model.cpp
            train/dataset.cpp train/lc0.cpp)
target_link_libraries(remora_train PUBLIC remora_core)
foreach(name datagen trainer lc0_convert)
    add_executable(${name} train/${name}.cpp)
    target_link_libraries(${name} PRIVATE remora_train)
endforeach()
add_executable(test_train train/test_train.cpp)
target_link_libraries(test_train PRIVATE remora_train)
add_test(NAME train COMMAND test_train)
