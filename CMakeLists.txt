cmake_minimum_required(VERSION 3.20)
project(fasttextembed C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
add_compile_options(-O3 -ffp-contract=off -Wall -Wextra)

# No -march/-mcpu flags: src/kernels/kernels.c compiles every instruction set it supports and
# picks one at run time, so the result is both fast and portable.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()
find_package(Threads REQUIRED)

include_directories(include src)

file(GLOB CORE
    src/*.c
    src/kernels/*.c
    src/tokenizer/*.c)
add_library(fte STATIC ${CORE})
target_link_libraries(fte PUBLIC m Threads::Threads)
set_property(TARGET fte PROPERTY POSITION_INDEPENDENT_CODE ON)

# Shared library for language bindings (Python ctypes, Node N-API). Same sources.
option(FTE_SHARED "Build the shared library libfte" ON)
if(FTE_SHARED)
    add_library(fte_shared SHARED ${CORE})
    set_target_properties(fte_shared PROPERTIES OUTPUT_NAME fte)
    target_link_libraries(fte_shared PRIVATE m Threads::Threads)
endif()

add_executable(fte_cli cli/main.c)
target_link_libraries(fte_cli fte m)

enable_testing()
foreach(t test_kernels test_tokenizer test_pool test_e2e test_robust)
    add_executable(${t} tests/${t}.c)
    target_link_libraries(${t} fte m)
    add_test(NAME ${t} COMMAND ${t} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    set_tests_properties(${t} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endforeach()

# The portable fallback has to produce the same vectors as the SIMD path.
add_test(NAME test_e2e_scalar COMMAND test_e2e WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
set_tests_properties(test_e2e_scalar PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300 ENVIRONMENT "FTE_ISA=scalar")
