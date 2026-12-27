cmake_minimum_required(VERSION 3.20)
project(fasttextembed_py C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
add_compile_options(-O3 -ffp-contract=off)

# No SIMD flags: the engine picks the best instruction set at run time (src/kernels/kernels.c).
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
find_package(Threads REQUIRED)

# Repo layout when building in-tree; vendored ./csrc layout for sdist / isolated builds.
set(ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../..)
if(NOT EXISTS ${ROOT}/src)
    set(ROOT ${CMAKE_CURRENT_SOURCE_DIR}/csrc)
endif()
file(GLOB CORE ${ROOT}/src/*.c ${ROOT}/src/kernels/*.c ${ROOT}/src/tokenizer/*.c)

add_library(fte SHARED ${CORE})
target_include_directories(fte PRIVATE ${ROOT}/include ${ROOT}/src)
target_link_libraries(fte PRIVATE m Threads::Threads)

# Drop the compiled library into the importable package directory.
install(TARGETS fte LIBRARY DESTINATION fasttextembed RUNTIME DESTINATION fasttextembed)
