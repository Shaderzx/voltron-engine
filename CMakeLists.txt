cmake_minimum_required(VERSION 3.24)
project(voltron_engine LANGUAGES CXX OBJCXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

add_compile_options(-O3 -Wall -Wextra -Wno-unused-parameter -fno-omit-frame-pointer)
set(CMAKE_OBJCXX_FLAGS "${CMAKE_OBJCXX_FLAGS} -fobjc-arc")

# Precompile all raw Metal 4 (.metal) shaders offline into voltron.metallib
file(GLOB METAL_SHADERS "${CMAKE_SOURCE_DIR}/shaders/*.metal")
set(METAL_AIRS "")
foreach(SHADER ${METAL_SHADERS})
    get_filename_component(SHADER_NAME ${SHADER} NAME_WE)
    set(AIR_FILE "${CMAKE_BINARY_DIR}/${SHADER_NAME}.air")
    add_custom_command(
        OUTPUT ${AIR_FILE}
        COMMAND xcrun -sdk macosx metal -std=metal4.0 -O3 -I "${CMAKE_SOURCE_DIR}/shaders" -c "${SHADER}" -o "${AIR_FILE}"
        DEPENDS ${SHADER} "${CMAKE_SOURCE_DIR}/shaders/common.metal"
        COMMENT "Compiling Metal 4 shader ${SHADER_NAME}.metal"
    )
    list(APPEND METAL_AIRS ${AIR_FILE})
endforeach()

set(METALLIB_FILE "${CMAKE_BINARY_DIR}/voltron.metallib")
add_custom_command(
    OUTPUT ${METALLIB_FILE}
    COMMAND xcrun -sdk macosx metallib ${METAL_AIRS} -o "${METALLIB_FILE}"
    DEPENDS ${METAL_AIRS}
    COMMENT "Linking voltron.metallib"
)
add_custom_target(voltron_shaders ALL DEPENDS ${METALLIB_FILE})

set(VOLTRON_CORE_SOURCES
    src/json_min.cpp
    src/vbin_format.cpp
    src/tokenizer.cpp
    src/metal_ctx.mm
    src/kv_cache.mm
    src/engine.mm
    src/spec_decode.cpp
    src/scheduler.cpp
    src/server.cpp
)

add_library(voltron_core STATIC ${VOLTRON_CORE_SOURCES})
target_include_directories(voltron_core PUBLIC "${CMAKE_SOURCE_DIR}/src")
# Strictly raw Metal.framework + Foundation only — ZERO MPS, ZERO MLX, ZERO PyTorch, ZERO llama.cpp!
target_link_libraries(voltron_core PUBLIC "-framework Metal" "-framework Foundation")
add_dependencies(voltron_core voltron_shaders)

add_executable(voltron src/main.cpp)
target_link_libraries(voltron PRIVATE voltron_core)
add_dependencies(voltron voltron_shaders)

add_executable(test_voltron_core tests/test_core.cpp)
target_link_libraries(test_voltron_core PRIVATE voltron_core)
add_dependencies(test_voltron_core voltron_shaders)
