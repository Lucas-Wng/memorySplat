cmake_minimum_required(VERSION 3.24)
project(memorysplat_viewer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(APPLE AND NOT DEFINED ENV{VULKAN_SDK})
    file(GLOB _vulkan_sdk_candidates "$ENV{HOME}/VulkanSDK/*/macOS")
    list(SORT _vulkan_sdk_candidates ORDER DESCENDING)
    if(_vulkan_sdk_candidates)
        list(GET _vulkan_sdk_candidates 0 _vulkan_sdk_dir)
        set(ENV{VULKAN_SDK} "${_vulkan_sdk_dir}")
        list(PREPEND CMAKE_PREFIX_PATH "${_vulkan_sdk_dir}")
    endif()
endif()

if(APPLE)
    list(APPEND CMAKE_PREFIX_PATH "/opt/homebrew" "/usr/local")
endif()

find_package(Vulkan REQUIRED)
find_package(glfw3 REQUIRED)
find_package(glm REQUIRED)
find_program(SLANGC_EXECUTABLE slangc REQUIRED)

find_path(VMA_INCLUDE_DIR
    NAMES vma/vk_mem_alloc.h
    HINTS
        "$ENV{VULKAN_SDK}/include"
        "${Vulkan_INCLUDE_DIRS}"
        "/usr/local/include"
        "/opt/homebrew/include"
    REQUIRED
)

include(FetchContent)

FetchContent_Declare(
    nlohmann_json
    GIT_REPOSITORY https://github.com/nlohmann/json.git
    GIT_TAG v3.11.3
    GIT_SHALLOW TRUE
)

FetchContent_Declare(
    imgui
    GIT_REPOSITORY https://github.com/ocornut/imgui.git
    GIT_TAG v1.91.8
    GIT_SHALLOW TRUE
)

FetchContent_Declare(
    Catch2
    GIT_REPOSITORY https://github.com/catchorg/Catch2.git
    GIT_TAG v3.7.1
    GIT_SHALLOW TRUE
)

FetchContent_Declare(
    stb
    GIT_REPOSITORY https://github.com/nothings/stb.git
    GIT_TAG master
    GIT_SHALLOW TRUE
)

FetchContent_MakeAvailable(nlohmann_json imgui Catch2 stb)

add_library(imgui_vk STATIC
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_vulkan.cpp
)
target_include_directories(imgui_vk PUBLIC
    ${imgui_SOURCE_DIR}
    ${imgui_SOURCE_DIR}/backends
)
target_link_libraries(imgui_vk PUBLIC glfw Vulkan::Vulkan)

add_library(memorysplat_core STATIC
    src/core/ply_loader.cpp
    src/core/memory_scene.cpp
    src/core/camera.cpp
    src/core/picking.cpp
)
target_include_directories(memorysplat_core PUBLIC src)
target_link_libraries(memorysplat_core PUBLIC glm::glm nlohmann_json::nlohmann_json)

set(SHADER_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/shaders")
set(SHADER_SPIRV_DIR "${CMAKE_CURRENT_BINARY_DIR}/shaders")
set(SHADER_WGSL_DIR "${CMAKE_CURRENT_BINARY_DIR}/shaders_wgsl")
file(MAKE_DIRECTORY "${SHADER_SPIRV_DIR}" "${SHADER_WGSL_DIR}")

function(add_slang_shader TARGET_LIST_SPIRV TARGET_LIST_WGSL FILE_NAME ENTRY_POINT STAGE OUTPUT_BASE)
    set(SRC_FILE "${SHADER_SRC_DIR}/${FILE_NAME}")
    set(SPV_FILE "${SHADER_SPIRV_DIR}/${OUTPUT_BASE}.spv")
    set(WGSL_FILE "${SHADER_WGSL_DIR}/${OUTPUT_BASE}.wgsl")

    add_custom_command(
        OUTPUT "${SPV_FILE}"
        COMMAND "${SLANGC_EXECUTABLE}" "${SRC_FILE}"
            -I "${SHADER_SRC_DIR}"
            -target spirv
            -profile spirv_1_4
            -emit-spirv-directly
            -fvk-use-entrypoint-name
            -entry "${ENTRY_POINT}"
            -stage "${STAGE}"
            -o "${SPV_FILE}"
        DEPENDS "${SRC_FILE}" "${SHADER_SRC_DIR}/common.slang"
        COMMENT "Compiling ${FILE_NAME} (${ENTRY_POINT}) -> SPIR-V"
        VERBATIM
    )

    add_custom_command(
        OUTPUT "${WGSL_FILE}"
        COMMAND "${SLANGC_EXECUTABLE}" "${SRC_FILE}"
            -I "${SHADER_SRC_DIR}"
            -target wgsl
            -entry "${ENTRY_POINT}"
            -stage "${STAGE}"
            -o "${WGSL_FILE}"
        DEPENDS "${SRC_FILE}" "${SHADER_SRC_DIR}/common.slang"
        COMMENT "Verifying WGSL portability for ${FILE_NAME} (${ENTRY_POINT})"
        VERBATIM
    )

    list(APPEND ${TARGET_LIST_SPIRV} "${SPV_FILE}")
    list(APPEND ${TARGET_LIST_WGSL} "${WGSL_FILE}")
    set(${TARGET_LIST_SPIRV} "${${TARGET_LIST_SPIRV}}" PARENT_SCOPE)
    set(${TARGET_LIST_WGSL} "${${TARGET_LIST_WGSL}}" PARENT_SCOPE)
endfunction()

set(SPIRV_OUTPUTS "")
set(WGSL_OUTPUTS "")
add_slang_shader(SPIRV_OUTPUTS WGSL_OUTPUTS preprocess.slang preprocess_main compute preprocess)
add_slang_shader(SPIRV_OUTPUTS WGSL_OUTPUTS radix_sort.slang radix_histogram compute radix_histogram)
add_slang_shader(SPIRV_OUTPUTS WGSL_OUTPUTS radix_sort.slang radix_prefix_sum compute radix_prefix_sum)
add_slang_shader(SPIRV_OUTPUTS WGSL_OUTPUTS radix_sort.slang radix_scatter compute radix_scatter)
add_slang_shader(SPIRV_OUTPUTS WGSL_OUTPUTS radix_sort.slang write_indirect compute write_indirect)
add_slang_shader(SPIRV_OUTPUTS WGSL_OUTPUTS splat_draw.slang vs_main vertex splat_vs)
add_slang_shader(SPIRV_OUTPUTS WGSL_OUTPUTS splat_draw.slang fs_main fragment splat_fs)

add_custom_target(compile_shaders_spirv ALL DEPENDS ${SPIRV_OUTPUTS})
add_custom_target(check_shaders_wgsl DEPENDS ${WGSL_OUTPUTS})

add_executable(memorysplat_viewer
    src/vulkan/vk_context.cpp
    src/vulkan/vk_splat_renderer.cpp
    src/app/main.cpp
)
add_dependencies(memorysplat_viewer compile_shaders_spirv)
target_include_directories(memorysplat_viewer PRIVATE
    src
    "${VMA_INCLUDE_DIR}"
    "${stb_SOURCE_DIR}"
)
target_compile_definitions(memorysplat_viewer PRIVATE
    MEMORYSPLAT_SHADER_DIR="${SHADER_SPIRV_DIR}"
)
target_link_libraries(memorysplat_viewer PRIVATE
    memorysplat_core
    Vulkan::Vulkan
    glfw
    imgui_vk
)

enable_testing()
add_executable(memorysplat_tests
    tests/test_core.cpp
)
target_link_libraries(memorysplat_tests PRIVATE
    memorysplat_core
    Catch2::Catch2WithMain
)
include(CTest)
include(Catch)
catch_discover_tests(memorysplat_tests)
