cmake_minimum_required(VERSION 3.20)
project(Venturi VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Threads REQUIRED)
find_package(SDL3 REQUIRED)
find_package(Freetype REQUIRED)

# Link against NoGravity physics engine (either parent dir or sibling ../nogravity)
if(NOT DEFINED NOGRAVITY_DIR)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../include/nogravity/nogravity.hpp")
        set(NOGRAVITY_DIR "${CMAKE_CURRENT_SOURCE_DIR}/..")
    else()
        set(NOGRAVITY_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../nogravity")
    endif()
endif()

if(NOT TARGET nogravity)
    set(NOGRAVITY_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(NOGRAVITY_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    add_subdirectory("${NOGRAVITY_DIR}" nogravity_engine_build)
endif()

add_executable(Venturi
    src/main.cpp
    src/core/obj_loader.cpp
    src/core/glb_loader.cpp
    src/solver/boundary_rep.cpp
    src/solver/nogravity_solver_adapter.cpp
    src/solver/smoke_sim.cpp
    src/render/tunnel_scene.cpp
    src/render/font_atlas.cpp
    src/render/gpu_renderer.cpp
    src/ui/studio_ui.cpp
)

target_include_directories(Venturi PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${NOGRAVITY_DIR}/include"
)

target_link_libraries(Venturi PRIVATE
    nogravity
    SDL3::SDL3
    Freetype::Freetype
    Threads::Threads
)

if(APPLE)
    set_target_properties(Venturi PROPERTIES
        MACOSX_BUNDLE FALSE
    )
endif()
