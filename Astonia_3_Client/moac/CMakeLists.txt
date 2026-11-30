cmake_minimum_required(VERSION 3.18)
project(moac C)

include(FetchContent)

# --- zlib (static) ---
set(ZLIB_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(SKIP_INSTALL_ALL ON CACHE BOOL "" FORCE)
FetchContent_Declare(
    zlib
    URL https://github.com/madler/zlib/releases/download/v1.3.1/zlib-1.3.1.tar.gz
)
FetchContent_MakeAvailable(zlib)

# Expose fetched zlib to libpng's find_package(ZLIB)
set(ZLIB_FOUND TRUE CACHE BOOL "" FORCE)
set(ZLIB_INCLUDE_DIR "${zlib_SOURCE_DIR}" CACHE PATH "" FORCE)
set(ZLIB_INCLUDE_DIRS "${zlib_SOURCE_DIR};${zlib_BINARY_DIR}" CACHE STRING "" FORCE)
set(ZLIB_LIBRARY zlibstatic CACHE STRING "" FORCE)
set(ZLIB_LIBRARIES zlibstatic CACHE STRING "" FORCE)
if(NOT TARGET ZLIB::ZLIB)
    add_library(ZLIB::ZLIB ALIAS zlibstatic)
endif()

# --- libpng (static) ---
set(PNG_SHARED OFF CACHE BOOL "" FORCE)
set(PNG_STATIC ON CACHE BOOL "" FORCE)
set(PNG_TESTS OFF CACHE BOOL "" FORCE)
set(PNG_TOOLS OFF CACHE BOOL "" FORCE)
set(PNG_HARDWARE_OPTIMIZATIONS OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    libpng
    URL https://github.com/pnggroup/libpng/archive/refs/tags/v1.6.44.tar.gz
)
FetchContent_MakeAvailable(libpng)
target_include_directories(png_static PUBLIC "${zlib_SOURCE_DIR}" "${zlib_BINARY_DIR}")
add_dependencies(png_static zlibstatic)

# --- SDL2 (static) ---
set(SDL_SHARED OFF CACHE BOOL "" FORCE)
set(SDL_STATIC ON CACHE BOOL "" FORCE)
set(SDL_TEST OFF CACHE BOOL "" FORCE)
set(SDL2_DISABLE_INSTALL ON CACHE BOOL "" FORCE)
FetchContent_Declare(
    sdl2
    URL https://github.com/libsdl-org/SDL/releases/download/release-2.30.10/SDL2-2.30.10.tar.gz
)
FetchContent_MakeAvailable(sdl2)

set(MOAC_SOURCES
    gui.c
    client.c
    skill.c
    dd.c
    hd_render.c
    font.c
    gfx.c
    main.c
    sprite.c
    game.c
    neuquant.c
    edit.c
    edit_tool.c
    sound.c
    questlog.c
    resource.rc
)

add_executable(moac WIN32 ${MOAC_SOURCES})

target_include_directories(moac PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${zlib_SOURCE_DIR}"
    "${zlib_BINARY_DIR}"
    "${libpng_SOURCE_DIR}"
    "${libpng_BINARY_DIR}"
)

target_compile_definitions(moac PRIVATE
    _CRT_SECURE_NO_WARNINGS
    _CRT_NONSTDC_NO_DEPRECATE
    _WINSOCK_DEPRECATED_NO_WARNINGS
    _USE_MATH_DEFINES
    NOMINMAX
    SDL_MAIN_HANDLED
)

if(MSVC)
    target_compile_options(moac PRIVATE
        /W1
        /wd4018 /wd4244 /wd4267 /wd4305 /wd4311 /wd4312 /wd4996
    )
    # Place moac.exe directly alongside assets in Astonia_3_Client/moac/
    add_custom_command(TARGET moac POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:moac>" "${CMAKE_CURRENT_SOURCE_DIR}/moac.exe"
    )
endif()

target_link_libraries(moac PRIVATE
    zlibstatic
    png_static
    SDL2::SDL2-static
    ws2_32
    winmm
    comctl32
)

# Standalone .pak & sound.pak extractor / 2x HD upscaler
add_executable(pak_tool pak_tool.c)
target_include_directories(pak_tool PRIVATE
    "${zlib_SOURCE_DIR}"
    "${zlib_BINARY_DIR}"
    "${libpng_SOURCE_DIR}"
    "${libpng_BINARY_DIR}"
)
target_link_libraries(pak_tool PRIVATE zlibstatic png_static)
if(MSVC)
    add_custom_command(TARGET pak_tool POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:pak_tool>" "${CMAKE_CURRENT_SOURCE_DIR}/pak_tool.exe"
    )
endif()
