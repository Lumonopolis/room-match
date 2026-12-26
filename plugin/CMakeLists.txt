cmake_minimum_required(VERSION 3.21)
project(RoomMatchPlugin VERSION 0.4.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(APPLE)
    enable_language(OBJCXX)
endif()

include(FetchContent)

# --- 1. Core zero-dependency DSP library + standalone parity test binary ---
add_library(room_match_dsp STATIC
    src/room_match_dsp.cpp
)
target_include_directories(room_match_dsp PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(NOT MSVC)
    target_compile_options(room_match_dsp PRIVATE -O3 -Wall -Wextra)
endif()

# --- 2. Permissive Plugin SDKs (MIT CLAP + MIT clap-wrapper + MIT VST3 + Apache-2.0 AUv2 + Apache-2.0 ARA2) ---
option(ROOM_MATCH_BUILD_PLUGIN "Build CLAP, VST3, and AUv2 DAW plugins" ON)
if(NOT ROOM_MATCH_BUILD_PLUGIN)
    return()
endif()

set(CLAP_WRAPPER_DOWNLOAD_DEPENDENCIES TRUE CACHE BOOL "Download permissive SDKs automatically")

if(NOT CLAP_SDK_ROOT)
    FetchContent_Declare(
        clap
        GIT_REPOSITORY https://github.com/free-audio/clap.git
        GIT_TAG 1.2.9
        GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(clap)
    set(CLAP_SDK_ROOT "${clap_SOURCE_DIR}" CACHE PATH "CLAP SDK root" FORCE)
else()
    add_subdirectory("${CLAP_SDK_ROOT}" clap_build EXCLUDE_FROM_ALL)
endif()

if(NOT CLAP_WRAPPER_ROOT)
    FetchContent_Declare(
        clap_wrapper
        GIT_REPOSITORY https://github.com/free-audio/clap-wrapper.git
        GIT_TAG v0.18.0
        GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(clap_wrapper)
else()
    add_subdirectory("${CLAP_WRAPPER_ROOT}" clap_wrapper_build EXCLUDE_FROM_ALL)
endif()

if(NOT ARA_API_DIR)
    FetchContent_Declare(
        ara_api
        GIT_REPOSITORY https://github.com/Celemony/ARA_API.git
        GIT_TAG 65ec5c43b943a48cb5446f448a0492db6af8534b
        SOURCE_DIR "${CMAKE_BINARY_DIR}/_deps/ARA_API"
    )
    FetchContent_MakeAvailable(ara_api)
    set(ARA_API_DIR "${CMAKE_BINARY_DIR}/_deps/ARA_API" CACHE PATH "ARA API dir" FORCE)
endif()

if(NOT ARA_LIBRARY_DIR)
    FetchContent_Declare(
        ara_library
        GIT_REPOSITORY https://github.com/Celemony/ARA_Library.git
        GIT_TAG d18a6a5e489816316be84a9de0eaf7307bc1abe4
        SOURCE_DIR "${CMAKE_BINARY_DIR}/_deps/ARA_Library"
    )
    FetchContent_MakeAvailable(ara_library)
    set(ARA_LIBRARY_DIR "${CMAKE_BINARY_DIR}/_deps/ARA_Library" CACHE PATH "ARA Library dir" FORCE)
else()
    add_subdirectory("${ARA_LIBRARY_DIR}" ara_library_build EXCLUDE_FROM_ALL)
endif()

# --- 3. Plugin implementation static library (CLAP + ARA2 + Native UI) ---
set(PLUGIN_SOURCES
    src/plugin_instance.cpp
    src/plugin_ara.cpp
)
if(APPLE)
    list(APPEND PLUGIN_SOURCES src/plugin_gui_macos.mm)
endif()

add_library(RoomMatch-impl STATIC ${PLUGIN_SOURCES})
target_include_directories(RoomMatch-impl PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${ARA_API_DIR}/..
    ${ARA_LIBRARY_DIR}/..
)
target_link_libraries(RoomMatch-impl PUBLIC
    room_match_dsp
    clap
    clap-wrapper-extensions
    ARA_PlugIn_Library
)
if(APPLE)
    target_link_libraries(RoomMatch-impl PUBLIC "-framework Cocoa" "-framework CoreGraphics")
    set_source_files_properties(src/plugin_gui_macos.mm PROPERTIES COMPILE_FLAGS "-fobjc-arc")
endif()

add_executable(room_match_cpp_test tests/room_match_cpp_test.cpp)
target_include_directories(room_match_cpp_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${ARA_API_DIR}/..
    ${ARA_LIBRARY_DIR}/..
)
target_link_libraries(room_match_cpp_test PRIVATE RoomMatch-impl base-sdk-vst3 ${CMAKE_DL_LIBS})
if(APPLE)
    target_link_libraries(room_match_cpp_test PRIVATE "-framework AudioToolbox" "-framework CoreFoundation")
endif()

set(RM_PLUGIN_FORMATS CLAP VST3)
if(APPLE)
    list(APPEND RM_PLUGIN_FORMATS AUV2)
endif()

make_clapfirst_plugins(
    TARGET_NAME RoomMatch
    IMPL_TARGET RoomMatch-impl
    OUTPUT_NAME "RoomMatch"
    ENTRY_SOURCE src/plugin_entry.cpp
    BUNDLE_IDENTIFIER "com.lumonopolis.room-match"
    BUNDLE_VERSION "${PROJECT_VERSION}"
    COPY_AFTER_BUILD FALSE
    PLUGIN_FORMATS ${RM_PLUGIN_FORMATS}
    ASSET_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/plugins"
)

if(APPLE AND TARGET RoomMatch_auv2)
    add_custom_command(TARGET RoomMatch_auv2 POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy
            "${CMAKE_BINARY_DIR}/RoomMatch_auv2-build-helper-output/auv2_Info.plist"
            "$<TARGET_BUNDLE_CONTENT_DIR:RoomMatch_auv2>/Info.plist"
        COMMAND codesign --force --sign - "$<TARGET_BUNDLE_DIR:RoomMatch_auv2>"
        COMMENT "Installing generated AUv2+ARA Info.plist and ad-hoc signing RoomMatch.component"
    )
endif()
