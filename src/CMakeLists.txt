add_library(cudalern)

target_compile_features(cudalern PUBLIC cxx_std_23)

target_include_directories(cudalern
    PUBLIC
        ${CMAKE_SOURCE_DIR}/include
)

target_link_libraries(cudalern PUBLIC
    CUDA::cudart
)

target_sources(cudalern
    PRIVATE
        device/stream.cpp
        device/device.cpp
)

# device.cpp includes kernel.cuh (__global__), so it must go through nvcc
set_source_files_properties(device/device.cpp PROPERTIES LANGUAGE CUDA)
set_target_properties(cudalern PROPERTIES CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")

# Export compile commands (for clangd)
set_property(TARGET cudalern PROPERTY EXPORT_COMPILE_COMMANDS ON)

# Scratch executable for trying things out (not a test)
add_executable(main main.cpp)
target_link_libraries(main PRIVATE cudalern)
set_property(TARGET main PROPERTY EXPORT_COMPILE_COMMANDS ON)

# Tests
option(BUILD_TESTING "Build tests" ON)
if(BUILD_TESTING)
    include(FetchContent)
    add_subdirectory(tests)
endif()
