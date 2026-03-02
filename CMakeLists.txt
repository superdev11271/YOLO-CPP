cmake_minimum_required(VERSION 3.16)

project(YoloSegment)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_BUILD_TYPE Release)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if (WIN32)
    message(STATUS "Building on Windows")
    set(OpenCV_DIR "C:/opencv/build/x64/vc16/lib")
    set(TENSORRT_ROOT "C:/TensorRT")
else()
    add_compile_options(-O3 -ffast-math -funroll-loops)
    add_compile_options(-march=native -mtune=native)
endif()
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")

find_package(OpenCV REQUIRED)
find_package(CUDAToolkit REQUIRED)

add_library(libTrtInfer STATIC src/TrtInfer.cpp)

add_executable(${PROJECT_NAME}
    src/main.cpp src/YoloSegment.cpp
)

if (WIN32)
    target_include_directories(libTrtInfer PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CUDAToolkit_INCLUDE_DIRS}
        "${TENSORRT_ROOT}/include"
        ${OpenCV_INCLUDE_DIRS}
    )
    target_include_directories(${PROJECT_NAME} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${OpenCV_INCLUDE_DIRS}
    )

    target_link_libraries(${PROJECT_NAME}
        ${OpenCV_LIBS}
        "${TENSORRT_ROOT}/lib/nvinfer_10.lib"
        "${TENSORRT_ROOT}/lib/nvinfer_plugin_10.lib"
        CUDA::cudart
        libTrtInfer
    )
else()
    target_include_directories(libTrtInfer PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CUDAToolkit_INCLUDE_DIRS}
        ${OpenCV_INCLUDE_DIRS}
    )
    target_include_directories(${PROJECT_NAME} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${OpenCV_INCLUDE_DIRS}
    )
    target_link_libraries(${PROJECT_NAME}
        ${OpenCV_LIBS}
        nvinfer
        nvinfer_plugin
        CUDA::cudart
        libTrtInfer
    )
endif()
# set(EXECUTABLE_OUTPUT_PATH "../")