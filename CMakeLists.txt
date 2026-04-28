cmake_minimum_required(VERSION 3.10)
project(StructuredLightReconstruction LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV REQUIRED)

add_executable(reconstruct_app
    src/main.cpp
    src/structured_light.cpp
)

target_include_directories(reconstruct_app PRIVATE include)

target_link_libraries(reconstruct_app PRIVATE ${OpenCV_LIBS})
