cmake_minimum_required(VERSION 3.18)
project(gdn2pc LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(GDN2PC_ENABLE_CUDA "Build CUDA-accelerated gdn2pc_gpu target" OFF)

find_package(Threads REQUIRED)
find_package(OpenMP)

add_executable(gdn2pc_cpu src/main.cpp)
target_include_directories(gdn2pc_cpu PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_compile_options(gdn2pc_cpu PRIVATE -O3 -Wall -Wextra -Werror)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_compile_options(gdn2pc_cpu PRIVATE -march=native)
elseif(CMAKE_SYSTEM_NAME STREQUAL "Darwin")
    target_compile_options(gdn2pc_cpu PRIVATE -mcpu=native)
endif()
target_link_libraries(gdn2pc_cpu PRIVATE Threads::Threads)
if(OpenMP_CXX_FOUND)
    target_link_libraries(gdn2pc_cpu PRIVATE OpenMP::OpenMP_CXX)
endif()

if(GDN2PC_ENABLE_CUDA)
    enable_language(CUDA)
    add_executable(gdn2pc_gpu src/main.cpp src/cuda/gpu_backend.cu)
    target_compile_definitions(gdn2pc_gpu PRIVATE USE_CUDA)
    target_include_directories(gdn2pc_gpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_compile_options(gdn2pc_gpu PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -Werror>)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        target_compile_options(gdn2pc_gpu PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-march=native>)
    endif()
    target_link_libraries(gdn2pc_gpu PRIVATE Threads::Threads)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(gdn2pc_gpu PRIVATE OpenMP::OpenMP_CXX)
    endif()
endif()
