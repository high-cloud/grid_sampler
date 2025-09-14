cmake_minimum_required(VERSION 3.18)
project(grid_sampler_cuda)

# 设置C++标准
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 查找CUDA
find_package(CUDA REQUIRED)
enable_language(CUDA)

# 查找Python
find_package(Python3 COMPONENTS Interpreter Development REQUIRED)

# 查找pybind11
find_package(pybind11 QUIET)
if(NOT pybind11_FOUND)
    # 如果找不到pybind11，尝试从Python包中获取
    execute_process(
        COMMAND ${Python3_EXECUTABLE} -c "import pybind11; print(pybind11.get_cmake_dir())"
        OUTPUT_VARIABLE pybind11_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    find_package(pybind11 REQUIRED PATHS ${pybind11_DIR})
endif()

# 设置CUDA架构
set(CMAKE_CUDA_ARCHITECTURES "50;60;70;75;80;86")

# 编译选项
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 -use_fast_math")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3")

# 包含目录
include_directories(${CUDA_INCLUDE_DIRS})
include_directories(${Python3_INCLUDE_DIRS})

# 创建CUDA静态库（用于测试）
add_library(grid_sampler_cuda_static STATIC
    grid_sampler.cu
)

# 创建Python扩展库
add_library(grid_sampler_cuda_lib SHARED
    grid_sampler.cu
    grid_sampler_python.cpp
)

# 链接库
target_link_libraries(grid_sampler_cuda_lib
    ${CUDA_LIBRARIES}
    pybind11::module
    pybind11::lto
    pybind11::windows_extras
)

# 设置输出名称
set_target_properties(grid_sampler_cuda_lib PROPERTIES
    OUTPUT_NAME "grid_sampler_cuda"
    PREFIX ""
)

# 设置CUDA属性
set_target_properties(grid_sampler_cuda_lib PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

# 安装目标
install(TARGETS grid_sampler_cuda_lib
    LIBRARY DESTINATION .
)

# 创建测试可执行文件
add_executable(test_cuda_kernel test_cuda_kernel.cpp)
target_link_libraries(test_cuda_kernel
    grid_sampler_cuda_static
    ${CUDA_LIBRARIES}
    ${CUDA_CUDART_LIBRARY}
)

# 设置编译选项
target_compile_options(grid_sampler_cuda_lib PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-v>
    $<$<COMPILE_LANGUAGE:CUDA>:-maxrregcount=64>
)

# 打印配置信息
message(STATUS "CUDA found: ${CUDA_FOUND}")
message(STATUS "CUDA version: ${CUDA_VERSION}")
message(STATUS "CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "Python executable: ${Python3_EXECUTABLE}")
message(STATUS "Python version: ${Python3_VERSION}")
message(STATUS "pybind11 found: ${pybind11_FOUND}")
