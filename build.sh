#!/bin/bash

# CUDA Grid Sampler 构建脚本

set -e  # 遇到错误时退出

echo "=== CUDA Grid Sampler 构建脚本 ==="

# 检查CUDA是否可用
if ! command -v nvcc &> /dev/null; then
    echo "错误: 未找到nvcc，请确保CUDA已正确安装"
    exit 1
fi

# 检查Python是否可用
if ! command -v python3 &> /dev/null; then
    echo "错误: 未找到python3"
    exit 1
fi

# 检查CMake是否可用
if ! command -v cmake &> /dev/null; then
    echo "错误: 未找到cmake，请安装cmake >= 3.18"
    exit 1
fi

echo "✓ 环境检查通过"

# 创建构建目录
echo "创建构建目录..."
mkdir -p build
cd build

# 配置CMake
echo "配置CMake..."
cmake .. -DCMAKE_BUILD_TYPE=Release

# 编译
echo "编译项目..."
make -j$(nproc)

echo "✓ 编译完成"

# 运行C++测试
echo "运行C++测试..."
if [ -f "./test_cuda_kernel" ]; then
    ./test_cuda_kernel
    echo "✓ C++测试通过"
else
    echo "警告: 未找到test_cuda_kernel可执行文件"
fi

# 复制Python模块
echo "安装Python模块..."
if [ -f "./grid_sampler_cuda.so" ]; then
    cp grid_sampler_cuda.so ../
    echo "✓ Python模块已复制"
else
    echo "错误: 未找到grid_sampler_cuda.so文件"
    exit 1
fi

cd ..

# 运行Python测试
echo "运行Python测试..."
if [ -f "test_grid_sampler.py" ]; then
    python3 test_grid_sampler.py
    echo "✓ Python测试通过"
else
    echo "警告: 未找到test_grid_sampler.py文件"
fi

echo ""
echo "🎉 构建和测试完成！"
echo ""
echo "使用方法:"
echo "  python3 -c \"import grid_sampler_cuda; print('模块导入成功')\""
echo ""
echo "运行测试:"
echo "  python3 test_grid_sampler.py"
