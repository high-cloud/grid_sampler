#!/usr/bin/env python3
"""
Grid Sampler CUDA 综合精度测试运行脚本
运行所有精度测试用例
"""

import sys
import os
import time
import subprocess

# 添加当前目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def run_test_script(script_name, description):
    """运行测试脚本"""
    print(f"\n{'='*60}")
    print(f"运行 {description}")
    print(f"{'='*60}")

    start_time = time.time()

    try:
        # 运行测试脚本
        result = subprocess.run([sys.executable, script_name],
                              capture_output=True, text=True, timeout=300)

        end_time = time.time()
        duration = end_time - start_time

        print(f"执行时间: {duration:.2f} 秒")
        print(f"返回码: {result.returncode}")

        if result.stdout:
            print("\n标准输出:")
            print(result.stdout)

        if result.stderr:
            print("\n错误输出:")
            print(result.stderr)

        if result.returncode == 0:
            print(f"✓ {description} 通过")
            return True
        else:
            print(f"❌ {description} 失败")
            return False

    except subprocess.TimeoutExpired:
        print(f"❌ {description} 超时")
        return False
    except Exception as e:
        print(f"❌ {description} 异常: {e}")
        return False

def main():
    """运行所有精度测试"""
    print("Grid Sampler CUDA 综合精度测试")
    print("=" * 60)

    # 定义测试脚本
    test_scripts = [
        ("test_precision.py", "基础精度测试"),
        ("test_edge_cases.py", "边界情况测试"),
        ("test_align_corners.py", "align_corners参数测试"),
        ("test_reference_comparison.py", "参考实现对比测试"),
        ("test_extreme_values.py", "极端值和累积误差测试"),
    ]

    # 检查测试脚本是否存在
    missing_scripts = []
    for script_name, _ in test_scripts:
        if not os.path.exists(script_name):
            missing_scripts.append(script_name)

    if missing_scripts:
        print(f"❌ 缺少测试脚本: {', '.join(missing_scripts)}")
        return 1

    # 运行所有测试
    passed = 0
    total = len(test_scripts)
    results = []

    overall_start_time = time.time()

    for script_name, description in test_scripts:
        success = run_test_script(script_name, description)
        results.append((script_name, description, success))

        if success:
            passed += 1

    overall_end_time = time.time()
    total_duration = overall_end_time - overall_start_time

    # 输出总结
    print(f"\n{'='*60}")
    print("测试总结")
    print(f"{'='*60}")

    print(f"总执行时间: {total_duration:.2f} 秒")
    print(f"测试结果: {passed}/{total} 通过")

    print("\n详细结果:")
    for script_name, description, success in results:
        status = "✓ 通过" if success else "❌ 失败"
        print(f"  {description:25} {status}")

    if passed == total:
        print(f"\n🎉 所有精度测试通过！")
        return 0
    else:
        print(f"\n❌ {total - passed} 个测试失败")
        return 1

if __name__ == "__main__":
    exit(main())
