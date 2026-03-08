#!/usr/bin/env python3
"""
EchoMimic V2 测试脚本
用于验证数字人视频生成功能
"""

import os
import sys
import asyncio

# 添加项目路径
sys.path.insert(0, os.path.dirname(__file__))

print("=" * 60)
print("🚀 EchoMimic V2 测试脚本")
print("=" * 60)

# 1. 检查环境
print("\n📋 步骤1: 检查环境...")
try:
    from echomimic_integration import get_echomimic_engine
    print("✅ echomimic_integration 导入成功")
except Exception as e:
    print(f"❌ echomimic_integration 导入失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# 2. 检查文件
print("\n📋 步骤2: 检查必要文件...")

# 检查图片
test_image = "1.png"
if os.path.exists(test_image):
    print(f"✅ 测试图片存在: {test_image}")
else:
    print(f"❌ 测试图片不存在: {test_image}")
    # 尝试找EchoMimic的示例图片
    example_image = "echomimic_v2/assets/halfbody_demo/refimag/test.png"
    if os.path.exists(example_image):
        print(f"✅ 找到示例图片: {example_image}")
        import shutil
        shutil.copy(example_image, test_image)
        print(f"✅ 已复制到: {test_image}")
    else:
        print(f"❌ 示例图片也不存在")
        sys.exit(1)

# 检查音频 - 使用EchoMimic的示例音频
test_audio = "echomimic_v2/assets/halfbody_demo/audio/chinese/echomimicv2_woman.wav"
if os.path.exists(test_audio):
    print(f"✅ 测试音频存在: {test_audio}")
else:
    print(f"❌ 测试音频不存在: {test_audio}")
    sys.exit(1)

# 3. 初始化引擎
print("\n📋 步骤3: 初始化EchoMimic引擎...")
try:
    engine = get_echomimic_engine()
    available, msg = engine.is_available()
    print(f"   可用性检查: {available} - {msg}")
    
    if not available:
        print(f"❌ EchoMimic不可用")
        sys.exit(1)
        
    print("✅ 引擎创建成功")
except Exception as e:
    print(f"❌ 引擎创建失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# 4. 生成测试视频
print("\n📋 步骤4: 生成测试视频...")
async def test_generate():
    try:
        video_path = await engine.generate_video(
            source_image_path=test_image,
            audio_path=test_audio,
            output_dir="videos_test",
            width=512,
            height=512,
            steps=20,
            cfg_scale=2.5
        )
        print(f"✅ 视频生成成功: {video_path}")
        print(f"📂 文件大小: {os.path.getsize(video_path) / 1024 / 1024:.2f} MB")
        return True
    except Exception as e:
        print(f"❌ 视频生成失败: {e}")
        import traceback
        traceback.print_exc()
        return False

print("\n" + "=" * 60)
print("🎬 开始生成测试视频...")
print("=" * 60)

result = asyncio.run(test_generate())

print("\n" + "=" * 60)
if result:
    print("🎉 测试成功！")
else:
    print("❌ 测试失败")
print("=" * 60)
