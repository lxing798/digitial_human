#!/usr/bin/env python3
"""
简单的EchoMimic测试脚本
"""

import os
import sys
import asyncio

# 添加路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'echomimic_v2'))

print("=" * 60)
print("🚀 EchoMimic 简单测试")
print("=" * 60)

# 1. 首先检查文件
print("\n📋 步骤1: 检查必要文件...")

test_image = "1.png"
if os.path.exists(test_image):
    print(f"✅ 测试图片存在: {test_image}")
else:
    print(f"❌ 测试图片不存在: {test_image}")
    # 尝试复制示例图片
    example_image = "echomimic_v2/assets/halfbody_demo/refimag/test.png"
    if os.path.exists(example_image):
        import shutil
        shutil.copy(example_image, test_image)
        print(f"✅ 已复制示例图片到: {test_image}")
    else:
        print(f"❌ 示例图片也不存在")
        sys.exit(1)

test_audio = "echomimic_v2/assets/halfbody_demo/audio/chinese/echomimicv2_woman.wav"
if os.path.exists(test_audio):
    print(f"✅ 测试音频存在: {test_audio}")
else:
    print(f"❌ 测试音频不存在: {test_audio}")
    sys.exit(1)

# 2. 检查模型目录
print("\n📋 步骤2: 检查模型目录...")
model_dir = "echomimic_v2/pretrained_weights/EchoMimicV2"
if os.path.exists(model_dir):
    print(f"✅ 模型目录存在: {model_dir}")
    print(f"📂 内容: {os.listdir(model_dir)}")
else:
    print(f"❌ 模型目录不存在: {model_dir}")
    sys.exit(1)

# 3. 检查audio_processor
audio_processor_dir = os.path.join(model_dir, "audio_processor")
if os.path.exists(audio_processor_dir):
    print(f"\n✅ audio_processor目录存在")
    print(f"📂 内容: {os.listdir(audio_processor_dir)}")
    
    tiny_pt = os.path.join(audio_processor_dir, "tiny.pt")
    if os.path.exists(tiny_pt):
        size = os.path.getsize(tiny_pt)
        print(f"📂 tiny.pt大小: {size / 1024 / 1024:.2f} MB")
        if size < 1024 * 1024:
            print("⚠️  tiny.pt太小了，可能损坏！")
        else:
            print("✅ tiny.pt看起来正常")
    else:
        print("❌ tiny.pt不存在")
else:
    print(f"❌ audio_processor目录不存在")

# 4. 尝试用whisper下载tiny模型
print("\n" + "=" * 60)
print("📋 步骤3: 尝试用whisper获取tiny模型...")
print("=" * 60)

try:
    import whisper
    print("\n🔍 加载whisper tiny模型...")
    model = whisper.load_model("tiny", device="cpu")
    print("✅ whisper tiny加载成功！")
    
    # 找到模型文件
    import glob
    cache_dir = os.path.expanduser("~/.cache/whisper")
    print(f"\n📂 Whisper缓存: {cache_dir}")
    
    tiny_files = glob.glob(os.path.join(cache_dir, "**", "tiny.pt"), recursive=True)
    if tiny_files:
        source = tiny_files[0]
        print(f"\n✅ 找到: {source}")
        target = os.path.join(audio_processor_dir, "tiny.pt")
        import shutil
        shutil.copy(source, target)
        print(f"✅ 已复制到: {target}")
        
        new_size = os.path.getsize(target)
        print(f"📂 新大小: {new_size / 1024 / 1024:.2f} MB")
    else:
        print("\n❌ 没找到tiny.pt")
        
except Exception as e:
    print(f"\n❌ 失败: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 60)
print("✅ 检查完成！")
print("=" * 60)
