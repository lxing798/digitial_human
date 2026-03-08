#!/usr/bin/env python3
"""
使用whisper自动下载tiny模型
"""

import os
import whisper

print("=" * 60)
print("🚀 使用whisper下载tiny模型")
print("=" * 60)

# 设置代理
os.environ['HTTP_PROXY'] = 'http://127.0.0.1:7897'
os.environ['HTTPS_PROXY'] = 'http://127.0.0.1:7897'

# 目标路径
target_dir = "/home/work/digitial_human/echomimic_v2/pretrained_weights/EchoMimicV2/audio_processor"
target_path = os.path.join(target_dir, "tiny.pt")

print(f"\n📂 目标目录: {target_dir}")
os.makedirs(target_dir, exist_ok=True)

print("\n🔍 加载whisper tiny模型（会自动下载）...")
try:
    # 这会自动下载模型到~/.cache/whisper
    model = whisper.load_model("tiny", device="cpu")
    print("✅ whisper tiny模型加载成功！")
    
    # 找到下载的模型文件
    import glob
    cache_dir = os.path.expanduser("~/.cache/whisper")
    print(f"\n📂 Whisper缓存目录: {cache_dir}")
    
    # 查找tiny.pt文件
    tiny_files = glob.glob(os.path.join(cache_dir, "**", "tiny.pt"), recursive=True)
    if tiny_files:
        source_path = tiny_files[0]
        print(f"\n✅ 找到tiny.pt: {source_path}")
        
        # 复制文件
        import shutil
        shutil.copy(source_path, target_path)
        print(f"✅ 已复制到: {target_path}")
        
        # 检查文件大小
        file_size = os.path.getsize(target_path)
        print(f"📂 文件大小: {file_size / 1024 / 1024:.2f} MB")
        
        if file_size > 1024 * 1024:
            print("\n🎉 成功！")
        else:
            print("\n⚠️  文件可能不完整！")
    else:
        print("\n❌ 没有找到tiny.pt文件")
        
except Exception as e:
    print(f"\n❌ 失败: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 60)
