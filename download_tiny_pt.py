#!/usr/bin/env python3
"""
重新下载 tiny.pt 文件
"""

import os
import urllib.request

print("=" * 60)
print("🚀 下载 tiny.pt 文件")
print("=" * 60)

# 设置代理
os.environ['HTTP_PROXY'] = 'http://127.0.0.1:7897'
os.environ['HTTPS_PROXY'] = 'http://127.0.0.1:7897'

# 目标路径
target_path = "/home/work/digitial_human/echomimic_v2/pretrained_weights/EchoMimicV2/audio_processor/tiny.pt"

# Whisper tiny模型的下载链接
url = "https://openaipublic.azureedge.net/main/whisper/models/65147644a518d12f04e32d6f3b26facc3f8dd46e5390956a9424a650c0ce22b9/tiny.pt"

print(f"\n📥 从以下地址下载:")
print(f"   {url}")
print(f"\n📂 保存到: {target_path}")

try:
    print("\n⏳ 正在下载...")
    
    def progress_hook(block_num, block_size, total_size):
        downloaded = block_num * block_size
        percent = 100.0 * downloaded / total_size
        print(f"\r   下载进度: {percent:.1f}% ({downloaded/1024/1024:.1f} MB / {total_size/1024/1024:.1f} MB)", end="")
    
    urllib.request.urlretrieve(url, target_path, progress_hook)
    
    print("\n\n✅ 下载完成！")
    
    # 检查文件大小
    file_size = os.path.getsize(target_path)
    print(f"📂 文件大小: {file_size / 1024 / 1024:.2f} MB")
    
    if file_size < 1024 * 1024:  # 小于1MB
        print("⚠️  文件可能不完整！")
    else:
        print("✅ 文件看起来完整！")
        
except Exception as e:
    print(f"\n❌ 下载失败: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 60)
