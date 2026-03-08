#!/usr/bin/env python3
"""
下载缺失的EchoMimic V2模型文件
"""

import os
import sys
from huggingface_hub import snapshot_download

print("=" * 60)
print("🚀 下载EchoMimic V2缺失的模型")
print("=" * 60)

# 设置代理
os.environ['HTTP_PROXY'] = 'http://127.0.0.1:7897'
os.environ['HTTPS_PROXY'] = 'http://127.0.0.1:7897'

base_dir = os.path.dirname(__file__)
pretrained_dir = os.path.join(base_dir, "echomimic_v2", "pretrained_weights", "EchoMimicV2")

print(f"\n📂 目标目录: {pretrained_dir}")
os.makedirs(pretrained_dir, exist_ok=True)

# 1. 下载 sd-vae-ft-mse
print("\n📋 步骤1: 下载 sd-vae-ft-mse...")
vae_dir = os.path.join(pretrained_dir, "sd-vae-ft-mse")
if not os.path.exists(os.path.join(vae_dir, "config.json")):
    print("   正在从 HuggingFace 下载...")
    try:
        snapshot_download(
            "stabilityai/sd-vae-ft-mse",
            local_dir=vae_dir,
            local_dir_use_symlinks=False
        )
        print("   ✅ sd-vae-ft-mse 下载完成")
    except Exception as e:
        print(f"   ❌ 下载失败: {e}")
        print("   尝试使用 ModelScope...")
        try:
            from modelscope import snapshot_download as ms_download
            ms_download(
                "AI-ModelScope/sd-vae-ft-mse",
                local_dir=vae_dir
            )
            print("   ✅ sd-vae-ft-mse 下载完成 (ModelScope)")
        except Exception as e2:
            print(f"   ❌ ModelScope 也失败: {e2}")
else:
    print("   ✅ sd-vae-ft-mse 已存在")

# 2. 下载 sd-image-variations-diffusers
print("\n📋 步骤2: 下载 sd-image-variations-diffusers...")
sd_dir = os.path.join(pretrained_dir, "sd-image-variations-diffusers")
if not os.path.exists(os.path.join(sd_dir, "config.json")):
    print("   正在从 HuggingFace 下载...")
    try:
        snapshot_download(
            "lambdalabs/sd-image-variations-diffusers",
            local_dir=sd_dir,
            local_dir_use_symlinks=False
        )
        print("   ✅ sd-image-variations-diffusers 下载完成")
    except Exception as e:
        print(f"   ❌ 下载失败: {e}")
else:
    print("   ✅ sd-image-variations-diffusers 已存在")

# 3. 检查 wav2vec2 模型
print("\n📋 步骤3: 检查 wav2vec2 模型...")
wav2vec_dir = os.path.join(pretrained_dir, "wav2vec2-base-960h")
if not os.path.exists(wav2vec_dir):
    print("   正在从 HuggingFace 下载...")
    try:
        snapshot_download(
            "facebook/wav2vec2-base-960h",
            local_dir=wav2vec_dir,
            local_dir_use_symlinks=False
        )
        print("   ✅ wav2vec2-base-960h 下载完成")
    except Exception as e:
        print(f"   ❌ 下载失败: {e}")
else:
    print("   ✅ wav2vec2-base-960h 已存在")

print("\n" + "=" * 60)
print("✅ 模型下载完成！")
print("=" * 60)

# 列出所有文件
print("\n📂 模型目录结构:")
for root, dirs, files in os.walk(pretrained_dir):
    level = root.replace(pretrained_dir, '').count(os.sep)
    indent = ' ' * 2 * level
    print(f"{indent}{os.path.basename(root)}/")
    subindent = ' ' * 2 * (level + 1)
    for file in files[:5]:  # 只显示前5个文件
        print(f"{subindent}{file}")
    if len(files) > 5:
        print(f"{subindent}... 和 {len(files) - 5} 个更多文件")
