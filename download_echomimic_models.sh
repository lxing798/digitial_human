#!/bin/bash

echo "=========================================="
echo "🚀 EchoMimic V2 模型下载脚本"
echo "=========================================="
echo ""

# 检查代理配置
PROXY_CONFIG="$HOME/.digital_human_proxy"
if [ -f "$PROXY_CONFIG" ]; then
    echo "🔍 找到代理配置，正在加载..."
    source "$PROXY_CONFIG"
    echo "   代理已配置: $http_proxy"
else
    echo "⚠️  未找到代理配置，如果需要请先运行: ./setup_proxy.sh"
fi

# 进入echomimic_v2目录
cd "$(dirname "$0")/echomimic_v2" || exit 1

echo "📍 当前目录: $(pwd)"
echo ""

# 创建pretrained_weights目录
mkdir -p pretrained_weights
cd pretrained_weights || exit 1

echo "📦 开始下载模型..."
echo ""

# 检查git lfs是否可用
if command -v git-lfs &> /dev/null; then
    echo "✅ git-lfs 可用"
else
    echo "⚠️  git-lfs 未安装，正在尝试安装..."
    if command -v apt &> /dev/null; then
        sudo apt update && sudo apt install -y git-lfs
    elif command -v yum &> /dev/null; then
        sudo yum install -y git-lfs
    elif command -v brew &> /dev/null; then
        brew install git-lfs
    else
        echo "❌ 无法自动安装git-lfs，请手动安装"
        exit 1
    fi
fi

git lfs install

# 克隆模型仓库
echo ""
echo "🌀 正在从HuggingFace下载模型..."
echo "   这可能需要一些时间，请耐心等待..."
echo ""

if [ -d "EchoMimicV2" ]; then
    echo "📂 模型目录已存在，正在更新..."
    cd EchoMimicV2 || exit 1
    git pull
else
    git clone https://huggingface.co/BadToBest/EchoMimicV2
    cd EchoMimicV2 || exit 1
fi

echo ""
echo "✅ 模型下载完成！"
echo ""

# 回到上级目录
cd ../..

# 检查配置文件中的路径
echo "🔧 检查配置文件..."
CONFIG_FILE="configs/prompts/infer.yaml"
if [ -f "$CONFIG_FILE" ]; then
    echo "✅ 配置文件存在"
else
    echo "❌ 配置文件不存在"
    exit 1
fi

echo ""
echo "=========================================="
echo "🎉 模型准备完成！"
echo "=========================================="
echo ""
echo "📁 模型位置: $(pwd)/pretrained_weights/EchoMimicV2"
echo ""
echo "接下来请运行:"
echo "  cd .."
echo "  python main.py"
echo ""
