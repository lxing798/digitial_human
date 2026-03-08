#!/bin/bash

echo "=========================================="
echo "🚀 数字人系统 v4.0 - 一键安装脚本"
echo "=========================================="
echo ""

# 第一步：配置代理
echo "📋 第一步：配置代理 (端口 7897)"
echo ""

read -p "是否配置代理？(y/n): " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    ./setup_proxy.sh
    echo ""
    echo "✅ 代理配置完成！"
    echo ""
    read -p "按回车继续..."
fi

# 第二步：安装EchoMimic依赖
echo ""
echo "📋 第二步：安装EchoMimic V2依赖"
echo ""

cd echomimic_v2 || {
    echo "❌ EchoMimic目录不存在，请先下载：git clone https://github.com/antgroup/echomimic_v2"
    exit 1
}

echo "📍 进入目录: $(pwd)"
echo ""

read -p "是否运行自动安装依赖？(y/n): " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo ""
    echo "🔧 正在安装依赖..."
    echo "   这可能需要一些时间..."
    echo ""
    
    if [ -f "../install_echomimic_fixed.sh" ]; then
        echo "   使用修复版安装脚本..."
        cd ..
        chmod +x install_echomimic_fixed.sh
        ./install_echomimic_fixed.sh
        cd echomimic_v2
    elif [ -f "linux_setup.sh" ]; then
        echo "   使用自动安装脚本..."
        sh linux_setup.sh
    else
        echo "   手动安装依赖..."
        pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 xformers==0.0.28.post3 --index-url https://download.pytorch.org/whl/cu124
        pip install torchao --index-url https://download.pytorch.org/whl/nightly/cu124
        pip install -r requirements.txt
        pip install --no-deps facenet_pytorch==2.6.0
    fi
    
    echo ""
    echo "✅ 依赖安装完成！"
fi

# 第三步：下载模型
echo ""
echo "📋 第三步：下载预训练模型"
echo ""

cd ..

read -p "是否下载EchoMimic V2模型？(y/n): " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    ./download_echomimic_models.sh
fi

# 第四步：准备数字人图片
echo ""
echo "📋 第四步：准备数字人图片"
echo ""

if [ -f "1.jpg" ]; then
    echo "✅ 找到1.jpg"
else
    echo "⚠️  未找到1.jpg"
    echo "   请将你的数字人图片命名为1.jpg放到项目根目录"
fi

echo ""
echo "=========================================="
echo "🎉 安装完成！"
echo "=========================================="
echo ""
echo "📋 下一步："
echo "   1. 确保你的数字人图片已命名为1.jpg"
echo "   2. 运行: ./start.sh 启动系统"
echo "   3. 访问: http://[服务器IP]:8000"
echo ""
echo "📖 详细说明请查看: 数字人系统v4.0使用说明.md"
echo ""
