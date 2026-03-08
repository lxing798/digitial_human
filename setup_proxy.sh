#!/bin/bash

echo "=========================================="
echo "🔧 代理配置脚本 (端口 7897)"
echo "=========================================="
echo ""

PROXY_PORT=7897
PROXY_HOST="127.0.0.1"

# 检查是否提供了自定义代理地址
if [ $# -ge 1 ]; then
    PROXY_HOST=$1
fi

if [ $# -ge 2 ]; then
    PROXY_PORT=$2
fi

PROXY_HTTP="http://${PROXY_HOST}:${PROXY_PORT}"
PROXY_HTTPS="http://${PROXY_HOST}:${PROXY_PORT}"

echo "📍 代理地址: ${PROXY_HTTP}"
echo ""

# 设置环境变量
export http_proxy="${PROXY_HTTP}"
export https_proxy="${PROXY_HTTPS}"
export HTTP_PROXY="${PROXY_HTTP}"
export HTTPS_PROXY="${PROXY_HTTPS}"

# Git配置
echo "🔧 配置Git代理..."
git config --global http.proxy "${PROXY_HTTP}"
git config --global https.proxy "${PROXY_HTTPS}"

# pip配置
echo "🔧 配置pip代理..."
mkdir -p ~/.pip
cat > ~/.pip/pip.conf << EOF
[global]
proxy = ${PROXY_HTTP}
EOF

# 保存配置到文件
CONFIG_FILE="$HOME/.digital_human_proxy"
echo "export http_proxy=${PROXY_HTTP}" > "$CONFIG_FILE"
echo "export https_proxy=${PROXY_HTTPS}" >> "$CONFIG_FILE"
echo "export HTTP_PROXY=${PROXY_HTTP}" >> "$CONFIG_FILE"
echo "export HTTPS_PROXY=${PROXY_HTTPS}" >> "$CONFIG_FILE"

echo ""
echo "✅ 代理配置完成！"
echo ""
echo "📝 配置已保存到: $CONFIG_FILE"
echo ""
echo "使用方式："
echo "  source $CONFIG_FILE"
echo "  或重新运行此脚本"
echo ""
echo "=========================================="
