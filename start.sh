#!/bin/bash

echo "=========================================="
echo "🚀 数字人系统启动脚本"
echo "=========================================="
echo ""

# 获取本机IP地址
echo "📡 正在获取本机IP地址..."
if command -v ip &> /dev/null; then
    SERVER_IP=$(ip addr show | grep "inet " | grep -v "127.0.0.1" | awk '{print $2}' | cut -d'/' -f1 | head -n1)
elif command -v ifconfig &> /dev/null; then
    SERVER_IP=$(ifconfig | grep "inet " | grep -v "127.0.0.1" | awk '{print $2}' | head -n1)
else
    SERVER_IP="无法自动获取，请手动查看"
fi

echo "✅ 服务器IP: $SERVER_IP"
echo ""
echo "🌐 访问地址："
echo "   本机:   http://localhost:8000"
echo "   局域网: http://$SERVER_IP:8000"
echo ""
echo "📋 API文档:"
echo "   Swagger UI: http://localhost:8000/docs"
echo ""
echo "=========================================="
echo "⏳ 正在启动服务..."
echo "=========================================="
echo ""

# 启动FastAPI服务
python3 main.py
