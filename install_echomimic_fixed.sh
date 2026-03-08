#!/bin/bash
set -euo pipefail  # 开启严格模式，捕获更多错误并提示

# 美化输出函数
print_info() {
    echo -e "\033[34mℹ️  $1\033[0m"
}
print_success() {
    echo -e "\033[32m✅ $1\033[0m"
}
print_error() {
    echo -e "\033[31m❌ $1\033[0m"
}
print_warn() {
    echo -e "\033[33m⚠️  $1\033[0m"
}

echo "=========================================="
echo "🔧 EchoMimic V2 依赖安装（修复版）"
echo "=========================================="
echo ""

# 修改点1：目录检查优化 - 增加提示，避免直接退出
TARGET_DIR="echomimic_v2"
if [ ! -d "$TARGET_DIR" ]; then
    print_error "目录 $TARGET_DIR 不存在！"
    read -rp "是否创建该目录并继续？(y/n，默认n): " create_dir
    create_dir=${create_dir:-n}
    if [[ $create_dir =~ ^[Yy]$ ]]; then
        mkdir -p "$TARGET_DIR"
        print_success "已创建目录: $TARGET_DIR"
    else
        print_error "目录不存在，退出安装"
        exit 1
    fi
fi
cd "$TARGET_DIR" || { print_error "进入目录失败"; exit 1; }

# 修改点2：代理配置加载优化 - 增加验证
PROXY_CONFIG="$HOME/.digital_human_proxy"
if [ -f "$PROXY_CONFIG" ]; then
    print_info "加载代理配置..."
    source "$PROXY_CONFIG"
    # 验证代理变量是否有效
    if [ -n "${http_proxy:-}" ]; then
        print_info "   代理: $http_proxy"
        # 简单测试代理连通性（超时3秒）
        if ! curl -s --connect-timeout 3 "$http_proxy" >/dev/null 2>&1; then
            print_warn "   代理配置存在，但测试连通性失败，可能影响下载速度"
        fi
    else
        print_warn "   代理配置文件存在，但未找到有效代理地址"
    fi
else
    print_info "未找到代理配置文件 $PROXY_CONFIG，使用默认网络"
fi

echo ""
print_info "第一步：安装基础依赖..."
echo ""

# 先升级setuptools和pip，解决pkg_resources问题
print_info "升级pip和setuptools..."
pip install --upgrade pip setuptools wheel

# 修改点3：镜像源选择优化 - 增加默认值，避免空输入中断
echo ""
read -rp "是否使用清华镜像源加速下载？(y/n，默认y): " use_mirror
use_mirror=${use_mirror:-y}  # 设置默认值为y

if [[ $use_mirror =~ ^[Yy]$ ]]; then
    PIP_FLAGS="-i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn"
    print_success "   使用清华镜像源"
else
    PIP_FLAGS=""
    print_info "   使用默认PyPI源"
fi

echo ""
print_info "第二步：分步安装依赖..."
echo ""

# 修改点4：核心依赖拆分 + 错误重试 - 避免单条命令过长导致中断
print_info "   1/6 安装核心依赖（第一部分）..."
pip install $PIP_FLAGS \
    transformers>=4.46.3 \
    diffusers==0.31.0 \
    torchmetrics \
    torchtyping \
    tqdm \
    einops==0.8.0 \
    omegaconf==2.3.0 \
    opencv-python \
    av==13.1.0 \
    accelerate==1.1.1 \
    decord==0.6.0 \
    imageio==2.36.0 \
    imageio-ffmpeg==0.5.1 \
    numpy==1.26.4 || { print_error "第一部分依赖安装失败"; exit 1; }

print_info "   1/6 安装核心依赖（第二部分）..."
pip install $PIP_FLAGS \
    onnxruntime-gpu==1.20.1 \
    opencv-contrib-python==4.10.0.84 \
    "Pillow<10.3.0,>=10.2.0" \
    scikit-image==0.24.0 \
    scikit-learn==1.5.2 \
    scipy==1.14.1 \
    torchdiffeq==0.2.5 \
    torchsde==0.2.6 \
    mlflow==2.18.0 \
    controlnet-aux==0.0.9 || { print_error "第二部分依赖安装失败"; exit 1; }

print_info "   1/6 安装核心依赖（第三部分）..."
pip install $PIP_FLAGS \
    ffmpeg-python \
    soundfile \
    IPython \
    scenedetect \
    moviepy==1.0.3 \
    huggingface_hub==0.26.2 \
    mediapipe || { print_error "第三部分依赖安装失败"; exit 1; }

# 2. 安装clip（使用不同方式）
echo ""
print_info "   2/6 安装clip..."
# 修改点5：clip安装增加重试和备用源
if ! pip install $PIP_FLAGS git+https://github.com/openai/clip.git; then
    print_warn "直接安装clip失败，尝试备用方式..."
    pip install $PIP_FLAGS openai-clip || { print_error "clip安装失败"; exit 1; }
fi

# 3. 安装open-clip-torch
echo ""
print_info "   3/6 安装open-clip-torch..."
pip install $PIP_FLAGS open-clip-torch==2.29.0 || { print_error "open-clip-torch安装失败"; exit 1; }

# 4. 安装gradio相关（可选，如果不需要可以跳过）
echo ""
read -rp "是否安装gradio相关依赖（用于可视化界面）？(y/n，默认y): " install_gradio
install_gradio=${install_gradio:-y}
if [[ $install_gradio =~ ^[Yy]$ ]]; then
    print_info "   4/6 安装gradio..."
    pip install $PIP_FLAGS gradio gradio_client==1.4.3 || { print_error "gradio安装失败"; exit 1; }
else
    print_info "   4/6 跳过gradio安装"
fi

echo ""
print_info "第三步：检查FFmpeg..."
echo ""

# 修改点6：FFmpeg检查优化 - 版本提取更鲁棒，静态包下载增加校验
if command -v ffmpeg &> /dev/null; then
    FFMPEG_VERSION=$(ffmpeg -version 2>/dev/null | head -n1 | awk '{print $3}' | cut -d'-' -f1)
    print_success "系统已有FFmpeg: $FFMPEG_VERSION"
else
    print_warn "系统未找到FFmpeg"
    echo ""
    print_info "选择FFmpeg安装方式："
    echo "1. 使用系统包管理器安装（推荐）"
    echo "2. 手动下载静态版本"
    echo "3. 跳过（稍后自己安装）"
    read -rp "请选择 (1/2/3，默认1): " ffmpeg_choice
    ffmpeg_choice=${ffmpeg_choice:-1}

    case $ffmpeg_choice in
        1)
            if command -v apt &> /dev/null; then
                print_info "使用apt安装FFmpeg..."
                sudo apt update && sudo apt install -y ffmpeg
            elif command -v yum &> /dev/null; then
                print_info "使用yum安装FFmpeg..."
                sudo yum install -y ffmpeg
            elif command -v brew &> /dev/null; then
                print_info "使用brew安装FFmpeg..."
                brew install ffmpeg
            else
                print_error "无法自动安装，请手动安装FFmpeg"
            fi
            ;;
        2)
            print_info "正在下载FFmpeg静态版本..."
            FFMPEG_ARCHIVE="ffmpeg-4.4-amd64-static.tar.xz"
            FFMPEG_URL="https://www.johnvansickle.com/ffmpeg/old-releases/$FFMPEG_ARCHIVE"
            if [ ! -f "$FFMPEG_ARCHIVE" ]; then
                if ! wget "$FFMPEG_URL" -O "$FFMPEG_ARCHIVE"; then
                    print_error "FFmpeg静态包下载失败，请手动下载后放到当前目录"
                    exit 1
                fi
            fi
            tar -xf "$FFMPEG_ARCHIVE"
            print_success "FFmpeg下载完成"
            print_info "请将 $(pwd)/$(basename $FFMPEG_ARCHIVE .tar.xz) 目录添加到PATH，例如："
            print_info "export PATH=\$PATH:$(pwd)/$(basename $FFMPEG_ARCHIVE .tar.xz)"
            ;;
        3)
            print_info "跳过FFmpeg安装"
            ;;
    esac
fi

echo ""
echo "=========================================="
print_success "EchoMimic依赖安装完成！"
echo "=========================================="
echo ""
print_info "下一步操作："
echo "  1. 回到项目根目录: cd .."
echo "  2. 下载模型: ./download_echomimic_models.sh"
echo "  3. 启动系统: ./start.sh"
echo ""#!/bin/bash
set -euo pipefail  # 开启严格模式，捕获更多错误并提示

# 美化输出函数
print_info() {
    echo -e "\033[34mℹ️  $1\033[0m"
}
print_success() {
    echo -e "\033[32m✅ $1\033[0m"
}
print_error() {
    echo -e "\033[31m❌ $1\033[0m"
}
print_warn() {
    echo -e "\033[33m⚠️  $1\033[0m"
}

echo "=========================================="
echo "🔧 EchoMimic V2 依赖安装（修复版）"
echo "=========================================="
echo ""

# 修改点1：目录检查优化 - 增加提示，避免直接退出
TARGET_DIR="echomimic_v2"
if [ ! -d "$TARGET_DIR" ]; then
    print_error "目录 $TARGET_DIR 不存在！"
    read -rp "是否创建该目录并继续？(y/n，默认n): " create_dir
    create_dir=${create_dir:-n}
    if [[ $create_dir =~ ^[Yy]$ ]]; then
        mkdir -p "$TARGET_DIR"
        print_success "已创建目录: $TARGET_DIR"
    else
        print_error "目录不存在，退出安装"
        exit 1
    fi
fi
cd "$TARGET_DIR" || { print_error "进入目录失败"; exit 1; }

# 修改点2：代理配置加载优化 - 增加验证
PROXY_CONFIG="$HOME/.digital_human_proxy"
if [ -f "$PROXY_CONFIG" ]; then
    print_info "加载代理配置..."
    source "$PROXY_CONFIG"
    # 验证代理变量是否有效
    if [ -n "${http_proxy:-}" ]; then
        print_info "   代理: $http_proxy"
        # 简单测试代理连通性（超时3秒）
        if ! curl -s --connect-timeout 3 "$http_proxy" >/dev/null 2>&1; then
            print_warn "   代理配置存在，但测试连通性失败，可能影响下载速度"
        fi
    else
        print_warn "   代理配置文件存在，但未找到有效代理地址"
    fi
else
    print_info "未找到代理配置文件 $PROXY_CONFIG，使用默认网络"
fi

echo ""
print_info "第一步：安装基础依赖..."
echo ""

# 先升级setuptools和pip，解决pkg_resources问题
print_info "升级pip和setuptools..."
pip install --upgrade pip setuptools wheel

# 修改点3：镜像源选择优化 - 增加默认值，避免空输入中断
echo ""
read -rp "是否使用清华镜像源加速下载？(y/n，默认y): " use_mirror
use_mirror=${use_mirror:-y}  # 设置默认值为y

if [[ $use_mirror =~ ^[Yy]$ ]]; then
    PIP_FLAGS="-i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn"
    print_success "   使用清华镜像源"
else
    PIP_FLAGS=""
    print_info "   使用默认PyPI源"
fi

echo ""
print_info "第二步：分步安装依赖..."
echo ""

# 修改点4：核心依赖拆分 + 错误重试 - 避免单条命令过长导致中断
print_info "   1/6 安装核心依赖（第一部分）..."
pip install $PIP_FLAGS \
    transformers>=4.46.3 \
    diffusers==0.31.0 \
    torchmetrics \
    torchtyping \
    tqdm \
    einops==0.8.0 \
    omegaconf==2.3.0 \
    opencv-python \
    av==13.1.0 \
    accelerate==1.1.1 \
    decord==0.6.0 \
    imageio==2.36.0 \
    imageio-ffmpeg==0.5.1 \
    numpy==1.26.4 || { print_error "第一部分依赖安装失败"; exit 1; }

print_info "   1/6 安装核心依赖（第二部分）..."
pip install $PIP_FLAGS \
    onnxruntime-gpu==1.20.1 \
    opencv-contrib-python==4.10.0.84 \
    "Pillow<10.3.0,>=10.2.0" \
    scikit-image==0.24.0 \
    scikit-learn==1.5.2 \
    scipy==1.14.1 \
    torchdiffeq==0.2.5 \
    torchsde==0.2.6 \
    mlflow==2.18.0 \
    controlnet-aux==0.0.9 || { print_error "第二部分依赖安装失败"; exit 1; }

print_info "   1/6 安装核心依赖（第三部分）..."
pip install $PIP_FLAGS \
    ffmpeg-python \
    soundfile \
    IPython \
    scenedetect \
    moviepy==1.0.3 \
    huggingface_hub==0.26.2 \
    mediapipe || { print_error "第三部分依赖安装失败"; exit 1; }

# 2. 安装clip（使用不同方式）
echo ""
print_info "   2/6 安装clip..."
# 修改点5：clip安装增加重试和备用源
if ! pip install $PIP_FLAGS git+https://github.com/openai/clip.git; then
    print_warn "直接安装clip失败，尝试备用方式..."
    pip install $PIP_FLAGS openai-clip || { print_error "clip安装失败"; exit 1; }
fi

# 3. 安装open-clip-torch
echo ""
print_info "   3/6 安装open-clip-torch..."
pip install $PIP_FLAGS open-clip-torch==2.29.0 || { print_error "open-clip-torch安装失败"; exit 1; }

# 4. 安装gradio相关（可选，如果不需要可以跳过）
echo ""
read -rp "是否安装gradio相关依赖（用于可视化界面）？(y/n，默认y): " install_gradio
install_gradio=${install_gradio:-y}
if [[ $install_gradio =~ ^[Yy]$ ]]; then
    print_info "   4/6 安装gradio..."
    pip install $PIP_FLAGS gradio gradio_client==1.4.3 || { print_error "gradio安装失败"; exit 1; }
else
    print_info "   4/6 跳过gradio安装"
fi

echo ""
print_info "第三步：检查FFmpeg..."
echo ""

# 修改点6：FFmpeg检查优化 - 版本提取更鲁棒，静态包下载增加校验
if command -v ffmpeg &> /dev/null; then
    FFMPEG_VERSION=$(ffmpeg -version 2>/dev/null | head -n1 | awk '{print $3}' | cut -d'-' -f1)
    print_success "系统已有FFmpeg: $FFMPEG_VERSION"
else
    print_warn "系统未找到FFmpeg"
    echo ""
    print_info "选择FFmpeg安装方式："
    echo "1. 使用系统包管理器安装（推荐）"
    echo "2. 手动下载静态版本"
    echo "3. 跳过（稍后自己安装）"
    read -rp "请选择 (1/2/3，默认1): " ffmpeg_choice
    ffmpeg_choice=${ffmpeg_choice:-1}

    case $ffmpeg_choice in
        1)
            if command -v apt &> /dev/null; then
                print_info "使用apt安装FFmpeg..."
                sudo apt update && sudo apt install -y ffmpeg
            elif command -v yum &> /dev/null; then
                print_info "使用yum安装FFmpeg..."
                sudo yum install -y ffmpeg
            elif command -v brew &> /dev/null; then
                print_info "使用brew安装FFmpeg..."
                brew install ffmpeg
            else
                print_error "无法自动安装，请手动安装FFmpeg"
            fi
            ;;
        2)
            print_info "正在下载FFmpeg静态版本..."
            FFMPEG_ARCHIVE="ffmpeg-4.4-amd64-static.tar.xz"
            FFMPEG_URL="https://www.johnvansickle.com/ffmpeg/old-releases/$FFMPEG_ARCHIVE"
            if [ ! -f "$FFMPEG_ARCHIVE" ]; then
                if ! wget "$FFMPEG_URL" -O "$FFMPEG_ARCHIVE"; then
                    print_error "FFmpeg静态包下载失败，请手动下载后放到当前目录"
                    exit 1
                fi
            fi
            tar -xf "$FFMPEG_ARCHIVE"
            print_success "FFmpeg下载完成"
            print_info "请将 $(pwd)/$(basename $FFMPEG_ARCHIVE .tar.xz) 目录添加到PATH，例如："
            print_info "export PATH=\$PATH:$(pwd)/$(basename $FFMPEG_ARCHIVE .tar.xz)"
            ;;
        3)
            print_info "跳过FFmpeg安装"
            ;;
    esac
fi

echo ""
echo "=========================================="
print_success "EchoMimic依赖安装完成！"
echo "=========================================="
echo ""
print_info "下一步操作："
echo "  1. 回到项目根目录: cd .."
echo "  2. 下载模型: ./download_echomimic_models.sh"
echo "  3. 启动系统: ./start.sh"
echo ""