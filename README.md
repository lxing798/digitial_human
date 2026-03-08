# 🤖 数字人实时对话系统

一个完整的端到端数字人交互系统，集成了语音识别、AI对话、语音合成和高质量数字人视频生成功能。

## ✨ 特性

- 🎤 **语音识别** - 使用 OpenAI Whisper 实现精准的语音转文字
- 💬 **AI 对话** - 基于 Qwen3.5-4B 大语言模型，支持上下文对话
- 🔊 **语音合成** - 使用微软 Edge-TTS，提供自然流畅的语音输出
- 🎬 **数字人视频** - 集成 EchoMimic V2 (CVPR 2025)，生成高质量的口型同步视频
- 🖥️ **美观界面** - 现代化的 Web 界面，支持实时语音录制和文字输入
- 📸 **自定义数字人** - 支持上传自定义数字人图片

## 🚀 快速开始

### 环境要求

- Python 3.10 - 3.12
- CUDA 11.8+ (推荐)
- 24GB+ 显存 (RTX 4090 / A10 完美适配)
- FFmpeg

### 一键安装 (推荐)

```bash
# 1. 克隆项目
git clone https://github.com/你的用户名/digitial_human.git
cd digitial_human

# 2. 运行一键安装脚本
chmod +x install_all.sh
./install_all.sh

# 3. 启动系统
./start.sh
```

### 手动安装

#### 1. 创建虚拟环境 (推荐)

```bash
conda create -n digital_human python=3.12
conda activate digital_human
```

#### 2. 安装 PyTorch

根据你的 CUDA 版本安装对应的 PyTorch：

```bash
# CUDA 12.4
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124

# CUDA 11.8
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu118

# CPU (不推荐，会很慢)
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1
```

#### 3. 安装项目依赖

```bash
pip install -r requirements.txt

# 安装 CLIP
pip install git+https://github.com/openai/clip.git
```

#### 4. 下载 EchoMimic V2

```bash
git clone https://github.com/TencentARC/EchoMimic.git echomimic_v2
```

#### 5. 下载预训练模型

```bash
# 下载 Qwen3.5-4B 到 local_models/
# 从 https://huggingface.co/Qwen/Qwen3.5-4B 下载

# 下载 EchoMimic V2 模型
chmod +x download_echomimic_models.sh
./download_echomimic_models.sh
```

#### 6. 准备数字人图片

将你的数字人图片命名为 `1.png` 放到项目根目录，推荐尺寸 512x512 或 768x768。

#### 7. 启动系统

```bash
python main.py
```

然后访问 `http://localhost:8000` 即可使用！

## 📖 使用说明

### 文字对话

1. 在输入框中输入文字
2. 点击"发送"按钮
3. 等待 AI 回复和数字人视频生成

### 语音对话

1. 点击 🎤 按钮开始录音
2. 再次点击停止录音
3. 系统会自动识别语音并生成回复

### 自定义数字人

1. 点击"上传数字人图片"
2. 选择你的图片 (推荐 512x512 像素)
3. 发送消息即可看到你的数字人

### 选择声音

系统提供 4 种声音：
- 晓晓 (女声)
- 云希 (男声)
- 小艺 (女声)
- 云扬 (男声)

## 📁 项目结构

```
digitial_human/
├── main.py                      # FastAPI 后端主程序
├── echomimic_integration.py     # EchoMimic V2 集成模块
├── requirements.txt             # Python 依赖
├── .gitignore                  # Git 忽略文件
├── install_all.sh              # 一键安装脚本
├── install_echomimic_fixed.sh  # EchoMimic 依赖安装
├── download_echomimic_models.sh # EchoMimic 模型下载
├── setup_proxy.sh              # 代理配置
├── start.sh                    # 启动脚本
├── static/
│   └── index_v4.html          # 前端界面
├── config/                     # 配置文件
├── echomimic_v2/              # EchoMimic V2 源码
│   └── pretrained_weights/    # EchoMimic 模型
├── local_models/              # Qwen 模型
├── uploads/                   # 上传的文件
├── outputs/                   # 生成的语音
└── videos/                    # 生成的视频
```

## 🎯 API 接口

### POST /api/chat-full

完整的聊天接口：生成 AI 回复 + 语音 + 数字人视频

**请求参数：**
- `audio`: 音频文件 (可选)
- `text`: 文字内容 (可选)
- `voice`: 声音类型 (xiaoxiao/yunxi/xiaoyi/yunyang)
- `generate_video`: 是否生成数字人视频
- `image_file`: 自定义数字人图片 (可选)

**响应：**
```json
{
  "success": true,
  "input_text": "你好",
  "ai_reply": "你好！很高兴认识你。",
  "audio_url": "/outputs/xxx.mp3",
  "video_url": "/videos/xxx.mp4"
}
```

### GET /api/health

健康检查

## ⚙️ 配置优化

### 加速推理

在 `main.py` 中可以调整以下参数：

```python
# EchoMimic 推理参数
steps=15,           # 推理步数 (15-30，越小越快)
cfg_scale=2.0,      # CFG 尺度 (1.5-3.0)
fps=30,              # 视频帧率 (24-40)
```

### 调整视频质量

```python
width=768,           # 视频宽度 (512/768)
height=768,          # 视频高度 (512/768)
```

## 🛠️ 故障排除

### 常见问题

1. **模型加载失败**
   - 检查 CUDA 版本和 PyTorch 版本是否匹配
   - 确保显存足够 (24GB+)

2. **EchoMimic 导入失败**
   - 运行 `install_echomimic_fixed.sh` 修复依赖
   - 检查 transformers 和 diffusers 版本

3. **视频生成很慢**
   - 减少推理步数 (steps=15)
   - 降低分辨率 (512x512)
   - 降低帧率 (fps=24)

4. **AI 回复质量不好**
   - 检查 Qwen 模型是否正确下载
   - 调整 temperature 参数

详细的故障排除请参考：[快速修复指南.md](快速修复指南.md)

## 📄 许可证

本项目仅供学习和研究使用。

- EchoMimic V2: [TencentARC/EchoMimic](https://github.com/TencentARC/EchoMimic)
- Qwen: [QwenLM/Qwen](https://github.com/QwenLM/Qwen)
- Whisper: [openai/whisper](https://github.com/openai/whisper)

## 🙏 致谢

- [EchoMimic V2](https://github.com/TencentARC/EchoMimic) - 高质量数字人视频生成
- [Qwen](https://github.com/QwenLM/Qwen) - 强大的大语言模型
- [Whisper](https://github.com/openai/whisper) - 精准的语音识别
- [Edge-TTS](https://github.com/rany2/edge-tts) - 免费的语音合成

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

## 📞 联系方式

如有问题，请提交 Issue。

---

**享受你的数字人！** 🎉
