import whisper
import torch
import asyncio
import edge_tts
import os
import re
from transformers import AutoTokenizer, AutoModelForCausalLM

# ===================== 1. 初始化所有模型 =====================
print("="*60)
print("数字人系统初始化 (改进版)")
print("="*60)

# 检查CUDA
if torch.cuda.is_available():
    print(f"✅ CUDA 可用: {torch.cuda.get_device_name(0)}")
    print(f"   显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
else:
    print("⚠️  CUDA 不可用，将使用 CPU（速度会很慢）")

# 1.1 Whisper（语音识别）
print("\n🔍 初始化 Whisper 语音识别模型...")
try:
    model_whisper = whisper.load_model("medium", device="cuda" if torch.cuda.is_available() else "cpu")
    print("✅ Whisper 模型加载成功！")
except Exception as e:
    print(f"❌ Whisper 加载失败: {e}")
    raise

# 1.2 Qwen3.5-4B（AI对话）
print("\n🔍 初始化 Qwen3.5-4B 大语言模型...")
LOCAL_MODEL_PATH = "./local_models/Qwen3.5-4B"
try:
    tokenizer = AutoTokenizer.from_pretrained(
        LOCAL_MODEL_PATH,
        trust_remote_code=True,
        local_files_only=True
    )
    model_llm = AutoModelForCausalLM.from_pretrained(
        LOCAL_MODEL_PATH,
        torch_dtype=torch.float16,
        trust_remote_code=True,
        local_files_only=True
    ).to("cuda").eval()
    print("✅ Qwen3.5-4B 模型加载成功！")
except Exception as e:
    print(f"❌ Qwen 模型加载失败: {e}")
    raise

# ===================== 2. Whisper语音转文字 =====================
print("\n" + "="*60)
print("步骤 1: 语音识别")
print("="*60)

if os.path.exists("test.wav"):
    print("🔍 处理用户语音...")
    try:
        text = model_whisper.transcribe("test.wav", language="zh")["text"]
        input_text = text.strip() if text.strip() else "你好呀！"
        print(f"✅ 用户语音转文字：{input_text}")
    except Exception as e:
        print(f"⚠️  语音识别出错，使用默认文本")
        input_text = "你好呀！"
else:
    print("⚠️  test.wav 文件不存在，使用默认文本")
    input_text = "你好呀！"

# ===================== 3. Qwen3.5生成AI回复（改进版） =====================
print("\n" + "="*60)
print("步骤 2: AI 对话生成")
print("="*60)

print("🔍 生成AI回复...")
try:
    # 更严格的中文提示词
    system_prompt = """你是一个友好的中文数字人助手。请遵守以下规则：
1. 只用中文回答，不要使用任何英文
2. 回答要简短、友好、自然
3. 不要输出任何思考过程或特殊标记
4. 直接给出你的回答"""
    
    prompt = f"<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{input_text}<|im_end|>\n<|im_start|>assistant\n"
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    
    # 生成回复（更保守的参数）
    with torch.no_grad():
        outputs = model_llm.generate(
            **inputs,
            max_new_tokens=80,
            temperature=0.6,
            top_p=0.9,
            do_sample=True,
            eos_token_id=tokenizer.eos_token_id
        )
    
    ai_reply = tokenizer.decode(outputs[0], skip_special_tokens=False)
    
    # 超级严格的文本清理 - 专门针对 Qwen 模型
    def clean_text(text):
        # 1. 只保留assistant之后的部分
        if "assistant" in text:
            parts = text.split("assistant")
            if len(parts) > 1:
                text = parts[-1]
        
        # 2. 移除所有特殊标记
        text = text.replace("<|im_start|>", "").replace("<|im_end|>", "")
        text = text.replace("<think>", "").replace("</think>", "")
        
        # 3. 移除 system prompt 的关键词
        keywords_to_remove = [
            "你是一个友好的中文数字人助手",
            "请遵守以下规则",
            "只用中文回答",
            "不要使用任何英文",
            "回答要简短",
            "友好",
            "自然",
            "不要输出任何思考过程",
            "特殊标记",
            "直接给出你的回答",
            "system",
            "user",
            "assistant",
        ]
        for kw in keywords_to_remove:
            text = text.replace(kw, "")
        
        # 4. 只保留中文字符和常用标点
        text = re.sub(r'[^\u4e00-\u9fff，。！？、；：""''（）【】]', '', text)
        
        # 5. 如果还是没有有效内容，返回默认值
        if len(text.strip()) < 2:
            return "你好！我是数字人，很高兴能和你聊天！"
        
        return text.strip()
    
    ai_reply = clean_text(ai_reply)
    
    # 截取合适的长度
    if len(ai_reply) > 30:
        ai_reply = ai_reply[:30]
    
    print(f"✅ AI回复：{ai_reply}")
    
except Exception as e:
    print(f"⚠️  AI 生成出错，使用默认回复: {e}")
    ai_reply = "你好！我是数字人，很高兴能和你聊天！"

# ===================== 4. 语音合成（改进版） =====================
print("\n" + "="*60)
print("步骤 3: 语音合成")
print("="*60)

async def text_to_speech(text, output_file="reply.mp3"):
    """使用 Edge-TTS 将文本转换为语音（改进版）"""
    try:
        # 使用多个中文声音备选
        voices = [
            "zh-CN-XiaoxiaoNeural",  # 女声1（默认）
            "zh-CN-YunxiNeural",     # 男声1
            "zh-CN-XiaoyiNeural",     # 女声2
        ]
        
        # 选择第一个可用的声音
        voice = voices[0]
        print(f"🔍 生成语音，使用声音: {voice}")
        
        # 确保文本只包含中文，避免混合语言问题
        def filter_chinese(text):
            return re.sub(r'[^\u4e00-\u9fff，。！？、；：""''（）【】]', '', text)
        
        clean_text_for_tts = filter_chinese(text)
        if not clean_text_for_tts:
            clean_text_for_tts = "你好！"
        
        print(f"📝 最终合成文本: {clean_text_for_tts}")
        
        communicate = edge_tts.Communicate(clean_text_for_tts, voice)
        await communicate.save(output_file)
        
        print(f"✅ 语音已保存：{output_file}")
        print(f"   文件大小: {os.path.getsize(output_file)/1024:.1f} KB")
        return output_file
    except Exception as e:
        print(f"❌ 语音合成失败: {e}")
        import traceback
        traceback.print_exc()
        return None

# 最后确保ai_reply是有效的中文
if not ai_reply or len(ai_reply) < 2:
    ai_reply = "你好！很高兴认识你！"

print(f"📝 准备合成的文本: {ai_reply}")

try:
    output_file = asyncio.run(text_to_speech(ai_reply))
except Exception as e:
    print(f"⚠️  运行出错: {e}")
    output_file = None

# ===================== 输出汇总 =====================
print("\n" + "="*60)
print("数字人交互结果汇总")
print("="*60)
print(f"📥 用户输入：{input_text}")
print(f"🤖 AI回复：{ai_reply}")
if output_file and os.path.exists(output_file):
    print(f"🎵 语音文件：{output_file} (已生成)")
else:
    print(f"🎵 语音文件：未生成")
print("="*60)
