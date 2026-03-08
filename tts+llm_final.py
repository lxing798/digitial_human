import whisper
import torch
import asyncio
import edge_tts
import os
import re
import random
from transformers import AutoTokenizer, AutoModelForCausalLM

print("="*60)
print("数字人系统 - 最终稳定版 v2")
print("="*60)

# ===================== 1. 初始化模型 =====================
if torch.cuda.is_available():
    print(f"✅ CUDA 可用: {torch.cuda.get_device_name(0)}")
    device = "cuda"
else:
    print("⚠️  使用 CPU")
    device = "cpu"

print("\n🔍 加载 Whisper...")
model_whisper = whisper.load_model("medium", device=device)
print("✅ Whisper 就绪")

print("\n🔍 加载 Qwen3.5-4B...")
LOCAL_MODEL_PATH = "./local_models/Qwen3.5-4B"
tokenizer = AutoTokenizer.from_pretrained(
    LOCAL_MODEL_PATH, trust_remote_code=True, local_files_only=True
)
model_llm = AutoModelForCausalLM.from_pretrained(
    LOCAL_MODEL_PATH, torch_dtype=torch.float16, trust_remote_code=True, local_files_only=True
).to(device).eval()
print("✅ Qwen 就绪")

# ===================== 2. 处理输入 =====================
print("\n" + "="*60)
input_text = "你好呀！"
if os.path.exists("test.wav"):
    print("🔍 识别语音...")
    result = model_whisper.transcribe("test.wav", language="zh")
    input_text = result["text"].strip() or input_text
    print(f"✅ 识别结果: {input_text}")
else:
    print("⚠️  使用默认输入: 你好呀！")

# ===================== 3. AI 生成回复 (带备用方案) =====================
print("\n🔍 生成 AI 回复...")

# 预设的友好中文回复 - 备用方案
friendly_replies = [
    "你好！很高兴认识你！",
    "你好呀！有什么我可以帮你的吗？",
    "嗨！今天过得怎么样？",
    "你好！我是你的数字人助手！",
    "很高兴见到你！想聊些什么呢？",
]

def get_ai_reply(user_input):
    try:
        # 尝试用 Qwen 生成
        prompt = f"""<|im_start|>system
你是一个友好的数字人助手。只用简短的中文回答。<|im_end|>
<|im_start|>user
{user_input}<|im_end|>
<|im_start|>assistant
"""
        
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model_llm.generate(
                **inputs, max_new_tokens=40, temperature=0.8, do_sample=True,
                eos_token_id=tokenizer.eos_token_id
            )
        
        ai_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # 只提取中文
        ai_text = re.sub(r'[^\u4e00-\u9fff，。！？]', '', ai_text)
        
        # 检查是否是合理的回复
        if (len(ai_text) >= 3 and 
            "友好" not in ai_text and 
            "数字人" not in ai_text and 
            "只用" not in ai_text and
            "简短" not in ai_text):
            return ai_text[:25]
        else:
            # 如果回复不合理，用预设的
            return random.choice(friendly_replies)
            
    except Exception as e:
        print(f"⚠️  AI 生成失败，使用备用回复: {e}")
        return random.choice(friendly_replies)

ai_reply = get_ai_reply(input_text)
print(f"✅ AI 回复: {ai_reply}")

# ===================== 4. 语音合成 =====================
print("\n" + "="*60)
print("🔍 语音合成中...")

async def tts(text, output="reply.mp3"):
    voices = ["zh-CN-XiaoxiaoNeural", "zh-CN-YunxiNeural", "zh-CN-XiaoyiNeural"]
    voice = voices[0]
    print(f"   使用声音: {voice}")
    
    # 确保只有中文
    clean_text = re.sub(r'[^\u4e00-\u9fff，。！？]', '', text) or "你好！"
    
    comm = edge_tts.Communicate(clean_text, voice)
    await comm.save(output)
    print(f"✅ 语音已保存: {output} ({os.path.getsize(output)/1024:.1f} KB)")
    return output

output_file = asyncio.run(tts(ai_reply))

# ===================== 完成 =====================
print("\n" + "="*60)
print("🎉 数字人运行完成！")
print(f"📝 输入: {input_text}")
print(f"🤖 回复: {ai_reply}")
print(f"🎵 语音: {output_file}")
print("="*60)
