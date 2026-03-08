import whisper
import torch
import asyncio
import edge_tts
import os
from transformers import AutoTokenizer, AutoModelForCausalLM

print("="*60)
print("数字人系统 - 简单测试版")
print("="*60)

# 1. 初始化 Whisper（只用CPU，不需要加载大模型）
print("\n🔍 初始化 Whisper...")
model_whisper = whisper.load_model("tiny", device="cpu")
print("✅ Whisper 准备就绪")

# 2. 初始化 Qwen
print("\n🔍 初始化 Qwen3.5-4B...")
LOCAL_MODEL_PATH = "./local_models/Qwen3.5-4B"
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
print("✅ Qwen 准备就绪")

# 3. 直接用中文测试
test_input = "你好，我是你的数字人用户，请介绍一下你自己！"
print(f"\n📝 测试输入: {test_input}")

# 4. AI 生成
print("\n🔍 生成 AI 回复...")
prompt = f"<|im_start|>user\n{test_input}<|im_end|>\n<|im_start|>assistant\n"
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
with torch.no_grad():
    outputs = model_llm.generate(
        **inputs,
        max_new_tokens=100,
        temperature=0.7,
        do_sample=True,
        eos_token_id=tokenizer.eos_token_id
    )
ai_reply = tokenizer.decode(outputs[0], skip_special_tokens=True).replace(prompt, "")
ai_reply = ai_reply.strip()[:80]
print(f"✅ AI回复: {ai_reply}")

# 5. 语音合成
print("\n🔍 生成语音...")
async def tts(text):
    communicate = edge_tts.Communicate(text, "zh-CN-XiaoxiaoNeural")
    await communicate.save("simple_test.mp3")
    print("✅ 语音已保存: simple_test.mp3")

asyncio.run(tts(ai_reply))

print("\n" + "="*60)
print("测试完成！")
print("="*60)
