import whisper
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# 1. Whisper语音转文字（不变）
print("🔍 加载Whisper medium模型...")
model_whisper = whisper.load_model("medium", device="cuda")
text = model_whisper.transcribe("test.wav", language="zh")["text"]
print("用户语音转文字：", text if text.strip() else "（无有效语音内容）")

# 2. 处理空输入（兜底）
input_text = text.strip() if text.strip() else "你好，我是数字人，很高兴和你聊天！"

# 3. 加载本地Qwen3.5-4B模型（核心：去掉device_map，手动加载到GPU）
print("🔍 加载本地Qwen3.5-4B模型...")
LOCAL_MODEL_PATH = "./local_models/Qwen3.5-4B"

# 加载tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    LOCAL_MODEL_PATH,
    trust_remote_code=True,
    local_files_only=True
)

# 加载模型（去掉device_map，加载后手动to("cuda")，适配所有版本）
model_llm = AutoModelForCausalLM.from_pretrained(
    LOCAL_MODEL_PATH,
    dtype=torch.float16,
    trust_remote_code=True,
    local_files_only=True
).to("cuda").eval()  # 手动指定GPU，替代device_map

# 4. 生成AI回复
prompt = f"<|im_start|>user\n{input_text}<|im_end|>\n<|im_start|>assistant\n"
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")  # 输入也手动到GPU
outputs = model_llm.generate(
    **inputs,
    max_new_tokens=200,
    temperature=0.7,
    do_sample=True,
    eos_token_id=tokenizer.eos_token_id
)
response = tokenizer.decode(outputs[0], skip_special_tokens=True).replace(prompt, "")

# 5. 输出结果
print("\n===== 数字人对话结果 =====")
print(f"用户输入：{input_text}")
print(f"数字人回复：{response}")
print("==========================")