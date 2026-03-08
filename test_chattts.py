import ChatTTS
import torch
import soundfile as sf

print("ChatTTS 版本测试")
print("="*50)

chat = ChatTTS.Chat()
print("Chat 对象创建成功")

print("\n尝试查看 Chat 的方法:")
print(dir(chat))

print("\n尝试加载模型...")
try:
    chat.load()
    print("✅ 模型加载成功")
except Exception as e:
    print(f"❌ 加载失败:", e)
    import traceback
    traceback.print_exc()

print("\n测试简单的文本合成...")
try:
    texts = ["你好，这是一个测试。"]
    wavs = chat.infer(texts)
    print(f"✅ 生成结果类型:", type(wavs))
    print(f"✅ 生成结果长度:", len(wavs))
    
    if wavs and len(wavs) > 0:
        sf.write("test_output.wav", wavs[0], 24000)
        print("✅ 保存成功: test_output.wav")
except Exception as e:
    print(f"❌ 生成失败:", e)
    import traceback
    traceback.print_exc()
