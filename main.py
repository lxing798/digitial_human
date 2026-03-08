from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import os
import uuid
import asyncio
import edge_tts
import whisper
import torch
import re
import random
import json
from datetime import datetime

app = FastAPI(title="数字人系统 API", version="3.0")

# 启用 CORS - 允许局域网访问
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 创建目录
os.makedirs("uploads", exist_ok=True)
os.makedirs("outputs", exist_ok=True)
os.makedirs("static", exist_ok=True)

# 挂载静态文件
app.mount("/static", StaticFiles(directory="static"), name="static")

# 全局模型
model_whisper = None
model_llm = None
tokenizer = None
device = "cuda" if torch.cuda.is_available() else "cpu"

# 对话历史（用于上下文理解）
conversation_history = []
MAX_HISTORY_LENGTH = 3

# 预设的高质量友好回复
high_quality_replies = [
    "你好！很高兴认识你，今天有什么可以帮助你的吗？",
    "嗨！欢迎你，想聊点什么呢？",
    "你好呀！我是你的数字人助手，很高兴为你服务。",
    "欢迎！今天过得怎么样？有什么想聊的吗？",
    "很高兴见到你！我会尽力帮助你的。",
]

# 声音配置
VOICE_OPTIONS = {
    "xiaoxiao": "zh-CN-XiaoxiaoNeural",
    "yunxi": "zh-CN-YunxiNeural",
    "xiaoyi": "zh-CN-XiaoyiNeural",
    "yunyang": "zh-CN-YunyangNeural"
}
DEFAULT_VOICE = "xiaoxiao"

# 数字人配置
DIGITAL_HUMAN_IMAGE = "1.png"
os.makedirs("videos", exist_ok=True)

# 实时对话状态
streaming_sessions = {}

# 先导入EchoMimic（应用猴子补丁）
try:
    from echomimic_integration import get_echomimic_engine
    ECHOMIMIC_AVAILABLE = True
    print("✅ EchoMimic导入成功")
except Exception as e:
    print(f"⚠️  EchoMimic导入失败: {e}")
    ECHOMIMIC_AVAILABLE = False

# 然后再导入transformers
from transformers import AutoTokenizer, AutoModelForCausalLM

@app.on_event("startup")
async def startup_event():
    """启动时加载模型"""
    global model_whisper, model_llm, tokenizer
    
    print("="*60)
    print("🚀 数字人系统 v2.0 启动中...")
    print("="*60)
    
    # 加载 Whisper
    print("\n🔍 加载 Whisper (medium)...")
    model_whisper = whisper.load_model("medium", device=device)
    print("✅ Whisper 就绪")
    
    # 加载 Qwen
    print("\n🔍 加载 Qwen3.5-4B...")
    LOCAL_MODEL_PATH = "./local_models/Qwen3.5-4B"
    tokenizer = AutoTokenizer.from_pretrained(
        LOCAL_MODEL_PATH, trust_remote_code=True, local_files_only=True
    )
    model_llm = AutoModelForCausalLM.from_pretrained(
        LOCAL_MODEL_PATH, torch_dtype=torch.float16, trust_remote_code=True, local_files_only=True
    ).to(device).eval()
    print("✅ Qwen 就绪")
    
    print("\n" + "="*60)
    print("🎉 数字人系统启动成功！")
    print("📡 局域网访问地址: http://<服务器IP>:8000")
    print("="*60)

def build_prompt_with_history(user_input):
    """构建包含对话历史的Prompt"""
    history_part = ""
    for msg in conversation_history[-MAX_HISTORY_LENGTH:]:
        history_part += f"<|im_start|>user\n{msg['user']}<|im_end|>\n"
        history_part += f"<|im_start|>assistant\n{msg['assistant']}<|im_end|>\n"
    
    return f"""<|im_start|>system
你是一个友好、自然的助手。请直接回答用户的问题，不要进行思考过程的描述，不要使用任何思考标签。回复要简洁、自然、流畅，像真人在对话一样。不要说你是AI或数字人。<|im_end|>
{history_part}<|im_start|>user
{user_input}<|im_end|>
<|im_start|>assistant
"""

def clean_ai_output(raw_text):
    """清理AI输出，移除思考过程"""
    try:
        # 1. 先提取assistant部分
        if "<|im_start|>" in raw_text or "<|im_end|>" in raw_text:
            parts = raw_text.split("<|im_start|>assistant")
            if len(parts) > 1:
                raw_text = parts[-1]
            raw_text = raw_text.replace("<|im_end|>", "").strip()
        
        # 2. 使用正则表达式移除think标签及其内容
        raw_text = re.sub(r'<think>.*?</think>', '', raw_text, flags=re.DOTALL)
        raw_text = re.sub(r'<think>.*$', '', raw_text, flags=re.DOTALL)
        
        # 3. 清理空白
        raw_text = raw_text.strip()
        
        # 4. 返回合理长度的回复
        if len(raw_text) >= 2 and len(raw_text) <= 300:
            return raw_text
        else:
            return None
            
    except Exception as e:
        print(f"清理AI输出时出错: {e}")
        return None

def get_ai_reply(user_input):
    """获取高质量AI回复"""
    try:
        prompt = build_prompt_with_history(user_input)
        
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model_llm.generate(
                **inputs,
                max_new_tokens=100,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.eos_token_id
            )
        
        ai_text = tokenizer.decode(outputs[0], skip_special_tokens=False)
        print(f"原始AI输出: {ai_text[:200]}...")
        
        cleaned_text = clean_ai_output(ai_text)
        
        if cleaned_text:
            conversation_history.append({"user": user_input, "assistant": cleaned_text})
            return cleaned_text
        else:
            # 如果清理失败，尝试更简单的提取方法
            if "<|im_start|>" in ai_text or "<|im_end|>" in ai_text:
                parts = ai_text.split("<|im_start|>assistant")
                if len(parts) > 1:
                    ai_text = parts[-1]
                ai_text = ai_text.replace("<|im_end|>", "").strip()
            # 移除可能残留的think标签
            ai_text = re.sub(r'<think>.*?</think>', '', ai_text, flags=re.DOTALL)
            ai_text = ai_text.strip()
            if len(ai_text) > 1 and len(ai_text) <= 300:
                conversation_history.append({"user": user_input, "assistant": ai_text})
                return ai_text
            return random.choice(high_quality_replies)
            
    except Exception as e:
        print(f"⚠️  AI 生成失败: {e}")
        import traceback
        traceback.print_exc()
        return random.choice(high_quality_replies)

async def text_to_speech(text, output_file, voice_type=DEFAULT_VOICE):
    """高质量文本转语音"""
    voice = VOICE_OPTIONS.get(voice_type, VOICE_OPTIONS[DEFAULT_VOICE])
    clean_text = re.sub(r'[^\u4e00-\u9fff，。！？、；：""''（）【]', '', text) or "你好！很高兴认识你。"
    
    try:
        comm = edge_tts.Communicate(
            clean_text,
            voice,
            rate="+0%",
            volume="+0%"
        )
        await comm.save(output_file)
        
        if os.path.getsize(output_file) < 1024:
            raise Exception("音频文件过小")
            
        return output_file
    except Exception as e:
        print(f"⚠️  语音合成失败，重试: {e}")
        comm = edge_tts.Communicate("你好！很高兴认识你。", voice)
        await comm.save(output_file)
        return output_file

@app.get("/")
async def root():
    """根路径 - 返回新的v4前端页面"""
    return FileResponse("static/index_v4.html")

@app.get("/v3")
async def v3():
    """v3版本前端"""
    return FileResponse("static/index_v3.html")

@app.get("/v2")
async def v2():
    """v2版本前端"""
    return FileResponse("static/index.html")

@app.post("/api/chat")
async def chat_endpoint(
    audio: UploadFile = File(None),
    text: str = None,
    voice: str = DEFAULT_VOICE,
    clear_history: bool = False
):
    """
    完整的聊天接口：
    - 可以上传音频，也可以直接发文本
    - voice: 选择声音 (xiaoxiao/yunxi/xiaoyi/yunyang)
    - clear_history: 是否清空对话历史
    - 返回：AI回复文本 + 语音文件
    """
    try:
        # 清空对话历史
        if clear_history:
            conversation_history.clear()
            print("🗑️  对话历史已清空")
        
        # 1. 处理输入
        input_text = text or "你好呀！"
        
        if audio:
            # 保存上传的音频
            audio_id = str(uuid.uuid4())
            audio_path = f"uploads/{audio_id}.wav"
            with open(audio_path, "wb") as f:
                content = await audio.read()
                f.write(content)
            
            # 语音识别
            print(f"🔍 识别语音: {audio_path}")
            result = model_whisper.transcribe(audio_path, language="zh")
            input_text = result["text"].strip() or input_text
            print(f"✅ 识别结果: {input_text}")
        
        # 2. AI 生成回复
        print(f"🤖 生成 AI 回复...")
        ai_reply = get_ai_reply(input_text)
        print(f"✅ AI 回复: {ai_reply}")
        
        # 3. 语音合成
        print(f"🎵 合成语音 (声音: {voice})...")
        audio_output_id = str(uuid.uuid4())
        audio_output_path = f"outputs/{audio_output_id}.mp3"
        await text_to_speech(ai_reply, audio_output_path, voice)
        print(f"✅ 语音已保存: {audio_output_path}")
        
        return JSONResponse({
            "success": True,
            "input_text": input_text,
            "ai_reply": ai_reply,
            "audio_url": f"/outputs/{audio_output_id}.mp3",
            "voice_used": voice,
            "history_length": len(conversation_history)
        })
        
    except Exception as e:
        print(f"❌ 错误: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/clear-history")
async def clear_history_endpoint():
    """清空对话历史"""
    conversation_history.clear()
    return JSONResponse({
        "success": True,
        "message": "对话历史已清空"
    })

@app.get("/api/voices")
async def get_voices():
    """获取可用声音列表"""
    return JSONResponse({
        "success": True,
        "voices": list(VOICE_OPTIONS.keys()),
        "default": DEFAULT_VOICE
    })

@app.get("/outputs/{filename}")
async def get_output_file(filename: str):
    """获取输出文件"""
    file_path = f"outputs/{filename}"
    if os.path.exists(file_path):
        return FileResponse(file_path, media_type="audio/mpeg")
    raise HTTPException(status_code=404, detail="File not found")

@app.get("/api/health")
async def health_check():
    """健康检查"""
    return {
        "status": "ok",
        "device": device,
        "echomimic_available": ECHOMIMIC_AVAILABLE
    }

# ==================== 数字人视频生成 (EchoMimic V2) ====================

@app.post("/api/generate-digital-human")
async def generate_digital_human(
    audio_file: UploadFile = File(...),
    image_file: UploadFile = File(None),
    width: int = 512,
    height: int = 512,
    steps: int = 30,
    cfg_scale: float = 2.5
):
    """
    使用EchoMimic V2生成数字人视频
    
    参数:
        audio_file: 音频文件
        image_file: 图片文件（可选，默认使用1.jpg）
        width: 视频宽度（默认512）
        height: 视频高度（默认512）
        steps: 推理步数（默认30）
        cfg_scale: CFG尺度（默认2.5）
    """
    if not ECHOMIMIC_AVAILABLE:
        raise HTTPException(status_code=500, detail="EchoMimic未安装或初始化失败")
    
    try:
        # 保存音频文件
        audio_id = str(uuid.uuid4())
        audio_path = f"uploads/{audio_id}.mp3"
        with open(audio_path, "wb") as f:
            content = await audio_file.read()
            f.write(content)
        
        # 确定使用的图片
        if image_file:
            image_id = str(uuid.uuid4())
            image_path = f"uploads/{image_id}.jpg"
            with open(image_path, "wb") as f:
                content = await image_file.read()
                f.write(content)
        else:
            if os.path.exists(DIGITAL_HUMAN_IMAGE):
                image_path = DIGITAL_HUMAN_IMAGE
            else:
                raise HTTPException(status_code=400, detail="未提供图片且默认图片不存在")
        
        print(f"🎬 开始生成数字人视频 (EchoMimic V2)...")
        print(f"   图片: {image_path}")
        print(f"   音频: {audio_path}")
        print(f"   分辨率: {width}x{height}, 步数: {steps}")
        
        # 获取EchoMimic引擎
        engine = get_echomimic_engine()
        
        # 生成视频
        video_path = await engine.generate_video(
            source_image_path=image_path,
            audio_path=audio_path,
            output_dir="videos",
            width=width,
            height=height,
            steps=steps,
            cfg_scale=cfg_scale
        )
        
        video_filename = os.path.basename(video_path)
        
        return JSONResponse({
            "success": True,
            "video_url": f"/videos/{video_filename}",
            "audio_url": f"/uploads/{audio_id}.mp3"
        })
        
    except Exception as e:
        print(f"❌ 数字人视频生成失败: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/videos/{filename}")
async def get_video(filename: str):
    """获取生成的视频文件"""
    file_path = f"videos/{filename}"
    if os.path.exists(file_path):
        return FileResponse(file_path, media_type="video/mp4")
    raise HTTPException(status_code=404, detail="Video not found")

# ==================== 实时对话功能 ====================

@app.post("/api/chat-full")
async def chat_full_endpoint(
    audio: UploadFile = File(None),
    text: str = None,
    voice: str = DEFAULT_VOICE,
    clear_history: str = "false",
    generate_video: str = "false",
    image_file: UploadFile = File(None)
):
    """
    完整的聊天接口：生成AI回复 + 语音 + 数字人视频（可选）
    
    参数:
        generate_video: 是否同时生成数字人视频
    """
    try:
        # 解析字符串参数为布尔值
        clear_history = clear_history.lower() in ("true", "1", "yes")
        # 强制开启视频生成！不管前端传什么
        generate_video = True
        
        print(f"📋 参数解析结果: clear_history={clear_history}, generate_video={generate_video} (已强制开启)")
        
        # 清空对话历史
        if clear_history:
            conversation_history.clear()
            print("🗑️  对话历史已清空")
        
        # 1. 处理输入
        input_text = text or "你好呀！"
        print(f"📝 收到用户输入: text={text}, input_text={input_text}")
        
        if audio:
            audio_id = str(uuid.uuid4())
            audio_path = f"uploads/{audio_id}.wav"
            with open(audio_path, "wb") as f:
                content = await audio.read()
                f.write(content)
            
            print(f"🔍 识别语音: {audio_path}")
            result = model_whisper.transcribe(audio_path, language="zh")
            input_text = result["text"].strip() or input_text
            print(f"✅ 识别结果: {input_text}")
        
        # 2. AI 生成回复
        print(f"🤖 生成 AI 回复，输入: {input_text}")
        ai_reply = get_ai_reply(input_text)
        print(f"✅ AI 回复: {ai_reply}")
        
        # 3. 语音合成
        print(f"🎵 合成语音 (声音: {voice})...")
        audio_output_id = str(uuid.uuid4())
        audio_output_path = f"outputs/{audio_output_id}.mp3"
        await text_to_speech(ai_reply, audio_output_path, voice)
        print(f"✅ 语音已保存: {audio_output_path}")
        
        # 4. 如果需要，同步生成数字人视频
        video_url = None
        if generate_video and ECHOMIMIC_AVAILABLE:
            try:
                # 确定使用的图片
                if image_file:
                    image_id = str(uuid.uuid4())
                    image_path = f"uploads/{image_id}.png"
                    with open(image_path, "wb") as f:
                        content = await image_file.read()
                        f.write(content)
                else:
                    image_path = DIGITAL_HUMAN_IMAGE if os.path.exists(DIGITAL_HUMAN_IMAGE) else None
                
                if image_path:
                    print("🎬 开始生成数字人视频 (EchoMimic V2)...")
                    engine = get_echomimic_engine()
                    video_path = await engine.generate_video(
                        source_image_path=image_path,
                        audio_path=audio_output_path,
                        output_dir="videos",
                        width=768,
                        height=768,
                        steps=15,
                        cfg_scale=2.0,
                        fps=30
                    )
                    video_filename = os.path.basename(video_path)
                    video_url = f"/videos/{video_filename}"
                    print(f"✅ 数字人视频生成完成: {video_url}")
            except Exception as video_error:
                print(f"⚠️  数字人视频生成失败: {video_error}")
                import traceback
                traceback.print_exc()
                video_url = None
        
        return JSONResponse({
            "success": True,
            "input_text": input_text,
            "ai_reply": ai_reply,
            "audio_url": f"/outputs/{audio_output_id}.mp3",
            "video_url": video_url,
            "video_generating": False,
            "voice_used": voice,
            "history_length": len(conversation_history)
        })
        
    except Exception as e:
        print(f"❌ 错误: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

# ==================== 流式实时对话 ====================

@app.post("/api/stream-chat")
async def stream_chat_endpoint(
    text: str = None,
    voice: str = DEFAULT_VOICE,
    clear_history: bool = False
):
    """
    流式实时对话接口 - 适用于实时语音输入场景
    
    使用方式：
    1. 调用此接口开始会话
    2. 通过WebSocket或轮询获取实时更新
    """
    session_id = str(uuid.uuid4())
    
    if clear_history:
        conversation_history.clear()
    
    input_text = text or "你好呀！"
    
    streaming_sessions[session_id] = {
        "status": "processing",
        "input_text": input_text,
        "ai_reply": None,
        "audio_url": None,
        "created_at": datetime.now().isoformat()
    }
    
    async def generate_stream():
        yield json.dumps({
            "session_id": session_id,
            "status": "started",
            "input_text": input_text
        }) + "\n"
        
        try:
            # AI生成回复
            ai_reply = get_ai_reply(input_text)
            streaming_sessions[session_id]["ai_reply"] = ai_reply
            streaming_sessions[session_id]["status"] = "generating_audio"
            
            yield json.dumps({
                "session_id": session_id,
                "status": "ai_reply_ready",
                "ai_reply": ai_reply
            }) + "\n"
            
            # 生成语音
            audio_output_id = str(uuid.uuid4())
            audio_output_path = f"outputs/{audio_output_id}.mp3"
            await text_to_speech(ai_reply, audio_output_path, voice)
            
            streaming_sessions[session_id]["audio_url"] = f"/outputs/{audio_output_id}.mp3"
            streaming_sessions[session_id]["status"] = "completed"
            
            yield json.dumps({
                "session_id": session_id,
                "status": "completed",
                "ai_reply": ai_reply,
                "audio_url": f"/outputs/{audio_output_id}.mp3",
                "voice_used": voice
            }) + "\n"
            
        except Exception as e:
            streaming_sessions[session_id]["status"] = "error"
            yield json.dumps({
                "session_id": session_id,
                "status": "error",
                "error": str(e)
            }) + "\n"
    
    return StreamingResponse(generate_stream(), media_type="application/x-ndjson")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
