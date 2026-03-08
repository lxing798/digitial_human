import os
import sys
import uuid
import asyncio
import random
from pathlib import Path

# 添加EchoMimic V2路径
ECHOMIMIC_PATH = os.path.join(os.path.dirname(__file__), 'echomimic_v2')
sys.path.insert(0, ECHOMIMIC_PATH)

# 先应用猴子补丁，再导入其他模块
try:
    import transformers
    if not hasattr(transformers.utils, 'FLAX_WEIGHTS_NAME'):
        transformers.utils.FLAX_WEIGHTS_NAME = 'flax_model.msgpack'
    if not hasattr(transformers.utils, 'SAFE_WEIGHTS_NAME'):
        transformers.utils.SAFE_WEIGHTS_NAME = 'model.safetensors'
    print("✅ 猴子补丁已应用")
except Exception as e:
    print(f"⚠️  猴子补丁失败: {e}")

import torch
import numpy as np
from omegaconf import OmegaConf
from PIL import Image
from einops import repeat

from decord import VideoReader
from moviepy.editor import VideoFileClip, AudioFileClip

# 延迟导入可能有冲突的库
diffusers_imported = False
try:
    from diffusers import AutoencoderKL, DDIMScheduler
    diffusers_imported = True
    print("✅ diffusers导入成功")
except Exception as e:
    print(f"⚠️  diffusers导入失败: {e}")
    diffusers_imported = False

# 延迟导入EchoMimic模块
src_imported = False
try:
    from src.models.unet_2d_condition import UNet2DConditionModel
    from src.models.unet_3d_emo import EMOUNet3DConditionModel
    from src.models.whisper.audio2feature import load_audio_model
    from src.pipelines.pipeline_echomimicv2 import EchoMimicV2Pipeline
    from src.utils.util import save_videos_grid
    from src.models.pose_encoder import PoseEncoder
    from src.utils.dwpose_util import draw_pose_select_v2
    src_imported = True
    print("✅ EchoMimic模块导入成功")
except Exception as e:
    print(f"⚠️  EchoMimic模块导入失败: {e}")
    import traceback
    traceback.print_exc()
    src_imported = False

# 配置FFmpeg路径（如果需要）
ffmpeg_path = os.getenv('FFMPEG_PATH')
if ffmpeg_path and ffmpeg_path not in os.getenv('PATH', ''):
    os.environ["PATH"] = f"{ffmpeg_path}:{os.environ.get('PATH', '')}"

class EchoMimicEngine:
    def __init__(self, device='cuda'):
        self.device = device
        self.echomimic_dir = ECHOMIMIC_PATH
        self.pretrained_weights_dir = os.path.join(ECHOMIMIC_PATH, 'pretrained_weights')
        self.config_path = os.path.join(ECHOMIMIC_PATH, 'configs/prompts/infer_custom.yaml')
        
        self.vae = None
        self.reference_unet = None
        self.denoising_unet = None
        self.pose_net = None
        self.audio_processor = None
        self.pipe = None
        self.weight_dtype = torch.float16
        self.initialized = False
        
    def is_available(self):
        """检查EchoMimic是否可用"""
        if not os.path.exists(self.echomimic_dir):
            return False, "EchoMimic目录不存在"
        
        if not os.path.exists(self.pretrained_weights_dir):
            return False, "pretrained_weights目录不存在，请先下载模型"
        
        if not os.path.exists(self.config_path):
            return False, "配置文件不存在"
        
        if not diffusers_imported:
            return False, "diffusers库导入失败"
        
        if not src_imported:
            return False, "EchoMimic模块导入失败"
        
        return True, "EchoMimic可用"
    
    def initialize(self):
        """初始化EchoMimic模型"""
        if self.initialized:
            return True
            
        print("🔍 初始化EchoMimic V2模型...")
        
        available, msg = self.is_available()
        if not available:
            print(f"⚠️  {msg}")
            return False
        
        try:
            # 加载配置
            config = OmegaConf.load(self.config_path)
            if config.get('weight_dtype') == "fp16":
                self.weight_dtype = torch.float16
            else:
                self.weight_dtype = torch.float32
            
            # 转换为绝对路径
            def to_abs_path(path):
                if not os.path.isabs(path):
                    return os.path.join(self.echomimic_dir, path)
                return path
            
            config.pretrained_base_model_path = to_abs_path(config.pretrained_base_model_path)
            config.pretrained_vae_path = to_abs_path(config.pretrained_vae_path)
            config.denoising_unet_path = to_abs_path(config.denoising_unet_path)
            config.reference_unet_path = to_abs_path(config.reference_unet_path)
            config.pose_encoder_path = to_abs_path(config.pose_encoder_path)
            config.motion_module_path = to_abs_path(config.motion_module_path)
            config.audio_mapper_path = to_abs_path(config.audio_mapper_path)
            config.auido_guider_path = to_abs_path(config.auido_guider_path)
            config.auto_flow_path = to_abs_path(config.auto_flow_path)
            config.audio_model_path = to_abs_path(config.audio_model_path)
            
            inference_config_path = to_abs_path(config.inference_config)
            infer_config = OmegaConf.load(inference_config_path)
            
            device = self.device
            if "cuda" in device and not torch.cuda.is_available():
                device = "cpu"
                self.device = device
            
            print(f"   使用设备: {device}")
            
            # 初始化VAE
            print("   加载VAE...")
            self.vae = AutoencoderKL.from_pretrained(
                config.pretrained_vae_path,
            ).to(device, dtype=self.weight_dtype)
            
            # 初始化Reference UNet
            print("   加载Reference UNet...")
            self.reference_unet = UNet2DConditionModel.from_pretrained(
                config.pretrained_base_model_path,
                subfolder="unet",
            ).to(dtype=self.weight_dtype, device=device)
            self.reference_unet.load_state_dict(
                torch.load(config.reference_unet_path, map_location="cpu"),
            )
            
            # 初始化Denoising UNet
            print("   加载Denoising UNet...")
            self.denoising_unet = EMOUNet3DConditionModel.from_pretrained_2d(
                config.pretrained_base_model_path,
                config.motion_module_path,
                subfolder="unet",
                unet_additional_kwargs=infer_config.unet_additional_kwargs,
            ).to(dtype=self.weight_dtype, device=device)
            
            self.denoising_unet.load_state_dict(
                torch.load(config.denoising_unet_path, map_location="cpu"),
                strict=False
            )
            
            # 初始化Pose Encoder
            print("   加载Pose Encoder...")
            self.pose_net = PoseEncoder(320, conditioning_channels=3, block_out_channels=(16, 32, 96, 256)).to(
                dtype=self.weight_dtype, device=device
            )
            self.pose_net.load_state_dict(torch.load(config.pose_encoder_path))
            
            # 初始化Audio Processor
            print("   加载Audio Processor...")
            self.audio_processor = load_audio_model(model_path=config.audio_model_path, device=device)
            
            # 初始化Pipeline
            print("   创建Pipeline...")
            sched_kwargs = OmegaConf.to_container(infer_config.noise_scheduler_kwargs)
            scheduler = DDIMScheduler(**sched_kwargs)
            
            self.pipe = EchoMimicV2Pipeline(
                vae=self.vae,
                reference_unet=self.reference_unet,
                denoising_unet=self.denoising_unet,
                audio_guider=self.audio_processor,
                pose_encoder=self.pose_net,
                scheduler=scheduler,
            ).to(device, dtype=self.weight_dtype)
            
            self.initialized = True
            print("✅ EchoMimic V2初始化成功！")
            return True
            
        except Exception as e:
            print(f"❌ EchoMimic初始化失败: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    async def generate_video(self,
                            source_image_path,
                            audio_path,
                            output_dir='videos',
                            width=512,
                            height=512,
                            num_frames=240,
                            steps=30,
                            cfg_scale=2.5,
                            fps=24,
                            seed=3407,
                            context_frames=12,
                            context_overlap=3):
        """
        使用EchoMimic V2生成数字人视频
        
        参数:
            source_image_path: 源图片路径
            audio_path: 音频路径
            output_dir: 输出目录
            width: 视频宽度
            height: 视频高度
            num_frames: 最大帧数
            steps: 推理步数
            cfg_scale: CFG尺度
            fps: 帧率
            seed: 随机种子
            context_frames: 上下文帧数
            context_overlap: 上下文重叠帧数
        
        返回:
            生成的视频路径
        """
        if not self.initialized:
            success = self.initialize()
            if not success:
                raise Exception("EchoMimic初始化失败")
        
        os.makedirs(output_dir, exist_ok=True)
        video_id = str(uuid.uuid4())
        
        try:
            print(f"🎬 开始生成数字人视频...")
            print(f"   图片: {source_image_path}")
            print(f"   音频: {audio_path}")
            
            # 设置随机种子
            if seed is not None and seed > -1:
                generator = torch.manual_seed(seed)
            else:
                generator = torch.manual_seed(random.randint(100, 1000000))
            
            # 加载图片
            ref_image_pil = Image.open(source_image_path).resize((width, height))
            
            # 加载音频
            audio_clip = AudioFileClip(audio_path)
            
            # 计算实际需要的帧数
            actual_frames = min(num_frames, int(audio_clip.duration * fps))
            print(f"   生成帧数: {actual_frames}, 时长: {audio_clip.duration:.1f}s")
            
            # 准备Pose（使用默认Pose目录）
            pose_dir = os.path.join(ECHOMIMIC_PATH, 'assets/halfbody_demo/pose/01')
            
            pose_list = []
            for index in range(actual_frames):
                tgt_musk = np.zeros((width, height, 3)).astype('uint8')
                tgt_musk_path = os.path.join(pose_dir, "{}.npy".format(index))
                
                if not os.path.exists(tgt_musk_path):
                    tgt_musk_path = os.path.join(pose_dir, "0.npy")
                
                detected_pose = np.load(tgt_musk_path, allow_pickle=True).tolist()
                imh_new, imw_new, rb, re, cb, ce = detected_pose['draw_pose_params']
                im = draw_pose_select_v2(detected_pose, imh_new, imw_new, ref_w=800)
                im = np.transpose(np.array(im), (1, 2, 0))
                tgt_musk[rb:re, cb:ce, :] = im
                
                tgt_musk_pil = Image.fromarray(np.array(tgt_musk)).convert('RGB')
                pose_list.append(
                    torch.Tensor(np.array(tgt_musk_pil)).to(
                        dtype=self.weight_dtype, device=self.device
                    ).permute(2, 0, 1) / 255.0
                )
            
            poses_tensor = torch.stack(pose_list, dim=1).unsqueeze(0)
            
            # 生成视频
            video = self.pipe(
                ref_image_pil,
                audio_path,
                poses_tensor[:, :, :actual_frames, ...],
                width,
                height,
                actual_frames,
                steps,
                cfg_scale,
                generator=generator,
                audio_sample_rate=16000,
                context_frames=context_frames,
                fps=fps,
                context_overlap=context_overlap,
                start_idx=0,
            ).videos
            
            # 保存临时视频（无音频）
            temp_output_path = os.path.join(output_dir, f"{video_id}_temp.mp4")
            final_output_path = os.path.join(output_dir, f"{video_id}.mp4")
            
            # 保存视频网格
            save_videos_grid(
                video[:, :, :actual_frames, :, :],
                temp_output_path,
                n_rows=1,
                fps=fps,
            )
            
            # 添加音频
            video_clip = VideoFileClip(temp_output_path)
            audio_clip = audio_clip.set_duration(actual_frames / fps)
            video_clip = video_clip.set_audio(audio_clip)
            video_clip.write_videofile(
                final_output_path,
                codec="libx264",
                audio_codec="aac",
                threads=4,
                logger=None
            )
            
            # 清理临时文件
            if os.path.exists(temp_output_path):
                os.remove(temp_output_path)
            
            print(f"✅ 数字人视频生成成功: {final_output_path}")
            return final_output_path
            
        except Exception as e:
            print(f"❌ 数字人视频生成失败: {e}")
            import traceback
            traceback.print_exc()
            raise

# 全局实例
echomimic_engine = None

def get_echomimic_engine():
    """获取EchoMimic引擎单例"""
    global echomimic_engine
    if echomimic_engine is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        echomimic_engine = EchoMimicEngine(device=device)
    return echomimic_engine
