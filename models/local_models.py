# models/local_models.py
import gc
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText
from diffusers import QwenImageEditPlusPipeline, Flux2Pipeline

from .base import BaseChatBackend, BaseEditBackend
from tqdm import tqdm
from typing import List, Optional

model_root_path = "/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/zskj-hub/"
model_map = {
    # Edit model
    "Qwen-Image-Edit-2511": model_root_path + "models--Qwen-Qwen-Image-Edit-2511",
    "Unipic3": model_root_path + "models--Skywork--Unipic3",
    "Bagel": model_root_path + "models--ByteDance-Seed-BAGEL-7B-MoT",
    "Step1X-Edit": model_root_path + "",
    "Flux-2-dev": model_root_path + "models--black-forest-labs--FLUX.2-dev",
    "OmniGen2": model_root_path+"models--OmniGen2--OmniGen2",
    # VL model
    "InternVL3_5-241B-A28B": model_root_path + "models--OpenGVLab--InternVL3_5-241B-A28B",
    "Qwen3-VL-235B-A22B-Instruct": model_root_path + "models--Qwen--Qwen3-VL-235B-A22B-Instruct",
    "LLama-3.2-90B-Vision" : model_root_path + "models--fireicewolf--Llama-3.2-90B-Vision-Instruct"
}


def _free_cuda():
    """清理所有GPU显存缓存"""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


class LocalChat(BaseChatBackend):
    def __init__(self, model_name: str, device: str = "cuda", batch_size: int = 4):
        n_gpus = torch.cuda.device_count()
        print(f"🔄 加载本地 VL 模型 (检测到 {n_gpus} 张GPU, Batch Size={batch_size})...")

        # 与 LocalEdit 保持一致：优先从 model_map 查表，找不到则将 model_name 视为完整路径
        model_path = model_map.get(model_name, model_name)

        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

        # device_map="auto" 自动将模型层分配到所有可用GPU
        # 对于超大模型（如241B），这是唯一可行的加载方式
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            device_map="auto",
        ).eval()

        # 获取 embedding 层所在设备，输入张量必须放到该设备
        # 不能使用固定的 "cuda"（= cuda:0），因为模型可能分布在多卡上
        self._input_device = self._get_input_device()
        self.batch_size = batch_size
        self.pad_token_id = self.processor.tokenizer.pad_token_id
        self.processor.tokenizer.padding_side = 'left'
        print(f"   ✅ VL模型加载完成，输入设备: {self._input_device}")

    def _get_input_device(self) -> torch.device:
        """返回模型第一个参数（通常是 embedding 层）所在的设备"""
        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return torch.device("cuda:0")

    def generate_batch(self, prompts: List[str], images_list: List[Optional[List[Image.Image]]],
                       on_result=None, **kwargs) -> List[str]:
        results = [""] * len(prompts)
        max_tokens = kwargs.get("max_new_tokens", 2048)
        temperature = kwargs.get("temperature", 0.0)

        total = len(prompts)
        n_batches = (total + self.batch_size - 1) // self.batch_size
        pbar = tqdm(total=total, desc="VL推理", unit="样本", dynamic_ncols=True)

        for batch_idx, i in enumerate(range(0, total, self.batch_size)):
            end_idx = min(i + self.batch_size, total)
            batch_prompts = prompts[i:end_idx]
            batch_images = images_list[i:end_idx]
            actual_bs = end_idx - i

            pbar.set_description(f"VL推理 [{batch_idx+1}/{n_batches}批]")

            messages_batch = []
            imgs_flat = []
            current_indices = []

            for idx, (p, imgs) in enumerate(zip(batch_prompts, batch_images)):
                content = [{"type": "text", "text": p}]
                if imgs:
                    for img in imgs:
                        content.insert(0, {"type": "image"})
                        if isinstance(img, str):
                            imgs_flat.append(Image.open(img).convert("RGB"))
                        else:
                            imgs_flat.append(img)

                messages_batch.append({"role": "user", "content": content})
                current_indices.append(i + idx)

            # 构建 Batch 输入
            text_inputs = [
                self.processor.tokenizer.apply_chat_template([m], tokenize=False, add_generation_prompt=True)
                for m in messages_batch
            ]

            inputs = self.processor(
                text=text_inputs,
                images=imgs_flat if imgs_flat else None,
                return_tensors="pt",
                padding=True
            )

            # 输入张量放到 embedding 层所在设备（多卡时不一定是 cuda:0）
            inputs = {k: v.to(self._input_device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

            with torch.no_grad():
                generated_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    do_sample=(temperature > 0),
                    temperature=temperature if temperature > 0 else None,
                    pad_token_id=self.pad_token_id
                )

            # 解码时 generated_ids 可能在不同设备，先统一 gather 到 CPU
            input_len = inputs["input_ids"].shape[1]
            new_tokens = generated_ids[:, input_len:].cpu()
            decoded = self.processor.batch_decode(new_tokens, skip_special_tokens=True)

            for idx, text in zip(current_indices, decoded):
                results[idx] = text.strip()
                # 每条结果解码完立即触发回调，与 ApiChat 行为一致
                if on_result is not None:
                    try:
                        on_result(idx, results[idx])
                    except Exception as cb_e:
                        print(f"⚠️ on_result callback 失败 (idx={idx}): {cb_e}")

            # 显存监控：显示各卡已用/总量
            if torch.cuda.is_available():
                mem_info = " | ".join(
                    f"G{g}:{torch.cuda.memory_reserved(g)//1024**3}G"
                    for g in range(torch.cuda.device_count())
                )
                pbar.set_postfix_str(mem_info)

            pbar.update(actual_bs)
            del inputs, generated_ids, new_tokens, decoded, imgs_flat, messages_batch, text_inputs
            _free_cuda()

        pbar.close()
        return results

    def unload(self):
        """显式卸载模型，释放GPU显存"""
        print("   🗑️ 卸载 LocalChat 模型...")
        # device_map 模型跨多卡，不能 .to('cpu')，直接删除引用即可
        if hasattr(self, 'model') and self.model is not None:
            del self.model
            self.model = None
        if hasattr(self, 'processor'):
            del self.processor
        _free_cuda()


class LocalEdit(BaseEditBackend):
    def __init__(self, model_name: str, device: str = "cuda", batch_size: int = 2):
        n_gpus = torch.cuda.device_count()
        print(f"🔄 加载本地编辑模型: {model_name} (检测到 {n_gpus} 张GPU, Batch Size={batch_size})...")

        model_path = model_map[model_name]
        if model_name == "Qwen-Image-Edit-2511":
            pipeline_cls = QwenImageEditPlusPipeline
        elif model_name == "Flux-2-dev":
            pipeline_cls = Flux2Pipeline
        elif model_name == "Step1X-Edit":
            from diffusers import Step1XEditPipeline
            pipeline_cls = Step1XEditPipeline
        else:
            raise ValueError(f"未知编辑模型: {model_name}")

        # 优先尝试 device_map="balanced"（diffusers >= 0.27 支持），均匀分布到所有 GPU
        # 失败时降级到 enable_model_cpu_offload（单卡显存不足时将部分层卸到 CPU）
        self._offload_mode = "single"
        loaded = False

        if n_gpus > 1:
            try:
                self.pipeline = pipeline_cls.from_pretrained(
                    model_path,
                    torch_dtype=torch.bfloat16,
                    device_map="balanced",
                )
                self._offload_mode = "device_map"
                loaded = True
                print(f"   ✅ 使用 device_map=balanced 均匀分布到 {n_gpus} 张GPU")
            except (TypeError, ValueError, NotImplementedError) as e:
                print(f"   ⚠️ device_map=balanced 不支持 ({e})，改用 enable_model_cpu_offload")

        if not loaded:
            self.pipeline = pipeline_cls.from_pretrained(
                model_path, torch_dtype=torch.bfloat16
            )
            if n_gpus > 1:
                # CPU offload：按需将子模块移到 GPU，显存压力最小
                self.pipeline.enable_model_cpu_offload()
                self._offload_mode = "cpu_offload"
                print(f"   ✅ 使用 enable_model_cpu_offload (共 {n_gpus} 张GPU)")
            else:
                self.pipeline = self.pipeline.to(device)
                self._offload_mode = "single"
                print(f"   ✅ 单GPU模式: {device}")

        self.device = device
        self.batch_size = batch_size

    def edit_batch(self, prompts: List[str], images: List[Image.Image], negative_prompts: List[str],
                   on_result=None, **kwargs) -> List[Image.Image]:
        results = [None] * len(prompts)
        steps = kwargs.get("num_inference_steps", 50)
        cfg = kwargs.get("true_cfg_scale", 5.5)
        seed = kwargs.get("seed", 42)

        pbar = tqdm(total=len(prompts), desc="图像编辑", unit="张", dynamic_ncols=True)

        for i in range(len(prompts)):
            prompt_i = prompts[i]
            imgs = images[i]
            neg = negative_prompts[i]

            # 进度条：显示当前 prompt 前20字符
            pbar.set_description(f"编辑 [{i+1}/{len(prompts)}] {prompt_i[:20].strip()}…")

            if isinstance(imgs, list):
                imgs = [Image.open(x).convert("RGB") if isinstance(x, str) else x for x in imgs]
            elif isinstance(imgs, str):
                imgs = Image.open(imgs).convert("RGB")

            # 使用 CPU generator，兼容所有 offload 模式（避免 device 不一致报错）
            generator = torch.Generator("cpu").manual_seed(seed + i)

            res = self.pipeline(
                prompt=prompt_i, negative_prompt=neg, image=imgs,
                num_inference_steps=steps, true_cfg_scale=cfg,
                generator=generator
            ).images[0]
            results[i] = res

            if on_result is not None:
                try:
                    on_result(i, res)
                except Exception as cb_e:
                    print(f"⚠️ on_result callback 失败 (task {i}): {cb_e}")

            # 显存监控
            if torch.cuda.is_available():
                mem_info = " | ".join(
                    f"G{g}:{torch.cuda.memory_reserved(g)//1024**3}G"
                    for g in range(torch.cuda.device_count())
                )
                pbar.set_postfix_str(mem_info)

            pbar.update(1)
            del prompt_i, imgs, neg, generator
            _free_cuda()

        pbar.close()
        return results

    def unload(self):
        """显式卸载模型，释放GPU显存"""
        print("   🗑️ 卸载 LocalEdit 模型...")
        if hasattr(self, 'pipeline') and self.pipeline is not None:
            # cpu_offload/device_map 模式不能 .to('cpu')，直接删除
            del self.pipeline
            self.pipeline = None
        _free_cuda()
