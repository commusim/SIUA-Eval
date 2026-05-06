# models/api_models.py
import requests
import base64
import io
from PIL import Image
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from typing import List, Optional, Union, Callable, Any
import time
# 假设您的基类在这个路径，如果报错请调整导入路径
from .base import BaseChatBackend, BaseEditBackend

# 图像最长边像素限制，防止大图导致 CPU/内存爆炸
MAX_IMAGE_SIDE = 1600

class ApiChat(BaseChatBackend):
    def __init__(self, base_url: str, api_key: str, model_name: str, max_workers: int = 10):
        self.url = f"{base_url}/v1/chat/completions"
        self.headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        self.model_name = model_name
        self.max_workers = max_workers

    def _call_single(self, args):
        """内部单次调用逻辑"""
        prompt, images = args

        # 1. 构建文本部分
        content = [{"type": "text", "text": prompt}]

        # 2. 安全处理图片 (兼容单张或列表，确保 RGB)
        if images:
            if not isinstance(images, (list, tuple)):
                images = [images]

            for img in images:
                if img is None:
                    continue
                try:
                    # 支持路径字符串或 PIL Image 对象
                    if isinstance(img, str):
                        img = Image.open(img).convert("RGB")
                    elif img.mode != "RGB":
                        # 强制转为 RGB，防止 RGBA 透明通道导致 API 报错
                        img = img.convert("RGB")

                    # 限制图像最长边，防止大图导致内存打满进程被 Kill
                    if max(img.size) > MAX_IMAGE_SIDE:
                        ratio = MAX_IMAGE_SIDE / max(img.size)
                        img = img.resize(
                            (int(img.width * ratio), int(img.height * ratio)),
                            Image.LANCZOS
                        )

                    buf = io.BytesIO()
                    img.save(buf, format="PNG")
                    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
                    # 编码完成后立即释放大对象，不等到函数返回
                    del img, buf
                    content.append({
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64}"}
                    })
                    del b64
                except Exception as e:
                    print(f"⚠️ 图片编码失败：{e}")
                    continue

        # 3. 发送请求
        payload = {
            "model": self.model_name, 
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 12000  # 限制最大生成长度为1024个token
        }
        
        # 可以在这里临时加断点调试 payload
        # import pdb; pdb.set_trace() 
        
        resp = requests.post(self.url, headers=self.headers, json=payload, timeout=1200)
        resp.raise_for_status()
        # import pdb; pdb.set_trace()
        # 4. 解析响应 (增加防御性检查)
        result = resp.json()
        if "choices" in result and len(result["choices"]) > 0:
            return result["choices"][0]["message"]["content"]
        else:
            print(f"⚠️ API 返回空结果：{result}")
            return ""

    def generate_batch(self, prompts: List[str], images_list: List[Optional[List]],
                       on_result: Optional[Callable[[int, str], None]] = None, **kwargs) -> List[str]:
        """
        异步并发版本，支持分块提交避免大批量 OOM。

        chunk_size 控制每批最多同时存活的 Future 数量（默认 max_workers×3）。
        每批全部完成后再提交下一批，确保图像对象及时被 GC 回收。

        on_result: 可选回调，签名为 on_result(global_idx, result_str)
                   每个任务完成时立即调用，用于动态保存结果。
        """
        chunk_size = kwargs.get("chunk_size", self.max_workers * 3)
        total      = len(prompts)
        results    = [""] * total

        with tqdm(total=total, desc="Processing Tasks") as pbar:
            for chunk_start in range(0, total, chunk_size):
                chunk_end     = min(chunk_start + chunk_size, total)
                chunk_prompts = prompts[chunk_start:chunk_end]
                chunk_images  = images_list[chunk_start:chunk_end]
                chunk_tasks   = list(zip(chunk_prompts, chunk_images))

                with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                    future_to_idx = {
                        executor.submit(self._call_single, task): chunk_start + i
                        for i, task in enumerate(chunk_tasks)
                    }
                    for future in as_completed(future_to_idx):
                        idx = future_to_idx[future]
                        try:
                            results[idx] = future.result()
                        except Exception as e:
                            results[idx] = f"ERROR: {str(e)}"
                            print(f"❌ Task {idx} failed: {e}")
                        # 立即触发回调，动态保存当前结果
                        if on_result is not None:
                            try:
                                on_result(idx, results[idx])
                            except Exception as cb_e:
                                print(f"⚠️ on_result callback failed for task {idx}: {cb_e}")
                        pbar.update(1)

                # 每批结束后显式清理，帮助 GC 尽快回收
                del chunk_tasks, future_to_idx

        return results

    def generate_batch_sync(self, prompts: List[str], images_list: List[Optional[List[Image.Image]]], **kwargs) -> List[str]:
    # def generate_batch(self, prompts: List[str], images_list: List[Optional[List[Image.Image]]], **kwargs) -> List[str]:
        """
        【调试专用】同步串行版本
        逐个处理请求，方便观察日志和打断点。
        """
        print(f"🔍 [DEBUG MODE] 开始同步处理 {len(prompts)} 个任务...")
        results = []
        
        for i, (prompt, images) in enumerate(tqdm(zip(prompts, images_list), total=len(prompts), desc="API Chat Sync Debug")):
            try:
                # 直接调用内部逻辑
                res = self._call_single((prompt, images))
                results.append(res)
                print(f"   ✅ [{i+1}/{len(prompts)}] 成功")
            except Exception as e:
                error_msg = f"ERROR: {str(e)}"
                results.append(error_msg)
                print(f"   ❌ [{i+1}/{len(prompts)}] 失败：{e}")
                # 调试模式下，遇到错误可以选择是否继续，这里选择继续以跑完所有数据
                # 如果想遇到错误立即停止，可以取消下面这行的注释：
                # raise e
        
        return results

class ApiEdit(BaseEditBackend):
    def __init__(self, base_url: str, api_key: str, model_name: str, max_workers: int = 5):
        self.model_type = self._detect_model_type(model_name)
        
        # URL 配置
        if self.model_type == "gemini":
            self.url = f"{base_url}/v1beta/models/{model_name}:generateContent"
        elif self.model_type == "openai":
            self.url = f"{base_url}/v1/images/edits"
        elif self.model_type == "sd":
            self.url = f"{base_url}/sdapi/v1/img2img"
        else:
            # 默认走通用编辑接口或 Qwen 特定接口
            self.url = f"{base_url}/v1/images/edits"

        self.headers = {"Authorization": f"Bearer {api_key}"}
        # if self.model_type != "gemini":
        #     self.headers["Content-Type"] = "application/json"        
        self.model_name = model_name
        # Qwen 通常并发限制较严，默认调低
        self.max_workers = 2 if self.model_type == "qwen" else max_workers
    
    def _detect_model_type(self, name: str) -> str:
        name_lower = name.lower()
        if "gemini" in name_lower: return "gemini"
        elif "qwen" in name_lower or "dashscope" in name_lower: return "qwen"
        elif "gpt" in name_lower or "dall-e" in name_lower or "openai" in name_lower: return "openai"
        elif "sd" in name_lower or "stable diffusion" in name_lower: return "sd"
        else: return "qwen" # 默认当做 Qwen 处理
        
    def _image_to_base64(self, image: Union[str, Image.Image]) -> str:
        # 支持路径字符串或 PIL Image 对象
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        elif image.mode != "RGB":
            image = image.convert("RGB")
        # 限制图像最长边，防止大图导致内存打满
        if max(image.size) > MAX_IMAGE_SIDE:
            ratio = MAX_IMAGE_SIDE / max(image.size)
            image = image.resize(
                (int(image.width * ratio), int(image.height * ratio)),
                Image.LANCZOS
            )
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        # 编码完成后立即释放大对象
        del image, buf
        return b64
    
    def _build_payload(self, prompt: str, images: List[Image.Image], neg_prompt: str):
        """
        【核心重构】统一处理单图和多图
        - images: 列表，可以是 [原图] 或 [原图，退化图]
        """
        if not images:
            raise ValueError("至少需要一张图片")
            
        b64_imgs = [self._image_to_base64(img) for img in images]
        is_multi_image = len(images) > 1
        
        # --- 通用指令增强 ---
        # 如果是多图，自动添加上下文说明，告诉模型哪张是哪张
        instruction_prefix = ""
        if is_multi_image:
            instruction_prefix = "[System Context]: The first image is the Source (to be edited). The second image is a Reference (degraded/structure). Align the Source with the Reference based on the user prompt. "
        
        final_prompt = instruction_prefix + prompt
        if neg_prompt:
            final_prompt += f" Avoid: {neg_prompt}."

        # --- 1. Google Gemini (原生支持多图) ---
        if self.model_type == "gemini":
            parts = []
            for b64 in b64_imgs:
                parts.append({"inline_data": {"mime_type": "image/png", "data": b64}})
            parts.append({"text": final_prompt})
            
            return {"contents": [{"role": "user", "parts": parts}]}

        # --- 2. Alibaba Qwen (DashScope / Qwen-VL) ---
        elif self.model_type == "qwen":
            content_list = []
            for b64 in b64_imgs:
                content_list.append({"image": f"data:image/png;base64,{b64}"})
            content_list.append({"text": final_prompt})

            return {
                "model": self.model_name,
                "input": {"messages": [{"role": "user", "content": content_list}]},
                "parameters": {"negative_prompt": neg_prompt, "watermark": False}
            }

        # --- 3. OpenAI (主要支持单图，多图需特殊策略) ---
        elif self.model_type == "openai":
            # 策略：如果多图，目前标准 Edits API 不支持，这里仅取第一张并警告
            # 如果是 GPT-4o Chat 接口改的，可能需要改 URL 和结构，这里保持兼容 Edits
            if is_multi_image:
                print(f"⚠️ Warning: OpenAI Edits API usually supports 1 image. Using only the 1st image. Prompt adjusted.")
                # 可以在 prompt 里描述第二张图的特征，如果用户把特征写在 prompt 里的话
                # 这里简单截取第一张
                b64_main = b64_imgs[0]
            else:
                b64_main = b64_imgs[0]

            return {
                "model": self.model_name,
                "prompt": final_prompt,
                "image": f"data:image/png;base64,{b64_main}"
            }

        # --- 4. Stable Diffusion (WebUI) ---
        elif self.model_type == "sd":
            payload = {
                "prompt": prompt, # SD 通常不需要把上下文塞进 prompt，靠 ControlNet
                "negative_prompt": neg_prompt,
                "init_images": [b64_imgs[0]]
            }
            # 如果有第二张图，尝试作为 ControlNet 输入 (假设 WebUI 开启了 CN)
            if is_multi_image:
                payload["alwayson_scripts"] = {
                    "ControlNet": {
                        "args": [{
                            "enabled": True,
                            "input_image": b64_imgs[1],
                            "module": "canny", # 默认用 Canny，可根据需要修改
                            "model": "control_v11p_sd15_canny"
                        }]
                    }
                }
            return payload
            
        else:
            # 兜底：强制按 Qwen 格式返回，防止递归
            content_list = [{"image": f"data:image/png;base64,{b64}"} for b64 in b64_imgs]
            content_list.append({"text": final_prompt})
            return {
                "model": self.model_name,
                "input": {"messages": [{"role": "user", "content": content_list}]},
                "parameters": {"negative_prompt": neg_prompt}
            }
        
    def _parse_response(self, resp) -> Image.Image:
        resp.raise_for_status()
        data = resp.json()
        
        if self.model_type == "gemini":
            candidates = data.get("candidates", [])
            if not candidates: raise Exception("No candidates in Gemini response")
            parts = candidates[0]["content"]["parts"]
            for part in parts:
                if "inlineData" in part:
                    return Image.open(io.BytesIO(base64.b64decode(part["inlineData"]["data"])))
            raise Exception("No image in Gemini response")

        elif self.model_type == "qwen":
            results = data.get("output", {}).get("results") or data.get("data", [])
            if results and len(results) > 0:
                item = results[0]
                if "url" in item:
                    return Image.open(io.BytesIO(requests.get(item["url"], timeout=60).content))
                elif "b64_json" in item and item["b64_json"]:
                    return Image.open(io.BytesIO(base64.b64decode(item["b64_json"])))
            raise Exception(f"No image in Qwen response: {data}")

        elif self.model_type == "openai":
            if "data" in data and len(data["data"]) > 0:
                item = data["data"][0]
                if "url" in item:
                    return Image.open(io.BytesIO(requests.get(item["url"], timeout=60).content))
                elif "b64_json" in item:
                    return Image.open(io.BytesIO(base64.b64decode(item["b64_json"])))
            raise Exception(f"No image in OpenAI response: {data}")

        elif self.model_type == "sd":
            if "images" in data and len(data["images"]) > 0:
                return Image.open(io.BytesIO(base64.b64decode(data["images"][0])))
            raise Exception(f"No image in SD response: {data}")
            
        else:
            # 兜底解析逻辑同 Qwen
            results = data.get("output", {}).get("results") or data.get("data", [])
            if results and len(results) > 0:
                item = results[0]
                if "url" in item:
                    return Image.open(io.BytesIO(requests.get(item["url"], timeout=60).content))
                elif "b64_json" in item:
                    return Image.open(io.BytesIO(base64.b64decode(item["b64_json"])))
            raise Exception(f"No image in unknown response: {data}")

    def _call_single(self, args):
        # 解包：args 现在可能是 (prompt, image, neg) 或 (prompt, [img1, img2], neg)
        prompt, images_input, neg_prompt = args
        
        # 标准化：确保 images_input 是列表，支持路径字符串或 PIL Image
        if isinstance(images_input, (str, Image.Image)):
            images = [images_input]
        elif isinstance(images_input, list):
            images = images_input
        else:
            raise ValueError("Invalid image input type")

        max_retries = 1
        attempt = 0
        while attempt < max_retries:
            try:
                payload = self._build_payload(prompt, images, neg_prompt)
                params = {}
                
                # OpenAI 特殊处理 (Form-data)
                if self.model_type == "openai" and len(images) == 1:
                    b64_str = payload["image"].split(",", 1)[1]
                    img_bytes = base64.b64decode(b64_str)
                    files = {"image": ("image.png", img_bytes, "image/png")}
                    data = {"model": payload["model"], "prompt": payload["prompt"]}
                    
                    resp = requests.post(self.url, headers=self.headers, files=files, data=data, timeout=300)
                else:
                    # 其他所有情况 (Gemini, Qwen, SD, OpenAI 多图兜底) 都用 JSON
                    # 注意：OpenAI 多图如果走 JSON 可能需要改 URL 为 chat/completions，这里视具体 API 而定
                    # 此处假设非单图 OpenAI 请求会由服务端处理或报错，客户端只负责发 JSON
                    resp = requests.post(self.url, headers=self.headers, json=payload, timeout=300)
                
                return self._parse_response(resp)

            except Exception as e:
                err_msg = str(e)
                if hasattr(e, 'response') and e.response is not None:
                    err_msg += f" | Response: {e.response.text[:300]}"
                if attempt >= max_retries - 1:
                    print(prompt)
                    raise e
                attempt += 1
                time.sleep(2)
        raise Exception(f"API Call Failed after retries: {err_msg}")

    def edit_batch(self, prompts: List[str], images: List[Union[Image.Image, List[Image.Image]]], negative_prompts: List[str],
                   on_result: Optional[Callable[[int, Any], None]] = None, **kwargs) -> List[Image.Image]:
        """
        【统一入口】支持分块提交避免大批量 OOM。
        images 参数可以是：
          1. List[Image/str] -> 每个元素是一张图 (单图模式)
          2. List[List[Image/str]] -> 每个元素是图片列表 (多图模式，如 [原图，退化图])
        on_result: 可选回调，每个任务完成时立即调用 on_result(global_idx, result_image)
        """
        chunk_size = kwargs.get("chunk_size", self.max_workers * 3)
        total      = len(prompts)
        results    = [None] * total

        is_multi_mode = total > 0 and isinstance(images[0], list)
        desc = "API Edit (Multi-Ref)" if is_multi_mode else "API Edit (Single)"

        with tqdm(total=total, desc=desc) as pbar:
            for chunk_start in range(0, total, chunk_size):
                chunk_end   = min(chunk_start + chunk_size, total)
                chunk_tasks = list(zip(
                    prompts[chunk_start:chunk_end],
                    images[chunk_start:chunk_end],
                    negative_prompts[chunk_start:chunk_end]
                ))

                with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                    future_to_idx = {
                        executor.submit(self._call_single, task): chunk_start + i
                        for i, task in enumerate(chunk_tasks)
                    }
                    for future in as_completed(future_to_idx):
                        idx = future_to_idx[future]
                        try:
                            results[idx] = future.result()
                        except Exception as e:
                            print(f"❌ Edit failed at {idx}: {e}")
                            results[idx] = None
                        if on_result is not None:
                            try:
                                on_result(idx, results[idx])
                            except Exception as cb_e:
                                print(f"⚠️ on_result callback failed for task {idx}: {cb_e}")
                        pbar.update(1)

                del chunk_tasks, future_to_idx

        return results

    def edit_batch_sync(self, prompts: List[str], images: List[Union[Image.Image, List[Image.Image]]], negative_prompts: List[str], **kwargs) -> List[Image.Image]:
        """调试专用同步版"""
        print(f"🔍 [DEBUG] Starting sync edit for {len(prompts)} tasks...")
        results = []
        for i, (p, imgs, n) in enumerate(tqdm(zip(prompts, images, negative_prompts), total=len(prompts))):
            try:
                res = self._call_single((p, imgs, n))
                results.append(res)
                print(f"   ✅ [{i+1}] Success")
            except Exception as e:
                print(f"   ❌ [{i+1}] Failed: {e}")
                results.append(None)
        return results