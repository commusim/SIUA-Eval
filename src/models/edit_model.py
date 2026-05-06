# backends/base.py
from abc import ABC, abstractmethod
from PIL import Image
from diffusers import QwenImageEditPlusPipeline
import torch
from PIL import Image
# backends/remote_openai.py
import requests
import re
from io import BytesIO
import base64
from PIL import Image


class BaseImageEditBackend(ABC):
    """
    图像编辑后端基类。
    子类只需实现 _call_model()，其余 I/O 由基类统一处理。
    """

    def edit(self, prompt: str, image_path: str) -> Image.Image:
        """
        统一入口：接收图像路径和提示，返回编辑后的 PIL.Image。
        """
        # 加载图像
        input_image = Image.open(image_path).convert("RGB")

        # 调用模型
        output_image = self._call_model(prompt=prompt, image=input_image)

        return output_image

    @abstractmethod
    def _call_model(self, prompt: str, image: Image.Image) -> Image.Image:
        """
        子类必须实现：接收 prompt + PIL.Image，返回编辑后的 PIL.Image。
        """
        pass


class LocalImageEdit(BaseImageEditBackend):
    def __init__(self, model_path: str, device: str = "cuda"):
        self.pipeline = QwenImageEditPlusPipeline.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
        ).to(device)
        self.device = device

    def _call_model(self, prompt: str, image: Image.Image) -> Image.Image:
        # 调用本地模型
        output_image = self.pipeline(
            prompt=prompt,
            image=image,
            num_inference_steps=70,
            true_cfg_scale=6.5,
            generator=torch.Generator(device=self.device).manual_seed(42)
        ).images[0]

        return output_image


def extract_pure_base64(content: str) -> str:
    # 情况1: Markdown 格式 ![image](data:image/...base64,...)
    match = re.search(r'data:image/[^;]+;base64,([A-Za-z0-9+/=]+)', content)
    if match:
        b64_str = match.group(1)
        print("   📌 检测到 Markdown 图像语法")
    # 情况2: 直接以 data:image 开头（如 data:image/png;base64,...）
    elif content.strip().startswith("data:image"):
        parts = content.strip().split(",", 1)
        if len(parts) == 2:
            b64_str = parts[1]
            print("   📌 检测到 data:image URL")
        else:
            b64_str = ""
    return b64_str


class ApiImageEdit(BaseImageEditBackend):
    def __init__(self, base_url: str, api_key: str, model_name: str):
        self.base_url = base_url.rstrip("/")
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}"
        }
        self.model_name = model_name

    def _call_model(self, prompt: str, image: Image.Image) -> Image.Image:
        # 将图像转换为 base64
        buf = BytesIO()
        image.save(buf, format="JPEG")
        image_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

        payload = {
            "model": self.model_name,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}}
                ]
            }],
            "stream": False
        }

        resp = requests.post(
            f"{self.base_url}/chat/completions",
            headers=self.headers,
            json=payload,
            timeout=120
        )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]

        # 提取纯 base64 并解码为图像
        b64_str = extract_pure_base64(content)
        image_bytes = base64.b64decode(b64_str)
        output_image = Image.open(BytesIO(image_bytes))

        return output_image