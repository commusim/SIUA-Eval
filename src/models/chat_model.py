# backends/base.py
from abc import ABC, abstractmethod
from typing import Optional, Union, List, Any
from PIL import Image
import base64
from io import BytesIO
import requests


class BaseChatBackend(ABC):
    def __init__(self, **kwargs):
        """
        初始化后端，子类需调用 super().__init__() 并实现 _init_model。
        """
        self._init_model(**kwargs)

    @abstractmethod
    def _init_model(self, **kwargs) -> None:
        pass

    def encode_image(self, image: Union[str, Image.Image]) -> str:
        """将图像编码为 base64 字符串（PNG 格式）"""
        if isinstance(image, str):
            with open(image, "rb") as f:
                return base64.b64encode(f.read()).decode("utf-8")
        elif isinstance(image, Image.Image):
            buf = BytesIO()
            image.save(buf, format="PNG")
            return base64.b64encode(buf.getvalue()).decode("utf-8")
        else:
            raise TypeError(f"Unsupported image type: {type(image)}")

    def generate(
        self,
        user_prompt: str,
        system_prompt: Optional[str] = None,
        images: Optional[List[Union[str, Image.Image]]] = None,
        max_tokens: int = 80,
        temperature: float = 0.0,
        **kwargs
    ) -> str:
        """
        统一生成接口，支持多图输入（主流多模态模型标准）。
        - images: List of image paths (str) or PIL.Image objects.
        - If no images, pass None or [].
        """
        input_data = {
            "user_prompt": user_prompt,
            "system_prompt": system_prompt,
            "images": images,
            "max_tokens": max_tokens,
            "temperature": temperature,
            **kwargs
        }

        model_input = self._build_input(input_data)
        output_text = self._run_inference(model_input)
        return output_text.strip()

    @abstractmethod
    def _build_input(self, input_data: dict) -> Any:
        pass

    @abstractmethod
    def _run_inference(self, model_input: Any) -> str:
        pass


class ApiChat(BaseChatBackend):
    def _init_model(self, base_url: str, api_key: str, model_name: str, **kwargs):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model_name = model_name

    def _build_input(self, input_data: dict) -> dict:
        messages = []
        if input_data["system_prompt"]:
            messages.append({"role": "system", "content": input_data["system_prompt"]})

        content_parts = [{"type": "text", "text": input_data["user_prompt"]}]

        # 处理多图：images 是 List[Union[str, Image.Image]] 或 None
        image_list = input_data.get("images") or []
        for img in image_list:
            img_b64 = self.encode_image(img)
            content_parts.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{img_b64}"}
            })
        messages.append({"role": "user", "content": content_parts})

        return {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": input_data["max_tokens"],
            "temperature": input_data["temperature"]
        }

    def _run_inference(self, model_input: dict) -> str:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        resp = requests.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json=model_input,
            timeout=120
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


# ========================
# LocalChat: Qwen-VL 示例
# ========================
# 注意：以下导入仅在使用 LocalChat 时才需要，建议延迟导入或由用户确保环境
try:
    from transformers import AutoProcessor, AutoModelForCausalLM
    import torch
except ImportError:
    AutoProcessor = AutoModelForCausalLM = torch = None


class LocalChat(BaseChatBackend):
    def _init_model(self, model_path: str, device: str = "cuda", **kwargs):
        if AutoProcessor is None:
            raise ImportError(
                "LocalChat requires 'transformers' and 'torch'. "
                "Please install: pip install transformers torch"
            )
        print(f"Loading local multimodal model from {model_path}...")
        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map=device,
            trust_remote_code=True
        )
        self.device = device

    def _build_input(self, input_data: dict) -> dict:
        messages = []
        if input_data["system_prompt"]:
            messages.append({"role": "system", "content": input_data["system_prompt"]})
        messages.append({"role": "user", "content": input_data["user_prompt"]})

        text = self.processor.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        inputs = {"text": text}
        image_list = input_data.get("images") or []
        if image_list:
            imgs = []
            for img in image_list:
                if isinstance(img, str):
                    img_obj = Image.open(img).convert("RGB")
                elif isinstance(img, Image.Image):
                    img_obj = img.convert("RGB")
                else:
                    raise TypeError(f"Unsupported image type in list: {type(img)}")
                imgs.append(img_obj)
            inputs["images"] = imgs

        return {
            "inputs": inputs,
            "max_new_tokens": input_data["max_tokens"],
            "temperature": input_data["temperature"]
        }

    def _run_inference(self, model_input: dict) -> str:
        inputs = self.processor(
            text=[model_input["inputs"]["text"]],
            images=model_input["inputs"].get("images"),
            return_tensors="pt"
        ).to(self.model.device)

        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=model_input["max_new_tokens"],
                do_sample=(model_input["temperature"] > 0),
                temperature=model_input["temperature"] if model_input["temperature"] > 0 else None,
                top_p=0.95 if model_input["temperature"] > 0 else None,
                pad_token_id=self.processor.tokenizer.pad_token_id,
                eos_token_id=self.processor.tokenizer.eos_token_id,
            )

        generated_text = self.processor.batch_decode(
            generated_ids[:, inputs.input_ids.shape[1]:],
            skip_special_tokens=True
        )[0]
        return generated_text