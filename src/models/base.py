# models/base.py
from abc import ABC, abstractmethod
from PIL import Image
from typing import List, Optional, Any, Union

# 图像输入类型：支持路径字符串或 PIL Image 对象
ImageInput = Union[str, Image.Image]

class BaseChatBackend(ABC):
    @abstractmethod
    def generate_batch(self, prompts: List[str], images_list: List[Optional[List[ImageInput]]], **kwargs) -> List[str]:
        pass

class BaseEditBackend(ABC):
    @abstractmethod
    def edit_batch(self, prompts: List[str], images: List[Union[ImageInput, List[ImageInput]]], negative_prompts: List[str], **kwargs) -> List[Image.Image]:
        pass