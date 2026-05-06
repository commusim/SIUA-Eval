# 如何添加新的图像编辑模型到 SCI-QEdit 评测系统

本文档说明如何将你的自定义图像编辑模型集成到 SCI-QEdit 评测流程。

---

## 📋 Runner 接口规范

任何图像编辑模型都需要实现以下接口：

```python
class YourModelRunner:
    def __init__(self, model_path: str, **kwargs):
        """
        初始化模型

        Args:
            model_path: 模型路径
            **kwargs: 其他自定义参数
        """
        pass

    def run(
        self,
        prompt: str,
        input_images: Union[str, List[str]],
        seed: int = 42,
        steps: int = 50,
        **kwargs
    ) -> List[Image.Image]:
        """
        执行图像编辑（必须实现）

        Args:
            prompt: 编辑指令（如 "Remove the Y-axis label"）
            input_images: 输入图像路径或路径列表
            seed: 随机种子
            steps: 推理步数
            **kwargs: 其他模型特定参数

        Returns:
            编辑后的图像列表（至少包含一张图像）
        """
        # 你的模型推理逻辑
        pass
```

**关键要求**：
1. ✅ 必须有 `run()` 方法
2. ✅ 接受 `prompt` 和 `input_images` 参数
3. ✅ 返回 `List[Image.Image]`（PIL Image 对象列表）

---

## 🚀 方式1：创建独立的 Runner 文件

### Step 1: 创建 your_model_batch.py

```python
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Your Model Runner for SCI-QEdit

将你的模型包装成 SCI-QEdit 兼容的 Runner
"""

import torch
from pathlib import Path
from typing import List, Union
from PIL import Image

# 导入你的模型
from your_model import YourModel


class YourModelRunner:
    """你的模型 Runner"""

    def __init__(
        self,
        model_path: str,
        device: str = None,
        # 添加你的模型特定参数
        temperature: float = 1.0,
        guidance_scale: float = 7.5
    ):
        self.model_path = Path(model_path)
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")

        print(f"[YourModelRunner] 加载模型: {self.model_path}")

        # 加载你的模型
        self.model = YourModel.load(
            model_path=str(self.model_path),
            device=self.device
        )

        self.temperature = temperature
        self.guidance_scale = guidance_scale

        print("✅ 模型加载完成")

    def run(
        self,
        prompt: str,
        input_images: Union[str, List[str]],
        seed: int = 42,
        steps: int = 50,
        **kwargs
    ) -> List[Image.Image]:
        """
        执行图像编辑
        """
        # 处理输入图像
        if isinstance(input_images, str):
            input_images = [input_images]

        images = [Image.open(p).convert("RGB") for p in input_images]

        # 调用你的模型
        output = self.model.edit(
            images=images,
            prompt=prompt,
            seed=seed,
            num_steps=steps,
            temperature=self.temperature,
            guidance_scale=self.guidance_scale,
            **kwargs
        )

        # 返回结果（必须是 List[Image.Image]）
        if isinstance(output, Image.Image):
            return [output]
        return output


if __name__ == "__main__":
    # 测试代码
    runner = YourModelRunner(model_path="/path/to/model")

    result = runner.run(
        prompt="Remove the Y-axis label",
        input_images="/path/to/image.png",
        seed=42,
        steps=50
    )

    result[0].save("test_output.png")
    print("✅ 测试完成")
```

### Step 2: 在 run_sci_edit_task.py 中注册

编辑 `run_sci_edit_task.py` 的 `register_builtin_runners()` 函数：

```python
def register_builtin_runners():
    """注册内置的 Runners"""

    # OmniGen2
    try:
        from omni_batch import OmniGen2Runner
        RunnerFactory.register("omnigen2", OmniGen2Runner)
    except ImportError:
        pass

    # 添加你的模型 ⭐
    try:
        from your_model_batch import YourModelRunner

        def init_your_model(args):
            return YourModelRunner(
                model_path=args.model_path,
                # 可以从 args 读取更多参数
            )

        RunnerFactory.register("your_model", YourModelRunner, init_your_model)
    except ImportError:
        print("⚠️ 未找到 your_model_batch.py")
```

### Step 3: 运行任务

```bash
python run_sci_edit_task.py \
    --runner your_model \
    --model-path /path/to/your_model \
    --degraded-root /path/to/degraded \
    --improve-root /path/to/improved \
    --vl-model gpt-5.2 \
    --edit-model your_model \
    --steps 50 \
    --seed 42
```

---

## 🔧 方式2：动态注册（不修改源码）

创建一个启动脚本：

```python
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_your_model.py - 动态注册你的模型"""

from run_sci_edit_task import RunnerFactory, SCIEditTaskProcessor
from your_model_batch import YourModelRunner

# 注册你的模型
def init_your_model(args):
    return YourModelRunner(model_path=args.model_path)

RunnerFactory.register("your_model", YourModelRunner, init_your_model)

# 创建并运行
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--degraded-root", required=True)
    parser.add_argument("--improve-root", required=True)
    parser.add_argument("--vl-model", required=True)
    parser.add_argument("--edit-model", default="your_model")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # 创建 Runner
    runner = RunnerFactory.create("your_model", args)

    # 创建处理器
    processor = SCIEditTaskProcessor(
        runner=runner,
        degraded_root=args.degraded_root,
        improve_root=args.improve_root,
        vl_model_name=args.vl_model,
        edit_model_name=args.edit_model,
        skip_existing=True
    )

    # 运行
    processor.run(seed=args.seed, steps=args.steps)
```

---

## 📝 完整示例：DALL-E Edit

假设你要集成 DALL-E Edit 模型：

```python
# dalle_edit_batch.py
from openai import OpenAI
from PIL import Image
from typing import List, Union
import requests
from io import BytesIO

class DALLEEditRunner:
    def __init__(self, model_path: str):
        # model_path 这里可以是 API Key 或配置文件路径
        self.client = OpenAI(api_key=model_path)

    def run(
        self,
        prompt: str,
        input_images: Union[str, List[str]],
        seed: int = 42,
        steps: int = 50,
        **kwargs
    ) -> List[Image.Image]:
        if isinstance(input_images, str):
            input_images = [input_images]

        # 使用第一张图像
        with open(input_images[0], "rb") as img_file:
            response = self.client.images.edit(
                image=img_file,
                prompt=prompt,
                n=1,
                size="1024x1024"
            )

        # 下载结果
        image_url = response.data[0].url
        img_data = requests.get(image_url).content
        result = Image.open(BytesIO(img_data))

        return [result]
```

注册：

```python
# 在 run_sci_edit_task.py 中添加
try:
    from dalle_edit_batch import DALLEEditRunner
    RunnerFactory.register("dalle_edit", DALLEEditRunner)
except ImportError:
    pass
```

运行：

```bash
python run_sci_edit_task.py \
    --runner dalle_edit \
    --model-path "sk-your-api-key" \
    --degraded-root /path/to/degraded \
    --improve-root /path/to/improved \
    --vl-model gpt-5.2 \
    --edit-model dalle_edit
```

---

## ✅ 验证清单

在集成新模型后，确保：

- [ ] Runner 实现了 `run()` 方法
- [ ] `run()` 方法返回 `List[Image.Image]`
- [ ] 可以独立测试 Runner（运行 `__main__` 部分）
- [ ] 已在 `register_builtin_runners()` 中注册
- [ ] 可以通过 `--list-runners` 看到你的模型
- [ ] 可以成功运行完整流程
- [ ] 输出图像保存到正确位置

---

## 🐛 常见问题

### Q1: 我的模型返回的不是 PIL Image

**解决**：在 `run()` 方法中转换：

```python
import numpy as np
from PIL import Image

def run(self, ...):
    # 假设你的模型返回 numpy array
    output_array = self.model.forward(...)

    # 转换为 PIL Image
    if isinstance(output_array, np.ndarray):
        if output_array.dtype != np.uint8:
            output_array = (output_array * 255).astype(np.uint8)
        output_image = Image.fromarray(output_array)

    return [output_image]
```

### Q2: 我的模型需要额外的配置参数

**解决**：在 `init_func` 中处理：

```python
def init_your_model(args):
    return YourModelRunner(
        model_path=args.model_path,
        config_path=args.config_path,  # 添加 --config-path 参数
        batch_size=args.batch_size      # 添加 --batch-size 参数
    )

RunnerFactory.register("your_model", YourModelRunner, init_your_model)
```

然后在运行时传入：

```bash
python run_sci_edit_task.py \
    --runner your_model \
    --model-path /path/to/model \
    --config-path /path/to/config.yaml \
    --batch-size 4 \
    ...
```

### Q3: 如何处理多输入图像？

如果你的模型支持多输入（如参考图像 + 退化图像），修改接口：

```python
def run(self, prompt, input_images, seed, steps, **kwargs):
    # input_images 已经是列表
    degraded_img = Image.open(input_images[0])

    # 如果有参考图像
    if "reference_image" in kwargs:
        ref_img = Image.open(kwargs["reference_image"])
        output = self.model.edit(degraded_img, ref_img, prompt)
    else:
        output = self.model.edit(degraded_img, prompt)

    return [output]
```

---

**最后更新**: 2026-03-12
**版本**: v1.0
