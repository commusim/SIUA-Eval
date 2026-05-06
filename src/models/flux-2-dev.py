import torch
from diffusers import Flux2Pipeline
from diffusers.utils import load_image
from PIL import Image
import os
# 配置参数
repo_id = "/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/zskj-hub/models--black-forest-labs--FLUX.2-dev"
device = "cuda:0"
torch_dtype = torch.bfloat16

pipe = Flux2Pipeline.from_pretrained(
    repo_id, 
    torch_dtype=torch_dtype
).to(device)

# 注意：请确保该路径在你的本地环境中存在，或者替换为实际的图片URL/路径
original_image_path = "/mnt/shared-storage-user/liwenzhe/SCI-QEdit/quality_images_no_map/images/0.png"
if os.path.exists(original_image_path):
    image_ref = load_image(original_image_path)
    print(f"✅ 成功加载原始图片: {original_image_path}")
else:
    print(f"⚠️ 警告：本地路径 {original_image_path} 不存在。请替换为有效的图片路径。")
    raise FileNotFoundError(f"请确认文件存在: {original_image_path}")

# 2. 构建编辑指令 (Prompt)
# 提取自 metadata -> instruction_used
# 任务目标：移除底部 detached 的 f-block 行 (镧系和锕系)，并无缝修复背景
prompt = (
    "Remove ONLY the two detached f-block rows (lanthanides and actinides), "
    "including their row labels and all element cells in those rows, "
    "and seamlessly inpaint background so the area below the main grid looks like a clean blank region. "
    "Ensure localized edit, high quality, scientific diagram style."
)

print("正在执行图像编辑任务...")
print(f"指令: {prompt}")

# 【关键修改 3】执行编辑
# Flux2Pipeline 支持 image-to-image 或 inpainting 逻辑，直接传入 image 参数即可
generator = torch.Generator(device=device).manual_seed(42)

output_image = pipe(
    prompt=prompt,
    image=image_ref,          # 传入原始图片作为编辑底图
    generator=generator,
    num_inference_steps=50,   # 50步保证高质量，可酌情减少到 28 加速
    guidance_scale=4,         # Flux 推荐值
).images[0]

# 保存结果
output_path = "flux2_edited_periodic_table.png"
output_image.save(output_path)
print(f"✅ 编辑完成！结果已保存至: {output_path}")