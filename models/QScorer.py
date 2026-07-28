# models/q_scorer.py
import torch
import torch.nn as nn
from typing import List, Union, Literal, Optional
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText
import numpy as np

class ScoreSoftHead(nn.Module):
    def __init__(self, processor, score_token_ids):
        super().__init__()
        self.processor = processor
        self.score_token_ids = score_token_ids
        
        self.score_words = ["Bad", "Poor", "Fair", "Good", "Excellent"]
        self.score_values = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], dtype=torch.float32)

        self.class_token_ids = []
        all_token_ids = []
        token_id_to_class = {}

        for class_idx, word in enumerate(self.score_words):
            tids = score_token_ids.get(word, [])
            if not tids:
                raise ValueError(f"Word '{word}' has no valid token!")
            self.class_token_ids.append(tids)
            for tid in tids:
                all_token_ids.append(tid)
                token_id_to_class[tid] = class_idx

        self.register_buffer("all_token_ids", torch.tensor(all_token_ids, dtype=torch.long))
        self.register_buffer("score_values_buf", self.score_values)

        max_vocab = processor.tokenizer.vocab_size
        token_to_class_map = torch.full((max_vocab,), -1, dtype=torch.long)
        for tid, cls in token_id_to_class.items():
            token_to_class_map[tid] = cls
        self.register_buffer("token_to_class_map", token_to_class_map)

    def forward(self, logits, shift_token_ids, task=None):
        """
        Args:
            logits: [Batch_Size, Seq_Len, Vocab_Size]
            shift_token_ids: [Batch_Size, Seq_Len] (Generated tokens shifted)
            task: List[str] of length Batch_Size, e.g., ["score_sub", "score_obj", ...]
        Returns:
            score_pred: [Batch_Size]
        """
        device = logits.device
        batch_size = logits.size(0)

        score_pred = torch.full((batch_size,), float('nan'), device=device, dtype=torch.float32)
        
        # Mask logic: find positions where generated token is one of the score tokens
        # shape: [Batch, Seq]
        mask = torch.isin(shift_token_ids, self.all_token_ids)
        
        # Only consider the first 2 occurrences to avoid noise from repetition
        mask = (mask.cumsum(dim=1) <= 2) & mask
        
        # Task filtering: Create a mask based on the task list
        # task_list example: ["score_sub", "score_obj"]
        # We need to map task string to boolean for each batch item
        if task is None:
            # If no task specified, assume all are valid (or raise error depending on needs)
            task_mask = torch.ones((batch_size, 1), dtype=torch.bool, device=device)
        else:
            # Create boolean mask: True if task is score_sub or score_obj
            # This allows flexibility if you add more tasks later
            task_flags = [t in ("score_sub", "score_obj") for t in task]
            task_mask = torch.tensor(task_flags, dtype=torch.bool, device=device).unsqueeze(1)
        
        # Expand task_mask to match sequence length
        task_mask = task_mask.expand_as(mask)
        
        final_mask = mask & task_mask

        if final_mask.sum().item() == 0:
            return score_pred

        # Extract logits and tokens where mask is True
        # logits_pred shape: [Num_Valid_Predictions, Vocab_Size]
        logits_pred = logits[final_mask]
        token_pred = shift_token_ids[final_mask]
        
        # Get batch indices for each valid prediction to map back results
        # nonzero returns [N, 2] where N is num of true values. Column 0 is batch_idx
        batch_indices = final_mask.nonzero()[:, 0]

        num_classes = len(self.score_words)
        # Initialize class logits with very small number
        class_logits = torch.full((logits_pred.size(0), num_classes), -1e9, device=device)
        
        # For each class, find the max logit among its candidate tokens
        for class_idx, tids in enumerate(self.class_token_ids):
            if tids:
                tids_tensor = torch.tensor(tids, device=device)
                # logits_pred[:, tids_tensor] -> [N, Num_Tokens_For_Class]
                # max(dim=1) -> [N]
                class_logits[:, class_idx] = logits_pred[:, tids_tensor].max(dim=1).values

        # Softmax over classes
        probs = torch.softmax(class_logits, dim=-1)
        # Expected score = Sum(prob * value)
        pred_scores = (probs * self.score_values_buf.to(device)).sum(dim=-1)

        # Scatter results back to batch tensor
        # Note: If a sample has multiple valid tokens, the last one will overwrite previous ones.
        # This is usually acceptable as they should be consistent.
        for i in range(batch_indices.size(0)):
            bid = batch_indices[i].item()
            score_pred[bid] = pred_scores[i]

        return score_pred


class ScoreModel(nn.Module):
    TERMS_STR = "Bad, Poor, Fair, Good, Excellent"

    def __init__(self, base_model, processor):
        super().__init__()
        self.base_model = base_model
        self.processor = processor

        # Build score_token_id map
        score_words = ["Bad", "Poor", "Fair", "Good", "Excellent"]
        score_token_id = {}
        tokenizer = processor.tokenizer
        for word in score_words:
            candidates = []
            for form in [" " + word, word]:
                token_ids = tokenizer.encode(form, add_special_tokens=False)
                if len(token_ids) == 1 and token_ids[0] != tokenizer.unk_token_id:
                    tid = token_ids[0]
                    if tid not in candidates:
                        candidates.append(tid)
            if candidates:
                score_token_id[word] = candidates
            else:
                raise RuntimeError(f"Cannot find single-token representation for '{word}'")

        self.score_head = ScoreSoftHead(processor, score_token_id)

    @classmethod
    def from_pretrained(cls, model_name_or_path, device=None, **kwargs):
        processor = AutoProcessor.from_pretrained(model_name_or_path, trust_remote_code=True)
        processor.tokenizer.padding_side = 'left'

        # 修复：不使用device_map，直接加载到指定device
        # device_map会创建独立的CUDA context导致冲突
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        base_model = AutoModelForImageTextToText.from_pretrained(
            model_name_or_path,
            torch_dtype=torch.bfloat16,  # 使用bfloat16节省显存
            trust_remote_code=True,
            **kwargs
        ).to(device).eval()  # 设置eval模式

        model = cls(base_model, processor)

        # Ensure score_head is on the correct device
        model.score_head = model.score_head.to(device)
        model.eval()
        return model

    def _build_prompt(self, task: str) -> tuple[str, str]:
        if task == "score_sub":
            instruct = f"""You are an expert in scientific image analysis. Evaluate the given image on **Subjective Quality** only:

- Consider technical quality (sharpness, lighting, legibility) and aesthetic quality (visual appeal, layout balance, information density).
- Ignore scientific correctness.

Use exactly one of these five terms: [{self.TERMS_STR}]. Respond ONLY as:

Subjective: [Quality Word]
"""
            question = "How would you rate the subjective quality of this image?"
        elif task == "score_obj":
            instruct = f"""You are an expert in scientific image analysis. Evaluate the given image on **Objective Quality** only:

- Assess scientific rigor: completeness (e.g., scale bars, axis labels, units), correctness of data, and avoidance of redundancy.
- Ignore aesthetics or technical rendering.

Use exactly one of these five terms: [{self.TERMS_STR}]. Respond ONLY as:

Objective: [Quality Word]
"""
            question = "How would you rate the objective quality of this image?"
        else:
            raise ValueError("task must be 'score_sub' or 'score_obj'")
        return instruct, question

    def _preprocess_batch(self, images: List[Image.Image], tasks: List[str]):
        """
        Batch version of preprocess.
        Args:
            images: List of PIL Images
            tasks: List of task strings (e.g., ['score_sub', 'score_obj', ...]) corresponding to images
        Returns:
            inputs: Dict of tensors ready for model
        """
        if len(images) != len(tasks):
            raise ValueError("Number of images must match number of tasks.")
        
        messages_batch = []
        for img, task in zip(images, tasks):
            instruct, question = self._build_prompt(task)
            messages = [
                {"role": "system", "content": instruct},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": question},
                        {"type": "image", "image": img}
                    ]
                }
            ]
            messages_batch.append(messages)

        # Apply chat template for the whole batch
        texts = self.processor.apply_chat_template(
            messages_batch, tokenize=False, add_generation_prompt=True
        )
        
        # Process images and text together
        # images argument expects a list of lists if multiple images per sample, 
        # but here we have 1 image per sample, so [[img1], [img2]] or just [img1, img2] depending on processor
        # Qwen2-VL processor usually accepts list of images directly for batch
        inputs = self.processor(
            text=texts,
            images=images, 
            return_tensors="pt",
            padding=True,  # Important for batch: pad to max length
            truncation=True,
            max_length=4096,
        )

        device = next(self.parameters()).device
        inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
        return inputs

    @torch.no_grad()
    def predict_score(self, image_path: Union[str, list], task: Literal["score_sub", "score_obj"]) -> float:
        """
        Legacy single-image inference for backward compatibility.
        """
        if isinstance(image_path, list):
            # If a list is passed to the old function, redirect to batch mode and return first result
            return self.predict_score_batch(image_path, [task] * len(image_path))[0]
        
        img = Image.open(image_path).convert("RGB")
        result = self.predict_score_batch([img], [task])
        return result[0]

    @torch.no_grad()
    def predict_score_batch(
        self, 
        images: Union[List[str], List[Image.Image]], 
        tasks: List[Literal["score_sub", "score_obj"]]
    ) -> List[float]:
        """
        Batch inference: List of Images -> List of Scores
        Args:
            images: List of file paths OR List of PIL Images
            tasks: List of tasks corresponding to each image
        Returns:
            List of predicted scores (floats)
        """
        batch_size = len(images)
        if batch_size == 0:
            return []
        if len(tasks) != batch_size:
            raise ValueError("Length of images and tasks must be equal.")

        # 1. Load images if paths are provided
        pil_images = []
        for img_input in images:
            if isinstance(img_input, str):
                pil_images.append(Image.open(img_input).convert("RGB"))
            elif isinstance(img_input, Image.Image):
                pil_images.append(img_input.convert("RGB"))
            else:
                raise TypeError("Image input must be str path or PIL Image")

        # 2. Preprocess Batch
        inputs = self._preprocess_batch(pil_images, tasks)

        # 3. Generate
        # We need output_scores=True to get logits for every step
        outputs = self.base_model.generate(
            **inputs,
            max_new_tokens=20,
            output_scores=True,
            return_dict_in_generate=True,
            do_sample=False,
            pad_token_id=self.processor.tokenizer.pad_token_id,
            eos_token_id=self.processor.tokenizer.eos_token_id,
        )

        # 4. Extract Logits and Generated Tokens
        input_len = inputs["input_ids"].shape[1]
        generated_ids = outputs.sequences[:, input_len:]  # [Batch, Gen_Len]
        
        # outputs.scores is a tuple of length Gen_Len, each element is [Batch, Vocab]
        # Stack them to get [Batch, Gen_Len, Vocab]
        logits = torch.stack(outputs.scores, dim=1)       

        # 5. Compute Scores using Head
        # Pass the full task list to the head for masking
        pred_tensor = self.score_head(logits, generated_ids, task=tasks)  # [Batch]

        pred_scores = pred_tensor.cpu().tolist()

        # 立即清理GPU中间变量
        del inputs, outputs, generated_ids, logits, pred_tensor, pil_images
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Validation warning
        for i, score in enumerate(pred_scores):
            if not np.isnan(score) and not (1.0 <= score <= 5.0):
                # Allow slight floating point errors outside range if needed, but warn
                if score < 0.9 or score > 5.1:
                    print(f"⚠️ Warning: Batch item {i} score {score:.2f} is out of expected [1,5] range.")

        return pred_scores

    def unload(self):
        """显式卸载模型，释放GPU显存"""
        print("   🗑️ 卸载 ScoreModel...")
        # 先移到CPU再删除（避免CUDA context残留）
        if hasattr(self, 'base_model') and self.base_model is not None:
            self.base_model = self.base_model.to('cpu')
            del self.base_model
        if hasattr(self, 'score_head') and self.score_head is not None:
            self.score_head = self.score_head.to('cpu')
            del self.score_head
        if hasattr(self, 'processor'):
            del self.processor

        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()  # 确保所有CUDA操作完成
