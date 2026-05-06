# src/utils/json_parser
import json
import re
from typing import Any, Dict, List, Union

def extract_json_block(text: str, expected_type: str = 'dict') -> str:
    """从混合文本中提取最外层的 JSON 代码块"""
    if not isinstance(text, str):
        return text
    
    text = text.strip()
    
    # 1. 去除 Markdown 代码块标记
    markdown_pattern = r'```(?:json)?\s*(.*?)\s*```'
    match = re.search(markdown_pattern, text, re.DOTALL | re.IGNORECASE)
    if match:
        text = match.group(1).strip()
    
    # 2. 定位括号范围
    start_char = '{' if expected_type == 'dict' else '['
    end_char = '}' if expected_type == 'dict' else ']'
    
    start_idx = text.find(start_char)
    end_idx = text.rfind(end_char)
    
    if start_idx == -1 or end_idx == -1 or end_idx <= start_idx:
        return text
    
    return text[start_idx : end_idx + 1]

def safe_json_parse(text: str, expected_type: str = 'dict') -> Union[Dict, List, None]:
    """高鲁棒性 JSON 解析器。解析失败时返回 None（不抛异常），供调用方用 or {} 兜底。"""
    if not text:
        return None
    json_str = extract_json_block(text, expected_type)
    try:
        data = json.loads(json_str)
        if expected_type == 'dict' and not isinstance(data, dict):
            return None
        if expected_type == 'list' and not isinstance(data, list):
            return None
        return data
    except (json.JSONDecodeError, Exception):
        return None