"""
从 3.0识别擦字翻译json输出.py 抽离：Qwen 调用、段落规范化、擦除。

不导入该文件本体，避免模块级 PaddleOCR 重复初始化。Prompt 与请求体保持与原脚本一致。
"""

from __future__ import annotations

import base64
from typing import Any, Dict, List

import cv2
import requests

# 与 3.0识别擦字翻译json输出.py 配置区一致
QWEN_URL = "http://127.0.0.1:1234/v1/chat/completions"
MODEL_NAME = "Qwen2.5-VL-7B-Instruct"


def image_to_base64_payload(crop_img):
    _, buffer = cv2.imencode(".jpg", crop_img)
    b64_str = base64.b64encode(buffer).decode("utf-8").replace("\n", "").replace("\r", "")
    return f"data:image/jpeg;base64,{b64_str}"


def qwen_vl_recognize_and_translate(crop_img):
    """一箭双雕：识别英文并直接翻译成中文（与原脚本一致）。"""
    if crop_img.shape[0] < 15 or crop_img.shape[1] < 15:
        return "", ""

    data_url = image_to_base64_payload(crop_img)

    prompt = "请识别图中的英文并翻译成中文。返回格式必须严格为：原文|译文"

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
        "temperature": 0.3,
        "max_tokens": 500,
    }

    try:
        r = requests.post(QWEN_URL, json=payload, timeout=30)
        r.raise_for_status()
        content = r.json()["choices"][0]["message"]["content"].strip()

        if "|" in content:
            original, translated = content.split("|", 1)
            return original.strip(), translated.strip()
        return content, ""
    except Exception as e:
        print(f"⚠️ API 请求失败: {e}")
        return "", ""


def qwen_translate_paragraph(english_text: str) -> str:
    """
    只做翻译：把同一气泡的整段英文一次性翻译成中文，减少“断词/断句”。
    """
    english_text = (english_text or "").strip()
    if not english_text:
        return ""

    prompt = (
        "你将收到【同一个漫画气泡的完整英文文本】。\n"
        "请一次性整体翻译，不要按行拆开翻译。\n\n"
        "翻译要求：\n"
        "1) 必须基于整段语义翻译，禁止逐行直译。\n"
        "2) 保持人物语气、情绪和上下文连贯，不丢关键信息。\n"
        "3) 中文要自然口语化，符合漫画对白表达。\n"
        "4) 不要添加注释、解释、括号说明或额外内容。\n"
        "5) 只输出最终中文译文。\n\n"
        f"英文完整气泡文本：{english_text}"
    )

    payload = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
        "temperature": 0.3,
        "max_tokens": 800,
    }

    try:
        r = requests.post(QWEN_URL, json=payload, timeout=60)
        r.raise_for_status()
        content = r.json()["choices"][0]["message"]["content"].strip()
        return content
    except Exception as e:
        print(f"⚠️ 翻译请求失败: {e}")
        return ""


def normalize_paragraph(lines: List[str]) -> str:
    """将同气泡多行英文按阅读顺序拼成段落，尽量修复断词/换行。"""
    cleaned: List[str] = []
    for s in lines:
        s = (s or "").strip()
        if not s:
            continue
        cleaned.append(s)
    if not cleaned:
        return ""

    out = ""
    for s in cleaned:
        if not out:
            out = s
            continue
        if out.endswith("-"):
            out = out[:-1] + s.lstrip()
        else:
            out = out.rstrip() + " " + s.lstrip()

    out = " ".join(out.split())
    return out


def erase_bubble_bboxes_inplace(img_bgr, results: List[Dict[str, Any]]) -> None:
    """在原图上按 results[*]['bbox'] 白矩形擦除（与 3.0识别擦字翻译json输出.py 一致）。

    仅当 ``should_inpaint`` 为 True 时擦除；缺省时按 ``not skip_inpaint`` 兼容旧 JSON。
    """
    clean_img = img_bgr
    img_h, img_w = clean_img.shape[:2]
    for b in results:
        if "should_inpaint" in b:
            if not b.get("should_inpaint"):
                continue
        elif b.get("skip_inpaint"):
            continue
        x, y, w, h = b["bbox"]
        pad = int(max(8, min(14, round(min(w, h) * 0.10))))
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(img_w - 1, x + w + pad)
        y2 = min(img_h - 1, y + h + pad)
        cv2.rectangle(clean_img, (x1, y1), (x2, y2), (255, 255, 255), -1)
