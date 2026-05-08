"""
OCR 行过滤：与 3.0识别擦字翻译json输出.py process_image 中逻辑一致。

core.ocr_engine 输出 confidence；结果 JSON 的 lines 仍使用 score 字段。
"""

from __future__ import annotations

import re
from typing import Any, Dict, List


def looks_like_dialogue_text(text: str) -> bool:
    """过滤明显噪声 OCR：至少包含字母，且不能几乎全是符号。"""
    s = (text or "").strip()
    if not s:
        return False
    letters = len(re.findall(r"[A-Za-z]", s))
    if letters == 0:
        return False
    meaningful = len(re.findall(r"[A-Za-z0-9]", s))
    return meaningful >= max(1, len(s) // 3)


def filter_ocr_lines_for_bubbles(ocr_lines: List[Dict[str, Any]], min_confidence: float = 0.45) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for ln in ocr_lines:
        text = (ln.get("text") or "").strip()
        if not text:
            continue
        conf = float(ln.get("confidence", ln.get("score", 0.0)) or 0.0)
        if conf < min_confidence:
            continue
        if not looks_like_dialogue_text(text):
            continue
        out.append(ln)
    return out


def lines_for_json_blob(grouped_lines: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """嵌套 lines 字段：bbox + text + score（与原 JSON 兼容）。"""
    serializable: List[Dict[str, Any]] = []
    for ln in grouped_lines:
        bb = ln.get("bbox")
        if not bb or len(bb) != 4:
            continue
        conf = ln.get("confidence", ln.get("score", 0.0))
        try:
            score = float(conf) if conf is not None else 0.0
        except (TypeError, ValueError):
            score = 0.0
        serializable.append(
            {
                "bbox": [int(bb[0]), int(bb[1]), int(bb[2]), int(bb[3])],
                "text": str(ln.get("text", "")),
                "score": score,
            }
        )
    return serializable
