"""
OCR 文本清洗：处理中文重复字符噪声。
"""

from __future__ import annotations

import re

# 仅处理中文字符连续重复，避免影响英文、数字、标点
_CN_REPEAT_RE = re.compile(r"([\u3400-\u4dbf\u4e00-\u9fff])\1{3,}")


def normalize_repetition(text: str) -> str:
    """
    连续重复中文字符超过 3 次时，压缩到 3 次。

    示例:
    - "啊啊啊啊啊啊" -> "啊啊啊"
    - "哈哈哈哈哈哈" -> "哈哈哈"
    """
    if not text:
        return text
    return _CN_REPEAT_RE.sub(r"\1\1\1", text)

