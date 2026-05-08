"""
文本布局引擎：根据气泡区域自动选择字号与换行结果。
"""

from __future__ import annotations

import re
from statistics import median
from typing import List, Tuple

from PIL import Image, ImageDraw, ImageFont

MIN_FONT_SIZE = 8
MAX_FONT_SIZE = 96
TARGET_FILL_MIN = 0.85
TARGET_FILL_MAX = 0.95
PADDING_RATIO = 0.09  # 8%~10%
_PUNCT_RE = re.compile(r"[，。！？!?；：,.;]")
EMA_ALPHA = 0.3
VARIANCE_STD_THRESHOLD = 2.4
FILL_MIN = 0.85
FILL_MAX = 0.95


class PageLayoutContext:
    """单页布局上下文：管理页内基线字号，避免跨页漂移。"""

    def __init__(self, page_key: str):
        self.page_key = page_key
        self.baseline_font_size: float | None = None
        self.font_history: List[int] = []
        self.font_candidates: List[float] = []
        self.fill_ratio_history: List[float] = []

    def update_baseline(self, font_size: int) -> float:
        self.font_history.append(int(font_size))
        # robust median + EMA：既抗异常又平滑收敛
        median_baseline = float(median(self.font_history))
        if self.baseline_font_size is None:
            self.baseline_font_size = median_baseline
        else:
            self.baseline_font_size = (1.0 - EMA_ALPHA) * float(self.baseline_font_size) + EMA_ALPHA * median_baseline
        return self.baseline_font_size

    def clamp_font_size(self, font_size: int) -> int:
        if self.baseline_font_size is None:
            return int(font_size)
        low = int(round(self.baseline_font_size * 0.85))
        high = int(round(self.baseline_font_size * 1.15))
        return max(low, min(high, int(font_size)))


def finalize_page_layout(context: PageLayoutContext) -> dict:
    """
    页级收敛：在整页渲染结束后统一计算 baseline，并输出调试信息。
    仅用于统计与 debug，不回写已绘制文本。
    """
    baseline_before = context.baseline_font_size
    distribution_raw = [float(v) for v in context.font_candidates]
    variance_before = _std(distribution_raw)

    if context.font_candidates:
        final_baseline = float(median(context.font_candidates))
        context.baseline_font_size = final_baseline
    else:
        final_baseline = context.baseline_font_size

    distribution_clamped: List[float] = []
    if final_baseline is not None:
        low = int(round(final_baseline * 0.85))
        high = int(round(final_baseline * 1.15))
        distribution_clamped = [float(max(low, min(high, int(round(v))))) for v in context.font_candidates]
    context.font_history = [int(round(v)) for v in distribution_clamped] if distribution_clamped else context.font_history
    variance_after = _std(distribution_clamped if distribution_clamped else distribution_raw)
    fill_ratio_std = _std(context.fill_ratio_history)

    return {
        "page_key": context.page_key,
        "baseline_before": baseline_before,
        "baseline_after": context.baseline_font_size,
        "font_distribution": [int(round(v)) for v in (distribution_clamped if distribution_clamped else distribution_raw)],
        "variance_before": variance_before,
        "variance_after": variance_after,
        "fill_ratio_std": fill_ratio_std,
    }


def _std(values: List[float]) -> float:
    if not values:
        return 0.0
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / len(values)
    return var ** 0.5


def _measure_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont) -> Tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def _wrap_char_level(text: str, max_width: int, draw: ImageDraw.ImageDraw, font: ImageFont.FreeTypeFont) -> List[str]:
    body = (text or "").strip()
    if not body:
        return []

    lines: List[str] = []
    current = ""
    for ch in body:
        candidate = current + ch
        cand_w, _ = _measure_text(draw, candidate, font)
        if cand_w <= max_width:
            current = candidate
            continue
        if current:
            lines.append(current)
            current = ch
        else:
            lines.append(ch)
            current = ""
    if current:
        lines.append(current)
    return lines


def _split_semantic_chunks(text: str) -> List[str]:
    body = (text or "").strip()
    if not body:
        return []
    chunks: List[str] = []
    buf = ""
    for ch in body:
        buf += ch
        if _PUNCT_RE.match(ch):
            chunks.append(buf)
            buf = ""
    if buf:
        chunks.append(buf)
    return chunks


def _wrap_text_semantic_first(text: str, max_width: int, draw: ImageDraw.ImageDraw, font: ImageFont.FreeTypeFont) -> List[str]:
    chunks = _split_semantic_chunks(text)
    if not chunks:
        return []

    lines: List[str] = []
    current = ""
    for chunk in chunks:
        candidate = current + chunk
        cand_w, _ = _measure_text(draw, candidate, font)
        if cand_w <= max_width:
            current = candidate
            continue

        if current:
            lines.append(current)
            current = ""

        # 单个语义块超宽，回退字符级补齐
        piece_lines = _wrap_char_level(chunk, max_width, draw, font)
        if not piece_lines:
            continue
        if len(piece_lines) == 1:
            current = piece_lines[0]
        else:
            lines.extend(piece_lines[:-1])
            current = piece_lines[-1]

    if current:
        lines.append(current)
    return lines


def _layout_metrics(
    text: str,
    box: Tuple[int, int, int, int],
    draw: ImageDraw.ImageDraw,
    font_path: str,
    font_size: int,
) -> Tuple[bool, float, List[str]]:
    x1, y1, x2, y2 = box
    box_w = max(1, x2 - x1)
    box_h = max(1, y2 - y1)
    pad = int(round(min(box_w, box_h) * PADDING_RATIO))
    inner_w = max(1, box_w - 2 * pad)
    inner_h = max(1, box_h - 2 * pad)

    font = ImageFont.truetype(font_path, font_size, encoding="utf-8")
    lines = _wrap_text_semantic_first(text, inner_w, draw, font)
    if not lines:
        return False, 0.0, []

    line_spacing = max(1, int(round(font_size * 0.2)))
    sizes = [_measure_text(draw, ln, font) for ln in lines]
    text_w = max(w for w, _ in sizes)
    text_h = sum(h for _, h in sizes) + max(0, len(lines) - 1) * line_spacing
    fits = text_w <= inner_w and text_h <= inner_h

    usable_area = inner_w * inner_h
    text_area = text_w * text_h
    fill = (text_area / usable_area) if usable_area > 0 else 0.0
    return fits, fill, lines


def _apply_visual_weight(base_size: int, text: str) -> int:
    length = len((text or "").strip())
    size = int(base_size)
    if length < 6:
        # 短文本放大 10%~20%
        boost = 1.20 if length <= 3 else 1.10
        size = int(round(size * boost))
    return max(MIN_FONT_SIZE, min(MAX_FONT_SIZE, size))


def _estimate_readability(font_size: int, line_count: int, fill_ratio: float, text_len: int) -> float:
    # 0~1 的粗略可读性分数：字号越大越好，行数过多/过少填充会扣分
    size_score = min(1.0, max(0.0, (font_size - MIN_FONT_SIZE) / max(1.0, (MAX_FONT_SIZE - MIN_FONT_SIZE) * 0.55)))
    line_penalty = max(0.0, (line_count - 5) * 0.08)
    fill_penalty = abs(0.88 - fill_ratio) * 0.7
    len_penalty = 0.06 if text_len > 20 and line_count <= 1 else 0.0
    score = size_score - line_penalty - fill_penalty - len_penalty
    return max(0.0, min(1.0, score))


def fit_text_to_box(text, box, font_path):
    """
    box: (x1, y1, x2, y2)
    return: (font_size, wrapped_text)
    """
    dummy = Image.new("RGB", (8, 8), color="white")
    draw = ImageDraw.Draw(dummy)

    x1, y1, x2, y2 = [int(v) for v in box]
    box_h = max(1, y2 - y1)
    max_size = min(MAX_FONT_SIZE, box_h)
    low = MIN_FONT_SIZE
    high = max(low, max_size)

    best_size = low
    best_fill = -1.0
    best_lines: List[str] = []

    while low <= high:
        mid = (low + high) // 2
        fits, fill, lines = _layout_metrics(text, (x1, y1, x2, y2), draw, font_path, mid)
        if not fits:
            high = mid - 1
            continue

        if fill >= best_fill:
            best_fill = fill
            best_size = mid
            best_lines = lines

        if fill > TARGET_FILL_MAX:
            high = mid - 1
        elif fill < TARGET_FILL_MIN:
            low = mid + 1
        else:
            best_size = mid
            best_lines = lines
            break

    if not best_lines:
        # 兜底：最小字号强制换行
        _, _, best_lines = _layout_metrics(text, (x1, y1, x2, y2), draw, font_path, MIN_FONT_SIZE)
        best_size = MIN_FONT_SIZE
        if not best_lines:
            best_lines = ["..."]

    wrapped_text = "\n".join(best_lines)
    return best_size, wrapped_text


def compute_visual_font_size(text, box, font_path, context: PageLayoutContext):
    """
    layout_engine_v2:
    - 先按 fit_text_to_box 求基础布局
    - 再做视觉权重修正（短文本放大、长文本可读性优先）
    - 同页字号约束在 baseline ±15%

    Returns
    -------
    (font_size, wrapped_text, debug_info)
    """
    dummy = Image.new("RGB", (8, 8), color="white")
    draw = ImageDraw.Draw(dummy)

    x1, y1, x2, y2 = [int(v) for v in box]
    text_norm = (text or "").strip()
    text_len = len(text_norm)

    # 长句可接受更低填充率，提高可读性
    target_min = 0.80 if text_len > 20 else TARGET_FILL_MIN
    target_max = TARGET_FILL_MAX

    box_h = max(1, y2 - y1)
    max_size = min(MAX_FONT_SIZE, box_h)
    low = MIN_FONT_SIZE
    high = max(low, max_size)
    best_size = low
    best_fill = -1.0
    best_lines: List[str] = []

    while low <= high:
        mid = (low + high) // 2
        fits, fill, lines = _layout_metrics(text_norm, (x1, y1, x2, y2), draw, font_path, mid)
        if not fits:
            high = mid - 1
            continue

        if fill >= best_fill:
            best_fill = fill
            best_size = mid
            best_lines = lines

        if fill > target_max:
            high = mid - 1
        elif fill < target_min:
            low = mid + 1
        else:
            best_size = mid
            best_lines = lines
            break

    if not best_lines:
        _, _, best_lines = _layout_metrics(text_norm, (x1, y1, x2, y2), draw, font_path, MIN_FONT_SIZE)
        best_size = MIN_FONT_SIZE
        if not best_lines:
            best_lines = ["..."]

    weighted_size = _apply_visual_weight(best_size, text_norm)
    variance_before = _std([float(v) for v in context.font_candidates])

    # page-level variance penalty：波动过大时向中位数收敛
    if context.font_candidates and variance_before > VARIANCE_STD_THRESHOLD:
        median_size = int(round(median(context.font_candidates)))
        weighted_size = int(round(0.6 * weighted_size + 0.4 * median_size))

    visual_size = context.clamp_font_size(weighted_size)

    fits, fill_ratio, final_lines = _layout_metrics(text_norm, (x1, y1, x2, y2), draw, font_path, visual_size)
    while not fits and visual_size > MIN_FONT_SIZE:
        visual_size -= 1
        fits, fill_ratio, final_lines = _layout_metrics(text_norm, (x1, y1, x2, y2), draw, font_path, visual_size)
    if not final_lines:
        final_lines = ["..."]

    # fill_ratio normalization：在 clamp 范围内微调字号
    if fill_ratio < FILL_MIN:
        while visual_size < MAX_FONT_SIZE:
            cand = context.clamp_font_size(visual_size + 1)
            if cand <= visual_size:
                break
            c_fits, c_fill, c_lines = _layout_metrics(text_norm, (x1, y1, x2, y2), draw, font_path, cand)
            if not c_fits:
                break
            visual_size, fill_ratio, final_lines = cand, c_fill, c_lines
            if fill_ratio >= FILL_MIN:
                break
    elif fill_ratio > FILL_MAX:
        while visual_size > MIN_FONT_SIZE and fill_ratio > FILL_MAX:
            cand = context.clamp_font_size(visual_size - 1)
            if cand >= visual_size:
                cand = visual_size - 1
            c_fits, c_fill, c_lines = _layout_metrics(text_norm, (x1, y1, x2, y2), draw, font_path, cand)
            if not c_lines:
                break
            visual_size, fill_ratio, final_lines = cand, c_fill, c_lines
            if fill_ratio <= FILL_MAX:
                break

    context.font_candidates.append(float(visual_size))
    context.fill_ratio_history.append(float(fill_ratio))
    variance_after = _std([float(v) for v in context.font_candidates])

    wrapped = "\n".join(final_lines)
    readability = _estimate_readability(visual_size, len(final_lines), fill_ratio, text_len)
    return visual_size, wrapped, {
        "visual_font_size": int(visual_size),
        "fill_ratio": float(fill_ratio),
        "readability_score": float(readability),
        "wrapped": len(final_lines) > 1,
        "baseline_before": context.baseline_font_size,
        "baseline_after": context.baseline_font_size,
        "variance_before": float(variance_before),
        "variance_after": float(variance_after),
        "fill_ratio_std": float(_std(context.fill_ratio_history)),
    }

