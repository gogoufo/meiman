import math
import os
from dataclasses import dataclass
from typing import List, Tuple, Literal, Dict, Any, Optional

import cv2
import numpy as np
from PIL import ImageFont, ImageDraw


BubbleOrientation = Literal["horizontal", "vertical", "normal"]
Point = Tuple[int, int]


@dataclass
class BubbleShape:
    """
    Optional richer bubble geometry.

    Backward compatible:
    - bbox required
    - polygon/mask optional
    """

    bbox: Tuple[int, int, int, int]
    polygon: Optional[List[Point]] = None
    mask: Optional[np.ndarray] = None


@dataclass
class LayoutConfig:
    """
    High‑level layout configuration.

    This is kept lightweight so the engine can be reused in batch mode.
    """

    # Target characters per line for Chinese text
    target_min_chars: int = 6
    target_max_chars: int = 12

    # Target fill ratio (area of text vs. usable bubble area)
    target_fill_min: float = 0.60
    target_fill_max: float = 0.85

    # Safety padding inside bubble to avoid touching borders
    padding_ratio: float = 0.15

    # Font size search space
    base_font_size: int = 22
    min_font_size: int = 8
    max_font_size: int = 28

    # Line spacing in pixels
    line_spacing: int = 2

    # Maximum layout refinement attempts
    max_attempts: int = 5

    # Center alignment penalty (visual center drift)
    center_penalty_weight: float = 300.0


@dataclass
class LayoutResult:
    lines: List[str]
    font: ImageFont.FreeTypeFont
    font_size: int
    orientation: BubbleOrientation
    score: float
    overflow: bool
    fill_ratio: float
    meta: Dict[str, Any]


def segment_text(
    text: str,
    target_min: int = 6,
    target_max: int = 12,
) -> List[str]:
    """
    Split translated Chinese text into short, natural segments.

    - Prefer splitting on strong punctuation first.
    - Aim for ~6‑12 Chinese characters per segment.
    - Avoid single‑character segments when possible.
    """

    if not text:
        return []

    text = text.strip()

    # Normalize some common punctuation variants
    strong_punct = "。！？!?…"
    weak_punct = "，、：；,."

    segments: List[str] = []
    buf: List[str] = []

    def flush_buffer(force: bool = False):
        nonlocal buf
        if not buf:
            return
        segment = "".join(buf).strip()
        if not segment:
            buf = []
            return

        # Merge very short trailing segments into previous when not forced
        if (
            not force
            and len(segment) == 1
            and segments
            and len(segments[-1]) < target_max
        ):
            segments[-1] += segment
        else:
            segments.append(segment)
        buf = []

    for ch in text:
        buf.append(ch)

        # Strong punctuation: hard break
        if ch in strong_punct:
            flush_buffer()
            continue

        # Soft break on weak punctuation if buffer is already long enough
        if ch in weak_punct and len(buf) >= target_min:
            flush_buffer()
            continue

        # Length‑based split when there is no punctuation
        if len(buf) >= target_max:
            flush_buffer()

    # Flush remaining
    flush_buffer(force=True)

    # Post‑processing: avoid single‑character segments
    if len(segments) >= 2:
        merged: List[str] = []
        for seg in segments:
            if len(seg) == 1 and merged:
                merged[-1] += seg
            else:
                merged.append(seg)
        segments = merged

    return segments


def classify_bubble(
    box: Tuple[int, int, int, int] | Dict[str, float] | Dict[str, int]
) -> BubbleOrientation:
    """
    Classify bubble orientation based on aspect ratio.

    Parameters
    ----------
    box:
        Either (x, y, w, h) or a dict containing at least width/height keys.

    Returns
    -------
    "horizontal" | "vertical" | "normal"
    """

    if isinstance(box, dict):
        w = float(
            box.get("w")
            or box.get("width")
            or (box.get("x2", 0) - box.get("x1", 0))
        )
        h = float(
            box.get("h")
            or box.get("height")
            or (box.get("y2", 0) - box.get("y1", 0))
        )
    else:
        _, _, w, h = box
        w = float(w)
        h = float(h)

    if h <= 0 or w <= 0:
        return "normal"

    ratio = w / h

    if ratio > 2.0:
        return "horizontal"
    elif ratio < 0.6:
        return "vertical"
    else:
        return "normal"


def _measure_text(text: str, font: ImageFont.FreeTypeFont, draw: ImageDraw.ImageDraw) -> Tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def _round_even(size: int) -> int:
    return int(size // 2 * 2) if size % 2 == 0 else int((size // 2) * 2 + 2)


def _resolve_shape(
    bubble_box: Tuple[int, int, int, int],
    bubble_shape: Optional[Dict[str, Any] | BubbleShape],
) -> BubbleShape:
    if bubble_shape is None:
        return BubbleShape(bbox=bubble_box)

    if isinstance(bubble_shape, BubbleShape):
        return bubble_shape

    bbox = bubble_shape.get("bbox", bubble_box)
    polygon = bubble_shape.get("polygon")
    mask = bubble_shape.get("mask")
    return BubbleShape(bbox=bbox, polygon=polygon, mask=mask)


def _line_rectangles(
    lines: List[str],
    font: ImageFont.FreeTypeFont,
    draw: ImageDraw.ImageDraw,
    bubble_box: Tuple[int, int, int, int],
    line_spacing: int,
) -> List[Tuple[int, int, int, int]]:
    """Return text line rectangles after centered placement."""
    x, y, w, h = bubble_box
    sizes = [_measure_text(line, font, draw) for line in lines]
    total_h = sum(height for _, height in sizes) + max(0, len(lines) - 1) * line_spacing
    start_y = y + max((h - total_h) // 2, 0)

    rects: List[Tuple[int, int, int, int]] = []
    cur_y = start_y
    for line, (lw, lh) in zip(lines, sizes):
        tx = x + max((w - lw) // 2, 0)
        rects.append((tx, cur_y, lw, lh))
        cur_y += lh + line_spacing
    return rects


def check_text_inside_mask(
    lines: List[str],
    font: ImageFont.FreeTypeFont,
    bubble_shape: BubbleShape,
    draw: ImageDraw.ImageDraw,
    line_spacing: int = 2,
) -> Dict[str, Any]:
    """
    Mask-priority collision check.

    Returns:
    - overflow: whether text pixels collide outside bubble shape
    - outside_ratio: ratio of text pixels outside mask/polygon
    - text_mask: binary mask of rendered text rects
    """
    x, y, w, h = bubble_shape.bbox
    if w <= 0 or h <= 0:
        return {"overflow": True, "outside_ratio": 1.0, "text_mask": None}

    # Build text rectangle mask on bubble-local canvas
    text_canvas = np.zeros((h, w), dtype=np.uint8)
    rects = _line_rectangles(lines, font, draw, bubble_shape.bbox, line_spacing)
    for rx, ry, rw, rh in rects:
        lx1 = max(0, rx - x)
        ly1 = max(0, ry - y)
        lx2 = min(w, lx1 + rw)
        ly2 = min(h, ly1 + rh)
        if lx2 > lx1 and ly2 > ly1:
            text_canvas[ly1:ly2, lx1:lx2] = 255

    # Build shape mask in bubble-local coordinates
    if bubble_shape.mask is not None:
        shape_mask = bubble_shape.mask
        if shape_mask.ndim == 3:
            shape_mask = shape_mask[:, :, 0]
        shape_mask = (shape_mask > 0).astype(np.uint8) * 255
        if shape_mask.shape != text_canvas.shape:
            shape_mask = cv2.resize(shape_mask, (w, h), interpolation=cv2.INTER_NEAREST)
    elif bubble_shape.polygon:
        shape_mask = np.zeros((h, w), dtype=np.uint8)
        pts = np.array([[(px - x), (py - y)] for px, py in bubble_shape.polygon], dtype=np.int32)
        if len(pts) >= 3:
            cv2.fillPoly(shape_mask, [pts], 255)
    else:
        shape_mask = np.ones((h, w), dtype=np.uint8) * 255

    outside = np.logical_and(text_canvas > 0, shape_mask == 0)
    text_pixels = int(np.sum(text_canvas > 0))
    outside_pixels = int(np.sum(outside))
    outside_ratio = outside_pixels / text_pixels if text_pixels > 0 else 1.0
    overflow = outside_pixels > 0

    return {
        "overflow": overflow,
        "outside_ratio": outside_ratio,
        "text_mask": text_canvas,
        "shape_mask": shape_mask,
    }


def evaluate_layout(
    lines: List[str],
    font: ImageFont.FreeTypeFont,
    bubble_box: Tuple[int, int, int, int],
    draw: ImageDraw.ImageDraw,
    bubble_shape: Optional[Dict[str, Any] | BubbleShape] = None,
    config: Optional[LayoutConfig] = None,
) -> Dict[str, Any]:
    """
    Evaluate layout quality.

    Metrics:
    - overflow: whether any line exceeds usable width/height
    - fill_ratio: text area / usable bubble area (target 60%‑85%)
    - line_balance: variance of line widths
    - line_count: number of lines

    Returns a dict with a scalar "score" (lower is better) and diagnostics.
    """

    if config is None:
        config = LayoutConfig()

    shape = _resolve_shape(bubble_box, bubble_shape)
    x, y, w, h = shape.bbox

    inner_w = max(1, int(w * (1.0 - config.padding_ratio)))
    inner_h = max(1, int(h * (1.0 - config.padding_ratio)))

    if not lines:
        return {
            "score": 1e9,
            "overflow": True,
            "fill_ratio": 0.0,
            "line_count": 0,
            "line_widths": [],
            "total_height": 0,
        }

    line_sizes = [_measure_text(line, font, draw) for line in lines]
    line_widths = [lw for lw, _ in line_sizes]
    line_heights = [lh for _, lh in line_sizes]

    total_height = sum(line_heights) + max(0, len(lines) - 1) * config.line_spacing
    max_width = max(line_widths) if line_widths else 0

    bbox_overflow = max_width > inner_w or total_height > inner_h

    # Prioritize mask collision detection if mask exists
    mask_check = check_text_inside_mask(
        lines=lines,
        font=font,
        bubble_shape=shape,
        draw=draw,
        line_spacing=config.line_spacing,
    )
    overflow = mask_check["overflow"] if shape.mask is not None else (bbox_overflow or mask_check["overflow"])

    # Use bounding rect approximated by max line width * total height
    text_area = max_width * total_height
    usable_area = inner_w * inner_h
    fill_ratio = text_area / usable_area if usable_area > 0 else 0.0

    # Visual center penalty (text visual center vs bubble center)
    rects = _line_rectangles(lines, font, draw, shape.bbox, config.line_spacing)
    if rects:
        x1 = min(r[0] for r in rects)
        y1 = min(r[1] for r in rects)
        x2 = max(r[0] + r[2] for r in rects)
        y2 = max(r[1] + r[3] for r in rects)
        txc = (x1 + x2) / 2.0
        tyc = (y1 + y2) / 2.0
    else:
        txc, tyc = x + w / 2.0, y + h / 2.0
    bxc, byc = x + w / 2.0, y + h / 2.0
    dx = abs(txc - bxc) / max(1.0, w / 2.0)
    dy = abs(tyc - byc) / max(1.0, h / 2.0)
    center_penalty = (dx + dy) / 2.0

    # Build scalar score (lower is better)
    score = 0.0

    # Heavy penalty for overflow
    if overflow:
        score += 1000.0
        # Stronger penalty when text is largely outside mask
        score += mask_check["outside_ratio"] * 1000.0

    # Penalize deviation from target fill band
    if fill_ratio <= 0:
        score += 500.0
    else:
        if fill_ratio < config.target_fill_min:
            score += (config.target_fill_min - fill_ratio) * 400.0
        elif fill_ratio > config.target_fill_max:
            score += (fill_ratio - config.target_fill_max) * 400.0

    # Penalize too many lines (dense vertical stacking)
    score += max(0, len(lines) - 5) * 20.0

    # Penalize line width imbalance
    if len(line_widths) >= 2:
        mean_w = sum(line_widths) / len(line_widths)
        var = sum((w_ - mean_w) ** 2 for w_ in line_widths) / len(line_widths)
        std = math.sqrt(var)
        # Normalize by mean width to be scale‑independent
        if mean_w > 0:
            imbalance = std / mean_w
            score += imbalance * 200.0

    # Avoid single‑character lines
    for line in lines:
        if len(line) == 1:
            score += 50.0

    # Penalize poor visual centering
    score += center_penalty * config.center_penalty_weight

    return {
        "score": score,
        "overflow": overflow,
        "bbox_overflow": bbox_overflow,
        "fill_ratio": fill_ratio,
        "line_count": len(lines),
        "line_widths": line_widths,
        "total_height": total_height,
        "center_penalty": center_penalty,
        "outside_ratio": mask_check["outside_ratio"],
        "line_rects": rects,
    }


def _load_font(font_path: Optional[str], size: int) -> ImageFont.FreeTypeFont:
    preferred = [
        font_path,
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf",
        "/usr/share/fonts/truetype/noto/NotoSansCJKsc-Regular.otf",
        "/usr/share/fonts/opentype/source-han-sans/SourceHanSansSC-Regular.otf",
        "/usr/share/fonts/truetype/source-han-sans/SourceHanSansSC-Regular.otf",
    ]
    tried = []
    for path in preferred:
        if not path:
            continue
        tried.append(path)
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size, encoding="utf-8")
            except Exception:
                continue
    raise RuntimeError(
        "No valid CJK font found for Chinese rendering. "
        f"Tried: {tried}. Please install Noto Sans CJK SC or Source Han Sans SC."
    )


def _layout_with_font_size(
    text: str,
    bubble_box: Tuple[int, int, int, int],
    bubble_shape: Optional[Dict[str, Any] | BubbleShape],
    font_path: Optional[str],
    font_size: int,
    draw: ImageDraw.ImageDraw,
    config: Optional[LayoutConfig] = None,
) -> Tuple[List[str], ImageFont.FreeTypeFont, Dict[str, Any]]:
    if config is None:
        config = LayoutConfig()

    shape = _resolve_shape(bubble_box, bubble_shape)
    x, y, w, h = shape.bbox

    inner_w = max(1, int(w * (1.0 - config.padding_ratio)))
    inner_h = max(1, int(h * (1.0 - config.padding_ratio)))

    font = _load_font(font_path, font_size)

    # Segment text into natural pieces, then rewrap within width
    segments = segment_text(
        text,
        target_min=config.target_min_chars,
        target_max=config.target_max_chars,
    )

    lines: List[str] = []
    for seg in segments:
        if not seg:
            continue

        buf = ""
        for ch in seg:
            candidate = buf + ch
            w_candidate, _ = _measure_text(candidate, font, draw)
            if w_candidate <= inner_w:
                buf = candidate
            else:
                if buf:
                    lines.append(buf)
                buf = ch
        if buf:
            lines.append(buf)

    # Fallback if segmentation produced nothing
    if not lines:
        lines = [text]

    metrics = evaluate_layout(
        lines,
        font,
        bubble_box,
        draw,
        bubble_shape=shape,
        config=config,
    )
    return lines, font, metrics


def layout_engine(
    text: str,
    bubble_box: Tuple[int, int, int, int],
    draw: ImageDraw.ImageDraw,
    font_path: Optional[str],
    bubble_shape: Optional[Dict[str, Any] | BubbleShape] = None,
    config: Optional[LayoutConfig] = None,
) -> LayoutResult:
    """
    Single pass layout attempt:

    - Choose a base font size based on config and bubble size.
    - Wrap text to lines.
    - Evaluate with `evaluate_layout`.
    - Center lines logically (y‑alignment is handled by caller when drawing).
    """

    if config is None:
        config = LayoutConfig()

    _, _, w, h = bubble_box

    effective_max = min(config.max_font_size, int(h))
    effective_min = max(config.min_font_size, 4)
    base = min(config.base_font_size, effective_max)
    base = max(base, effective_min)
    base = _round_even(base)

    lines, font, metrics = _layout_with_font_size(
        text=text,
        bubble_box=bubble_box,
        bubble_shape=bubble_shape,
        font_path=font_path,
        font_size=base,
        draw=draw,
        config=config,
    )

    orientation = classify_bubble(bubble_box)

    return LayoutResult(
        lines=lines,
        font=font,
        font_size=font.size if hasattr(font, "size") else base,
        orientation=orientation,
        score=metrics["score"],
        overflow=metrics["overflow"],
        fill_ratio=metrics["fill_ratio"],
        meta=metrics,
    )


def score_and_refine(
    text: str,
    bubble_box: Tuple[int, int, int, int],
    draw: ImageDraw.ImageDraw,
    font_path: Optional[str],
    bubble_shape: Optional[Dict[str, Any] | BubbleShape] = None,
    config: Optional[LayoutConfig] = None,
) -> LayoutResult:
    """
    Simulate multiple layout attempts and automatically refine:

    for i in range(config.max_attempts):
        generate layout
        evaluate layout
        adjust font size
        retry

    Returns the best‑scoring `LayoutResult`.
    """

    if config is None:
        config = LayoutConfig()

    _, _, w, h = bubble_box
    shape = _resolve_shape(bubble_box, bubble_shape)
    orientation = classify_bubble(shape.bbox)

    effective_max = min(config.max_font_size, int(h))
    effective_min = max(config.min_font_size, 4)
    base = min(config.base_font_size, effective_max)
    base = max(base, effective_min)
    base = _round_even(base)

    # Orientation‑aware starting size
    if orientation == "vertical":
        current_size = max(effective_min, int(base * 0.85))
    elif orientation == "horizontal":
        current_size = min(effective_max, int(base * 1.1))
    else:
        current_size = base

    best_result: Optional[LayoutResult] = None

    for _ in range(config.max_attempts):
        current_size = max(effective_min, min(effective_max, _round_even(current_size)))

        lines, font, metrics = _layout_with_font_size(
            text=text,
            bubble_box=bubble_box,
            bubble_shape=shape,
            font_path=font_path,
            font_size=current_size,
            draw=draw,
            config=config,
        )

        result = LayoutResult(
            lines=lines,
            font=font,
            font_size=font.size if hasattr(font, "size") else current_size,
            orientation=orientation,
            score=metrics["score"],
            overflow=metrics["overflow"],
            fill_ratio=metrics["fill_ratio"],
            meta=metrics,
        )

        if best_result is None or result.score < best_result.score:
            best_result = result

        # Early exit if layout is within target band and not overflowing
        if (
            not result.overflow
            and config.target_fill_min <= result.fill_ratio <= config.target_fill_max
        ):
            break

        # Adjust font size based on fill ratio and overflow
        overflow_severity = result.meta.get("outside_ratio", 0.0)
        high_overfill = result.fill_ratio - config.target_fill_max
        low_fill = config.target_fill_min - result.fill_ratio

        # Dynamic severity-aware refinement
        if result.overflow:
            if overflow_severity >= 0.20 or high_overfill > 0.25:
                # Severe overflow: aggressively shrink
                current_size = max(effective_min, int(current_size * 0.72))
            else:
                # Minor overflow: slightly shrink
                current_size = max(effective_min, int(current_size * 0.90))
        elif result.fill_ratio < config.target_fill_min:
            if low_fill > 0.25:
                # Very empty: aggressively enlarge
                current_size = min(effective_max, int(current_size * 1.22))
            elif low_fill > 0.10:
                current_size = min(effective_max, int(current_size * 1.12))
            else:
                # Near target: small adjustment
                current_size = min(effective_max, int(current_size * 1.05))
        elif result.fill_ratio > config.target_fill_max:
            if high_overfill > 0.15:
                current_size = max(effective_min, int(current_size * 0.82))
            else:
                current_size = max(effective_min, int(current_size * 0.95))
        else:
            # Near target band: keep tiny centering optimization wiggle room
            if result.meta.get("center_penalty", 0.0) > 0.12:
                current_size = max(effective_min, int(current_size * 0.98))
            else:
                current_size = current_size

    # Fallback in case everything failed
    if best_result is None:
        _, font, _ = _layout_with_font_size(
            text=text,
            bubble_box=bubble_box,
            bubble_shape=shape,
            font_path=font_path,
            font_size=effective_min,
            draw=draw,
            config=config,
        )
        best_result = LayoutResult(
            lines=[text],
            font=font,
            font_size=font.size if hasattr(font, "size") else effective_min,
            orientation=orientation,
            score=1e9,
            overflow=True,
            fill_ratio=0.0,
            meta={},
        )

    return best_result

