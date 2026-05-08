"""
Pillow 中文气泡写回：换行、字号自适应、区域内居中。

升级为 layout_engine 驱动：动态字号、自动换行、高填充率与居中绘制。
"""

from __future__ import annotations

import logging
import os
from typing import List, Sequence, Tuple, Union

from PIL import Image, ImageDraw, ImageFont

from pipeline.layout_engine import PageLayoutContext, compute_visual_font_size

MIN_FONT_SIZE = 8

RegionBBox = Union[Sequence[int], Tuple[int, int, int, int]]
logger = logging.getLogger(__name__)


def load_font(font_path: str | None, size: int) -> ImageFont.FreeTypeFont:
    """加载字体：与 3.0写入中文_pillow.load_font 相同候选与报错逻辑。"""
    candidates = [
        font_path,
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf",
        "/usr/share/fonts/truetype/noto/NotoSansCJKsc-Regular.otf",
        "/usr/share/fonts/opentype/source-han-sans/SourceHanSansSC-Regular.otf",
        "/usr/share/fonts/truetype/source-han-sans/SourceHanSansSC-Regular.otf",
    ]
    tried: List[str] = []
    for path in candidates:
        if not path:
            continue
        tried.append(path)
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size, encoding="utf-8")
            except (OSError, IOError, TypeError):
                continue
    raise RuntimeError(
        "未找到可用中文字体（Noto Sans CJK SC / Source Han Sans SC）。"
        f"已尝试: {tried}"
    )


def measure_text(text: str, font: ImageFont.FreeTypeFont, draw: ImageDraw.ImageDraw) -> Tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def draw_centered_text(
    draw: ImageDraw.ImageDraw,
    bbox: Tuple[int, int, int, int],
    lines: List[str],
    font: ImageFont.FreeTypeFont,
    fill: Tuple[int, int, int] = (0, 0, 0),
    line_spacing: int = 2,
) -> None:
    x, y, w, h = bbox
    line_sizes = [measure_text(line, font, draw) for line in lines]
    total_height = sum(height for _, height in line_sizes) + max(0, len(lines) - 1) * line_spacing
    start_y = y + max((h - total_height) // 2, 0)

    for line, (line_width, line_height) in zip(lines, line_sizes):
        text_x = x + max((w - line_width) // 2, 0)
        draw.text((text_x, start_y), line, font=font, fill=fill)
        start_y += line_height + line_spacing


def render_text_to_region(
    image: Image.Image,
    text: str,
    region_bbox: RegionBBox,
    font_path: str,
    context: PageLayoutContext | None = None,
) -> Image.Image:
    """
    在矩形区域内绘制中文：自动换行、字号自适应、水平与垂直居中。

    Parameters
    ----------
    image :
        PIL 图像，原地绘制（与现有脚本一致）。
    text :
        中文（或其它由该字体支持的）文本。
    region_bbox :
        [x, y, w, h]，与 JSON bbox 一致。
    font_path :
        主字体路径，与 3.0 脚本相同。

    Returns
    -------
    传入的 image（便于链式调用）。
    """
    body = (text or "").strip()
    if not body:
        return image

    if len(region_bbox) != 4:
        return image

    x, y, w, h = (int(region_bbox[0]), int(region_bbox[1]), int(region_bbox[2]), int(region_bbox[3]))
    if w <= 0 or h <= 0:
        return image

    draw = ImageDraw.Draw(image)
    box_xyxy = (x, y, x + w, y + h)
    if context is None:
        context = PageLayoutContext(page_key=str(id(image)))
    font_size, wrapped_text, layout_debug = compute_visual_font_size(
        body,
        box_xyxy,
        font_path,
        context=context,
    )
    lines = [ln for ln in wrapped_text.splitlines() if ln.strip()]
    if not lines:
        font_size = MIN_FONT_SIZE
        lines = ["..."]

    font = load_font(font_path, int(font_size))
    line_spacing = max(1, int(round(int(font_size) * 0.2)))
    draw_centered_text(draw, (x, y, w, h), lines, font, line_spacing=line_spacing)

    logger.info(
        "RenderDebug box=%sx%s text_raw=%r font_size=%d visual_font_size=%d fill_ratio=%.4f readability_score=%.4f baseline_before=%s baseline_after=%s variance_before=%.4f variance_after=%.4f fill_ratio_std=%.4f wrapped=%s",
        w,
        h,
        body,
        int(font_size),
        int(layout_debug.get("visual_font_size", int(font_size))),
        float(layout_debug.get("fill_ratio", 0.0)),
        float(layout_debug.get("readability_score", 0.0)),
        layout_debug.get("baseline_before"),
        layout_debug.get("baseline_after"),
        float(layout_debug.get("variance_before", 0.0)),
        float(layout_debug.get("variance_after", 0.0)),
        float(layout_debug.get("fill_ratio_std", 0.0)),
        bool(layout_debug.get("wrapped", len(lines) > 1)),
    )
    return image
