from __future__ import annotations

from typing import Any, List, Optional

import numpy as np

from .base import BBox, BaseDetector
from .paddle_cpu_env import apply_paddle_cpu_fallback_env

_det_only_engine: Optional[Any] = None


def _rect_from_quad(quad) -> BBox:
    x_coords = [p[0] for p in quad]
    y_coords = [p[1] for p in quad]
    x1, y1 = int(min(x_coords)), int(min(y_coords))
    x2, y2 = int(max(x_coords)), int(max(y_coords))
    return BBox(x=x1, y=y1, w=max(1, x2 - x1), h=max(1, y2 - y1))


def _get_paddle_det_engine():
    global _det_only_engine
    if _det_only_engine is None:
        apply_paddle_cpu_fallback_env()
        from paddleocr import PaddleOCR

        # CPU-only：与全页 OCR 一致；hybrid 下作为 CTD 的 recall 对照 / 补漏，不假设更快或更强。
        _det_only_engine = PaddleOCR(use_gpu=False, lang="en", use_angle_cls=False)
    return _det_only_engine


class PaddleDetector(BaseDetector):
    """PaddleOCR 检测头封装（仅 bbox）。始终 CPU，用于与 CTD 并行对比或补召回。"""

    def detect(self, image_bgr: np.ndarray) -> List[BBox]:
        ocr = _get_paddle_det_engine()
        # det-only mode; keep the detector fully decoupled from recognition.
        result = ocr.ocr(image_bgr, det=True, rec=False, cls=False)
        if not result or not result[0]:
            return []
        boxes: List[BBox] = []
        for quad in result[0]:
            try:
                boxes.append(_rect_from_quad(quad))
            except Exception:
                continue
        return boxes
