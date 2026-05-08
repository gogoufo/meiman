from typing import Any, Dict, List, Optional, Tuple

import json
import logging
from pathlib import Path

import cv2
import numpy as np

from pipeline.detectors.factory import create_detector
from pipeline.detectors.paddle_cpu_env import apply_paddle_cpu_fallback_env
from pipeline.text_merge import merge_ocr_boxes
from pipeline.text_normalizer import normalize_repetition


_ocr_instance: Optional[Any] = None
logger = logging.getLogger(__name__)


def _rect_from_quad(quad) -> Tuple[int, int, int, int]:
    x_coords = [p[0] for p in quad]
    y_coords = [p[1] for p in quad]
    x1, y1 = int(min(x_coords)), int(min(y_coords))
    x2, y2 = int(max(x_coords)), int(max(y_coords))
    return x1, y1, max(1, x2 - x1), max(1, y2 - y1)


def get_ocr_engine():
    global _ocr_instance
    if _ocr_instance is None:
        apply_paddle_cpu_fallback_env()
        from paddleocr import PaddleOCR

        # PaddleOCR 全页识别：仅 CPU（无 CUDA 前提）；与 CTD 检测实验并存。
        _ocr_instance = PaddleOCR(use_gpu=False, lang="en", use_angle_cls=True)
    return _ocr_instance


def run_ocr_lines(img_path: str) -> List[Dict[str, Any]]:
    """
    对图片执行 OCR，并返回统一结构：
    [
      {
        "text": "...",
        "bbox": [x, y, w, h],
        "confidence": 0.95
      }
    ]
    """
    ocr = get_ocr_engine()
    ocr_result = ocr.ocr(img_path, cls=True)
    raw_lines: List[Dict[str, Any]] = []

    if not ocr_result or not ocr_result[0]:
        return []

    for line in ocr_result[0]:
        quad = line[0]
        text = ""
        confidence: Optional[float] = None
        try:
            text = (line[1][0] or "").strip()
            confidence = float(line[1][1])
        except Exception:
            text = ""
            confidence = None

        if not text:
            continue

        raw_text = text
        text = normalize_repetition(text)
        logger.info("OCR原文: %s | 清洗后: %s", raw_text, text)

        x, y, w, h = _rect_from_quad(quad)
        raw_lines.append(
            {
                "text": text,
                "bbox": [x, y, w, h],
                "confidence": confidence if confidence is not None else 0.0,
            }
        )

    # OCR -> merge_ocr_boxes -> text_normalizer
    merged_lines = merge_ocr_boxes(raw_lines)
    lines: List[Dict[str, Any]] = []
    for ln in merged_lines:
        raw_text = str(ln.get("text", ""))
        norm_text = normalize_repetition(raw_text)
        logger.info("OCR原文: %s | 清洗后: %s", raw_text, norm_text)
        item = dict(ln)
        item["text"] = norm_text
        lines.append(item)
    return lines


def _paddle_subimage_to_global_lines(
    ocr: Any,
    crop_bgr: np.ndarray,
    offset_x: int,
    offset_y: int,
) -> List[Dict[str, Any]]:
    """Run Paddle **det+rec** on a crop; map boxes to full-image xywh."""
    out: List[Dict[str, Any]] = []
    if crop_bgr is None or crop_bgr.size == 0:
        return out
    try:
        sub = ocr.ocr(crop_bgr, det=True, rec=True, cls=True)
    except Exception as e:
        logger.warning("Paddle regional det+rec failed: %s", e)
        return out
    if not sub or not sub[0]:
        return out
    for line in sub[0]:
        quad = line[0]
        try:
            text = (line[1][0] or "").strip()
            confidence = float(line[1][1])
        except Exception:
            continue
        if not text:
            continue
        lx, ly, lw, lh = _rect_from_quad(quad)
        out.append(
            {
                "text": normalize_repetition(text),
                "bbox": [lx + offset_x, ly + offset_y, lw, lh],
                "confidence": confidence,
            }
        )
    return out


def run_ocr_lines_ctd_then_paddle_rec(img_path: str) -> List[Dict[str, Any]]:
    """
    CTD proposes text **blocks / line polygons**; PaddleOCR only **recognizes** per CTD line crop.

    - When CTD provides ``lines`` polygons: crop each polygon's axis-aligned bbox → ``ocr(..., det=False, rec=True)``.
    - When a block has no lines: crop the block ``xyxy`` (with padding) → **regional** ``det+rec`` inside ROI
      (still **no full-page** Paddle detection).

    Output format matches ``run_ocr_lines`` (merge + normalization).
    """
    from pipeline.detectors.ctd_detector import get_ctd_text_blocks

    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        raise RuntimeError(f"cv2 无法读取图片: {img_path}")
    im_h, im_w = img_bgr.shape[:2]
    blk_list = get_ctd_text_blocks(img_bgr)
    logger.info("OCR[ctd→paddle_rec] CTD TextBlocks=%d %s", len(blk_list), img_path)

    ocr = get_ocr_engine()
    raw_lines: List[Dict[str, Any]] = []

    for blk in blk_list:
        lines_polys = getattr(blk, "lines", None) or []
        if lines_polys and len(lines_polys) > 0:
            for poly in lines_polys:
                pts = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
                if pts.shape[0] < 2:
                    continue
                pad = 2
                x1 = int(np.clip(np.floor(pts[:, 0].min()) - pad, 0, im_w - 1))
                y1 = int(np.clip(np.floor(pts[:, 1].min()) - pad, 0, im_h - 1))
                x2 = int(np.clip(np.ceil(pts[:, 0].max()) + pad, 0, im_w))
                y2 = int(np.clip(np.ceil(pts[:, 1].max()) + pad, 0, im_h))
                if x2 <= x1 or y2 <= y1:
                    continue
                crop = img_bgr[y1:y2, x1:x2]
                if crop.size == 0 or crop.shape[0] < 8 or crop.shape[1] < 8:
                    continue
                try:
                    rec_out = ocr.ocr(crop, det=False, rec=True, cls=True)
                except Exception as e:
                    logger.warning("Paddle rec-only on CTD line crop failed: %s", e)
                    continue
                if not rec_out or not rec_out[0]:
                    continue
                batch_recs = rec_out[0]
                if not batch_recs:
                    continue
                rec_tuple = batch_recs[0]
                try:
                    text = (rec_tuple[0] or "").strip()
                    confidence = float(rec_tuple[1])
                except Exception:
                    continue
                if not text:
                    continue
                raw_text = text
                text = normalize_repetition(text)
                logger.info("OCR原文(CTD行): %s | 清洗后: %s", raw_text, text)
                raw_lines.append(
                    {
                        "text": text,
                        "bbox": [x1, y1, max(1, x2 - x1), max(1, y2 - y1)],
                        "confidence": confidence,
                    }
                )
        else:
            bx1, by1, bx2, by2 = [int(v) for v in blk.xyxy[:4]]
            pad = max(4, int(0.02 * max(bx2 - bx1, by2 - by1)))
            ox1 = max(0, bx1 - pad)
            oy1 = max(0, by1 - pad)
            ox2 = min(im_w, bx2 + pad)
            oy2 = min(im_h, by2 + pad)
            crop = img_bgr[oy1:oy2, ox1:ox2]
            if crop.size == 0 or crop.shape[0] < 12 or crop.shape[1] < 12:
                continue
            raw_lines.extend(_paddle_subimage_to_global_lines(ocr, crop, ox1, oy1))

    merged_lines = merge_ocr_boxes(raw_lines)
    lines: List[Dict[str, Any]] = []
    for ln in merged_lines:
        raw_text = str(ln.get("text", ""))
        norm_text = normalize_repetition(raw_text)
        logger.info("OCR原文: %s | 清洗后: %s", raw_text, norm_text)
        item = dict(ln)
        item["text"] = norm_text
        lines.append(item)
    logger.info("OCR[ctd→paddle_rec] 输出行数（合并后）: %d", len(lines))
    return lines


def detect_bboxes_for_image(
    img_path: str,
    detector: str = "paddle",
) -> Dict[str, List[List[int]]]:
    """
    Run detector(s) in bbox-only mode for side-by-side experiments (no fusion).

    Semantics
    ---------
    - **CTD** is the primary comic-oriented detector signal.
    - **Paddle** is CPU-only and serves as recall backup / comparison, not a speed or quality assumption.
    - **hybrid** runs both in parallel for eval JSON only; order (CTD then Paddle) fixes ``utils`` import
      collision and does not imply performance ranking.

    Returns
    -------
    {
      "paddle": [[x,y,w,h], ...],   # present for paddle/hybrid
      "ctd": [[x,y,w,h], ...],      # present for ctd/hybrid
    }
    """
    mode = (detector or "paddle").strip().lower()
    if mode not in {"paddle", "ctd", "hybrid"}:
        raise ValueError(f"Unsupported detector mode: {detector}")

    image = cv2.imread(img_path)
    if image is None:
        raise RuntimeError(f"cv2 无法读取图片（detector）: {img_path}")

    out: Dict[str, List[List[int]]] = {}
    # CTD first (primary); Paddle second (CPU-only recall / eval). Also avoids PaddleOCR stealing ``utils`` before CTD.
    if mode in {"ctd", "hybrid"}:
        ctd_det = create_detector("ctd")
        ctd_boxes = [b.as_xywh() for b in ctd_det.detect(image)]
        out["ctd"] = ctd_boxes
        logger.info(
            "Detector[CTD] mode=%s boxes=%d (comic-text-detector TextDetector, bbox-only sidecar)",
            mode,
            len(ctd_boxes),
        )
    if mode in {"paddle", "hybrid"}:
        paddle_det = create_detector("paddle")
        paddle_boxes = [b.as_xywh() for b in paddle_det.detect(image)]
        out["paddle"] = paddle_boxes
        logger.info(
            "Detector[Paddle] mode=%s boxes=%d (PaddleOCR det-only, CPU fallback, bbox-only sidecar)",
            mode,
            len(paddle_boxes),
        )
    return out


def build_detector_eval_stats(
    img_w: int,
    img_h: int,
    detector_boxes: Dict[str, List[List[int]]],
    *,
    detector_mode: str = "paddle",
) -> Dict[str, Any]:
    """
    Lightweight detector eval output (no IoU merge/fusion).

    ``detector_boxes`` keys indicate which sidecar detectors actually ran (``ctd`` / ``paddle``).
    """
    page_area = max(1, int(img_w) * int(img_h))
    detectors: Dict[str, Dict[str, Any]] = {}
    for name, boxes in detector_boxes.items():
        coverage_area = 0
        for b in boxes:
            if not isinstance(b, list) or len(b) != 4:
                continue
            try:
                w = max(1, int(b[2]))
                h = max(1, int(b[3]))
            except Exception:
                continue
            coverage_area += (w * h)
        coverage_ratio = min(1.0, coverage_area / float(page_area))
        detectors[name] = {
            "total_boxes": len(boxes),
            "bbox_count": len(boxes),
            "recall_proxy": round(coverage_ratio, 6),
            "miss_indicator": len(boxes) == 0,
        }
    bbox_counts = {str(k): len(v) for k, v in detector_boxes.items()}
    return {
        "image_size": {"width": int(img_w), "height": int(img_h)},
        "detector_mode": (detector_mode or "paddle").strip().lower(),
        "pipelines_ran": {
            "ctd_bbox_sidecar": "ctd" in detector_boxes,
            "paddle_bbox_sidecar": "paddle" in detector_boxes,
        },
        "bbox_counts": bbox_counts,
        "main_ocr_note": (
            "Field ``text_region_detector`` (set by main_pipeline) indicates OCR line source: "
            "``paddle`` = full-page det+rec; ``ctd`` = CTD text regions + Paddle recognition. "
            "``detectors`` below are optional sidecar bbox runs for eval only."
        ),
        "detectors": detectors,
    }


def aggregate_detector_eval_pages(json_root: Path) -> Dict[str, Any]:
    """
    Summarize all ``*.detector_eval.json`` under ``json_root`` (recursive).
    Used by batch_pipeline after ``--detector ctd|hybrid`` runs.
    """
    if not json_root.is_dir():
        return {"error": "json_root_missing", "path": str(json_root)}

    paths = sorted(json_root.rglob("*.detector_eval.json"))
    agg_ctd: List[int] = []
    agg_paddle: List[int] = []
    pages_ctd_empty = 0
    pages_paddle_empty = 0
    modes: Dict[str, int] = {}

    for p in paths:
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        mode = str(data.get("detector_mode", "")).strip().lower()
        if mode:
            modes[mode] = modes.get(mode, 0) + 1
        bc = data.get("bbox_counts") or {}
        if isinstance(bc, dict):
            if "ctd" in bc:
                n = int(bc["ctd"])
                agg_ctd.append(n)
                if n == 0:
                    pages_ctd_empty += 1
            if "paddle" in bc:
                n = int(bc["paddle"])
                agg_paddle.append(n)
                if n == 0:
                    pages_paddle_empty += 1

    def _avg(xs: List[int]) -> float:
        return round(sum(xs) / len(xs), 6) if xs else 0.0

    return {
        "eval_files_found": len(paths),
        "detector_mode_histogram": modes,
        "ctd": {
            "pages_with_counts": len(agg_ctd),
            "avg_boxes_per_page": _avg(agg_ctd),
            "pages_reported_zero_boxes": pages_ctd_empty,
        },
        "paddle": {
            "pages_with_counts": len(agg_paddle),
            "avg_boxes_per_page": _avg(agg_paddle),
            "pages_reported_zero_boxes": pages_paddle_empty,
        },
    }
