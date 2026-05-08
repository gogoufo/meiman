"""
单页闭环编排：OCR → 气泡分组 → crop → Qwen → 擦除 → 中文写回 → 保存 JSON / 成图。

业务逻辑分别在 core.* 与 pipeline.*；本文件只做流程与日志。
"""

from __future__ import annotations

import importlib.util
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from PIL import Image

from core.bubble_detector import group_and_build_regions
from core.ocr_engine import (
    build_detector_eval_stats,
    detect_bboxes_for_image,
    run_ocr_lines,
    run_ocr_lines_ctd_then_paddle_rec,
)
from core.renderer import render_text_to_region
from pipeline.layout_engine import PageLayoutContext, finalize_page_layout

from pipeline.bbox_inpaint_filter import (
    apply_skip_inpaint_overlay_flag,
    annotate_bubble_inpaint_policy,
)
from pipeline.ocr_filter import filter_ocr_lines_for_bubbles, lines_for_json_blob
from pipeline.qwen_translate_erase import (
    erase_bubble_bboxes_inplace,
    normalize_paragraph,
    qwen_translate_paragraph,
    qwen_vl_recognize_and_translate,
)

logger = logging.getLogger(__name__)


class PagePipelineError(Exception):
    """单页流水线失败，携带失败阶段（供 batch 记录 failure_stage）。"""

    __slots__ = ("stage",)

    def __init__(self, stage: str, message: str):
        self.stage = stage
        super().__init__(message)


@dataclass
class PagePipelineResult:
    """单页运行产物路径与结构化结果（便于脚本或测试断言）。"""

    image_path: str
    json_path: str
    final_image_path: str
    bubbles: List[Dict[str, Any]]


def _save_final_image_exact_size(
    pil_img: Image.Image,
    output_image: Path,
    source_w: int,
    source_h: int,
) -> None:
    """
    最终落盘兜底：
    1) 禁止任何调试拼接/分屏画布误写入
    2) 强制输出尺寸与原图一致
    """
    rgb_arr = np.asarray(pil_img)
    if rgb_arr.ndim != 3 or rgb_arr.shape[2] != 3:
        raise RuntimeError(f"最终图像通道异常: shape={rgb_arr.shape}")

    out_h, out_w = int(rgb_arr.shape[0]), int(rgb_arr.shape[1])
    if out_w != int(source_w) or out_h != int(source_h):
        raise RuntimeError(
            f"最终图像尺寸异常: got={out_w}x{out_h}, expected={source_w}x{source_h}"
        )

    bgr_arr = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)
    ok = cv2.imwrite(str(output_image), bgr_arr)
    if not ok:
        raise RuntimeError(f"写入最终图片失败: {output_image}")


def _load_find_font() -> str:
    """复用 3.0写入中文_pillow.find_font()，不复制字体探测逻辑。"""
    root = Path(__file__).resolve().parent
    mod_path = root / "3.0写入中文_pillow.py"
    spec = importlib.util.spec_from_file_location("manhua_pillow_write", mod_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载字体模块: {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    font_path = mod.find_font()
    if not font_path:
        raise RuntimeError("未找到可用中文字体，请安装 Noto / 文泉驿等（见 3.0写入中文_pillow.FONT_PATHS）")
    return font_path


def run_page_pipeline(
    image_path: str | Path,
    *,
    output_dir: str | Path | None = None,
    output_json: str | Path | None = None,
    output_image: str | Path | None = None,
    preserve_original_image: bool = False,
    render_on_skip_inpaint: bool = False,
    detector: str = "paddle",
    detector_eval_json: str | Path | None = None,
    text_region_detector: str = "paddle",
) -> PagePipelineResult:
    """
    单图端到端流程。

    Parameters
    ----------
    image_path :
        输入漫画页路径。
    output_dir :
        默认输出目录（默认 ``output/pipeline``）。在仅指定目录时写入 ``{stem}.json`` 与 ``{stem}_final.{ext}``。
    output_json / output_image :
        显式指定时可覆盖默认 JSON / 成图路径。
    preserve_original_image :
        为 True 时整页保留原图语义：不擦除、不调用翻译、不叠中文（每张气泡 ``render_policy=SKIP_ALL``）。
    render_on_skip_inpaint :
        为 True 时，将 ``SKIP_INPAINT_RENDER`` 提升为叠字模式（``SKIP_INPAINT_RENDER_OVERLAY``），仍不擦除。
    detector :
        检测器模式：``paddle`` / ``ctd`` / ``hybrid``。仅用于 bbox 实验统计，不影响当前翻译/擦写语义。
    detector_eval_json :
        可选 detector 评估输出 JSON 路径；不提供时按 ``{stem}_detector_eval.json`` 自动写到输出目录。
    text_region_detector :
        ``paddle``：全图 PaddleOCR 检测+识别（默认）。
        ``ctd``：CTD 定文字区 + 每区 Paddle 识别（无全图 Paddle 检测）；分组 / Qwen / 渲染逻辑不变。
    """
    image_path = Path(image_path).resolve()
    if not image_path.is_file():
        raise PagePipelineError("ocr", f"找不到输入图片: {image_path}")

    if output_dir is None:
        output_dir = Path(__file__).resolve().parent / "output" / "pipeline"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    stem = image_path.stem
    suffix = image_path.suffix.lower()
    if suffix not in (".jpg", ".jpeg", ".png", ".webp"):
        suffix = ".png"

    if output_json is None:
        output_json = output_dir / f"{stem}.json"
    else:
        output_json = Path(output_json)
        output_json.parent.mkdir(parents=True, exist_ok=True)

    if output_image is None:
        output_image = output_dir / f"{stem}_final{suffix}"
    else:
        output_image = Path(output_image)
        output_image.parent.mkdir(parents=True, exist_ok=True)

    if detector_eval_json is None:
        detector_eval_json = output_dir / f"{stem}_detector_eval.json"
    else:
        detector_eval_json = Path(detector_eval_json)
        detector_eval_json.parent.mkdir(parents=True, exist_ok=True)

    logger.info("输入: %s", image_path)
    logger.info("JSON 输出: %s", output_json)
    logger.info("成图输出: %s", output_image)

    try:
        det_mode = (detector or "paddle").strip().lower()
        if det_mode != "paddle":
            # This project no longer wants to use CTD.
            logger.warning("CTD disabled in this project: forcing detector=paddle (was %s)", det_mode)
            det_mode = "paddle"

        tr_mode = (text_region_detector or "paddle").strip().lower()
        if tr_mode != "paddle":
            # This project no longer wants to use CTD OCR.
            logger.warning(
                "CTD OCR disabled in this project: forcing text_region_detector=paddle (was %s)",
                tr_mode,
            )
            tr_mode = "paddle"

        img_bgr = cv2.imread(str(image_path))
        if img_bgr is None:
            raise RuntimeError(f"cv2 无法读取图片: {image_path}")

        img_h, img_w = img_bgr.shape[:2]
        logger.info("图像尺寸: %dx%d", img_w, img_h)

        try:
            detector_boxes = detect_bboxes_for_image(str(image_path), detector=det_mode)
            detector_eval = build_detector_eval_stats(
                img_w, img_h, detector_boxes, detector_mode=detector
            )
            detector_eval["text_region_detector"] = tr_mode
            with open(detector_eval_json, "w", encoding="utf-8") as f:
                json.dump(detector_eval, f, ensure_ascii=False, indent=2)
            logger.info(
                "Detector 评估已保存: %s mode=%s ran=%s counts=%s",
                detector_eval_json,
                detector_eval.get("detector_mode"),
                detector_eval.get("pipelines_ran"),
                detector_eval.get("bbox_counts"),
            )
        except Exception as det_e:
            if det_mode in ("ctd", "hybrid"):
                raise PagePipelineError("detector", str(det_e)) from det_e
            logger.warning("Detector 实验输出失败（已忽略）: %s", det_e)

        logger.info("步骤 1/6: OCR … (text_region_detector=%s)", tr_mode)
        if tr_mode == "ctd":
            ocr_lines = run_ocr_lines_ctd_then_paddle_rec(str(image_path))
        else:
            ocr_lines = run_ocr_lines(str(image_path))
        logger.info("OCR 行数（原始）: %d", len(ocr_lines))

        filtered = filter_ocr_lines_for_bubbles(ocr_lines)
        logger.info("OCR 行数（对话过滤后）: %d", len(filtered))
    except PagePipelineError:
        raise
    except Exception as e:
        raise PagePipelineError("ocr", str(e)) from e

    try:
        logger.info("步骤 2/6: 气泡分组与 crop 区域 …")
        regions = group_and_build_regions(filtered, image_w=img_w, image_h=img_h)
        logger.info("气泡数: %d", len(regions))
    except PagePipelineError:
        raise
    except Exception as e:
        raise PagePipelineError("bubble", str(e)) from e

    try:
        logger.info("步骤 3/6: Qwen 翻译（crop → VL，空则文本 API 兜底）…")
        results: List[Dict[str, Any]] = []
        for bi, reg in enumerate(regions):
            bubble_bbox = reg["bubble_bbox"]
            grouped_lines = reg["grouped_lines"]
            crop_region = reg["crop_region"]
            lines_text = [str(ln.get("text", "")) for ln in grouped_lines]
            paragraph = normalize_paragraph(lines_text)
            if not paragraph:
                logger.info("  [气泡 %d] 跳过（无有效段落）", bi + 1)
                continue

            lines_blob = lines_for_json_blob(grouped_lines)
            bubble_item: Dict[str, Any] = {
                "bbox": [int(bubble_bbox[0]), int(bubble_bbox[1]), int(bubble_bbox[2]), int(bubble_bbox[3])],
                "lines": lines_blob,
            }
            annotate_bubble_inpaint_policy(
                bubble_item,
                img_w,
                img_h,
                preserve_original_image=preserve_original_image,
            )

            if not bubble_item.get("should_translate"):
                bubble_item["original"] = paragraph
                bubble_item["translated"] = ""
                bubble_item["translation_skipped"] = True
                results.append(bubble_item)
                logger.info(
                    "  [气泡 %d] SKIP_ALL（不翻译/不渲染）: %s …",
                    bi + 1,
                    paragraph[:50] + ("…" if len(paragraph) > 50 else ""),
                )
                continue

            cx, cy, cw, ch = [int(v) for v in crop_region]
            crop = img_bgr[cy : cy + ch, cx : cx + cw]

            _vl_orig, vl_trans = qwen_vl_recognize_and_translate(crop)
            translated = (vl_trans or "").strip() or qwen_translate_paragraph(paragraph)

            merged: Dict[str, Any] = {**bubble_item, "original": paragraph, "translated": translated}
            merged["translation_skipped"] = False
            results.append(merged)
            logger.info(
                "  [气泡 %d] %s → %s",
                bi + 1,
                paragraph[:50] + ("…" if len(paragraph) > 50 else ""),
                translated[:40] + ("…" if len(translated) > 40 else ""),
            )
    except PagePipelineError:
        raise
    except Exception as e:
        raise PagePipelineError("translate", str(e)) from e

    apply_skip_inpaint_overlay_flag(results, render_on_skip_inpaint)

    try:
        logger.info("步骤 4/6: 写入 JSON …")
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        logger.info("已保存 JSON: %s", output_json)
    except PagePipelineError:
        raise
    except Exception as e:
        raise PagePipelineError("save", str(e)) from e

    try:
        skipped = sum(1 for r in results if not r.get("should_inpaint", False))
        logger.info("步骤 5/6: 擦除原文 …（不擦除 %d/%d 个气泡）", skipped, len(results))
        clean_bgr = img_bgr.copy()
        erase_bubble_bboxes_inplace(clean_bgr, results)

        logger.info("步骤 6/6: 中文写回 …")
        font_path = _load_find_font()
        pil_img = Image.fromarray(cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB))
        layout_context = PageLayoutContext(page_key=str(image_path))
        for item in results:
            if not item.get("should_render_text"):
                continue
            tb = item.get("translated", "").strip()
            if not tb:
                continue
            bbox = item["bbox"]
            render_text_to_region(pil_img, tb, bbox, font_path, context=layout_context)
        finalize_debug = finalize_page_layout(layout_context)
        logger.info(
            "LayoutFinalize page=%s baseline_before=%s baseline_after=%s variance_before=%.4f variance_after=%.4f fill_ratio_std=%.4f font_distribution=%s",
            finalize_debug.get("page_key", str(image_path)),
            finalize_debug.get("baseline_before"),
            finalize_debug.get("baseline_after"),
            float(finalize_debug.get("variance_before", 0.0)),
            float(finalize_debug.get("variance_after", 0.0)),
            float(finalize_debug.get("fill_ratio_std", 0.0)),
            finalize_debug.get("font_distribution"),
        )
    except PagePipelineError:
        raise
    except Exception as e:
        raise PagePipelineError("render", str(e)) from e

    try:
        _save_final_image_exact_size(
            pil_img=pil_img,
            output_image=output_image,
            source_w=img_w,
            source_h=img_h,
        )
        logger.info("已保存成图: %s", output_image)
    except PagePipelineError:
        raise
    except Exception as e:
        raise PagePipelineError("save", str(e)) from e

    return PagePipelineResult(
        image_path=str(image_path),
        json_path=str(output_json),
        final_image_path=str(output_image),
        bubbles=results,
    )


def main(argv: Optional[List[str]] = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(message)s",
    )
    argv = argv if argv is not None else sys.argv[1:]
    if not argv:
        print(
            "用法: python main_pipeline.py <image_path> "
            "[--out-dir DIR] [--json PATH] [--image PATH] [--preserve-original] "
            "[--render-skip-inpaint] [--detector paddle|ctd|hybrid] [--detector-eval-json PATH] "
            "[--text-region-detector paddle|ctd]"
        )
        sys.exit(1)

    image_arg = argv[0]
    out_dir: Optional[Path] = None
    json_path: Optional[Path] = None
    image_out: Optional[Path] = None
    detector_eval_out: Optional[Path] = None
    preserve_original = False
    render_skip_inpaint_overlay = False
    detector_mode = "paddle"
    text_region_mode = "paddle"

    i = 1
    while i < len(argv):
        a = argv[i]
        if a == "--text-region-detector" and i + 1 < len(argv):
            text_region_mode = str(argv[i + 1]).strip().lower()
            i += 2
            continue
        if a == "--render-skip-inpaint":
            render_skip_inpaint_overlay = True
            i += 1
            continue
        if a == "--detector" and i + 1 < len(argv):
            detector_mode = str(argv[i + 1]).strip().lower()
            i += 2
            continue
        if a == "--detector-eval-json" and i + 1 < len(argv):
            detector_eval_out = Path(argv[i + 1])
            i += 2
            continue
        if a == "--preserve-original":
            preserve_original = True
            i += 1
            continue
        if a == "--out-dir" and i + 1 < len(argv):
            out_dir = Path(argv[i + 1])
            i += 2
            continue
        if a == "--json" and i + 1 < len(argv):
            json_path = Path(argv[i + 1])
            i += 2
            continue
        if a == "--image" and i + 1 < len(argv):
            image_out = Path(argv[i + 1])
            i += 2
            continue
        print(f"未知参数: {a}")
        sys.exit(2)

    try:
        run_page_pipeline(
            image_arg,
            output_dir=out_dir,
            output_json=json_path,
            output_image=image_out,
            preserve_original_image=preserve_original,
            render_on_skip_inpaint=render_skip_inpaint_overlay,
            detector=detector_mode,
            detector_eval_json=detector_eval_out,
            text_region_detector=text_region_mode,
        )
    except Exception:
        logger.exception("流水线失败")
        sys.exit(1)


if __name__ == "__main__":
    main()
