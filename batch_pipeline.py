"""
整本漫画批量处理：遍历目录，逐页调用 main_pipeline.run_page_pipeline，错误隔离与汇总。

评测分工（与 evaluation_runner 独立）：

- ``evaluation_runner.py``：仅做 **PaddleOCR 端到端**稳定性报告（不读 CTD / hybrid）。
- ``batch_pipeline.py``：端到端 + ``--detector paddle|ctd|hybrid``；``ctd`` / ``hybrid`` 时
  每页写 ``json/**/*.detector_eval.json``，批次结束写 ``detector_eval_batch_summary.json``。

单线程；不修改 bubble / renderer / Qwen 实现。
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from core.ocr_engine import aggregate_detector_eval_pages
from main_pipeline import PagePipelineError, run_page_pipeline

logger = logging.getLogger(__name__)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def collect_comic_images(comic_dir: Path) -> List[Tuple[Path, str]]:
    """返回 (绝对路径, 相对 comic_dir 的 posix 路径)，按相对路径排序。"""
    comic_dir = comic_dir.resolve()
    found: List[Tuple[Path, str]] = []
    for dirpath, _, filenames in os.walk(comic_dir):
        for name in sorted(filenames):
            suf = Path(name).suffix.lower()
            if suf not in IMAGE_SUFFIXES:
                continue
            abs_p = (Path(dirpath) / name).resolve()
            rel = abs_p.relative_to(comic_dir).as_posix()
            found.append((abs_p, rel))
    return sorted(found, key=lambda x: x[1])


def _ensure_batch_layout(out_root: Path) -> Dict[str, Path]:
    images = out_root / "images"
    json_d = out_root / "json"
    logs = out_root / "logs"
    failures = out_root / "failures"
    for p in (images, json_d, logs, failures):
        p.mkdir(parents=True, exist_ok=True)
    return {"images": images, "json": json_d, "logs": logs, "failures": failures}


@dataclass
class PageRunRecord:
    page_name: str
    success: bool
    elapsed_time: float
    failure_stage: str = ""
    error_message: str = ""


@dataclass
class BatchSummary:
    total_pages: int = 0
    success_pages: int = 0
    failed_pages: int = 0
    total_elapsed_time: float = 0.0
    avg_time_per_page: float = 0.0

    def to_json_dict(self) -> Dict[str, Any]:
        return {
            "total_pages": self.total_pages,
            "success_pages": self.success_pages,
            "failed_pages": self.failed_pages,
            "avg_time_per_page": round(self.avg_time_per_page, 6),
        }


def _write_failure_artifacts(
    src_image: Path,
    rel_posix: str,
    failures_root: Path,
    failure_stage: str,
    err_text: str,
) -> None:
    dest_dir = failures_root / Path(rel_posix).parent
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_img = dest_dir / Path(rel_posix).name
    try:
        shutil.copy2(src_image, dest_img)
    except OSError as e:
        logger.error("无法复制失败页原图 %s -> %s: %s", src_image, dest_img, e)

    err_path = dest_img.with_name(dest_img.name + ".error.txt")
    try:
        err_path.write_text(
            f"page={rel_posix}\nfailure_stage={failure_stage}\n\n{err_text}\n",
            encoding="utf-8",
        )
    except OSError as e:
        logger.error("无法写入错误日志 %s: %s", err_path, e)


def run_batch_pipeline(
    comic_dir: str | Path,
    *,
    output_root: str | Path | None = None,
    detector: str = "paddle",
    text_region_detector: str = "paddle",
) -> BatchSummary:
    """
    批量处理 ``comic_dir`` 下所有 jpg/png/webp（递归）。

    输出目录结构::

        {output_root}/
            images/   # 最终成图
            json/     # 每页 JSON
            logs/     # 批次日志
            failures/ # 失败页原图 + *.error.txt
            summary.json

    text_region_detector :
        ``paddle``：全图 Paddle 检测+识别；``ctd``：CTD 定区 + Paddle 识别（主 OCR 路径）。
    """
    comic_dir = Path(comic_dir).resolve()
    if not comic_dir.is_dir():
        raise NotADirectoryError(f"不是目录: {comic_dir}")

    if output_root is None:
        output_root = Path.cwd() / "output"
    output_root = Path(output_root).resolve()
    dirs = _ensure_batch_layout(output_root)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = dirs["logs"] / f"batch_{ts}.log"

    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger().addHandler(fh)

    logger.info("批量任务开始 comic_dir=%s output_root=%s", comic_dir, output_root)
    logger.info("日志文件: %s", log_path)

    pairs = collect_comic_images(comic_dir)
    summary = BatchSummary(total_pages=len(pairs))

    for abs_path, rel_posix in pairs:
        stem = Path(rel_posix).stem
        suffix = Path(rel_posix).suffix.lower()
        if suffix not in IMAGE_SUFFIXES:
            suffix = ".png"

        out_json = dirs["json"] / Path(rel_posix).with_suffix(".json")
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_det_eval = dirs["json"] / Path(rel_posix).with_suffix(".detector_eval.json")
        out_det_eval.parent.mkdir(parents=True, exist_ok=True)
        out_img = dirs["images"] / Path(rel_posix).with_name(f"{stem}_final{suffix}")
        out_img.parent.mkdir(parents=True, exist_ok=True)

        t0 = time.perf_counter()
        record = PageRunRecord(page_name=rel_posix, success=False, elapsed_time=0.0)

        try:
            run_page_pipeline(
                abs_path,
                output_dir=output_root,
                output_json=out_json,
                output_image=out_img,
                detector=detector,
                detector_eval_json=out_det_eval,
                text_region_detector=text_region_detector,
            )
            record.success = True
            record.elapsed_time = time.perf_counter() - t0
            summary.success_pages += 1
        except PagePipelineError as e:
            record.elapsed_time = time.perf_counter() - t0
            record.failure_stage = e.stage
            record.error_message = str(e)
            summary.failed_pages += 1
            tb = traceback.format_exc()
            _write_failure_artifacts(
                abs_path,
                rel_posix,
                dirs["failures"],
                e.stage,
                f"{e}\n\n{tb}",
            )
        except Exception as e:
            record.elapsed_time = time.perf_counter() - t0
            record.failure_stage = "unknown"
            record.error_message = str(e)
            summary.failed_pages += 1
            tb = traceback.format_exc()
            _write_failure_artifacts(
                abs_path,
                rel_posix,
                dirs["failures"],
                "unknown",
                f"{e}\n\n{tb}",
            )

        summary.total_elapsed_time += record.elapsed_time

        logger.info(
            "page=%s success=%s elapsed_s=%.3f failure_stage=%s",
            record.page_name,
            record.success,
            record.elapsed_time,
            record.failure_stage or "-",
        )
        if not record.success and record.error_message:
            logger.info("page=%s error=%s", record.page_name, record.error_message[:500])

    if summary.total_pages > 0:
        summary.avg_time_per_page = summary.total_elapsed_time / summary.total_pages

    summary_path = output_root / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary.to_json_dict(), f, ensure_ascii=False, indent=2)

    det_mode = (detector or "paddle").strip().lower()
    if det_mode in ("ctd", "hybrid"):
        det_summary_path = output_root / "detector_eval_batch_summary.json"
        det_payload = {
            "detector_cli_mode": det_mode,
            "purpose": (
                "Sidecar bbox detectors only; main OCR/grouping still Paddle ``run_ocr_lines``. "
                "See per-page json/**/*.detector_eval.json."
            ),
            "aggregate": aggregate_detector_eval_pages(dirs["json"]),
        }
        with open(det_summary_path, "w", encoding="utf-8") as f:
            json.dump(det_payload, f, ensure_ascii=False, indent=2)
        logger.info("Detector 批次汇总: %s", det_summary_path)

    logger.info(
        "批量结束 total=%d success=%d failed=%d avg_time_per_page=%.3fs summary=%s",
        summary.total_pages,
        summary.success_pages,
        summary.failed_pages,
        summary.avg_time_per_page,
        summary_path,
    )

    return summary


def main(argv: Optional[List[str]] = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(message)s",
    )
    argv = argv if argv is not None else sys.argv[1:]
    if not argv:
        print(
            "用法: python batch_pipeline.py <comic_dir> [--out output_root] "
            "[--detector paddle] [--text-region-detector paddle]"
        )
        sys.exit(1)

    comic = argv[0]
    out_root: Optional[Path] = None
    detector_mode = "paddle"
    text_region_mode = "paddle"
    i = 1
    while i < len(argv):
        if argv[i] == "--text-region-detector" and i + 1 < len(argv):
            text_region_mode = str(argv[i + 1]).strip().lower()
            i += 2
            continue
        if argv[i] == "--detector" and i + 1 < len(argv):
            detector_mode = str(argv[i + 1]).strip().lower()
            i += 2
            continue
        if argv[i] == "--out" and i + 1 < len(argv):
            out_root = Path(argv[i + 1])
            i += 2
            continue
        print(f"未知参数: {argv[i]}")
        sys.exit(2)

    try:
        if detector_mode != "paddle":
            logger.warning("CTD disabled in this project: forcing --detector=paddle (was %s)", detector_mode)
            detector_mode = "paddle"
        if text_region_mode != "paddle":
            logger.warning(
                "CTD OCR disabled in this project: forcing --text-region-detector=paddle (was %s)",
                text_region_mode,
            )
            text_region_mode = "paddle"
        run_batch_pipeline(
            comic,
            output_root=out_root,
            detector=detector_mode,
            text_region_detector=text_region_mode,
        )
    except Exception:
        logger.exception("批量流水线启动失败")
        sys.exit(1)


if __name__ == "__main__":
    main()
