"""
多数据集稳定性评估：调用 batch_pipeline，汇总跨数据集指标并输出 ranking。
"""

from __future__ import annotations

import json
import logging
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from batch_pipeline import run_batch_pipeline

logger = logging.getLogger(__name__)

STAGES = ("ocr", "bubble", "translate", "render", "save")
DERIVED_DIR_KEYWORDS = (
    "output",
    "outputtu",
    "clean",
    "clean_img",
    "json_out",
    "evaluation_output",
)
PAGE_LOG_RE = re.compile(
    r"page=(?P<page>.+?)\s+success=(?P<success>True|False)\s+elapsed_s=(?P<elapsed>[0-9]+(?:\.[0-9]+)?)\s+failure_stage=(?P<stage>\S+)"
)


@dataclass
class PageEval:
    page_name: str
    success: bool
    elapsed_time: float
    failure_stage: str
    split_risk: bool = False
    over_merge_risk: bool = False
    has_empty_translation: bool = False
    empty_translation_ratio: float = 0.0
    risk_score: float = 0.0


def _line_style(text: str) -> str:
    s = (text or "").strip()
    if not s:
        return "unknown"
    letters = [ch for ch in s if ch.isalpha()]
    upper_ratio = (sum(1 for ch in letters if ch.isupper()) / len(letters)) if letters else 0.0
    long_sentence = len(s) >= 35 and ("," in s or "." in s)
    if long_sentence and upper_ratio < 0.75:
        return "narration_like"
    return "dialogue_like"


def _infer_bubble_risks_from_item(item: Dict[str, Any]) -> Dict[str, bool]:
    lines = item.get("lines") or []
    if not lines:
        return {"split_risk": False, "over_merge_risk": False}

    b = item.get("bbox") or [0, 0, 1, 1]
    try:
        _, _, w, h = [int(v) for v in b]
    except Exception:
        w, h = 1, 1
    aspect = w / max(1, h)

    sorted_lines = sorted(lines, key=lambda d: (int((d.get("bbox") or [0, 0, 0, 0])[1]), int((d.get("bbox") or [0, 0, 0, 0])[0])))
    max_gap = 0
    heights: List[int] = []
    for i, ln in enumerate(sorted_lines):
        lb = ln.get("bbox") or [0, 0, 0, 0]
        lh = max(1, int(lb[3]) if len(lb) >= 4 else 1)
        heights.append(lh)
        if i == 0:
            continue
        prev = sorted_lines[i - 1].get("bbox") or [0, 0, 0, 0]
        cur = lb
        gap = max(0, int(cur[1]) - (int(prev[1]) + int(prev[3])))
        max_gap = max(max_gap, gap)

    line_count = len(sorted_lines)
    avg_h = (sum(heights) / max(1, len(heights))) if heights else 1.0
    split_risk = line_count >= 2 and max_gap > avg_h * 2.8

    styles = {_line_style(str(ln.get("text", ""))) for ln in sorted_lines}
    over_merge_risk = len(styles - {"unknown"}) >= 2 and aspect > 3.8

    return {"split_risk": split_risk, "over_merge_risk": over_merge_risk}


def _parse_page_logs(log_path: Path) -> Dict[str, PageEval]:
    records: Dict[str, PageEval] = {}
    if not log_path.exists():
        return records
    for line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = PAGE_LOG_RE.search(line)
        if not m:
            continue
        page = m.group("page")
        success = m.group("success") == "True"
        elapsed = float(m.group("elapsed"))
        stage = m.group("stage")
        if stage == "-":
            stage = ""
        records[page] = PageEval(
            page_name=page,
            success=success,
            elapsed_time=elapsed,
            failure_stage=stage,
        )
    return records


def _latest_batch_log(log_dir: Path) -> Optional[Path]:
    candidates = sorted(log_dir.glob("batch_*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0] if candidates else None


def _evaluate_dataset(
    dataset_dir: Path,
    output_root: Path,
    top_n: int,
    *,
    text_region_detector: str,
) -> Dict[str, Any]:
    dataset_name = dataset_dir.name
    dataset_out = output_root / dataset_name
    dataset_out.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    batch_result = run_batch_pipeline(
        dataset_dir,
        output_root=dataset_out,
        text_region_detector=text_region_detector,
    )
    batch_elapsed = time.perf_counter() - t0

    # SOURCE OF TRUTH: summary.json -> batch return object -> debug fallback log
    summary_path = dataset_out / "summary.json"
    summary_data: Dict[str, Any] = {}
    if summary_path.exists():
        try:
            summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            summary_data = {}

    log_path = _latest_batch_log(dataset_out / "logs")
    page_map = _parse_page_logs(log_path) if log_path else {}

    json_root = dataset_out / "json"
    for jf in json_root.rglob("*.json"):
        rel_no_suffix = jf.relative_to(json_root).with_suffix("").as_posix()
        # try exact with known suffixes, then filename fallback
        page_key = None
        for suf in (".jpg", ".jpeg", ".png", ".webp"):
            candidate = rel_no_suffix + suf
            if candidate in page_map:
                page_key = candidate
                break
        if page_key is None:
            for k in page_map.keys():
                if Path(k).stem == jf.stem:
                    page_key = k
                    break
        if page_key is None:
            continue

        try:
            items = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(items, list):
            continue

        page_eval = page_map[page_key]
        if not page_eval.success:
            continue

        split_any = False
        over_any = False
        total_bubbles = 0
        empty_bubbles = 0

        for item in items:
            if not isinstance(item, dict):
                continue
            total_bubbles += 1
            tr = str(item.get("translated", "") or "").strip()
            if not tr:
                empty_bubbles += 1
            r = _infer_bubble_risks_from_item(item)
            split_any = split_any or r["split_risk"]
            over_any = over_any or r["over_merge_risk"]

        page_eval.split_risk = split_any
        page_eval.over_merge_risk = over_any
        page_eval.has_empty_translation = empty_bubbles > 0
        page_eval.empty_translation_ratio = (empty_bubbles / total_bubbles) if total_bubbles > 0 else 0.0

    pages = list(page_map.values())
    total_pages = int(summary_data.get("total_pages", getattr(batch_result, "total_pages", len(pages))))
    success_pages = int(summary_data.get("success_pages", getattr(batch_result, "success_pages", sum(1 for p in pages if p.success))))
    failed_pages = int(summary_data.get("failed_pages", getattr(batch_result, "failed_pages", max(0, total_pages - success_pages))))
    print("SOURCE_OF_TRUTH = summary.json" if summary_path.exists() else "SOURCE_OF_TRUTH = batch_return_or_log_fallback")
    print("total_pages =", total_pages)
    print("success_pages =", success_pages)

    # logs 仅作为 debug/fallback；不再作为页数真值来源
    if not pages and total_pages > 0:
        logger.info("日志中无 page-level 标记，跳过 page_map 细粒度统计，使用 summary 总量。")
    avg_time = float(summary_data.get("avg_time_per_page", 0.0))
    if avg_time <= 0 and pages and total_pages > 0:
        avg_time = sum(p.elapsed_time for p in pages) / total_pages

    stage_counts = {s: 0 for s in STAGES}
    stage_counts["unknown"] = 0
    if pages:
        for p in pages:
            if p.success:
                continue
            if p.failure_stage in stage_counts:
                stage_counts[p.failure_stage] += 1
            else:
                stage_counts["unknown"] += 1
    elif failed_pages > 0:
        stage_counts["unknown"] = failed_pages

    ocr_failure_rate = (stage_counts["ocr"] / total_pages) if total_pages else 0.0
    render_failure_rate = (stage_counts["render"] / total_pages) if total_pages else 0.0
    translate_stage_failure_rate = (stage_counts["translate"] / total_pages) if total_pages else 0.0

    bubble_risk_pages = sum(1 for p in pages if p.split_risk or p.over_merge_risk)
    bubble_failure_rate = ((bubble_risk_pages + stage_counts["bubble"]) / total_pages) if total_pages else 0.0

    empty_translation_pages = sum(1 for p in pages if p.has_empty_translation)
    translate_empty_failure_rate = (empty_translation_pages / total_pages) if total_pages else 0.0

    stage_weight = {
        "ocr": 1.00,
        "bubble": 0.90,
        "translate": 0.85,
        "render": 0.80,
        "save": 0.70,
        "unknown": 0.75,
        "": 0.0,
    }
    max_elapsed = max((p.elapsed_time for p in pages), default=1.0)
    for p in pages:
        if not p.success:
            p.risk_score = stage_weight.get(p.failure_stage, stage_weight["unknown"])
        else:
            risk = 0.0
            if p.split_risk:
                risk += 0.35
            if p.over_merge_risk:
                risk += 0.35
            if p.has_empty_translation:
                risk += 0.20
            risk += min(0.10, 0.10 * (p.elapsed_time / max(1e-6, max_elapsed)))
            risk += min(0.20, p.empty_translation_ratio * 0.20)
            p.risk_score = risk

    worst_pages = sorted(pages, key=lambda p: p.risk_score, reverse=True)[:top_n]
    stability_score = max(
        0.0,
        1.0
        - (
            (failed_pages / total_pages if total_pages else 0.0) * 0.50
            + bubble_failure_rate * 0.20
            + translate_empty_failure_rate * 0.20
            + min(1.0, avg_time / max(1.0, avg_time + 1.0)) * 0.10
        ),
    )

    return {
        "dataset_name": dataset_name,
        "text_region_detector": text_region_detector,
        "output_root": str(dataset_out),
        "log_file": str(log_path) if log_path else "",
        "total_pages": total_pages,
        "success_pages": success_pages,
        "failed_pages": failed_pages,
        "ocr_failure_rate": round(ocr_failure_rate, 6),
        "bubble_failure_rate": round(bubble_failure_rate, 6),
        "render_failure_rate": round(render_failure_rate, 6),
        "translate_failure_rate": round(translate_empty_failure_rate + translate_stage_failure_rate, 6),
        "translate_empty_failure_rate": round(translate_empty_failure_rate, 6),
        "avg_time_per_page": round(avg_time, 6),
        "failure_stage_distribution": stage_counts,
        "batch_elapsed_seconds": round(batch_elapsed, 6),
        "stability_score": round(stability_score, 6),
        "top_worst_pages": [
            {
                "page_name": p.page_name,
                "success": p.success,
                "failure_stage": p.failure_stage,
                "elapsed_time": round(p.elapsed_time, 6),
                "split_risk": p.split_risk,
                "over_merge_risk": p.over_merge_risk,
                "has_empty_translation": p.has_empty_translation,
                "empty_translation_ratio": round(p.empty_translation_ratio, 6),
                "risk_score": round(p.risk_score, 6),
            }
            for p in worst_pages
        ],
    }


def _discover_datasets(inputs: List[str]) -> List[Path]:
    def _is_derived_dir(p: Path) -> bool:
        name = p.name.lower()
        return any(k in name for k in DERIVED_DIR_KEYWORDS)

    out: List[Path] = []
    for raw in inputs:
        p = Path(raw).resolve()
        if not p.exists():
            raise FileNotFoundError(f"路径不存在: {p}")
        if p.is_dir():
            subs = [d for d in sorted(p.iterdir()) if d.is_dir()]
            if subs:
                has_direct_images = any(f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"} for f in p.iterdir())
                if has_direct_images:
                    if not _is_derived_dir(p):
                        out.append(p)
                    else:
                        logger.info("跳过疑似派生目录: %s", p)
                else:
                    for d in subs:
                        if _is_derived_dir(d):
                            logger.info("跳过疑似派生目录: %s", d)
                            continue
                        out.append(d)
            else:
                if not _is_derived_dir(p):
                    out.append(p)
                else:
                    logger.info("跳过疑似派生目录: %s", p)
        else:
            raise ValueError(f"仅支持目录输入: {p}")
    uniq: Dict[str, Path] = {}
    for d in out:
        uniq[str(d)] = d
    return list(uniq.values())


def run_evaluation(
    dataset_inputs: List[str],
    *,
    output_root: str | Path | None = None,
    top_n: int = 10,
    text_region_detector: str = "paddle",
) -> Dict[str, Any]:
    if not dataset_inputs:
        raise ValueError("请至少提供一个数据集目录或 datasets 根目录")

    datasets = _discover_datasets(dataset_inputs)
    if not datasets:
        raise ValueError("未发现可评估的数据集目录（可能都被识别为 output/clean/evaluation 派生目录）")
    if output_root is None:
        output_root = Path.cwd() / "evaluation_output"
    output_root = Path(output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    tr_mode = (text_region_detector or "paddle").strip().lower()
    if tr_mode != "paddle":
        # This project no longer wants to use CTD OCR; evaluation is Paddle-only.
        logger.warning(
            "CTD OCR disabled in this project: forcing text_region_detector=paddle (was %s)",
            tr_mode,
        )
        tr_mode = "paddle"

    dataset_reports: Dict[str, Any] = {}
    for ds in datasets:
        logger.info("评估数据集: %s (text_region_detector=%s)", ds, tr_mode)
        report = _evaluate_dataset(ds, output_root, top_n=top_n, text_region_detector=tr_mode)
        dataset_reports[ds.name] = report

    ranking = sorted(
        (
            {
                "dataset": name,
                "stability_score": rep["stability_score"],
                "failed_pages": rep["failed_pages"],
                "total_pages": rep["total_pages"],
            }
            for name, rep in dataset_reports.items()
        ),
        key=lambda x: x["stability_score"],
        reverse=True,
    )

    total_pages = sum(rep["total_pages"] for rep in dataset_reports.values())
    success_pages = sum(rep["success_pages"] for rep in dataset_reports.values())
    failed_pages = sum(rep["failed_pages"] for rep in dataset_reports.values())
    avg_time_per_page = (
        sum(rep["avg_time_per_page"] * rep["total_pages"] for rep in dataset_reports.values()) / total_pages
        if total_pages
        else 0.0
    )
    global_stage = {s: 0 for s in STAGES}
    global_stage["unknown"] = 0
    for rep in dataset_reports.values():
        for stage, n in rep["failure_stage_distribution"].items():
            global_stage[stage] = global_stage.get(stage, 0) + int(n)

    final_report = {
        "text_region_detector": tr_mode,
        "datasets": dataset_reports,
        "ranking": ranking,
        "global_summary": {
            "dataset_count": len(dataset_reports),
            "total_pages": total_pages,
            "success_pages": success_pages,
            "failed_pages": failed_pages,
            "avg_time_per_page": round(avg_time_per_page, 6),
            "failure_stage_distribution": global_stage,
            "most_stable_dataset": ranking[0]["dataset"] if ranking else "",
            "least_stable_dataset": ranking[-1]["dataset"] if ranking else "",
        },
    }

    report_path = output_root / "evaluation_report.json"
    report_path.write_text(json.dumps(final_report, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("评估报告已保存: %s", report_path)
    return final_report


def _print_console_summary(report: Dict[str, Any]) -> None:
    gs = report.get("global_summary", {})
    print("\n=== Evaluation Summary ===")
    print(f"text_region_detector={report.get('text_region_detector', 'paddle')}")
    print(
        f"datasets={gs.get('dataset_count', 0)} "
        f"total_pages={gs.get('total_pages', 0)} "
        f"success={gs.get('success_pages', 0)} failed={gs.get('failed_pages', 0)} "
        f"avg_time_per_page={gs.get('avg_time_per_page', 0)}s"
    )
    print("ranking (stable -> unstable):")
    for idx, row in enumerate(report.get("ranking", []), start=1):
        print(
            f"  {idx}. {row['dataset']} stability={row['stability_score']} "
            f"failed={row['failed_pages']}/{row['total_pages']}"
        )


def main(argv: Optional[List[str]] = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    argv = argv if argv is not None else sys.argv[1:]
    if not argv:
        print(
            "用法: python evaluation_runner.py <datasets_dir_or_dataset...> "
            "[--out DIR] [--top-n N] [--text-region-detector paddle]"
        )
        sys.exit(1)

    inputs: List[str] = []
    out_dir: Optional[Path] = None
    top_n = 10
    text_region_detector = "paddle"
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--out" and i + 1 < len(argv):
            out_dir = Path(argv[i + 1])
            i += 2
            continue
        if a == "--top-n" and i + 1 < len(argv):
            top_n = max(1, int(argv[i + 1]))
            i += 2
            continue
        if a == "--text-region-detector" and i + 1 < len(argv):
            text_region_detector = argv[i + 1]
            i += 2
            continue
        inputs.append(a)
        i += 1

    try:
        report = run_evaluation(
            inputs,
            output_root=out_dir,
            top_n=top_n,
            text_region_detector=text_region_detector,
        )
        _print_console_summary(report)
    except Exception:
        logger.exception("evaluation 运行失败")
        sys.exit(1)


if __name__ == "__main__":
    main()
