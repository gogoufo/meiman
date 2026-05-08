import argparse
import ast
import json
import shutil
import os
import subprocess
import tempfile
from typing import Any, Dict, List, Tuple

from core.bubble_detector import group_lines_into_bubbles as new_group_lines_into_bubbles
from core.bubble_detector import build_grouping_debug_summary, build_crop_region
from paddleocr import PaddleOCR


def classify_ocr_failure(result: Dict[str, Any]) -> str:
    """
    仅用于结果分析层的 OCR 失败归因，不改变 OCR 调用逻辑。
    返回值之一：
    - timeout
    - empty_output
    - low_confidence_all
    - exception_crash
    - format_error
    """
    reason = str(result.get("reason", "")).lower()
    error_text = str(result.get("error", "")).lower()
    lines = result.get("ocr_lines_data")
    if not isinstance(lines, list):
        lines = []

    if "timeout" in reason or "timeout" in error_text or "timed out" in error_text:
        return "timeout"
    if "returncode=-11" in error_text or "segmentation fault" in error_text or "crash" in error_text:
        return "exception_crash"
    if reason == "format_error" or "format_error" in error_text:
        return "format_error"

    if lines:
        confs = []
        for ln in lines:
            if isinstance(ln, dict):
                try:
                    confs.append(float(ln.get("confidence", 0.0)))
                except Exception:
                    confs.append(0.0)
        if confs and all(c < 0.30 for c in confs):
            return "low_confidence_all"
    return "empty_output"


def is_recoverable_ocr_failure(reason: str) -> bool:
    return reason in {"empty_output", "timeout", "low_confidence_all"}


def _failure_reason_to_dir(reason: str) -> str:
    if reason == "timeout":
        return "timeout"
    if reason == "empty_output":
        return "empty_output"
    if reason == "low_confidence_all":
        return "low_confidence"
    # exception_crash / format_error 都归入 crash
    return "crash"


def _safe_failure_stem(image_path: str) -> str:
    parent = os.path.basename(os.path.dirname(image_path))
    base = os.path.splitext(os.path.basename(image_path))[0]
    if parent:
        return f"{parent}__{base}"
    return base


def _save_ocr_failure_artifacts(result: Dict[str, Any], out_dir: str) -> None:
    if result.get("status") != "ocr_failed":
        return
    reason = str(result.get("ocr_failure_reason") or "exception_crash")
    bucket = _failure_reason_to_dir(reason)
    root = os.path.join(out_dir, "ocr_failures", bucket)
    os.makedirs(root, exist_ok=True)

    image_path = result.get("image", "")
    stem = _safe_failure_stem(image_path)

    if image_path and os.path.exists(image_path):
        ext = os.path.splitext(image_path)[1] or ".jpg"
        dst_img = os.path.join(root, f"{stem}{ext}")
        if not os.path.exists(dst_img):
            shutil.copy2(image_path, dst_img)

    log_text = result.get("ocr_log") or result.get("error") or result.get("warning") or ""
    log_path = os.path.join(root, f"{stem}.log")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(str(log_text))

    reason_json_path = os.path.join(root, f"{stem}.reason.json")
    reason_payload = {
        "image": image_path,
        "status": result.get("status"),
        "ocr_failure_reason": reason,
        "is_recoverable": result.get("is_recoverable"),
        "warning": result.get("warning"),
        "error": result.get("error"),
    }
    with open(reason_json_path, "w", encoding="utf-8") as f:
        json.dump(reason_payload, f, ensure_ascii=False, indent=2)


def _load_legacy_grouping_function(script_path: str):
    """
    只提取旧脚本里的 grouping 相关函数，避免执行顶层初始化代码（如 PaddleOCR）。
    """
    with open(script_path, "r", encoding="utf-8") as f:
        source = f.read()

    tree = ast.parse(source, filename=script_path)
    needed = {
        "_rect_union",
        "_center",
        "_overlap_ratio_1d",
        "_gap_1d",
        "_expand_rect",
        "_rect_intersects",
        "group_lines_into_bubbles",
    }
    picked_nodes = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in needed:
            picked_nodes.append(node)

    if not picked_nodes:
        raise RuntimeError(f"旧脚本中未找到 grouping 函数定义: {script_path}")

    mod = ast.Module(body=picked_nodes, type_ignores=[])
    ast.fix_missing_locations(mod)

    namespace: Dict[str, Any] = {
        "Any": Any,
        "Dict": Dict,
        "List": List,
        "Tuple": Tuple,
    }
    exec(compile(mod, script_path, "exec"), namespace, namespace)

    fn = namespace.get("group_lines_into_bubbles")
    if fn is None:
        raise RuntimeError(f"旧脚本中未找到 group_lines_into_bubbles: {script_path}")
    return fn


def _bbox_iou(a: List[int], b: List[int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh

    ix1 = max(ax, bx)
    iy1 = max(ay, by)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0

    union = aw * ah + bw * bh - inter
    if union <= 0:
        return 0.0
    return inter / union


def _rect_from_quad(quad) -> List[int]:
    x_coords = [p[0] for p in quad]
    y_coords = [p[1] for p in quad]
    x1, y1 = int(min(x_coords)), int(min(y_coords))
    x2, y2 = int(max(x_coords)), int(max(y_coords))
    return [x1, y1, max(1, x2 - x1), max(1, y2 - y1)]


def _run_ocr_lines_compat(img_path: str) -> List[Dict[str, Any]]:
    """
    回归脚本本地 OCR，兼容不同 PaddleOCR 版本参数差异。
    """
    use_gpu = os.environ.get("MANHUA_OCR_USE_GPU", "0").lower() in ("1", "true", "yes")
    ocr = None
    init_errors: List[str] = []
    init_candidates = [
        {"use_gpu": use_gpu, "lang": "en", "use_angle_cls": True},
        {"lang": "en", "use_angle_cls": True},
        {"lang": "en"},
    ]
    for kwargs in init_candidates:
        try:
            ocr = PaddleOCR(**kwargs)
            break
        except Exception as e:
            init_errors.append(f"{kwargs} -> {e}")
    if ocr is None:
        raise RuntimeError("PaddleOCR 初始化失败: " + " | ".join(init_errors))

    ocr_result = None
    ocr_call_errors: List[str] = []
    for kwargs in ({"cls": True}, {}, None):
        try:
            if kwargs is None:
                ocr_result = ocr.predict(img_path)
            else:
                ocr_result = ocr.ocr(img_path, **kwargs)
            break
        except Exception as e:
            ocr_call_errors.append(f"{kwargs} -> {e}")
    if ocr_result is None:
        fallback_lines, fallback_err = _run_ocr_lines_via_venv310_subprocess(img_path)
        if fallback_lines is not None:
            return fallback_lines
        cache_lines = _load_ocr_lines_from_json_cache(img_path)
        if cache_lines:
            return cache_lines
        raise RuntimeError("OCR 调用失败: " + " | ".join(ocr_call_errors) + f" | fallback={fallback_err}")

    lines: List[Dict[str, Any]] = []
    if not ocr_result:
        return lines

    # 兼容旧版结构：[[[quad, (text, score)], ...]]
    if isinstance(ocr_result, list) and ocr_result and isinstance(ocr_result[0], list):
        for line in ocr_result[0]:
            quad = line[0]
            text = ""
            confidence = 0.0
            try:
                text = (line[1][0] or "").strip()
                confidence = float(line[1][1])
            except Exception:
                text = ""
                confidence = 0.0
            if not text:
                continue
            lines.append(
                {
                    "text": text,
                    "bbox": _rect_from_quad(quad),
                    "confidence": confidence,
                }
            )
        return lines

    # 兼容新版本 predict 结构：[{ "rec_text", "rec_score", "dt_polys" }, ...]
    if isinstance(ocr_result, list):
        for item in ocr_result:
            if not isinstance(item, dict):
                continue
            text = str(item.get("rec_text", "")).strip()
            if not text:
                continue
            score = item.get("rec_score", 0.0)
            try:
                confidence = float(score)
            except Exception:
                confidence = 0.0
            polys = item.get("dt_polys")
            if polys is None:
                continue
            quad = polys
            if hasattr(polys, "tolist"):
                quad = polys.tolist()
            bbox = _rect_from_quad(quad)
            lines.append({"text": text, "bbox": bbox, "confidence": confidence})

    return lines


def _run_ocr_lines_via_venv310_subprocess(img_path: str) -> tuple[List[Dict[str, Any]] | None, str]:
    """
    当当前环境 Paddle 运行时报错时，回退到 .venv310 子进程提取 OCR 行。
    """
    py310 = "/home/gogo/manhua_agent/.venv310/bin/python"
    if not os.path.exists(py310):
        return None, "venv310 python not found"

    helper_code = r"""
import json
import os
import sys
from paddleocr import PaddleOCR

img_path = sys.argv[1]
out_path = sys.argv[2]
use_gpu = os.environ.get("MANHUA_OCR_USE_GPU", "0").lower() in ("1", "true", "yes")
ocr = PaddleOCR(use_gpu=use_gpu, lang="en", use_angle_cls=True)
ocr_result = ocr.ocr(img_path, cls=True)
out = []
if ocr_result and ocr_result[0]:
    for line in ocr_result[0]:
        quad = line[0]
        text = ""
        confidence = 0.0
        try:
            text = (line[1][0] or "").strip()
            confidence = float(line[1][1])
        except Exception:
            text = ""
            confidence = 0.0
        if not text:
            continue
        x_coords = [p[0] for p in quad]
        y_coords = [p[1] for p in quad]
        x1, y1 = int(min(x_coords)), int(min(y_coords))
        x2, y2 = int(max(x_coords)), int(max(y_coords))
        out.append({
            "text": text,
            "bbox": [x1, y1, max(1, x2 - x1), max(1, y2 - y1)],
            "confidence": confidence,
        })
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False)
"""
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        tmp_json = tf.name

    try:
        env = dict(os.environ)
        # 回退路径固定 CPU，避免不同环境 GPU 参数导致额外失败
        env["MANHUA_OCR_USE_GPU"] = "0"
        res = subprocess.run(
            [py310, "-c", helper_code, img_path, tmp_json],
            capture_output=True,
            text=True,
            check=False,
            env=env,
            timeout=180,
        )
        if res.returncode != 0:
            err = (res.stderr or "").strip()
            out = (res.stdout or "").strip()
            return None, f"subprocess returncode={res.returncode}, stdout={out[:300]}, stderr={err[:300]}"
        with open(tmp_json, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return data, ""
        return None, "subprocess output json is not list"
    except Exception as e:
        return None, f"subprocess exception: {e}"
    finally:
        try:
            os.remove(tmp_json)
        except Exception:
            pass


def _load_ocr_lines_from_json_cache(img_path: str) -> List[Dict[str, Any]]:
    """
    OCR 不可用时，尝试从已有 json_out 缓存中读取 lines 字段。
    """
    base = os.path.splitext(os.path.basename(img_path))[0]
    project_root = os.path.dirname(os.path.abspath(__file__))
    json_root = os.path.join(project_root, "json_out")
    if not os.path.isdir(json_root):
        return []

    candidates: List[tuple[float, str]] = []
    for dirpath, _, filenames in os.walk(json_root):
        for name in filenames:
            if not name.lower().endswith(".json"):
                continue
            if os.path.splitext(name)[0] != base:
                continue
            p = os.path.join(dirpath, name)
            try:
                mt = os.path.getmtime(p)
            except Exception:
                mt = 0.0
            candidates.append((mt, p))
    if not candidates:
        return []

    candidates.sort(reverse=True, key=lambda x: x[0])
    best_json = candidates[0][1]

    try:
        with open(best_json, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return []
    if not isinstance(data, list):
        return []

    out: List[Dict[str, Any]] = []
    seen = set()
    for bubble in data:
        lines = bubble.get("lines", [])
        if not isinstance(lines, list):
            continue
        for ln in lines:
            if not isinstance(ln, dict):
                continue
            text = str(ln.get("text", "")).strip()
            bbox = ln.get("bbox")
            if not text or not isinstance(bbox, list) or len(bbox) != 4:
                continue
            try:
                norm_bbox = [int(v) for v in bbox]
                conf = float(ln.get("confidence", ln.get("score", 0.0)) or 0.0)
            except Exception:
                continue
            k = (text, tuple(norm_bbox))
            if k in seen:
                continue
            seen.add(k)
            out.append({"text": text, "bbox": norm_bbox, "confidence": conf})
    return out


def _line_key(line: Dict[str, Any], idx: int) -> str:
    text = str(line.get("text", "")).strip()
    x, y, w, h = [int(v) for v in line["bbox"]]
    return f"{idx}|{text}|{x},{y},{w},{h}"


def _normalize_groups(groups: List[Dict[str, Any]], key_to_idx: Dict[str, int]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for g in groups:
        bbox = [int(v) for v in g["bbox"]]
        member_ids = []
        for ln in g["lines"]:
            k = ln.get("_line_key")
            if k in key_to_idx:
                member_ids.append(key_to_idx[k])
        out.append({"bbox": bbox, "members": sorted(set(member_ids))})
    return out


def _match_groups_by_iou(
    old_groups: List[Dict[str, Any]], new_groups: List[Dict[str, Any]]
) -> List[Tuple[int, int, float]]:
    candidates: List[Tuple[float, int, int]] = []
    for oi, og in enumerate(old_groups):
        for ni, ng in enumerate(new_groups):
            iou = _bbox_iou(og["bbox"], ng["bbox"])
            if iou > 0:
                candidates.append((iou, oi, ni))
    candidates.sort(reverse=True, key=lambda x: x[0])

    used_old = set()
    used_new = set()
    matches: List[Tuple[int, int, float]] = []
    for iou, oi, ni in candidates:
        if oi in used_old or ni in used_new:
            continue
        used_old.add(oi)
        used_new.add(ni)
        matches.append((oi, ni, iou))
    return matches


def _compute_crop_quality(new_groups_raw: List[Dict[str, Any]]) -> float:
    """
    用 crop 与邻泡 bbox 的 IoU 估计污染比例（>0.12 视为污染）。
    """
    if not new_groups_raw:
        return 0.0
    bbs: List[List[int]] = []
    for g in new_groups_raw:
        bb = g.get("bbox", [])
        if isinstance(bb, list) and len(bb) == 4:
            bbs.append([int(v) for v in bb])
    if not bbs:
        return 0.0

    max_x = max(b[0] + b[2] for b in bbs)
    max_y = max(b[1] + b[3] for b in bbs)
    image_w = max(1, max_x + 8)
    image_h = max(1, max_y + 8)
    density_hint = min(1.0, sum(max(1, b[2] * b[3]) for b in bbs) / max(1, image_w * image_h))

    contam = 0
    for i, bb in enumerate(bbs):
        crop = build_crop_region(bb, image_w=image_w, image_h=image_h, neighbor_bboxes=bbs, density_hint=density_hint)
        max_iou = 0.0
        for j, ob in enumerate(bbs):
            if i == j:
                continue
            max_iou = max(max_iou, _bbox_iou(crop, ob))
        if max_iou > 0.12:
            contam += 1
    return contam / max(1, len(bbs))


def _compute_final_risk(split_risk: float, over_merge: float, crop_quality: float) -> float:
    return 0.50 * crop_quality + 0.35 * over_merge + 0.15 * split_risk


def _compute_metrics_for_image(image_path: str, legacy_group_fn) -> Dict[str, Any]:
    try:
        raw_lines = _run_ocr_lines_compat(image_path)
    except Exception as e:
        err_text = str(e)
        cat = classify_ocr_failure({"error": err_text, "reason": "exception"})
        return {
            "image": image_path,
            "ocr_lines": 0,
            "legacy_bubble_count": 0,
            "new_bubble_count": 0,
            "bubble_count_diff": 0,
            "matched_groups": 0,
            "bbox_iou_avg": 0.0,
            "line_membership_diff_count": 0,
            "pass": False,
            "status": "ocr_failed",
            "ocr_failure_reason": cat,
            "is_recoverable": is_recoverable_ocr_failure(cat),
            "split_risk": None,
            "over_merge": None,
            "crop_quality": None,
            "final_risk": None,
            "error": err_text,
        }

    if not raw_lines:
        cat = classify_ocr_failure({"reason": "empty_output", "ocr_lines_data": raw_lines})
        return {
            "image": image_path,
            "ocr_lines": 0,
            "legacy_bubble_count": 0,
            "new_bubble_count": 0,
            "bubble_count_diff": 0,
            "matched_groups": 0,
            "bbox_iou_avg": 0.0,
            "line_membership_diff_count": 0,
            "pass": False,
            "status": "ocr_failed",
            "ocr_failure_reason": cat,
            "is_recoverable": is_recoverable_ocr_failure(cat),
            "split_risk": None,
            "over_merge": None,
            "crop_quality": None,
            "final_risk": None,
            "warning": "OCR 没有识别到文本",
        }

    low_conf = all(float(ln.get("confidence", 0.0)) < 0.30 for ln in raw_lines if isinstance(ln, dict))
    if low_conf:
        cat = classify_ocr_failure({"reason": "low_confidence_all", "ocr_lines_data": raw_lines})
        return {
            "image": image_path,
            "ocr_lines": len(raw_lines),
            "legacy_bubble_count": 0,
            "new_bubble_count": 0,
            "bubble_count_diff": 0,
            "matched_groups": 0,
            "bbox_iou_avg": 0.0,
            "line_membership_diff_count": 0,
            "pass": False,
            "status": "ocr_failed",
            "ocr_failure_reason": cat,
            "is_recoverable": is_recoverable_ocr_failure(cat),
            "split_risk": None,
            "over_merge": None,
            "crop_quality": None,
            "final_risk": None,
            "warning": "OCR 全部置信度过低",
        }

    indexed_lines: List[Dict[str, Any]] = []
    for idx, ln in enumerate(raw_lines):
        item = {
            "text": ln.get("text", ""),
            "bbox": [int(v) for v in ln["bbox"]],
            "confidence": float(ln.get("confidence", 0.0)),
        }
        item["_line_key"] = _line_key(item, idx)
        indexed_lines.append(item)

    key_to_idx = {ln["_line_key"]: i for i, ln in enumerate(indexed_lines)}

    old_input = [dict(ln) for ln in indexed_lines]
    new_input = [dict(ln) for ln in indexed_lines]

    old_groups_raw = legacy_group_fn(old_input)
    new_groups_raw = new_group_lines_into_bubbles(new_input)
    dbg = build_grouping_debug_summary(new_groups_raw, top_k=10)
    split_risk = float(dbg.get("split_risk_distribution", {}).get("true", 0)) / max(1, int(dbg.get("total_groups", 0)))
    over_merge = float(dbg.get("over_merge_distribution", {}).get("true", 0)) / max(1, int(dbg.get("total_groups", 0)))
    crop_quality = _compute_crop_quality(new_groups_raw)
    final_risk = _compute_final_risk(split_risk, over_merge, crop_quality)

    old_groups = _normalize_groups(old_groups_raw, key_to_idx)
    new_groups = _normalize_groups(new_groups_raw, key_to_idx)

    matches = _match_groups_by_iou(old_groups, new_groups)
    avg_iou = (sum(m[2] for m in matches) / len(matches)) if matches else 0.0

    old_matched = {m[0] for m in matches}
    new_matched = {m[1] for m in matches}

    line_membership_diff = 0
    for oi, ni, _ in matches:
        old_members = set(old_groups[oi]["members"])
        new_members = set(new_groups[ni]["members"])
        line_membership_diff += len(old_members.symmetric_difference(new_members))

    for oi, g in enumerate(old_groups):
        if oi not in old_matched:
            line_membership_diff += len(g["members"])
    for ni, g in enumerate(new_groups):
        if ni not in new_matched:
            line_membership_diff += len(g["members"])

    bubble_count_diff = len(new_groups) - len(old_groups)
    is_pass = abs(bubble_count_diff) <= 1 and avg_iou >= 0.85
    return {
        "image": image_path,
        "ocr_lines": len(indexed_lines),
        "legacy_bubble_count": len(old_groups),
        "new_bubble_count": len(new_groups),
        "bubble_count_diff": bubble_count_diff,
        "matched_groups": len(matches),
        "bbox_iou_avg": round(avg_iou, 6),
        "line_membership_diff_count": line_membership_diff,
        "pass": is_pass,
        "status": "valid",
        "ocr_failure_reason": None,
        "is_recoverable": None,
        "split_risk": round(split_risk, 6),
        "over_merge": round(over_merge, 6),
        "crop_quality": round(crop_quality, 6),
        "final_risk": round(final_risk, 6),
        # v2 在汇总阶段基于全局归一化再计算，这里先占位
        "final_risk_v2": None,
    }


def _collect_images(root_dir: str) -> List[str]:
    out: List[str] = []
    for dirpath, _, filenames in os.walk(root_dir):
        for name in filenames:
            if name.lower().endswith((".jpg", ".jpeg", ".png")):
                out.append(os.path.join(dirpath, name))
    return sorted(out)


def _write_per_image_result_json(result: Dict[str, Any], out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(result["image"]))[0]
    dst = os.path.join(out_dir, f"{base}.result.json")
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    _save_ocr_failure_artifacts(result, out_dir)


def run_single(image_path: str, legacy_script_path: str, out_dir: str) -> None:
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"图片不存在: {image_path}")
    if not os.path.exists(legacy_script_path):
        raise FileNotFoundError(f"旧脚本不存在: {legacy_script_path}")

    legacy_group_fn = _load_legacy_grouping_function(legacy_script_path)
    result = _compute_metrics_for_image(image_path, legacy_group_fn)
    _write_per_image_result_json(result, out_dir)

    print("\n=== Bubble Detector Regression Report ===")
    print(f"image: {result['image']}")
    print(f"ocr_lines: {result['ocr_lines']}")
    print(f"legacy_bubble_count: {result['legacy_bubble_count']}")
    print(f"new_bubble_count: {result['new_bubble_count']}")
    print(f"bubble_count_diff(new-old): {result['bubble_count_diff']}")
    print(f"matched_groups: {result['matched_groups']}")
    print(f"bbox_iou_avg: {result['bbox_iou_avg']:.4f}")
    print(f"line_membership_diff_count: {result['line_membership_diff_count']}")
    print(f"pass: {result['pass']}")
    if result.get("error"):
        print(f"error: {result['error']}")


def run_dir(image_dir: str, legacy_script_path: str, out_dir: str) -> None:
    if not os.path.isdir(image_dir):
        raise FileNotFoundError(f"目录不存在: {image_dir}")
    if not os.path.exists(legacy_script_path):
        raise FileNotFoundError(f"旧脚本不存在: {legacy_script_path}")

    legacy_group_fn = _load_legacy_grouping_function(legacy_script_path)
    images = _collect_images(image_dir)
    if not images:
        print("⚠️ 目录下没有找到 jpg/png 图片。")
        return

    all_results: List[Dict[str, Any]] = []
    for i, image_path in enumerate(images, 1):
        print(f"[{i}/{len(images)}] {image_path}")
        try:
            result = _compute_metrics_for_image(image_path, legacy_group_fn)
        except Exception as e:
            err_text = str(e)
            status = "ocr_failed" if "OCR 调用失败" in err_text or "PaddleOCR" in err_text else "pipeline_error"
            ocr_failure_reason = classify_ocr_failure({"error": err_text, "reason": "exception"}) if status == "ocr_failed" else None
            result = {
                "image": image_path,
                "ocr_lines": 0,
                "legacy_bubble_count": 0,
                "new_bubble_count": 0,
                "bubble_count_diff": 0,
                "matched_groups": 0,
                "bbox_iou_avg": 0.0,
                "line_membership_diff_count": 0,
                "pass": False,
                "status": status,
                "ocr_failure_reason": ocr_failure_reason,
                "is_recoverable": is_recoverable_ocr_failure(ocr_failure_reason) if ocr_failure_reason else None,
                "split_risk": None,
                "over_merge": None,
                "crop_quality": None,
                "final_risk": None,
                "final_risk_v2": None,
                "error": err_text,
            }
        all_results.append(result)
        _write_per_image_result_json(result, out_dir)

    total = len(all_results)
    valid_results = [r for r in all_results if r.get("status") == "valid"]
    ocr_failed_results = [r for r in all_results if r.get("status") == "ocr_failed"]
    pipeline_error_results = [r for r in all_results if r.get("status") == "pipeline_error"]
    ocr_failure_breakdown = {
        "timeout": 0,
        "empty_output": 0,
        "low_confidence_all": 0,
        "exception_crash": 0,
        "format_error": 0,
    }
    for r in ocr_failed_results:
        reason = r.get("ocr_failure_reason")
        if reason in ocr_failure_breakdown:
            ocr_failure_breakdown[reason] += 1

    valid_total = len(valid_results)
    valid_passed = sum(1 for r in valid_results if r.get("pass"))
    valid_pass_rate = (valid_passed / valid_total) if valid_total else 0.0
    ocr_failure_rate = (len(ocr_failed_results) / total) if total else 0.0
    recoverable_failed = sum(1 for r in ocr_failed_results if r.get("is_recoverable") is True)
    unrecoverable_failed = sum(1 for r in ocr_failed_results if r.get("is_recoverable") is False)
    recoverable_failure_rate = (recoverable_failed / total) if total else 0.0
    unrecoverable_failure_rate = (unrecoverable_failed / total) if total else 0.0
    avg_iou = (sum(float(r.get("bbox_iou_avg", 0.0)) for r in valid_results) / valid_total) if valid_total else 0.0
    avg_final_risk = (sum(float(r.get("final_risk", 0.0)) for r in valid_results) / valid_total) if valid_total else 0.0

    # FinalRisk v2: 原公式 + 轻量辅助项（iou/linediff 归一化）
    max_line_diff = max([int(r.get("line_membership_diff_count", 0)) for r in valid_results], default=1)
    for r in valid_results:
        iou = float(r.get("bbox_iou_avg", 0.0))
        line_diff = float(r.get("line_membership_diff_count", 0))
        # iou 越低风险越高
        iou_risk = max(0.0, min(1.0, 1.0 - iou))
        # line diff 归一化
        line_risk = max(0.0, min(1.0, line_diff / max(1.0, float(max_line_diff))))
        aux_risk = 0.70 * iou_risk + 0.30 * line_risk
        base_risk = float(r.get("final_risk", 0.0))
        final_risk_v2 = base_risk + 0.15 * aux_risk
        r["final_risk_v2"] = round(final_risk_v2, 6)
    avg_final_risk_v2 = (sum(float(r.get("final_risk_v2", 0.0)) for r in valid_results) / valid_total) if valid_total else 0.0
    worst5 = sorted(valid_results, key=lambda r: float(r.get("bbox_iou_avg", 0.0)))[:5]
    # 全页排序：valid 用真实 final_risk，失败页统一置顶风险 1.0
    ranked_all = sorted(
        all_results,
        key=lambda r: float(r.get("final_risk_v2")) if r.get("final_risk_v2") is not None else 1.0,
        reverse=True,
    )[:5]

    summary = {
        "total_images": total,
        "valid_images": valid_total,
        "ocr_failed_images": len(ocr_failed_results),
        "pipeline_error_images": len(pipeline_error_results),
        "valid_pass_rate": round(valid_pass_rate, 6),
        "ocr_failure_rate": round(ocr_failure_rate, 6),
        "recoverable_failure_rate": round(recoverable_failure_rate, 6),
        "unrecoverable_failure_rate": round(unrecoverable_failure_rate, 6),
        "ocr_failure_breakdown": ocr_failure_breakdown,
        "avg_iou": round(avg_iou, 6),
        "FinalRisk": round(avg_final_risk, 6),
        "FinalRisk_v2": round(avg_final_risk_v2, 6),
        "worst_5_images": [
            {"image": r["image"], "bbox_iou_avg": r.get("bbox_iou_avg", 0.0), "pass": r.get("pass", False)}
            for r in worst5
        ],
        "worst_5_pages_by_final_risk": [
            {
                "image": r["image"],
                "status": r.get("status"),
                "final_risk": r.get("final_risk") if r.get("final_risk") is not None else 1.0,
                "final_risk_v2": r.get("final_risk_v2") if r.get("final_risk_v2") is not None else 1.0,
                "split_risk": r.get("split_risk"),
                "over_merge": r.get("over_merge"),
                "crop_quality": r.get("crop_quality"),
                "bbox_iou_avg": r.get("bbox_iou_avg"),
                "line_membership_diff_count": r.get("line_membership_diff_count"),
            }
            for r in ranked_all
        ],
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== Bubble Detector Regression Summary ===")
    print(f"total_images: {summary['total_images']}")
    print(f"valid_images: {summary['valid_images']}")
    print(f"ocr_failed_images: {summary['ocr_failed_images']}")
    print(f"pipeline_error_images: {summary['pipeline_error_images']}")
    print(f"valid_pass_rate: {summary['valid_pass_rate']:.4f}")
    print(f"ocr_failure_rate: {summary['ocr_failure_rate']:.4f}")
    print(f"recoverable_failure_rate: {summary['recoverable_failure_rate']:.4f}")
    print(f"unrecoverable_failure_rate: {summary['unrecoverable_failure_rate']:.4f}")
    print(f"ocr_failure_breakdown: {summary['ocr_failure_breakdown']}")
    print(f"avg_iou: {summary['avg_iou']:.4f}")
    print(f"FinalRisk: {summary['FinalRisk']:.4f}")
    print(f"FinalRisk_v2: {summary['FinalRisk_v2']:.4f}")
    print("worst_5_images:")
    for item in summary["worst_5_images"]:
        print(f"  - {item['bbox_iou_avg']:.4f} | {item['image']}")
    print("worst_5_pages_by_final_risk:")
    for item in summary["worst_5_pages_by_final_risk"]:
        print(f"  - v1={item['final_risk']:.4f}, v2={item['final_risk_v2']:.4f} | {item['status']} | {item['image']}")


def main():
    parser = argparse.ArgumentParser(description="Bubble grouping regression test tool")
    parser.add_argument("--image", help="单张输入图片路径")
    parser.add_argument("--dir", help="批量输入目录（自动遍历 jpg/png）")
    parser.add_argument(
        "--legacy-script",
        default="3.0识别擦字翻译json输出.py",
        help="旧 grouping 所在脚本路径",
    )
    parser.add_argument(
        "--out-dir",
        default="bubble_regression_results",
        help="测试结果输出目录（每图一个 json + summary.json）",
    )
    args = parser.parse_args()
    if bool(args.image) == bool(args.dir):
        raise ValueError("必须且只能提供一个输入：--image 或 --dir")
    if args.image:
        run_single(image_path=args.image, legacy_script_path=args.legacy_script, out_dir=args.out_dir)
    else:
        run_dir(image_dir=args.dir, legacy_script_path=args.legacy_script, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
