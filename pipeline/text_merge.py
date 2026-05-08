"""
跨检测框文本合并与去重层。
"""

from __future__ import annotations

import math
import re
from typing import Dict, List, Tuple


def _to_bbox4(b: List[int]) -> Tuple[int, int, int, int]:
    x, y, w, h = [int(v) for v in b]
    return x, y, max(1, w), max(1, h)


def _iou(a: List[int], b: List[int]) -> float:
    ax, ay, aw, ah = _to_bbox4(a)
    bx, by, bw, bh = _to_bbox4(b)
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _bbox_center_dist(a: List[int], b: List[int]) -> float:
    ax, ay, aw, ah = _to_bbox4(a)
    bx, by, bw, bh = _to_bbox4(b)
    acx, acy = ax + aw / 2.0, ay + ah / 2.0
    bcx, bcy = bx + bw / 2.0, by + bh / 2.0
    return math.hypot(acx - bcx, acy - bcy)


def _union_bbox(a: List[int], b: List[int]) -> List[int]:
    ax, ay, aw, ah = _to_bbox4(a)
    bx, by, bw, bh = _to_bbox4(b)
    x1 = min(ax, bx)
    y1 = min(ay, by)
    x2 = max(ax + aw, bx + bw)
    y2 = max(ay + ah, by + bh)
    return [x1, y1, x2 - x1, y2 - y1]


def _same_line_adjacent(a: List[int], b: List[int]) -> bool:
    ax, ay, aw, ah = _to_bbox4(a)
    bx, by, bw, bh = _to_bbox4(b)
    a_bottom, b_bottom = ay + ah, by + bh
    inter_h = max(0, min(a_bottom, b_bottom) - max(ay, by))
    min_h = max(1, min(ah, bh))
    vertical_overlap_ratio = inter_h / min_h
    if vertical_overlap_ratio < 0.55:
        return False
    # 同行且水平间距较小
    h_gap = 0
    if ax + aw < bx:
        h_gap = bx - (ax + aw)
    elif bx + bw < ax:
        h_gap = ax - (bx + bw)
    scale = max(1, int(min(ah, bh) * 1.2))
    return h_gap <= scale


_ONOMATOPOEIA_RE = re.compile(r"^([\u3400-\u4dbf\u4e00-\u9fff])\1{1,3}$")


def _is_short_repeated_onomatopoeia(text: str) -> bool:
    s = (text or "").strip()
    return bool(_ONOMATOPOEIA_RE.match(s))


def merge_ocr_boxes(text_boxes: List[Dict]) -> List[Dict]:
    """
    输入 OCR box 列表（含 text + bbox），输出去重/合并后的列表。
    """
    if not text_boxes:
        return []

    # 先清理非法项
    items: List[Dict] = []
    for t in text_boxes:
        text = str(t.get("text", "")).strip()
        bbox = t.get("bbox")
        if not text or not isinstance(bbox, list) or len(bbox) != 4:
            continue
        item = dict(t)
        item["text"] = text
        item["bbox"] = [int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])]
        conf = item.get("confidence", item.get("score", 0.0))
        try:
            item["confidence"] = float(conf) if conf is not None else 0.0
        except Exception:
            item["confidence"] = 0.0
        items.append(item)

    if not items:
        return []

    # 规则1 + 规则2：空间重叠/邻近重复去重
    items = sorted(items, key=lambda d: d.get("confidence", 0.0), reverse=True)
    kept: List[Dict] = []
    for cur in items:
        merged = False
        for prev in kept:
            same_text = cur["text"] == prev["text"]
            iou = _iou(cur["bbox"], prev["bbox"])
            dist = _bbox_center_dist(cur["bbox"], prev["bbox"])
            th = max(12.0, min(cur["bbox"][2], cur["bbox"][3], prev["bbox"][2], prev["bbox"][3]) * 1.4)
            near_dup = same_text and dist < th

            if iou > 0.3 or near_dup:
                # 保留高置信文本，bbox 合并
                if cur.get("confidence", 0.0) > prev.get("confidence", 0.0):
                    prev["text"] = cur["text"]
                    prev["confidence"] = cur["confidence"]
                prev["bbox"] = _union_bbox(prev["bbox"], cur["bbox"])
                merged = True
                break
        if not merged:
            kept.append(cur)

    # 同行重复短文本再清一轮（防止贴边框重复检测）
    dedup2: List[Dict] = []
    for cur in sorted(kept, key=lambda d: (d["bbox"][1], d["bbox"][0])):
        dropped = False
        for prev in dedup2:
            if cur["text"] == prev["text"] and _same_line_adjacent(cur["bbox"], prev["bbox"]):
                # 更高置信保留文本，bbox并集
                if cur.get("confidence", 0.0) > prev.get("confidence", 0.0):
                    prev["text"] = cur["text"]
                    prev["confidence"] = cur["confidence"]
                prev["bbox"] = _union_bbox(prev["bbox"], cur["bbox"])
                dropped = True
                break
        if not dropped:
            dedup2.append(cur)

    # 规则3：拟声词短词页内限频（最多保留2次）
    final_items: List[Dict] = []
    ono_count: Dict[str, int] = {}
    for cur in sorted(dedup2, key=lambda d: (d["bbox"][1], d["bbox"][0])):
        text = cur["text"]
        if _is_short_repeated_onomatopoeia(text):
            c = ono_count.get(text, 0)
            if c >= 2:
                continue
            ono_count[text] = c + 1
        final_items.append(cur)

    return final_items

