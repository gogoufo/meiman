from typing import Any, Dict, List, Tuple


def _rect_union(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1 = min(ax, bx)
    y1 = min(ay, by)
    x2 = max(ax + aw, bx + bw)
    y2 = max(ay + ah, by + bh)
    return x1, y1, x2 - x1, y2 - y1


def _center(rect: Tuple[int, int, int, int]) -> Tuple[float, float]:
    x, y, w, h = rect
    return x + w / 2.0, y + h / 2.0


def _overlap_ratio_1d(a1: int, a2: int, b1: int, b2: int) -> float:
    inter = max(0, min(a2, b2) - max(a1, b1))
    denom = max(1, min(a2 - a1, b2 - b1))
    return inter / denom


def _gap_1d(a1: int, a2: int, b1: int, b2: int) -> int:
    if a2 < b1:
        return b1 - a2
    if b2 < a1:
        return a1 - b2
    return 0


def _expand_rect(rect: Tuple[int, int, int, int], pad: int) -> Tuple[int, int, int, int]:
    x, y, w, h = rect
    return x - pad, y - pad, w + 2 * pad, h + 2 * pad


def _rect_intersects(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return not (ax + aw <= bx or bx + bw <= ax or ay + ah <= by or by + bh <= ay)


def _to_tuple_bbox(bbox: List[int]) -> Tuple[int, int, int, int]:
    return int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])


def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


def _line_style(text: str) -> str:
    """
    简单区分旁白/对话风格，作为防误并约束。
    """
    s = (text or "").strip()
    if not s:
        return "unknown"
    letters = [ch for ch in s if ch.isalpha()]
    upper_ratio = (sum(1 for ch in letters if ch.isupper()) / len(letters)) if letters else 0.0
    long_sentence = len(s) >= 35 and ("," in s or "." in s)
    if long_sentence and upper_ratio < 0.75:
        return "narration_like"
    return "dialogue_like"


def _classify_group_type(lines: List[Dict[str, Any]], bbox: List[int]) -> str:
    """
    组级别旁白/对话类型，供 debug 使用。
    """
    if not lines:
        return "unknown"
    styles = [_line_style(str(ln.get("text", ""))) for ln in lines]
    narr = sum(1 for s in styles if s == "narration_like")
    dia = sum(1 for s in styles if s == "dialogue_like")
    x, y, w, h = bbox
    aspect = (w / max(1, h))
    # 旁白框常见更扁平更长
    if narr >= dia or (aspect > 4.2 and narr >= 1):
        return "narration"
    return "dialogue"


def _rect_iou(a: List[int], b: List[int]) -> float:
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


def _neighbor_gap(bbox: List[int], other: List[int]) -> Tuple[int, int]:
    x, y, w, h = bbox
    ox, oy, ow, oh = other
    h_gap = _gap_1d(x, x + w, ox, ox + ow)
    v_gap = _gap_1d(y, y + h, oy, oy + oh)
    return h_gap, v_gap


def summarize_grouping_stats(groups: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    汇总分组质量统计（merge/split 风险）供外部调试。
    """
    stats = {
        "total_groups": len(groups),
        "dialogue_groups": 0,
        "narration_groups": 0,
        "single_line_groups": 0,
        "multi_line_groups": 0,
        "low_confidence_groups": 0,
        "possible_over_merge_groups": 0,
        "possible_split_groups": 0,
    }
    for g in groups:
        q = g.get("quality_debug", {})
        gtype = q.get("group_type", "unknown")
        if gtype == "dialogue":
            stats["dialogue_groups"] += 1
        elif gtype == "narration":
            stats["narration_groups"] += 1
        nlines = int(q.get("line_count", 0))
        if nlines <= 1:
            stats["single_line_groups"] += 1
        else:
            stats["multi_line_groups"] += 1
        if q.get("mean_confidence", 1.0) < 0.55:
            stats["low_confidence_groups"] += 1
        if q.get("over_merge_risk", False):
            stats["possible_over_merge_groups"] += 1
        if q.get("split_risk", False):
            stats["possible_split_groups"] += 1
    return stats


def build_grouping_debug_summary(groups: List[Dict[str, Any]], top_k: int = 10) -> Dict[str, Any]:
    """
    面向分析的 debug 汇总（可直接 json.dump）：
    1) split_risk 分布
    2) over_merge 分布
    3) narration/dialogue 比例
    4) top K worst bubbles（按风险分数排序）
    """
    split_dist = {"true": 0, "false": 0}
    over_merge_dist = {"true": 0, "false": 0}
    type_count = {"narration": 0, "dialogue": 0, "unknown": 0}
    scored: List[Dict[str, Any]] = []

    for idx, g in enumerate(groups):
        q = g.get("quality_debug", {})
        split_flag = bool(q.get("split_risk", False))
        over_merge_flag = bool(q.get("over_merge_risk", False))
        split_dist["true" if split_flag else "false"] += 1
        over_merge_dist["true" if over_merge_flag else "false"] += 1

        gtype = str(q.get("group_type", "unknown"))
        if gtype not in type_count:
            gtype = "unknown"
        type_count[gtype] += 1

        mean_conf = float(q.get("mean_confidence", 0.0))
        # 风险分数：优先 split/over-merge，再考虑低置信度
        risk_score = (2.0 if split_flag else 0.0) + (2.0 if over_merge_flag else 0.0) + max(0.0, 0.7 - mean_conf)
        scored.append(
            {
                "group_index": idx,
                "bbox": g.get("bbox", []),
                "line_count": int(q.get("line_count", 0)),
                "group_type": gtype,
                "split_risk": split_flag,
                "over_merge_risk": over_merge_flag,
                "mean_confidence": round(mean_conf, 4),
                "risk_score": round(risk_score, 4),
            }
        )

    total = max(1, len(groups))
    type_ratio = {
        "narration": round(type_count["narration"] / total, 4),
        "dialogue": round(type_count["dialogue"] / total, 4),
        "unknown": round(type_count["unknown"] / total, 4),
    }
    split_ratio = split_dist["true"] / total
    over_merge_ratio = over_merge_dist["true"] / total
    dense_text_ratio = sum(1 for g in groups if int(g.get("quality_debug", {}).get("line_count", 0)) >= 4) / total

    worst = sorted(scored, key=lambda x: x["risk_score"], reverse=True)[: max(1, top_k)]
    failure_mode_flags = {
        "dense_text_pages": dense_text_ratio >= 0.35,
        "split_risk_heavy_pages": split_ratio >= 0.25,
        "over_merge_heavy_pages": over_merge_ratio >= 0.25,
        "narration_heavy_pages": type_ratio["narration"] >= 0.45,
    }
    return {
        "total_groups": len(groups),
        "split_risk_distribution": split_dist,
        "over_merge_distribution": over_merge_dist,
        "group_type_ratio": type_ratio,
        "group_type_count": type_count,
        "failure_mode_flags": failure_mode_flags,
        "top_worst_bubbles": worst,
    }


def summarize_failure_modes(page_summaries: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    基于多页 build_grouping_debug_summary 输出，统计失败模式占比。
    """
    total_pages = len(page_summaries)
    if total_pages == 0:
        return {
            "total_pages": 0,
            "failure_mode_ratio": {
                "dense_text_pages": 0.0,
                "split_risk_heavy_pages": 0.0,
                "over_merge_heavy_pages": 0.0,
                "narration_heavy_pages": 0.0,
            },
            "failure_mode_count": {
                "dense_text_pages": 0,
                "split_risk_heavy_pages": 0,
                "over_merge_heavy_pages": 0,
                "narration_heavy_pages": 0,
            },
        }

    keys = [
        "dense_text_pages",
        "split_risk_heavy_pages",
        "over_merge_heavy_pages",
        "narration_heavy_pages",
    ]
    count = {k: 0 for k in keys}
    for s in page_summaries:
        flags = s.get("failure_mode_flags", {})
        for k in keys:
            if bool(flags.get(k, False)):
                count[k] += 1

    ratio = {k: round(count[k] / total_pages, 4) for k in keys}
    return {
        "total_pages": total_pages,
        "failure_mode_ratio": ratio,
        "failure_mode_count": count,
    }


def analyze_top_failure_modes(page_summaries: List[Dict[str, Any]], top_k: int = 2) -> Dict[str, Any]:
    """
    基于 summarize_failure_modes 与单页 summary，输出：
    1) 占比最高 failure mode
    2) top-k 最严重问题类别
    3) 每类典型样本 page id + 平均 split/over-merge 风险
    说明：该函数仅做分析，不修改任何 bubble 逻辑。
    """
    agg = summarize_failure_modes(page_summaries)
    ratios = agg.get("failure_mode_ratio", {})
    if not ratios:
        return {
            "top_failure_mode": None,
            "top_issues": [],
            "details_by_mode": {},
        }

    ordered = sorted(ratios.items(), key=lambda kv: kv[1], reverse=True)
    top_failure_mode = ordered[0][0] if ordered else None
    top_issues = [k for k, _ in ordered[: max(1, top_k)]]

    details: Dict[str, Any] = {}
    for mode in top_issues:
        matched_pages = []
        for i, s in enumerate(page_summaries):
            flags = s.get("failure_mode_flags", {})
            if not bool(flags.get(mode, False)):
                continue
            split_dist = s.get("split_risk_distribution", {})
            over_dist = s.get("over_merge_distribution", {})
            total_groups = max(1, int(s.get("total_groups", 0)))
            split_ratio = float(split_dist.get("true", 0)) / total_groups
            over_ratio = float(over_dist.get("true", 0)) / total_groups
            pid = s.get("page_id", s.get("image", f"page_{i}"))
            matched_pages.append(
                {
                    "page_id": pid,
                    "split_ratio": split_ratio,
                    "over_merge_ratio": over_ratio,
                    "severity_score": split_ratio + over_ratio,
                }
            )

        matched_pages = sorted(matched_pages, key=lambda d: d["severity_score"], reverse=True)
        avg_split = sum(p["split_ratio"] for p in matched_pages) / max(1, len(matched_pages))
        avg_over = sum(p["over_merge_ratio"] for p in matched_pages) / max(1, len(matched_pages))
        details[mode] = {
            "ratio": ratios.get(mode, 0.0),
            "sample_size": len(matched_pages),
            "typical_sample_page_id": matched_pages[0]["page_id"] if matched_pages else None,
            "avg_split_risk": round(avg_split, 4),
            "avg_over_merge": round(avg_over, 4),
        }

    return {
        "top_failure_mode": top_failure_mode,
        "top_issues": top_issues,
        "details_by_mode": details,
    }


def group_lines_into_bubbles(
    ocr_lines: List[Dict[str, Any]],
    max_link_factor: float = 2.4,
) -> List[Dict[str, Any]]:
    """
    迁移自现有主脚本的 grouping 逻辑，保持结果一致。
    输入 ocr_lines 每项至少包含:
    {
      "text": str,
      "bbox": [x, y, w, h],
      "confidence": float (可选)
    }
    返回:
    [
      {"bbox": [x,y,w,h], "lines": [...]}
    ]
    """
    if not ocr_lines:
        return []

    norm_lines = []
    for ln in ocr_lines:
        rect = _to_tuple_bbox(ln["bbox"])
        item = dict(ln)
        item["bbox"] = rect
        norm_lines.append(item)

    ocr_lines = sorted(norm_lines, key=lambda d: (d["bbox"][1], d["bbox"][0]))
    n = len(ocr_lines)
    if n == 1:
        one = dict(ocr_lines[0])
        one["bbox"] = [one["bbox"][0], one["bbox"][1], one["bbox"][2], one["bbox"][3]]
        return [{"bbox": one["bbox"], "lines": [one]}]

    parent = list(range(n))
    edge_stats = {
        "candidate_pairs": 0,
        "linked_pairs": 0,
        "rejected_far": 0,
        "rejected_geometry": 0,
        "rejected_style_mismatch": 0,
        "first_pass_components": 0,
        "second_pass_merges": 0,
    }

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    def should_link(a_line: Dict[str, Any], b_line: Dict[str, Any]) -> bool:
        a_rect = a_line["bbox"]
        b_rect = b_line["bbox"]
        ax, ay, aw, ah = a_rect
        bx, by, bw, bh = b_rect
        acx, acy = _center(a_rect)
        bcx, bcy = _center(b_rect)
        scale = max(1.0, min(ah, bh))

        h_overlap = _overlap_ratio_1d(ax, ax + aw, bx, bx + bw)
        v_overlap = _overlap_ratio_1d(ay, ay + ah, by, by + bh)
        h_gap = _gap_1d(ax, ax + aw, bx, bx + bw)
        v_gap = _gap_1d(ay, ay + ah, by, by + bh)

        dx = abs(acx - bcx)
        dy = abs(acy - bcy)
        center_dist = (dx * dx + dy * dy) ** 0.5
        # 收紧距离阈值，降低远距离误并
        if center_dist > scale * 4.8:
            edge_stats["rejected_far"] += 1
            return False

        # 额外约束：尺寸差过大易误并（旁白条 + 对话泡）
        h_ratio = max(ah, bh) / max(1.0, min(ah, bh))
        w_ratio = max(aw, bw) / max(1.0, min(aw, bw))
        # 行结构：同列多行必须有更强水平重叠；同行碎片必须更近
        same_column_multiline = h_overlap >= 0.30 and v_gap <= scale * min(max_link_factor, 1.9)
        same_row_fragment = v_overlap >= 0.62 and h_gap <= scale * 1.8
        near_block = h_gap <= scale * 1.0 and v_gap <= scale * 1.0
        geometry_ok = same_column_multiline or same_row_fragment or near_block
        if not geometry_ok:
            edge_stats["rejected_geometry"] += 1
            return False
        if h_ratio > 2.6 or w_ratio > 4.5:
            edge_stats["rejected_geometry"] += 1
            return False

        # 强制不合并规则 1：旁白/对话跨类型直接禁止
        style_a = _line_style(str(a_line.get("text", "")))
        style_b = _line_style(str(b_line.get("text", "")))
        style_mismatch = style_a != "unknown" and style_b != "unknown" and style_a != style_b
        if style_mismatch:
            edge_stats["rejected_style_mismatch"] += 1
            return False

        # 强制不合并规则 2：不同垂直层级（明显上下分层）直接禁止
        vertical_tier_gap = max(0, int(v_gap))
        if vertical_tier_gap > scale * 1.45 and h_overlap < 0.55:
            edge_stats["rejected_geometry"] += 1
            return False
        return True

    for i in range(n):
        for j in range(i + 1, n):
            edge_stats["candidate_pairs"] += 1
            if should_link(ocr_lines[i], ocr_lines[j]):
                union(i, j)
                edge_stats["linked_pairs"] += 1

    comp: Dict[int, List[Dict[str, Any]]] = {}
    for idx, ln in enumerate(ocr_lines):
        root = find(idx)
        comp.setdefault(root, []).append(ln)
    edge_stats["first_pass_components"] = len(comp)

    groups: List[Dict[str, Any]] = []
    for lines in comp.values():
        bbox = lines[0]["bbox"]
        for ln in lines[1:]:
            bbox = _rect_union(bbox, ln["bbox"])
        groups.append({"bbox": bbox, "lines": lines})

    merged = True
    while merged and len(groups) > 1:
        merged = False
        new_groups: List[Dict[str, Any]] = []
        used = [False] * len(groups)
        for i, gi in enumerate(groups):
            if used[i]:
                continue
            cur_bbox = gi["bbox"]
            cur_lines = list(gi["lines"])
            avg_h = sum(max(1, ln["bbox"][3]) for ln in cur_lines) / max(1, len(cur_lines))
            for j in range(i + 1, len(groups)):
                if used[j]:
                    continue
                gj = groups[j]
                gx, gy, gw, gh = gj["bbox"]
                # 二次合并也收紧：减少跨泡误并
                ex = int(max(4, avg_h * 0.8))
                if not _rect_intersects(_expand_rect(cur_bbox, ex), (gx, gy, gw, gh)):
                    continue
                # 强制不合并：组类型不一致时禁止二次合并
                cur_bbox_list = [int(cur_bbox[0]), int(cur_bbox[1]), int(cur_bbox[2]), int(cur_bbox[3])]
                g_bbox_list = [int(gx), int(gy), int(gw), int(gh)]
                cur_type = _classify_group_type(cur_lines, cur_bbox_list)
                g_type = _classify_group_type(gj["lines"], g_bbox_list)
                if cur_type != "unknown" and g_type != "unknown" and cur_type != g_type:
                    continue
                # 强制不合并：不同垂直层级（明显上下分层）禁止
                vg = _gap_1d(cur_bbox[1], cur_bbox[1] + cur_bbox[3], gy, gy + gh)
                ho = _overlap_ratio_1d(cur_bbox[0], cur_bbox[0] + cur_bbox[2], gx, gx + gw)
                if vg > avg_h * 1.6 and ho < 0.55:
                    continue
                cur_bbox = _rect_union(cur_bbox, gj["bbox"])
                cur_lines.extend(gj["lines"])
                used[j] = True
                merged = True
                edge_stats["second_pass_merges"] += 1
            used[i] = True
            new_groups.append({"bbox": cur_bbox, "lines": cur_lines})
        groups = new_groups

    for g in groups:
        g["lines"] = sorted(g["lines"], key=lambda d: (d["bbox"][1], d["bbox"][0]))
        gx, gy, gw, gh = g["bbox"]
        g["bbox"] = [int(gx), int(gy), int(gw), int(gh)]
        for ln in g["lines"]:
            lx, ly, lw, lh = ln["bbox"]
            ln["bbox"] = [int(lx), int(ly), int(lw), int(lh)]
        confs: List[float] = []
        for ln in g["lines"]:
            try:
                confs.append(float(ln.get("confidence", ln.get("score", 0.0)) or 0.0))
            except Exception:
                confs.append(0.0)
        line_count = len(g["lines"])
        mean_conf = (sum(confs) / max(1, len(confs)))
        x, y, w, h = g["bbox"]
        aspect = w / max(1, h)
        group_type = _classify_group_type(g["lines"], g["bbox"])
        # split 风险：多行组但垂直跨度明显过大，可能把上下邻泡串起来
        sorted_lines = sorted(g["lines"], key=lambda d: d["bbox"][1])
        max_gap = 0
        for i in range(1, len(sorted_lines)):
            prev = sorted_lines[i - 1]["bbox"]
            cur = sorted_lines[i]["bbox"]
            gap = max(0, cur[1] - (prev[1] + prev[3]))
            max_gap = max(max_gap, gap)
        avg_h = sum(max(1, ln["bbox"][3]) for ln in g["lines"]) / max(1, line_count)
        split_risk = line_count >= 2 and max_gap > avg_h * 2.8
        # 过并风险：同组同时出现旁白/对话风格 + 特别宽扁
        styles = {_line_style(str(ln.get("text", ""))) for ln in g["lines"]}
        over_merge_risk = len(styles - {"unknown"}) >= 2 and aspect > 3.8
        g["quality_debug"] = {
            "line_count": line_count,
            "mean_confidence": round(mean_conf, 4),
            "group_type": group_type,
            "max_vertical_gap": int(max_gap),
            "split_risk": split_risk,
            "over_merge_risk": over_merge_risk,
        }

    groups = sorted(groups, key=lambda g: (g["bbox"][1], g["bbox"][0]))
    summary = summarize_grouping_stats(groups)
    summary.update(edge_stats)
    # 保留组级调试信息同时提供全局统计
    for g in groups:
        g.setdefault("quality_debug", {})
        g["quality_debug"]["grouping_summary"] = summary
    return groups


def build_crop_region(
    bubble_bbox: List[int],
    image_w: int,
    image_h: int,
    neighbor_bboxes: List[List[int]] | None = None,
    density_hint: float | None = None,
) -> List[int]:
    """
    crop 规则（提升 Qwen 输入质量）：
    1) 动态 padding：基于 bbox 尺寸 + 局部密度
    2) 邻泡抑制：遇到近邻 bubble 时下调 padding，避免跨泡
    3) 边界裁剪
    """
    x, y, w, h = [int(v) for v in bubble_bbox]
    # 基础 pad，兼容原策略
    base_pad = _clamp(int(round(min(w, h) * 0.10)), 8, 14)

    # 密度越高（更拥挤）则 pad 越小，防止吃到邻泡
    # density_hint 建议范围 [0,1]，越大代表越拥挤
    if density_hint is None:
        density_hint = 0.0
    density_hint = max(0.0, min(1.0, float(density_hint)))
    density_factor = 1.0 - 0.45 * density_hint
    pad = max(6, int(round(base_pad * density_factor)))

    # 邻泡抑制：如果近邻很近，进一步收缩 pad
    if neighbor_bboxes:
        min_proximity = 10**9
        for nb in neighbor_bboxes:
            if nb == bubble_bbox:
                continue
            h_gap, v_gap = _neighbor_gap(bubble_bbox, nb)
            min_proximity = min(min_proximity, h_gap + v_gap)
        if min_proximity < max(16, int(min(w, h) * 0.35)):
            pad = max(5, int(round(pad * 0.65)))
        elif min_proximity < max(24, int(min(w, h) * 0.55)):
            pad = max(6, int(round(pad * 0.8)))

    cx = _clamp(x - pad, 0, max(0, image_w - 1))
    cy = _clamp(y - pad, 0, max(0, image_h - 1))
    x2 = _clamp(x + w + pad, 0, max(0, image_w - 1))
    y2 = _clamp(y + h + pad, 0, max(0, image_h - 1))
    cw = max(1, x2 - cx)
    ch = max(1, y2 - cy)
    candidate = [cx, cy, cw, ch]

    # 最后一步防跨泡：若候选框与邻泡 IoU 超阈值，则再次收缩
    if neighbor_bboxes:
        retries = 2
        while retries > 0:
            overlap_too_much = False
            for nb in neighbor_bboxes:
                if nb == bubble_bbox:
                    continue
                if _rect_iou(candidate, nb) > 0.12:
                    overlap_too_much = True
                    break
            if not overlap_too_much:
                break
            retries -= 1
            pad = max(4, int(round(pad * 0.75)))
            cx = _clamp(x - pad, 0, max(0, image_w - 1))
            cy = _clamp(y - pad, 0, max(0, image_h - 1))
            x2 = _clamp(x + w + pad, 0, max(0, image_w - 1))
            y2 = _clamp(y + h + pad, 0, max(0, image_h - 1))
            candidate = [cx, cy, max(1, x2 - cx), max(1, y2 - cy)]
    return candidate


def group_and_build_regions(
    ocr_lines: List[Dict[str, Any]],
    image_w: int,
    image_h: int,
) -> List[Dict[str, Any]]:
    """
    输出格式：
    {
      "bubble_bbox": [x, y, w, h],
      "grouped_lines": [...],
      "crop_region": [cx, cy, cw, ch]
    }
    """
    groups = group_lines_into_bubbles(ocr_lines)
    out: List[Dict[str, Any]] = []
    all_bboxes = [g["bbox"] for g in groups]
    total_area = max(1, image_w * image_h)
    # 全局密度：组总面积占比（作为拥挤度近似）
    density_hint = min(1.0, sum(max(1, b[2] * b[3]) for b in all_bboxes) / total_area)
    for g in groups:
        bubble_bbox = g["bbox"]
        out.append(
            {
                "bubble_bbox": bubble_bbox,
                "grouped_lines": g["lines"],
                "crop_region": build_crop_region(
                    bubble_bbox,
                    image_w=image_w,
                    image_h=image_h,
                    neighbor_bboxes=all_bboxes,
                    density_hint=density_hint,
                ),
            }
        )
    return out
