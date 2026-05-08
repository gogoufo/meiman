import cv2
import json
import os
import base64
import requests
import re
from paddleocr import PaddleOCR
from typing import List, Dict, Any, Tuple, Optional

# ====================== 配置区 ======================
INPUT_IMG_DIR = "inputtu"       
OUTPUT_CLEAN_DIR = "clean_img"  
OUTPUT_JSON_DIR = "json_out"    
INPUT_IMG_CLEAN_DIR = INPUT_IMG_DIR + "_clean"
# ==================================================

# OCR runtime 强制 CPU，避免 GPU 环境不稳定导致崩溃
# 为了兼容不同 PaddleOCR 版本，这里不传 show_log 参数
ocr = PaddleOCR(use_gpu=False, lang='en', use_angle_cls=True)

# API配置 (同一个后端，Qwen2.5-VL 既能看图也能翻译)
QWEN_URL = "http://127.0.0.1:1234/v1/chat/completions"
MODEL_NAME = "Qwen2.5-VL-7B-Instruct"

os.makedirs(OUTPUT_CLEAN_DIR, exist_ok=True)
os.makedirs(OUTPUT_JSON_DIR, exist_ok=True)
os.makedirs(INPUT_IMG_CLEAN_DIR, exist_ok=True)

def _rect_from_quad(quad) -> Tuple[int, int, int, int]:
    x_coords = [p[0] for p in quad]
    y_coords = [p[1] for p in quad]
    x1, y1 = int(min(x_coords)), int(min(y_coords))
    x2, y2 = int(max(x_coords)), int(max(y_coords))
    return x1, y1, max(1, x2 - x1), max(1, y2 - y1)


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


def _looks_like_dialogue_text(text: str) -> bool:
    """
    过滤明显噪声 OCR：至少包含字母，且不能几乎全是符号。
    """
    s = (text or "").strip()
    if not s:
        return False
    letters = len(re.findall(r"[A-Za-z]", s))
    if letters == 0:
        return False
    meaningful = len(re.findall(r"[A-Za-z0-9]", s))
    return meaningful >= max(1, len(s) // 3)


def _normalize_paragraph(lines: List[str]) -> str:
    """
    将同气泡多行英文按阅读顺序拼成段落，尽量修复断词/换行。
    """
    cleaned: List[str] = []
    for s in lines:
        s = (s or "").strip()
        if not s:
            continue
        cleaned.append(s)
    if not cleaned:
        return ""

    out = ""
    for s in cleaned:
        if not out:
            out = s
            continue
        # 处理行末连字符断词: "some-" + "thing" => "something"
        if out.endswith("-"):
            out = out[:-1] + s.lstrip()
        else:
            out = out.rstrip() + " " + s.lstrip()

    # 压缩多余空格
    out = " ".join(out.split())
    return out


def group_lines_into_bubbles(
    ocr_lines: List[Dict[str, Any]],
    max_link_factor: float = 2.4,
) -> List[Dict[str, Any]]:
    """
    近似“气泡聚类”：将空间上靠近、且大致同一对话区域的文字行聚成一组。
    这是启发式（无需人工框泡），适合批量自动化。
    """
    if not ocr_lines:
        return []

    ocr_lines = sorted(ocr_lines, key=lambda d: (d["bbox"][1], d["bbox"][0]))
    n = len(ocr_lines)
    if n == 1:
        return [{"bbox": ocr_lines[0]["bbox"], "lines": [ocr_lines[0]]}]

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    def should_link(a_rect: Tuple[int, int, int, int], b_rect: Tuple[int, int, int, int]) -> bool:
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
        if center_dist > scale * 6.0:
            return False

        same_column_multiline = h_overlap >= 0.22 and v_gap <= scale * max_link_factor
        same_row_fragment = v_overlap >= 0.55 and h_gap <= scale * 2.4
        near_block = h_gap <= scale * 1.2 and v_gap <= scale * 1.2
        return same_column_multiline or same_row_fragment or near_block

    for i in range(n):
        ri = ocr_lines[i]["bbox"]
        for j in range(i + 1, n):
            rj = ocr_lines[j]["bbox"]
            if should_link(ri, rj):
                union(i, j)

    comp: Dict[int, List[Dict[str, Any]]] = {}
    for idx, ln in enumerate(ocr_lines):
        root = find(idx)
        comp.setdefault(root, []).append(ln)

    groups: List[Dict[str, Any]] = []
    for lines in comp.values():
        bbox = lines[0]["bbox"]
        for ln in lines[1:]:
            bbox = _rect_union(bbox, ln["bbox"])
        groups.append({"bbox": bbox, "lines": lines})

    # 二次合并：防止同一气泡在第一轮被轻微拆分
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
                ex = int(max(6, avg_h * 1.2))
                if not _rect_intersects(_expand_rect(cur_bbox, ex), (gx, gy, gw, gh)):
                    continue
                cur_bbox = _rect_union(cur_bbox, gj["bbox"])
                cur_lines.extend(gj["lines"])
                used[j] = True
                merged = True
            used[i] = True
            new_groups.append({"bbox": cur_bbox, "lines": cur_lines})
        groups = new_groups

    # sort lines inside each group by reading order
    for g in groups:
        g["lines"] = sorted(g["lines"], key=lambda d: (d["bbox"][1], d["bbox"][0]))

    # final sort bubbles by top-left
    groups = sorted(groups, key=lambda g: (g["bbox"][1], g["bbox"][0]))
    return groups


def image_to_base64_payload(crop_img):
    _, buffer = cv2.imencode('.jpg', crop_img)
    b64_str = base64.b64encode(buffer).decode('utf-8').replace('\n', '').replace('\r', '')
    return f"data:image/jpeg;base64,{b64_str}"

def qwen_vl_recognize_and_translate(crop_img):
    """一箭双雕：识别英文并直接翻译成中文"""
    if crop_img.shape[0] < 15 or crop_img.shape[1] < 15:
        return "", ""

    data_url = image_to_base64_payload(crop_img)

    # 这里的 Prompt 很关键，直接让它返回固定格式，方便我们切分
    prompt = "请识别图中的英文并翻译成中文。返回格式必须严格为：原文|译文"

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": prompt}
                ]
            }
        ],
        "temperature": 0.3,
        "max_tokens": 500
    }

    try:
        r = requests.post(QWEN_URL, json=payload, timeout=30)
        r.raise_for_status()
        content = r.json()["choices"][0]["message"]["content"].strip()
        
        # 处理返回结果（兼容各种奇怪的返回格式）
        if "|" in content:
            original, translated = content.split("|", 1)
            return original.strip(), translated.strip()
        else:
            # 如果模型没按格式回，就当它只回了原文（或者需要二次处理）
            return content, "" 
    except Exception as e:
        print(f"⚠️ API 请求失败: {e}")
        return "", ""

def qwen_translate_paragraph(english_text: str) -> str:
    """
    只做翻译：把同一气泡的整段英文一次性翻译成中文，减少“断词/断句”。
    """
    english_text = (english_text or "").strip()
    if not english_text:
        return ""

    prompt = (
        "你将收到【同一个漫画气泡的完整英文文本】。\n"
        "请一次性整体翻译，不要按行拆开翻译。\n\n"
        "翻译要求：\n"
        "1) 必须基于整段语义翻译，禁止逐行直译。\n"
        "2) 保持人物语气、情绪和上下文连贯，不丢关键信息。\n"
        "3) 中文要自然口语化，符合漫画对白表达。\n"
        "4) 不要添加注释、解释、括号说明或额外内容。\n"
        "5) 只输出最终中文译文。\n\n"
        f"英文完整气泡文本：{english_text}"
    )

    payload = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
        "temperature": 0.3,
        "max_tokens": 800,
    }

    try:
        r = requests.post(QWEN_URL, json=payload, timeout=60)
        r.raise_for_status()
        content = r.json()["choices"][0]["message"]["content"].strip()
        return content
    except Exception as e:
        print(f"⚠️ 翻译请求失败: {e}")
        return ""


def process_image(img_path, rel_path):
    print(f"\n🚀 正在轰炸: {img_path}")
    img = cv2.imread(img_path)
    if img is None:
        return

    ocr_result = ocr.ocr(img_path, cls=True)
    results: List[Dict[str, Any]] = []

    # 1) 用 PaddleOCR 做全页识别（按行）
    ocr_lines: List[Dict[str, Any]] = []
    if ocr_result and ocr_result[0]:
        for i, line in enumerate(ocr_result[0]):
            quad = line[0]
            text = ""
            score = None
            try:
                text = (line[1][0] or "").strip()
                score = float(line[1][1])
            except Exception:
                text = ""
                score = None
            if not text:
                continue
            if score is not None and score < 0.45:
                continue
            if not _looks_like_dialogue_text(text):
                continue
            rect = _rect_from_quad(quad)
            ocr_lines.append({"bbox": rect, "text": text, "score": score})

    # 2) 启发式聚类成“气泡/对话块”
    bubble_groups = group_lines_into_bubbles(ocr_lines)

    # 3) 每个气泡把所有行拼成段落，再整体翻译一次
    for bi, g in enumerate(bubble_groups):
        bx, by, bw, bh = g["bbox"]
        lines_text = [ln["text"] for ln in g["lines"]]
        paragraph = _normalize_paragraph(lines_text)
        if not paragraph:
            continue

        translated = qwen_translate_paragraph(paragraph)

        results.append(
            {
                "bbox": [bx, by, bw, bh],
                "original": paragraph,
                "translated": translated,
                "lines": g["lines"],  # 方便调试/后处理（渲染可忽略）
            }
        )
        print(f"   [气泡 {bi+1}] {paragraph[:60]}{'...' if len(paragraph) > 60 else ''} ➔ {translated[:40]}{'...' if len(translated) > 40 else ''}")

    # 保存 JSON，按相对路径结构
    def make_json_filename(filename):
        name, ext = os.path.splitext(filename)
        return f"{name}.json"

    json_rel_dir = os.path.dirname(rel_path)
    os.makedirs(os.path.join(OUTPUT_JSON_DIR, json_rel_dir), exist_ok=True)
    json_name = make_json_filename(os.path.basename(img_path))
    json_path = os.path.join(OUTPUT_JSON_DIR, json_rel_dir, json_name)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # 擦除逻辑
    clean_img = img.copy()
    img_h, img_w = clean_img.shape[:2]
    for b in results:
        x, y, w, h = b["bbox"]
        # 小幅自适应扩边：解决少量漏擦，同时避免过度覆盖气泡边框
        pad = int(max(8, min(14, round(min(w, h) * 0.10))))
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(img_w - 1, x + w + pad)
        y2 = min(img_h - 1, y + h + pad)
        cv2.rectangle(clean_img, (x1, y1), (x2, y2), (255, 255, 255), -1)

    def make_clean_filename(filename):
        name, ext = os.path.splitext(filename)
        import re
        m = re.match(r'^(.*?)(\d+)$', name)
        if m:
            return f"{m.group(1)}_clean{m.group(2)}{ext}"
        return f"{name}_clean{ext}"

    clean_rel_dir = os.path.dirname(rel_path)
    os.makedirs(os.path.join(OUTPUT_CLEAN_DIR, clean_rel_dir), exist_ok=True)
    clean_name = make_clean_filename(os.path.basename(img_path))
    clean_path = os.path.join(OUTPUT_CLEAN_DIR, clean_rel_dir, clean_name)
    cv2.imwrite(clean_path, clean_img)

    # 额外保存一份到输入文件夹名字+clean目录，保留相对结构
    extra_dir = os.path.join(INPUT_IMG_CLEAN_DIR, clean_rel_dir)
    os.makedirs(extra_dir, exist_ok=True)
    extra_path = os.path.join(extra_dir, clean_name)
    cv2.imwrite(extra_path, clean_img)
    print(f"✅ 额外保存清理图: {extra_path}")
    print(f"✅ 处理完成！JSON: {json_path}")


def collect_image_files(root_dir):
    image_files = []
    for dirpath, _, filenames in os.walk(root_dir):
        for name in filenames:
            if name.lower().endswith(('.jpg', '.jpeg', '.png')):
                abs_path = os.path.join(dirpath, name)
                rel_path = os.path.relpath(abs_path, root_dir)
                image_files.append((abs_path, rel_path))
    return sorted(image_files, key=lambda item: item[1])


def main():
    image_files = collect_image_files(INPUT_IMG_DIR)
    if not image_files:
        print("❌ 没有找到输入图片")
        return

    for img_path, rel_path in image_files:
        process_image(img_path, rel_path)

if __name__ == "__main__":
    main()