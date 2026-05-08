"""
OCR 气泡 bbox 后处理：所有启发式只在此模块计算；下游仅读 ``should_*`` 与 ``render_policy``。

SKIP_ALL（不译/不擦/不叠）仅用于**高置信度下的短非对白类**内容；**禁止**仅凭 bbox 面积或长宽比判 SFX/装饰。
正常英文对白（句式、足够词数、或高 OCR 置信）**永不** SKIP_ALL。

流水线动作三元组（唯一真源）：
- ``should_inpaint`` / ``should_translate`` / ``should_render_text``
- ``render_policy`` 仅由三元组派生（见 ``render_policy_from_action_triple``）。
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Set

# 几何仅作「装饰/条带」的弱提示，须与短文本 + 语义联合，不得单独触发 SKIP_ALL
MAX_BOX_AREA_RATIO_WEAK_HINT = 0.12
MIN_ASPECT_RATIO_WEAK_HINT = 0.2
MAX_ASPECT_RATIO_WEAK_HINT = 8.0

MIN_CONFIDENCE_FOR_INPAINT = 0.6
# 判定「像 SFX/UI」时 OCR 须足够可信，且对话框优先：过高置信一律不当 SFX
MIN_CONF_HIGH_FOR_SFX_CLASS = 0.65
DIALOG_PRIORITY_MIN_CONF = 0.75
MAX_WORDS_VERY_SHORT = 2  # 严格 < 3 词即 0～2

RENDER_POLICY_NORMAL_REPLACE = "NORMAL_REPLACE"
RENDER_POLICY_SKIP_INPAINT_RENDER = "SKIP_INPAINT_RENDER"
RENDER_POLICY_SKIP_INPAINT_RENDER_OVERLAY = "SKIP_INPAINT_RENDER_OVERLAY"
RENDER_POLICY_SKIP_ALL = "SKIP_ALL"

_SPEECH_LIKE_STARTERS: Set[str] = frozenset(
    {
        "i",
        "we",
        "you",
        "he",
        "she",
        "they",
        "it",
        "the",
        "a",
        "an",
        "what",
        "why",
        "how",
        "where",
        "when",
        "who",
        "which",
        "whose",
        "dont",
        "don't",
        "cant",
        "can't",
        "wont",
        "won't",
        "didnt",
        "didn't",
        "doesnt",
        "doesn't",
        "isnt",
        "isn't",
        "arent",
        "aren't",
        "wasnt",
        "wasn't",
        "werent",
        "weren't",
        "haven't",
        "hasn't",
        "hadn't",
        "wouldn't",
        "couldn't",
        "shouldn't",
        "please",
        "well",
        "oh",
        "ah",
        "um",
        "hmm",
        "hey",
        "hi",
        "hello",
        "yes",
        "no",
        "wait",
        "look",
        "listen",
        "come",
        "go",
        "stop",
        "help",
        "sure",
        "maybe",
    }
)


def _norm_word_token(w: str) -> str:
    return re.sub(r"^[^a-z0-9']+|[^a-z0-9']+$", "", w.lower())


def _bubble_text(lines: List[Dict[str, Any]]) -> str:
    parts = [str(ln.get("text", "")).strip() for ln in lines]
    return " ".join(p for p in parts if p).strip()


def _english_word_count(text: str) -> int:
    if not (text or "").strip():
        return 0
    return len(re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text))


def _has_sentence_structure(text: str) -> bool:
    """句号/问号/感叹号、足够长的分句，或明显从句标点。"""
    t = (text or "").strip()
    if not t:
        return False
    if re.search(r"[.!?]", t):
        return True
    if "," in t and _english_word_count(t) >= 4:
        return True
    if _english_word_count(t) >= 6:
        return True
    if any(q in t for q in ('"', "'", "\u201c", "\u201d", "\u2018", "\u2019")):
        return True
    return False


def _is_speech_like_text(text: str) -> bool:
    """更像对白/叙述，而非孤立音效字。"""
    t = (text or "").strip()
    if not t:
        return False
    if _has_sentence_structure(t):
        return True
    wc = _english_word_count(t)
    if wc >= 4:
        return True
    letters = len(re.findall(r"[A-Za-z]", t))
    if letters >= 14:
        return True
    if wc >= 3:
        return True
    words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", t)
    if len(words) >= 2:
        if _norm_word_token(words[0]) in _SPEECH_LIKE_STARTERS:
            return True
    if len(words) >= 1 and _norm_word_token(words[0]) in _SPEECH_LIKE_STARTERS and wc >= 2:
        return True
    if re.search(r"\b(?:n't|'re|'ll|'ve|'d|'m)\b", t.lower()):
        return True
    if wc >= 2 and re.search(r"[a-z]", t):
        return True
    return False


def _must_never_skip_all(text: str, conf: float) -> bool:
    """正常英文对白/句子：禁止进入 SKIP_ALL。"""
    if float(conf) > DIALOG_PRIORITY_MIN_CONF:
        return True
    if _is_speech_like_text(text):
        return True
    if _has_sentence_structure(text):
        return True
    if _english_word_count(text) >= 4:
        return True
    return False


def _geo_decor_hint(area_ratio: float, aspect_ratio: float) -> bool:
    return (
        area_ratio > MAX_BOX_AREA_RATIO_WEAK_HINT
        or aspect_ratio > MAX_ASPECT_RATIO_WEAK_HINT
        or aspect_ratio < MIN_ASPECT_RATIO_WEAK_HINT
    )


def _is_sfx_semantic(
    text: str,
    conf: float,
) -> bool:
    """
    语义 + 置信：高可信、极短、无语句结构，且未被对白规则覆盖（由调用方结合 NEVER 规则）。
    """
    c = float(conf)
    if c < MIN_CONF_HIGH_FOR_SFX_CLASS:
        return False
    if c > DIALOG_PRIORITY_MIN_CONF:
        return False
    if _is_speech_like_text(text):
        return False
    wc = _english_word_count(text)
    if wc > MAX_WORDS_VERY_SHORT:
        return False
    if _has_sentence_structure(text):
        return False
    return len((text or "").strip()) > 0


def _decorative_skip_all_semantic(
    text: str,
    conf: float,
    area_ratio: float,
    aspect_ratio: float,
) -> bool:
    """
    「装饰/UI」SKIP_ALL：极低语义结构 + 短文本 + 几何弱提示 + 置信在可判定噪声段内。
    单独大面积或极端长宽比**不足**以触发。
    """
    c = float(conf)
    if c < MIN_CONF_HIGH_FOR_SFX_CLASS or c > DIALOG_PRIORITY_MIN_CONF:
        return False
    if _must_never_skip_all(text, c):
        return False
    if _english_word_count(text) > MAX_WORDS_VERY_SHORT:
        return False
    if _has_sentence_structure(text) or _is_speech_like_text(text):
        return False
    if not _geo_decor_hint(area_ratio, aspect_ratio):
        return False
    return len((text or "").strip()) > 0


def render_policy_from_action_triple(
    should_inpaint: bool,
    should_translate: bool,
    should_render_text: bool,
) -> str:
    """由三元组唯一确定 ``render_policy``；非法组合直接抛错。"""
    si, st, sr = bool(should_inpaint), bool(should_translate), bool(should_render_text)
    if si and st and sr:
        return RENDER_POLICY_NORMAL_REPLACE
    if (not si) and st and (not sr):
        return RENDER_POLICY_SKIP_INPAINT_RENDER
    if (not si) and st and sr:
        return RENDER_POLICY_SKIP_INPAINT_RENDER_OVERLAY
    if (not si) and (not st) and (not sr):
        return RENDER_POLICY_SKIP_ALL
    raise ValueError(
        f"无效动作三元组: should_inpaint={si} should_translate={st} should_render_text={sr}"
    )


def apply_action_triple_to_item(
    item: Dict[str, Any],
    should_inpaint: bool,
    should_translate: bool,
    should_render_text: bool,
) -> None:
    """写入三元组、派生 ``render_policy``、并同步遗留字段 ``skip_inpaint``。"""
    item["should_inpaint"] = bool(should_inpaint)
    item["should_translate"] = bool(should_translate)
    item["should_render_text"] = bool(should_render_text)
    item["render_policy"] = render_policy_from_action_triple(should_inpaint, should_translate, should_render_text)
    item["skip_inpaint"] = not bool(should_inpaint)


def apply_skip_inpaint_overlay_flag(results: List[Dict[str, Any]], enabled: bool) -> None:
    """
    运行时显式开启「SKIP_INPAINT_RENDER 仍叠字」：仅把 (F,T,F) 提升为 (F,T,T)，并刷新 policy。

    必须在写 JSON / render 前调用，以便落盘与绘制一致。
    """
    if not enabled:
        return
    for item in results:
        if item.get("render_policy") != RENDER_POLICY_SKIP_INPAINT_RENDER:
            continue
        if not item.get("should_translate"):
            continue
        apply_action_triple_to_item(item, False, True, True)


def _min_line_score(lines: List[Dict[str, Any]]) -> float:
    scores: List[float] = []
    for ln in lines:
        v = ln.get("confidence", ln.get("score", 1.0))
        try:
            scores.append(float(v) if v is not None else 0.0)
        except (TypeError, ValueError):
            scores.append(0.0)
    return min(scores) if scores else 1.0


def annotate_bubble_inpaint_policy(
    item: Dict[str, Any],
    page_w: int,
    page_h: int,
    *,
    preserve_original_image: bool = False,
) -> None:
    """
    就地写入诊断字段与动作三元组 / ``render_policy``。

    Parameters
    ----------
    item :
        需含 ``bbox`` [x,y,w,h]；可选 ``lines``（含 text、score）。
    """
    page_area = max(1, int(page_w) * int(page_h))

    item["mark_as_sfx"] = False
    item["mark_as_low_quality"] = False
    item["treat_as_decorative_text"] = False
    item.pop("inpaint_skip_reasons", None)
    item.pop("bubble_confidence", None)
    item.pop("area_ratio", None)
    item.pop("aspect_ratio", None)
    item.pop("is_sfx_semantic", None)
    item.pop("is_decorative_skip_all", None)

    if preserve_original_image:
        item["inpaint_skip_reasons"] = ["preserve_original_image"]
        apply_action_triple_to_item(item, False, False, False)
        return

    bb = item.get("bbox")
    if not bb or len(bb) != 4:
        item["inpaint_skip_reasons"] = ["invalid_bbox"]
        apply_action_triple_to_item(item, False, False, False)
        return

    x, y, w, h = int(bb[0]), int(bb[1]), int(bb[2]), int(bb[3])
    w = max(1, w)
    h = max(1, h)
    box_area = w * h
    area_ratio = box_area / float(page_area)
    aspect_ratio = w / float(h)

    lines = item.get("lines") or []
    bubble_text = _bubble_text(lines)
    conf = _min_line_score(lines)
    item["bubble_confidence"] = conf
    item["area_ratio"] = area_ratio
    item["aspect_ratio"] = aspect_ratio

    reasons: List[str] = []

    if conf < MIN_CONFIDENCE_FOR_INPAINT:
        item["mark_as_low_quality"] = True
        reasons.append("low_confidence")

    never_skip_all = _must_never_skip_all(bubble_text, conf)

    sfx_sem = _is_sfx_semantic(bubble_text, conf)
    decor_sem = _decorative_skip_all_semantic(bubble_text, conf, area_ratio, aspect_ratio)
    item["is_sfx_semantic"] = bool(sfx_sem)
    item["is_decorative_skip_all"] = bool(decor_sem)

    if sfx_sem and not never_skip_all:
        item["mark_as_sfx"] = True
        reasons.append("sfx_semantic_short_highconf")
    if decor_sem and not never_skip_all and not sfx_sem:
        item["treat_as_decorative_text"] = True
        reasons.append("decorative_semantic_geo")

    skip_all = (sfx_sem or decor_sem) and not never_skip_all

    if skip_all:
        item["inpaint_skip_reasons"] = reasons or ["skip_all_non_dialogue"]
        apply_action_triple_to_item(item, False, False, False)
        return

    if item["mark_as_low_quality"]:
        item["inpaint_skip_reasons"] = reasons
        apply_action_triple_to_item(item, False, True, False)
        return

    apply_action_triple_to_item(item, True, True, True)


def apply_inpaint_policy_to_results(
    results: List[Dict[str, Any]],
    page_w: int,
    page_h: int,
    *,
    preserve_original_image: bool = False,
) -> None:
    """对整页 results 逐条标注擦除/翻译/叠字策略。"""
    for item in results:
        annotate_bubble_inpaint_policy(
            item,
            page_w,
            page_h,
            preserve_original_image=preserve_original_image,
        )
