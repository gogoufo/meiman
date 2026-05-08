from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


def _to_int_tuple(rect: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
    x, y, w, h = rect
    return int(x), int(y), int(w), int(h)


def render_debug_layout(
    image: np.ndarray,
    bubble_box: Tuple[int, int, int, int],
    polygon: Optional[List[Tuple[int, int]]] = None,
    text_rects: Optional[List[Tuple[int, int, int, int]]] = None,
    fill_ratio: Optional[float] = None,
    score: Optional[float] = None,
    output_path: Optional[str] = None,
) -> np.ndarray:
    """
    Draw debug overlays:
    - bubble bbox
    - polygon boundary
    - final text area rectangles
    - fill ratio and score
    """
    canvas = image.copy()
    x, y, w, h = _to_int_tuple(bubble_box)

    # BBox in yellow
    cv2.rectangle(canvas, (x, y), (x + w, y + h), (0, 255, 255), 2)

    # Polygon in green
    if polygon and len(polygon) >= 3:
        pts = np.array(polygon, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas, [pts], True, (0, 255, 0), 2)

    # Text area in blue
    if text_rects:
        for r in text_rects:
            rx, ry, rw, rh = _to_int_tuple(r)
            cv2.rectangle(canvas, (rx, ry), (rx + rw, ry + rh), (255, 0, 0), 2)

    labels = []
    if fill_ratio is not None:
        labels.append(f"fill={fill_ratio:.3f}")
    if score is not None:
        labels.append(f"score={score:.2f}")
    if labels:
        text = " | ".join(labels)
        cv2.putText(
            canvas,
            text,
            (x, max(20, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

    if output_path:
        cv2.imwrite(output_path, canvas)
    return canvas


def render_debug_from_result(
    image: np.ndarray,
    bubble_item: Dict[str, Any],
    layout_meta: Dict[str, Any],
    output_path: str,
) -> np.ndarray:
    """
    Convenience wrapper for batch debugging.
    Expects:
    - bubble_item: {'bbox': [...], 'polygon': [...]}
    - layout_meta: {'line_rects': [...], 'fill_ratio': x, 'score': y}
    """
    bbox = tuple(bubble_item["bbox"])
    polygon = bubble_item.get("polygon")
    text_rects = layout_meta.get("line_rects")
    fill_ratio = layout_meta.get("fill_ratio")
    score = layout_meta.get("score")

    return render_debug_layout(
        image=image,
        bubble_box=bbox,  # type: ignore[arg-type]
        polygon=polygon,
        text_rects=text_rects,
        fill_ratio=fill_ratio,
        score=score,
        output_path=output_path,
    )

