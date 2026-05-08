from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any, List, Set

import numpy as np

from .base import BBox, BaseDetector

logger = logging.getLogger(__name__)

_REPO_SUBPATH = Path("third_party") / "comic-text-detector"
_DEFAULT_MODEL_REL = Path("data") / "comictextdetector.pt"

_ctd_text_detector = None


def _manhua_root() -> Path:
    # pipeline/detectors/ctd_detector.py -> repo root
    return Path(__file__).resolve().parent.parent.parent


def _resolve_ctd_root() -> Path:
    env = (os.environ.get("COMIC_TEXT_DETECTOR_ROOT") or "").strip()
    if env:
        return Path(env).resolve()
    return (_manhua_root() / _REPO_SUBPATH).resolve()


def _default_model_path() -> Path:
    env = (os.environ.get("COMIC_TEXT_DETECTOR_MODEL") or "").strip()
    if env:
        return Path(env).resolve()
    return _resolve_ctd_root() / _DEFAULT_MODEL_REL


def _evict_non_ctd_utils_modules(ctd_root: Path) -> None:
    """
    PaddleOCR may bind ``sys.modules['utils']`` to ``ppocr.utils`` (``utils/__init__.py``, no ``general.py``).
    That blocks CTD's ``from utils.general import …`` even with CTD first on ``sys.path``.
    """
    ctd_root = ctd_root.resolve()
    keys = sorted(
        [k for k in sys.modules if k == "utils" or k.startswith("utils.")],
        key=len,
        reverse=True,
    )
    for k in keys:
        mod = sys.modules.get(k)
        if mod is None:
            continue
        under_ctd = False
        file = getattr(mod, "__file__", None)
        if file:
            try:
                under_ctd = Path(file).resolve().is_relative_to(ctd_root)
            except (ValueError, TypeError, OSError):
                under_ctd = str(file).startswith(str(ctd_root))
        paths = getattr(mod, "__path__", None)
        if not under_ctd and paths:
            for p in paths:
                try:
                    if Path(p).resolve().is_relative_to(ctd_root):
                        under_ctd = True
                        break
                except (ValueError, TypeError, OSError):
                    if str(p).startswith(str(ctd_root)):
                        under_ctd = True
                        break
        if not under_ctd:
            del sys.modules[k]


def _sys_path_entries_stub_utils(ctd_root: Path) -> List[str]:
    """
    ``sys.path`` entries under which ``utils`` is a regular package without ``general.py``.

    Typical case: ``…/site-packages/paddleocr/ppocr`` (PaddleOCR adds it during import). Those must be
    hidden while CTD imports, then restored so Paddle keeps working.
    """
    ctd_root = ctd_root.resolve()
    out: List[str] = []
    seen: Set[str] = set()
    for p in list(sys.path):
        if not p or p in seen:
            continue
        try:
            base = Path(p).resolve()
        except OSError:
            continue
        if base == ctd_root:
            continue
        if (base / "utils" / "__init__.py").is_file() and not (base / "utils" / "general.py").is_file():
            out.append(p)
            seen.add(p)
    return out


def _get_ctd_text_detector():
    """
    Lazy singleton for dmMaze/comic-text-detector ``TextDetector``.

    Repo: ``third_party/comic-text-detector`` (or ``COMIC_TEXT_DETECTOR_ROOT``).
    Weights: ``data/comictextdetector.pt`` (or ``COMIC_TEXT_DETECTOR_MODEL``).
    """
    global _ctd_text_detector
    if _ctd_text_detector is not None:
        return _ctd_text_detector

    repo = _resolve_ctd_root()
    model = _default_model_path()
    if not repo.is_dir():
        raise FileNotFoundError(f"CTD repo not found: {repo}")
    if not model.is_file():
        raise FileNotFoundError(
            f"CTD model not found: {model}. Download comictextdetector.pt from "
            "manga-image-translator release beta-0.2.1 into CTD data/."
        )

    # Isolate CTD imports: PaddleOCR leaves ``ppocr`` on ``sys.path`` with a top-level ``utils`` package
    # that wins over CTD's namespace-style ``utils`` (see ``utils.general`` in basemodel).
    ctd_root = repo.resolve()
    ctd_root_s = str(ctd_root)
    _evict_non_ctd_utils_modules(ctd_root)
    stub_utils_paths = _sys_path_entries_stub_utils(ctd_root)
    for sp in stub_utils_paths:
        while sp in sys.path:
            sys.path.remove(sp)
    while ctd_root_s in sys.path:
        sys.path.remove(ctd_root_s)
    sys.path.insert(0, ctd_root_s)
    try:
        from inference import TextDetector  # type: ignore

        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        _ctd_text_detector = TextDetector(
            model_path=str(model),
            input_size=1024,
            device=device,
            act="leaky",
        )
        logger.info("CTD TextDetector ready device=%s model=%s", device, model)
        return _ctd_text_detector
    finally:
        if sys.path and sys.path[0] == ctd_root_s:
            sys.path.pop(0)
        for sp in stub_utils_paths:
            if sp not in sys.path:
                sys.path.append(sp)


def get_ctd_text_blocks(image_bgr: np.ndarray) -> List[Any]:
    """
    Run Comic Text Detector and return raw ``blk_list`` (``TextBlock`` with ``xyxy`` + ``lines`` polygons).

    Used by the main OCR path: CTD proposes regions / lines; PaddleOCR runs recognition on crops.
    """
    if image_bgr is None or image_bgr.size == 0:
        return []
    det = _get_ctd_text_detector()
    _mask, _mask_refined, blk_list = det(image_bgr)
    return list(blk_list) if blk_list else []


class CTDDetector(BaseDetector):
    """Comic Text Detector (dmMaze/comic-text-detector): block-level xyxy → xywh ``BBox``."""

    def detect(self, image_bgr: np.ndarray) -> List[BBox]:
        if image_bgr is None or image_bgr.size == 0:
            return []
        try:
            det = _get_ctd_text_detector()
            _mask, _mask_refined, blk_list = det(image_bgr)
        except Exception as e:
            logger.warning("CTD detect failed: %s", e)
            return []

        out: List[BBox] = []
        for blk in blk_list:
            x1, y1, x2, y2 = blk.xyxy[:4]
            ix1, iy1, ix2, iy2 = int(x1), int(y1), int(x2), int(y2)
            out.append(BBox(x=ix1, y=iy1, w=max(1, ix2 - ix1), h=max(1, iy2 - iy1)))
        return out
