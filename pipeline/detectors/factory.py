from __future__ import annotations

from .base import BaseDetector
from .ctd_detector import CTDDetector
from .paddle_detector import PaddleDetector


def create_detector(name: str) -> BaseDetector:
    n = (name or "paddle").strip().lower()
    if n == "paddle":
        return PaddleDetector()
    if n == "ctd":
        # Hard-disable CTD detectors in this project.
        raise ValueError("CTD detector is disabled in this project; use paddle instead.")
    if n == "hybrid":
        # hybrid is handled by bbox sidecar logic, but we keep CTD disabled anyway.
        raise ValueError("hybrid detector is disabled in this project; use paddle instead.")
    raise ValueError(f"Unsupported detector: {name}")
