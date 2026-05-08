from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List

import numpy as np


@dataclass(frozen=True)
class BBox:
    """Axis-aligned bounding box in xywh format."""

    x: int
    y: int
    w: int
    h: int

    def as_xywh(self) -> List[int]:
        return [int(self.x), int(self.y), int(self.w), int(self.h)]


class BaseDetector(ABC):
    """Detector abstraction: only returns bbox list."""

    @abstractmethod
    def detect(self, image_bgr: np.ndarray) -> List[BBox]:
        raise NotImplementedError
