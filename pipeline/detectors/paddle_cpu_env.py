"""
PaddleOCR / Paddle 推理：**仅 CPU 回退**，不探测、不初始化 CUDA。

在首次 ``import paddle`` / ``paddleocr`` 之前调用 ``apply_paddle_cpu_fallback_env()``，
避免 GPU 版 Paddle 在无可用时仍访问 CUDA 导致崩溃。

本仓库漫画流水线以 CPU 为唯一前提；不引入 GPU 修复路径。
"""

from __future__ import annotations

import os


def apply_paddle_cpu_fallback_env() -> None:
    """屏蔽 GPU、关闭 Paddle GPU 相关开关（best-effort，兼容多版本）。"""
    # 对进程内后续 CUDA 可见设备置空，阻止 Paddle 走 GPU 推理路径
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("FLAGS_use_gpu", "0")
    os.environ.setdefault("FLAGS_use_cudnn", "0")
    os.environ.setdefault("PADDLE_USE_GPU", "0")
