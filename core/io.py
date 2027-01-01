"""带中文路径支持的图像读写。

Windows 上 cv2.imread / cv2.imwrite 对非 ASCII 路径可能静默失败，
本项目统一通过 PIL 读写文件，内存中始终使用 RGB / RGBA。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def read_rgb(path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB")).copy()


def read_rgba(path) -> np.ndarray:
    with Image.open(path) as im:
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            return np.asarray(im.convert("RGBA")).copy()
        rgb = np.asarray(im.convert("RGB")).copy()
        alpha = np.full(rgb.shape[:2] + (1,), 255, np.uint8)
        return np.concatenate([rgb, alpha], axis=2)


def write_rgb(path, img: np.ndarray, quality: int | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(np.asarray(img, dtype=np.uint8))
    if path.suffix.lower() in (".jpg", ".jpeg"):
        im.save(path, quality=quality or 92, subsampling=1)
    else:
        im.save(path)


def read_mask_file(path, size=None) -> np.ndarray:
    """读取单通道/调色板蒙版，返回 0/1 float32。"""
    with Image.open(path) as im:
        arr = np.asarray(im.convert("L"), dtype=np.uint8)
    m = (arr > 127).astype(np.float32)
    if size is not None and (m.shape[1], m.shape[0]) != tuple(size):
        import cv2
        m = cv2.resize(m, tuple(size), interpolation=cv2.INTER_NEAREST)
    return m
