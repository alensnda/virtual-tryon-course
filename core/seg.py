"""人体多类解析与 VITON 官方 parse 辅助。

MediaPipe Selfie Multiclass（CPU）给出 6 类软掩码：
0 背景 / 1 头发 / 2 身体皮肤 / 3 脸部皮肤 / 4 衣服 / 5 其他（鞋、配饰）。

对内置示例模特，优先使用 VITON-HD 官方 image-parse-v3 的上衣类别来得到
精确的旧衣掩码；对用户上传照片则退回 MediaPipe 解析 + 启发式下摆检测。
"""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

CLASS_NAMES = ["background", "hair", "body_skin", "face_skin", "clothes", "others"]


class Segmenter:
    def __init__(self, model_path: str | None = None):
        root = Path(__file__).resolve().parents[1]
        self.model_path = str(model_path or (root / "models" / "selfie_multiclass_256x256.tflite"))
        self.ready = False
        self.reason = ""
        self._seg = None
        self._mp = None
        self._load()

    def _load(self):
        if not os.path.exists(self.model_path):
            self.reason = "缺少多类解析模型"
            return
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            with open(self.model_path, "rb") as f:
                model_data = f.read()
            opts = vision.ImageSegmenterOptions(
                base_options=mp_python.BaseOptions(model_asset_buffer=model_data),
                output_category_mask=True,
                output_confidence_masks=True,
                running_mode=vision.RunningMode.IMAGE,
            )
            self._seg = vision.ImageSegmenter.create_from_options(opts)
            self._mp = mp
            self.ready = True
        except Exception as exc:
            self.reason = f"多类解析不可用：{exc}"

    def segments(self, rgb: np.ndarray) -> dict | None:
        """返回与原图同尺寸的软掩码 dict；失败返回 None。"""
        if not self.ready:
            return None
        try:
            h, w = rgb.shape[:2]
            arr = np.ascontiguousarray(rgb)
            res = self._seg.segment(
                self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=arr))
            out = {}
            # 优先用置信度图（边缘更自然）
            conf = getattr(res, "confidence_masks", None)
            if conf is not None and len(conf) >= 6:
                for i, name in enumerate(CLASS_NAMES):
                    m = conf[i].numpy_view().astype(np.float32)
                    if m.shape[:2] != (h, w):
                        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
                    out[name] = np.clip(m, 0.0, 1.0)
            else:
                cats = res.category_mask.numpy_view().astype(np.uint8)
                if cats.shape[:2] != (h, w):
                    cats = cv2.resize(cats, (w, h), interpolation=cv2.INTER_NEAREST)
                for i, name in enumerate(CLASS_NAMES):
                    m = (cats == i).astype(np.float32)
                    out[name] = cv2.GaussianBlur(m, (0, 0), 1.0)
            out["body"] = np.clip(1.0 - out["background"], 0.0, 1.0)
            return out
        except Exception as exc:
            self.reason = f"多类解析推理失败：{exc}"
            return None


def upper_from_parse(parse_rgb: np.ndarray) -> np.ndarray:
    """VITON-HD image-parse-v3 中上衣标签 (254,85,0) 的 0/1 掩码。"""
    d = np.sqrt(((parse_rgb.astype(np.float32) - np.array([254, 85, 0], np.float32)) ** 2).sum(axis=2))
    return (d < 60).astype(np.float32)


# parse-v3 里属于裸露皮肤的颜色：脸、脖子、左右手臂（两套配色都列出）
_PARSE_SKIN_COLORS = (
    (0, 0, 254), (85, 51, 0), (51, 169, 220), (0, 254, 254),
)


def skin_from_parse(parse_rgb: np.ndarray) -> np.ndarray:
    """VITON-HD 解析图中的皮肤区域（脸/颈/手臂），用于生成不被衣服污染的肤色场。"""
    p = parse_rgb.astype(np.float32)
    out = np.zeros(p.shape[:2], np.float32)
    for c in _PARSE_SKIN_COLORS:
        d = np.sqrt(((p - np.array(c, np.float32)) ** 2).sum(axis=2))
        out = np.maximum(out, (d < 48).astype(np.float32))
    return out


def _runs(row: np.ndarray, min_gap: int = 2):
    xs = np.flatnonzero(row)
    if xs.size == 0:
        return []
    cuts = np.flatnonzero(np.diff(xs) > min_gap)
    out, s = [], 0
    for c in list(cuts) + [len(xs) - 1]:
        out.append((int(xs[s]), int(xs[c])))
        s = c + 1
    return out


def hem_from_upper(upper: np.ndarray, pose: dict) -> float | None:
    """从旧上衣掩码的中心区域估计下摆 y（只用于决定新衣下摆落在哪）。"""
    h, w = upper.shape
    pts = pose["points"]
    SL = np.array(pts["r_shoulder"])
    SR = np.array(pts["l_shoulder"])
    HL = np.array(pts["r_hip"])
    HR = np.array(pts["l_hip"])
    SM = (SL + SR) * 0.5
    HM = (HL + HR) * 0.5
    sw = max(20.0, float(np.linalg.norm(SR - SL)))
    down = HM - SM
    n = float(np.linalg.norm(down))
    down = down / n if n > 1 else np.array([0.0, 1.0])
    torso_len = max(n, 1.55 * sw)
    ldir = np.array([down[1], -down[0]])
    if np.dot(SL - SR, ldir) < 0:
        ldir = -ldir
    U = upper > 0.5
    y0 = max(0, int(SM[1] + 0.28 * torso_len))
    y1 = min(h - 1, int(SM[1] + 1.12 * torso_len))
    widths = []
    rows = []
    for y in range(y0, y1 + 1):
        # 中心线在当前行的 x
        cx = float(SM[0] + (HM[0] - SM[0]) * ((y - SM[1]) / max(1.0, n)))
        row = U[y]
        rs = _runs(row)
        if not rs:
            widths.append(0)
            continue
        r = next((r for r in rs if r[0] - 3 <= cx <= r[1] + 3), None)
        if r is None:
            widths.append(0)
        else:
            widths.append(r[1] - r[0])
    if not widths:
        return None
    widths = np.asarray(widths, float)
    # 中位数宽度作为躯干参考
    pos = widths[widths > 0]
    if pos.size < 10:
        return None
    ref = float(np.median(pos))
    # 从下往上找第一个仍然足够宽的中心 run；优先限制在躯干中下部
    for i in range(len(widths) - 1, -1, -1):
        if widths[i] >= 0.45 * ref and widths[i] > 0:
            return float(y0 + i)
    return None
