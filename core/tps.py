"""薄板样条（Thin Plate Spline）非刚性形变。

用途：把二维服装模板按人体关键点贴到真实人像上。
思路：对"目标点 -> 模板点"拟合 TPS，再在输出网格上反向采样，
      这样每个输出像素都能找到服装模板里对应的颜色。
"""
from __future__ import annotations

import cv2
import numpy as np


def _kernel(r: np.ndarray) -> np.ndarray:
    r = np.maximum(r, 1e-6)
    return r * r * np.log(r)


class TPS:
    """二维薄板样条插值器。ctrl 为控制点，values 为对应的映射值。"""

    def __init__(self, ctrl, values, lam: float = 1e-3):
        ctrl = np.asarray(ctrl, dtype=np.float64)
        values = np.asarray(values, dtype=np.float64)
        n = len(ctrl)

        dist = ((ctrl[:, None, :] - ctrl[None, :, :]) ** 2).sum(-1)
        K = _kernel(np.sqrt(dist))
        K = K + np.eye(n) * lam * (K.max() + 1e-9)

        P = np.hstack([np.ones((n, 1)), ctrl])
        A = np.zeros((n + 3, n + 3))
        A[:n, :n] = K
        A[:n, n:] = P
        A[n:, :n] = P.T

        b = np.zeros((n + 3, 2))
        b[:n] = values

        sol = np.zeros((n + 3, 2))
        try:
            sol = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            # 关键点重合等退化情形：用最小二乘兜底，避免整张图 500
            sol, *_ = np.linalg.lstsq(A, b, rcond=None)
        self.w = sol[:n]
        self.a = sol[n:]
        self.ctrl = ctrl

    def __call__(self, pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, dtype=np.float64)
        dist = ((pts[:, None, :] - self.ctrl[None, :, :]) ** 2).sum(-1)
        K = _kernel(np.sqrt(dist))
        return self.a[0] + pts @ self.a[1:] + K @ self.w


def warp_rgba(garment: np.ndarray, src_pts, dst_pts, out_hw, bbox=None):
    """把 RGBA 服装图从 src_pts 形变到 dst_pts（目标图坐标）。

    返回 (color, alpha)：与 out_hw 同尺寸，bbox 外的区域为 0。
    """
    h, w = out_hw
    if bbox is None:
        x0, y0, x1, y1 = 0, 0, w, h
    else:
        x0, y0, x1, y1 = bbox
    x0 = int(max(0, x0)); y0 = int(max(0, y0))
    x1 = int(min(w, x1)); y1 = int(min(h, y1))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None, None

    gx, gy = np.meshgrid(np.arange(x0, x1, dtype=np.float64),
                         np.arange(y0, y1, dtype=np.float64))
    query = np.stack([gx.ravel(), gy.ravel()], axis=1)

    tps = TPS(dst_pts, src_pts)
    mapped = tps(query).astype(np.float32)
    if not np.isfinite(mapped).all():
        return None, None
    map_x = mapped[:, 0].reshape(gy.shape)
    map_y = mapped[:, 1].reshape(gy.shape)

    rgb = garment[:, :, :3]
    alpha = garment[:, :, 3]

    color = cv2.remap(rgb, map_x, map_y, cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    a = cv2.remap(alpha, map_x, map_y, cv2.INTER_LINEAR,
                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    full_color = np.zeros((h, w, 3), np.float32)
    full_alpha = np.zeros((h, w), np.float32)
    full_color[y0:y1, x0:x1] = color
    full_alpha[y0:y1, x0:x1] = a
    return full_color, full_alpha
