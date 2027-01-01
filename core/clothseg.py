"""预训练上衣分割（ONNX，CPU）——用于自拍/摄像头照片的旧上衣轮廓。

模型：u2net_cloth_seg（rembg 发布的 U-2-Net 服装分割 ONNX）。
输入 768×768 RGB，输出 4 个 logit 通道，经 softmax 后分别对应
背景 / 上装 / 下装 / 全身装；这里只取「上装」通道，输出 0..1 概率图。
全部在 CPU 上推理，只做上装分割，不生成或重绘人脸/身体。
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


class ClothSegmenter:
    UPPER_CHANNEL = 1  # 输出通道：0=背景 1=上装 2=下装 3=全身装

    def __init__(self, model_path: str | None = None):
        root = Path(__file__).resolve().parents[1]
        self.model_path = str(model_path or (root / "models" / "u2net_cloth_seg.onnx"))
        self.ready = False
        self.reason = ""
        self.last_ms = 0
        self._sess = None
        self._input = "input"
        self._load()

    def _load(self):
        if not Path(self.model_path).exists():
            self.reason = "缺少上装分割模型"
            return
        try:
            import onnxruntime as ort

            so = ort.SessionOptions()
            so.intra_op_num_threads = 4
            so.inter_op_num_threads = 1
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._sess = ort.InferenceSession(
                self.model_path, sess_options=so, providers=["CPUExecutionProvider"])
            self._input = self._sess.get_inputs()[0].name
            self.ready = True
        except Exception as exc:  # noqa: BLE001
            self.reason = f"上装分割模型加载失败：{exc}"

    def segment(self, rgb: np.ndarray) -> np.ndarray | None:
        """返回与原图同尺寸的上装概率图（float32 0..1）；失败返回 None。"""
        if not self.ready:
            return None
        try:
            t0 = time.perf_counter()
            h, w = rgb.shape[:2]
            x = cv2.resize(rgb, (768, 768), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            x = (x - _MEAN) / _STD
            x = np.ascontiguousarray(x.transpose((2, 0, 1))[None], dtype=np.float32)
            out = self._sess.run(None, {self._input: x})[0][0]
            # 取上装通道做 sigmoid；不要对 4 个通道整体 softmax，
            # 背景与全身装通道会让上装概率的边缘系统性偏低。
            z = np.clip(out[self.UPPER_CHANNEL], -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-z))
            p = cv2.resize(p.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
            self.last_ms = int((time.perf_counter() - t0) * 1000)
            return np.clip(p, 0.0, 1.0).astype(np.float32)
        except Exception as exc:  # noqa: BLE001
            self.reason = f"上装分割推理失败：{exc}"
            return None


def guided_refine(rgb: np.ndarray, prob: np.ndarray,
                  radius: int | None = None, eps: float = 2e-3) -> np.ndarray:
    """用图像做引导滤波的边缘感知精修（He et al., 2010）。

    分割网络在 768×768 上输出，放大回原图会糊边；以原图 RGB 为引导，
    掩码边缘会被拉回到真实颜色边界（衣领/袖口/下摆），同时不产生明显硬锯齿。
    若环境没有 ximgproc，则退化为普通的阈值 + 高斯羽化。
    """
    p = np.clip(np.asarray(prob, np.float32), 0, 1)
    h, w = p.shape[:2]
    r = int(max(2, min(h, w) * 0.006)) if radius is None else int(radius)
    try:
        if hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "guidedFilter"):
            guide = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).astype(np.float32) / 255.0
            q = cv2.ximgproc.guidedFilter(guide, p, r, eps)
            return np.clip(q, 0.0, 1.0).astype(np.float32)
    except Exception:  # noqa: BLE001
        pass
    return cv2.GaussianBlur(p, (0, 0), max(0.8, r * 0.3)).astype(np.float32)


def _arm_distance(yy, xx, pts):
    """像素到两条手臂折线（肩-肘-腕）的最小距离。"""
    def segdist(a, b):
        a = np.asarray(a, np.float32)
        b = np.asarray(b, np.float32)
        ab = b - a
        den = max(1e-3, float(ab @ ab))
        t = np.clip(((xx - a[0]) * ab[0] + (yy - a[1]) * ab[1]) / den, 0, 1)
        return np.hypot(xx - (a[0] + t * ab[0]), yy - (a[1] + t * ab[1]))
    ds = []
    for S, E, W in ((pts["r_shoulder"], pts["r_elbow"], pts["r_wrist"]),
                    (pts["l_shoulder"], pts["l_elbow"], pts["l_wrist"])):
        ds.append(np.minimum(segdist(S, E), segdist(E, W)))
    return np.minimum(ds[0], ds[1])


def _hem_from_mask(m, pts, sw, h):
    """按躯干中央列的行覆盖宽度找下摆。

    u2net 上装掩码在衣身中段通常保持稳定宽度；到真正下摆处宽度骤减。
    比“颜色梯度找边”稳定，尤其不会把腰部最强边缘误当成下摆。
    """
    cx = 0.5 * (float(pts["r_shoulder"][0]) + float(pts["l_shoulder"][0]))
    half = max(6, int(0.45 * sw))
    a0, a1 = max(0, int(cx - half)), min(m.shape[1], int(cx + half))
    rows = m[:, a0:a1].sum(axis=1).astype(np.float32)
    sy = int(0.5 * (pts["r_shoulder"][1] + pts["l_shoulder"][1]))
    top, bottom = max(0, sy), h
    peak = float(np.percentile(rows[top:bottom], 90)) if bottom > top else 0.0
    if peak <= 2:
        return None
    ys = np.where(rows > 0.25 * peak)[0]
    ys = ys[ys >= sy]
    if not len(ys):
        return None
    return float(ys.max())


def mask_from_cloth_prob(rgb: np.ndarray, prob: np.ndarray, pose: dict, seg: dict):
    """把 U-2-Net 上装概率整理成可用的旧上衣 mask。

    步骤（纯传统后处理）：
    1. 引导滤波（guided filter）把 768 的粗掩码对齐到原图衣边；
    2. 与 MediaPipe 人体区域求交，去掉背景光晕；减去皮肤/头发高置信区；
    3. 找到上衣下摆：下摆以下全部裁掉，避免把裤子/裙子误删；
    4. 若前臂被衣服覆盖（长袖），只沿肩-肘-腕走廊补回被模型漏掉的下摆以下袖管，
       短袖/无袖不补，避免把裤腰当成袖子；
    5. 开闭运算 + 最大连通域。
    返回 (float32 0..1 mask, info dict)；info 中 hem/long_sleeve/mask_source 用于界面提示。
    """
    from core.seg import hem_from_upper

    h, w = rgb.shape[:2]
    p = guided_refine(rgb, prob, radius=6, eps=2e-3)
    m = p > 0.45
    body = cv2.dilate((seg["body"] > 0.35).astype(np.uint8),
                      np.ones((9, 9), np.uint8)).astype(bool)
    m &= body
    skin = (seg["body_skin"] > 0.72) | (seg["face_skin"] > 0.75)
    hair = seg["hair"] > 0.65
    m &= ~skin & ~hair

    pts = pose["points"]
    SL = np.array(pts["r_shoulder"]); SR = np.array(pts["l_shoulder"])
    HL = np.array(pts["r_hip"]); HR = np.array(pts["l_hip"])
    SM = (SL + SR) * 0.5; HM = (HL + HR) * 0.5
    sw = max(20.0, float(np.linalg.norm(SR - SL)))
    down = HM - SM
    n = float(np.linalg.norm(down))
    down = down / n if n > 1 else np.array([0.0, 1.0], np.float32)
    torso_len = max(n, 1.55 * sw)
    hip_y = float(max(HL[1], HR[1]))
    wrist_y = float(max(pts["l_wrist"][1], pts["r_wrist"][1]))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    arm_skin = []
    for E, W in ((np.array(pts["l_elbow"]), np.array(pts["l_wrist"])),
                 (np.array(pts["r_elbow"]), np.array(pts["r_wrist"]))):
        mid = (E + W) / 2
        half = max(6, int(0.12 * sw))
        a0, a1 = max(0, int(mid[0] - half)), min(w, int(mid[0] + half))
        b0, b1 = max(0, int(mid[1] - half)), min(h, int(mid[1] + half))
        arm_skin.append(float(np.mean(seg["body_skin"][b0:b1, a0:a1])))
    long_sleeve = max(arm_skin) < 0.30

    hem = _hem_from_mask(m, pts, sw, h)
    if hem is None:
        hem = hem_from_upper(m.astype(np.float32), pose)
    if hem is None or hem > hip_y + 0.20 * torso_len:
        hem = hip_y + 0.12 * torso_len
    margin = 0.02 * torso_len
    below = yy > hem + margin
    keep = m & ~below

    if long_sleeve:
        ad = _arm_distance(yy, xx, pts)
        # 关键点在腕关节，真实袖口通常再往下 5~10cm；把走廊延伸到腕下约 15% 躯干长，
        # 否则会残留一截旧袖口（照片里表现为黑/彩色小边）。
        corridor = (ad < 0.14 * sw) & (yy <= wrist_y + 0.30 * torso_len)
        keep |= m & below & corridor

    m8 = keep.astype(np.uint8)
    m8 = cv2.morphologyEx(m8, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m8 = cv2.morphologyEx(m8, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    num, lab, stats, _ = cv2.connectedComponentsWithStats(m8, 8)
    if num > 1:
        biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        m8 = (lab == biggest).astype(np.uint8)
    info = {"mask_source": "onnx-cloth", "hem": float(hem),
            "long_sleeve": bool(long_sleeve), "cloth_ms": int(0)}
    return m8.astype(np.float32), info
