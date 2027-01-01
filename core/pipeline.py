"""换装主流程：姿态 + 解析 + 目标几何 + TPS 变形 + 旧衣移除/肤色补全 + 融合。

设计原则：
- 不生成、不重绘大面积人脸/头发；只替换上装区域；
- 旧上衣区域先清除，再由新衣覆盖；新衣露出的胸口/手臂用局部肤色场 + 旧衣明暗补全；
- 所有几何来自人体关键点与服装模板真实轮廓，不使用固定比例硬套。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from .garment import anchor_pairs, analyze_garment, extract_alpha
from .geometry import refine_targets_from_mask, target_geometry
from .io import read_rgb, read_rgba
from .texture import transfer as texture_transfer
from .pose import PoseEstimator, PoseError
from .seg import Segmenter, hem_from_upper, upper_from_parse
from .clothseg import ClothSegmenter, mask_from_cloth_prob


class TryOnError(RuntimeError):
    pass


def _protect_mask(seg, pose, shape):
    """只保留头部（脸 + 头发）保护掩码，去掉分割边界在身体上漏出的细线。"""
    raw = np.clip(seg["hair"] * 1.30 + seg["face_skin"] * 1.30, 0, 1).astype(np.float32)
    m = (raw > 0.55).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return np.zeros(shape[:2], np.float32)
    nose = pose.get("points", {}).get("nose")
    if nose is None:
        keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    else:
        x = int(np.clip(nose[0], 0, shape[1] - 1)); y = int(np.clip(nose[1], 0, shape[0] - 1))
        keep = int(lab[y, x])
        if keep == 0:
            keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    sel = (lab == keep).astype(np.uint8)
    # 头部区域外扩一点，保护发丝/耳饰
    sel = cv2.dilate(sel, np.ones((9, 9), np.uint8))
    out = cv2.GaussianBlur(sel.astype(np.float32), (0, 0), 2.0)
    return np.clip(out * np.clip(raw * 1.2, 0, 1) * 1.4, 0, 1).astype(np.float32)


def _fill_color_from_solid(rgb, solid):
    """用最近的有效布料像素颜色填补透明区域（在目标画布上做，颜色更连贯）。"""
    rgb = rgb.astype(np.float32)
    solid = solid.astype(bool)
    if not solid.any():
        return rgb
    if solid.all():
        return rgb
    inv = (~solid).astype(np.uint8)
    _, labels = cv2.distanceTransformWithLabels(inv, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(solid)
    lab_at = labels[ys, xs]
    col = rgb[ys, xs]
    nlab = int(labels.max()) + 1
    sums = np.zeros((nlab, 3), np.float64)
    cnt = np.zeros(nlab, np.float64)
    np.add.at(sums, lab_at, col)
    np.add.at(cnt, lab_at, 1.0)
    used = cnt > 0
    mean = np.zeros((nlab, 3), np.float32)
    mean[used] = (sums[used] / cnt[used, None]).astype(np.float32)
    mean[~used] = np.median(col, axis=0)
    return np.clip(mean[labels], 0, 255).astype(np.float32)


def _extend_source_rgba(rgba, anchors):
    """Seal arm/torso gaps inside a flat-lay garment (source space).

    The sealed fabric is only used (after warping) to cover pixels of the old
    garment that the fitted new garment otherwise cannot reach; the neckline
    above the armpit stays untouched.
    """
    h, w = rgba.shape[:2]
    rgb = rgba[:, :, :3].astype(np.float32)
    a = rgba[:, :, 3].astype(np.float32) / 255.0
    hull = (a > 0.35).astype(np.uint8)
    y_arm = anchors.get("ap_l", anchors.get("y_armpit"))
    y0 = int(max(0, np.floor(float(y_arm[1]) if y_arm is not None else 0.4 * h)))
    for y in range(y0, h):
        xs = np.where(hull[y] > 0)[0]
        if len(xs) >= 2:
            hull[y, xs[0]:xs[-1] + 1] = 1
    solid = (a > 0.60).astype(np.uint8)
    solid = cv2.erode(solid, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))).astype(bool)
    if int(solid.sum()) < 100:
        solid = a > 0.60
    fill = _fill_color_from_solid(rgb, solid)
    fill = cv2.GaussianBlur(fill, (0, 0), 1.0)
    # 边缘/透明区的 RGB 往往是白底或旧抠图残色，必须在源空间全部替换为布料色，
    # 否则双线性采样会在新旧 alpha 交界处拉出浅色“缝线”
    wgt = np.clip((a - 0.90) / 0.10, 0, 1)[..., None]
    color = rgb * wgt + fill * (1.0 - wgt)
    out = rgba.copy()
    out[:, :, :3] = np.clip(color, 0, 255).astype(np.uint8)
    out[:, :, 3] = (hull * 255).astype(np.uint8)
    return out


def _poly_mask(shape, pts):
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m, [np.asarray(pts, np.int32)], 1)
    return m.astype(np.float32)


class TryOnEngine:
    def __init__(self, base_dir=None):
        self.base = Path(base_dir or Path(__file__).resolve().parents[1])
        self.catalog = json.loads((self.base / "assets" / "catalog.json").read_text(encoding="utf-8"))
        self.garments = {g["id"]: g for g in self.catalog["garments"]}
        self.persons = {p["id"]: p for p in self.catalog["persons"]}
        self._garment_cache = {}
        self._person_cache = {}
        self.pose = PoseEstimator()
        self.seg = Segmenter()
        # 预训练上衣分割：只用于没有官方 parse 的自拍/摄像头照片；
        # 模型缺失时自动退回 MediaPipe 启发式，不阻塞示例图与上传。
        try:
            self.clothseg = ClothSegmenter()
        except Exception:  # noqa: BLE001
            self.clothseg = None

    # ------------------------------------------------------------ 资源加载
    def garment(self, garment_id):
        if garment_id not in self.garments:
            raise TryOnError(f"未找到服装：{garment_id}")
        if garment_id not in self._garment_cache:
            meta = self.garments[garment_id]
            self._garment_cache[garment_id] = read_rgba(self.base / "assets" / "garments" / meta["file"])
        return self._garment_cache[garment_id]

    def _prepare_person_from_file(self, path, parse_path=None, use_parse=True):
        rgb = read_rgb(path)
        pose = self.pose.estimate(rgb)
        seg = self.seg.segments(rgb)
        if seg is None:
            raise TryOnError(f"人体解析不可用：{self.seg.reason}")
        parse_rgb = None
        if use_parse and parse_path and Path(parse_path).exists():
            parse_rgb = read_rgb(parse_path)
            if parse_rgb.shape[:2] != rgb.shape[:2]:
                parse_rgb = cv2.resize(parse_rgb, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
        return rgb, pose, seg, parse_rgb

    def person(self, person_id):
        if person_id not in self.persons:
            raise TryOnError(f"未找到示例模特：{person_id}")
        if person_id not in self._person_cache:
            meta = self.persons[person_id]
            parse_path = meta.get("parse_upper")
            if parse_path and not Path(parse_path).is_absolute():
                parse_path = self.base / "assets" / "persons" / parse_path
            rgb, pose, seg, parse_rgb = self._prepare_person_from_file(
                self.base / "assets" / "persons" / meta["file"], parse_path)
            self._person_cache[person_id] = (rgb, pose, seg, parse_rgb)
        return self._person_cache[person_id]

    # ------------------------------------------------------------ 旧衣掩码
    def _old_mask(self, rgb, pose, seg, parse_rgb):
        if parse_rgb is not None:
            up = upper_from_parse(parse_rgb)
            # 去掉特别细碎的杂点，保留 1px 级边缘
            up = cv2.morphologyEx(up, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            # 官方解析偶尔会把袖口/衣角漏成背景或邻近类别；用 MediaPipe 的
            # clothes 概率在紧邻旧衣的区域内补洞，但不越过旧衣下摆、不吞皮肤与头发。
            h, w = up.shape
            ys, xs = np.nonzero(up > 0)
            if ys.size and seg is not None:
                near = cv2.dilate(up, np.ones((17, 17), np.uint8), iterations=1)
                band = np.zeros((h, w), bool)
                band[max(0, int(ys.min()) - 4):min(h, int(ys.max()) + 1),
                     max(0, int(xs.min()) - 8):min(w, int(xs.max()) + 8)] = True
                not_skin = ((seg["body_skin"] < 0.40) & (seg["face_skin"] < 0.40)
                            & (seg["hair"] < 0.50))
                aux = near.astype(bool) & band & (seg["clothes"] > 0.55) & not_skin
                up = np.maximum(up, aux.astype(np.uint8))
                up = cv2.morphologyEx(up, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            return up.astype(np.float32), "official-parse"
        if self.clothseg is not None and self.clothseg.ready:
            prob = self.clothseg.segment(rgb)
            if prob is not None:
                mask, info = mask_from_cloth_prob(rgb, prob, pose, seg)
                if float(mask.mean()) > 0.005:
                    return mask, info["mask_source"]
        return self._heuristic_old_mask(rgb, pose, seg), "multiclass-fallback"

    def _heuristic_old_mask(self, rgb, pose, seg):
        pts = pose["points"]
        SL = np.array(pts["r_shoulder"]); SR = np.array(pts["l_shoulder"])
        HL = np.array(pts["r_hip"]); HR = np.array(pts["l_hip"])
        SM = (SL + SR) * 0.5; HM = (HL + HR) * 0.5
        sw = max(20.0, float(np.linalg.norm(SR - SL)))
        down = HM - SM
        n = max(1.0, float(np.linalg.norm(down)))
        down = down / n
        torso_len = max(n, 1.55 * sw)
        ldir = np.array([down[1], -down[0]])
        if np.dot(SL - SR, ldir) < 0:
            ldir = -ldir
        h, w = rgb.shape[:2]
        # 在躯干中心条带上找水平分界（下摆）——Lab 行均值差分
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        ts = np.linspace(0.42, 1.04, 70)
        means = []
        for t in ts:
            # 沿躯干轴取点；再取横向 ±0.28sw 的矩形均值
            c = SM + down * (t * torso_len)
            x0 = int(max(0, c[0] - 0.28 * sw)); x1 = int(min(w, c[0] + 0.28 * sw))
            y0 = int(max(0, c[1] - 3)); y1 = int(min(h, c[1] + 4))
            if x1 <= x0 or y1 <= y0:
                means.append(np.zeros(3, np.float32))
            else:
                means.append(lab[y0:y1, x0:x1].reshape(-1, 3).mean(axis=0))
        M = np.stack(means)
        k = 7
        ker = np.exp(-0.5 * (np.arange(-3, 4) / 1.6) ** 2); ker /= ker.sum()
        Ms = np.stack([np.convolve(np.pad(M[:, i], (3, 3), mode="edge"), ker, mode="valid") for i in range(3)], axis=1)
        grad = np.zeros(len(ts))
        for i in range(4, len(ts) - 4):
            grad[i] = np.linalg.norm(Ms[i + 3] - Ms[i - 3])
        mask_range = (ts >= 0.58) & (ts <= 1.02)
        idx = int(np.argmax(np.where(mask_range, grad, -1)))
        if grad[idx] > 2.4:
            t_hem = float(ts[idx])
        else:
            t_hem = 0.84
        hem_y = float(SM[1] + down[1] * t_hem * torso_len)
        y_top = int(max(0, SM[1] - 0.22 * torso_len))
        y_bot = int(min(h - 1, hem_y + 0.01 * h))
        clothes = (seg["clothes"] > 0.35).astype(np.float32)
        m = np.zeros((h, w), np.float32)
        m[y_top:y_bot + 1] = clothes[y_top:y_bot + 1]
        # 限制在躯干横向范围内，避免误删旁边的同色物体
        xy = np.arange(w)[None, :]
        xcenter = SM[0] + (HM[0] - SM[0]) * ((np.arange(h)[:, None] - SM[1]) / max(1.0, down[1] * torso_len + 1e-6))
        xcenter = np.clip(xcenter, 0, w - 1)
        reach = 0.70 * sw
        m = m * ((np.abs(xy - xcenter) <= reach).astype(np.float32))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        return m

    # ------------------------------------------------------------ 肤色场
    @staticmethod
    def _skin_fill(rgb, old_mask, seg, person_mask, parse_skin=None):
        """为旧衣区域生成肤色底：最近可见皮肤色 + 旧衣低频明暗。"""
        h, w = rgb.shape[:2]
        if parse_skin is not None:
            skin_vis = (parse_skin > 0.5).astype(np.uint8)
        else:
            skin_vis = np.clip(seg["body_skin"] + seg["face_skin"], 0, 1)
            skin_vis = (skin_vis > 0.5).astype(np.uint8)
        # 避免用被旧衣遮挡的区域当采样
        skin_vis[(old_mask > 0.5) | (seg["clothes"] > 0.5)] = 0
        if int(skin_vis.sum()) < 50:
            # 兜底：用画面中人物区域的高明度暖色像素
            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
            cand = ((hsv[..., 1] > 25) & (hsv[..., 1] < 180) & (hsv[..., 0] > 3) & (hsv[..., 0] < 35)
                    & (hsv[..., 2] > 60) & (person_mask > 0.5)).astype(np.uint8)
            skin_vis = cand
        if int(skin_vis.sum()) < 20:
            fill = np.array([205, 165, 140], np.float32)
            return np.broadcast_to(fill, rgb.shape).copy()

        # 最近皮肤像素传播（distanceTransformWithLabels 的零像素标签映射）
        inv = (1 - skin_vis).astype(np.uint8)
        _, labels = cv2.distanceTransformWithLabels(inv, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        srclab = labels[skin_vis > 0]
        maxlab = int(labels.max()) + 1
        # 每个标签对应一个可见皮肤像素的 Lab 颜色
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        lab_at = lab[skin_vis > 0]
        # labels 在零像素上的值是唯一标签；直接用 (label -> avg color)
        sums = np.zeros((maxlab, 3), np.float64)
        cnt = np.zeros(maxlab, np.float64)
        np.add.at(sums, srclab, lab_at)
        np.add.at(cnt, srclab, 1.0)
        cnt_safe = np.maximum(cnt, 1.0)
        mean_lab = (sums / cnt_safe[:, None]).astype(np.float32)
        # 未使用的标签回退到全局皮肤中位数
        global_med = np.median(lab_at, axis=0)
        used = cnt > 0
        mean_lab[~used] = global_med
        fill_lab = mean_lab[labels]
        # 强平滑得到连续肤色场
        sig = max(6.0, 0.035 * min(h, w))
        fill_lab = cv2.GaussianBlur(fill_lab, (0, 0), sig)
        # 只保留 a/b 的慢变与 L 的平滑；肤色 L 参考中位数
        skin_l = float(np.median(lab_at[:, 0]))
        fill_lab[..., 0] = skin_l * 0.7 + fill_lab[..., 0] * 0.3
        fill_rgb = cv2.cvtColor(np.clip(fill_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)

        # 用旧衣的衣褶明暗给皮肤加体积感
        old = rgb.astype(np.float32)
        lum = 0.299 * old[..., 0] + 0.587 * old[..., 1] + 0.114 * old[..., 2]
        m = old_mask > 0.4
        if int(m.sum()) > 500:
            med = float(np.median(lum[m]))
            sig2 = max(5.0, 0.024 * min(h, w))
            lum_blur = cv2.GaussianBlur(lum, (0, 0), sig2)
            shade = np.clip(lum_blur / max(1.0, med), 0.55, 1.35)
            # 黑色衣物的明暗起伏较弱，放大一点点；白色衣物不放大
            shade = 1.0 + 0.60 * (shade - 1.0)
            shade = np.clip(shade, 0.72, 1.18)
            fill_rgb *= shade[..., None]
        return np.clip(fill_rgb, 0, 255).astype(np.float32)

    # ------------------------------------------------------------ 主渲染
    def _render(self, rgb, pose, seg, parse_rgb, garment_rgba, anchors, fit=1.0,
                old_mask=None, step=1):
        """纹理迁移式换装：保留原衣轮廓，迁移新衣颜色/印花/质感。"""
        h, w = rgb.shape[:2]
        if old_mask is None:
            old_mask, mask_src = self._old_mask(rgb, pose, seg, parse_rgb)
        else:
            mask_src = "provided"
        old_mask = np.clip(old_mask, 0, 1).astype(np.float32)

        protect = _protect_mask(seg, pose, rgb.shape)
        old_hem = hem_from_upper(old_mask, pose)
        tg = target_geometry(pose, anchors, fit, old_hem)
        # 用旧衣真实轮廓校正肩缝、领口、腰围、下摆，使图案落在正确的人体位置。
        if old_mask.sum() > 500:
            tg = refine_targets_from_mask(pose, anchors, tg, old_mask, old_hem, fit)

        src_pairs = anchor_pairs(anchors)
        dst_pairs = []
        names = []
        for name, sp in src_pairs:
            if name in tg["anchors"]:
                names.append(name)
                dst_pairs.append(tg["anchors"][name])
        if len(names) < 4:
            raise TryOnError("服装模板锚点不足，无法建立变形关系")
        src_pts = np.array([dict(src_pairs)[n] for n in names], np.float64)
        dst_pts = np.array(dst_pairs, np.float64)

        try:
            comp, a, color, _M = texture_transfer(
                rgb, old_mask, garment_rgba, anchors, tg, fit=fit,
                protect=protect, fallback_mask=(mask_src != "official-parse"),
            )
        except ValueError as exc:
            raise TryOnError(str(exc)) from exc

        # ---------------- 指标与提示 ----------------
        vis = pose.get("visibility", {})
        key_names = ["l_shoulder", "r_shoulder", "l_hip", "r_hip"]
        key_conf = float(np.mean([vis.get(k, 0.8) for k in key_names]))
        key_conf = float(np.clip(key_conf, 0, 1))
        if float(a.sum()) > 1e-3:
            fit_score = float(np.clip((a * old_mask).sum() / max(1e-3, old_mask.sum()), 0, 1))
            leak = float((a * protect).sum() / max(1e-3, a.sum()))
            protect_score = float(np.clip(1.0 - 2.5 * leak, 0, 1))
        else:
            fit_score = protect_score = 0.0
        composite = float(np.clip(0.42 * key_conf + 0.40 * fit_score + 0.18 * protect_score, 0, 1))
        removed = 1.0  # 旧衣区域整体被新纹理替换

        notes = ["纹理迁移模式：保留人物原有衣型轮廓，替换服装颜色、印花与质感。"]
        if mask_src == "onnx-cloth":
            notes.append("自拍/摄像头照片：使用预训练上装分割（ONNX）+ 引导滤波提取旧衣轮廓。")
        elif mask_src != "official-parse":
            notes.append("未提供官方分析图，旧衣轮廓由轻量人体解析估计，边缘可能不够精细。")
        if abs(float(fit) - 1.0) > 1e-3:
            notes.append("版型滑杆已按比例调整纹理缩放；纹理迁移不改变衣服外轮廓。")
        if old_hem is None:
            notes.append("未能精确识别旧衣下摆，纹理按躯干范围覆盖。")

        metrics = {
            "composite": round(composite * 100, 1),
            "keypoint": round(key_conf * 100, 1),
            "fit": round(fit_score * 100, 1),
            "protect": round(protect_score * 100, 1),
            "old_removed": round(removed * 100, 1),
        }
        ys, xs = np.nonzero(a > 0.05)
        roi = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())) if xs.size else (0, 0, 0, 0)
        debug = {
            "target_pts": dst_pts, "src_pts": src_pts, "names": names,
            "tg": tg, "alpha": a, "old_mask": old_mask, "skin": None,
            "garment_roi": roi, "mask_source": mask_src,
            "color": color, "M": _M,
        }
        return {
            "image": comp, "metrics": metrics, "notes": notes,
            "old_hem": old_hem, "mask_source": mask_src, "debug": debug,
        }

    # ------------------------------------------------------------ 对外接口
    def try_on_preset(self, person_id, garment_id, fit=1.0):
        t0 = time.perf_counter()
        rgb, pose, seg, parse_rgb = self.person(person_id)
        garment = self.garment(garment_id)
        anchors = self.garments[garment_id]["anchors"]
        res = self._render(rgb, pose, seg, parse_rgb, garment, anchors, fit=fit)
        res["elapsed_ms"] = int((time.perf_counter() - t0) * 1000)
        return res

    def try_on_upload(self, rgb, garment_id, fit=1.0, parse_rgb=None):
        t0 = time.perf_counter()
        rgb = np.ascontiguousarray(rgb[:, :, :3], dtype=np.uint8)
        pose = self.pose.estimate(rgb)
        seg = self.seg.segments(rgb)
        if seg is None:
            raise TryOnError(f"人体解析不可用：{self.seg.reason}")
        garment = self.garment(garment_id)
        anchors = self.garments[garment_id]["anchors"]
        res = self._render(rgb, pose, seg, parse_rgb, garment, anchors, fit=fit)
        res["elapsed_ms"] = int((time.perf_counter() - t0) * 1000)
        return res

    def try_on_upload_garment(self, rgb, garment_rgb, garment_alpha=None, fit=1.0,
                              neck_w=0.36, neck_d=0.105):
        """使用用户上传的服装图（自动抠图/分析锚点）。"""
        t0 = time.perf_counter()
        rgb = np.ascontiguousarray(rgb[:, :, :3], dtype=np.uint8)
        alpha = extract_alpha(garment_rgb, garment_alpha)
        # 裁剪并限制尺寸
        ys, xs = np.nonzero(alpha > 127)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        pad = int(0.02 * max(x1 - x0, y1 - y0))
        H, W = alpha.shape
        x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
        x1, y1 = min(W, x1 + pad), min(H, y1 + pad)
        rgb_c = garment_rgb[y0:y1, x0:x1]
        a_c = alpha[y0:y1, x0:x1]
        scale = min(1.0, 720.0 / max(rgb_c.shape[:2]))
        if scale < 1.0:
            nw, nh = max(1, round(rgb_c.shape[1] * scale)), max(1, round(rgb_c.shape[0] * scale))
            rgb_c = cv2.resize(rgb_c, (nw, nh), interpolation=cv2.INTER_AREA)
            a_c = cv2.resize(a_c, (nw, nh), interpolation=cv2.INTER_NEAREST)
        result = analyze_garment(a_c, {"w": neck_w, "d": neck_d})
        garment = np.dstack([rgb_c, result["alpha"]])
        anchors = result["anchors"]
        pose = self.pose.estimate(rgb)
        seg = self.seg.segments(rgb)
        if seg is None:
            raise TryOnError(f"人体解析不可用：{self.seg.reason}")
        res = self._render(rgb, pose, seg, None, garment, anchors, fit=fit)
        res["elapsed_ms"] = int((time.perf_counter() - t0) * 1000)
        return res
