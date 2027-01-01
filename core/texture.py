"""纹理迁移式虚拟试衣（保留人物原有衣型轮廓，迁移新衣的颜色/印花/质感）。

纯 CPU 传统视觉方案的目标是“看起来真实”，而不是强行改变衣服版型：
1. 用官方 parse 的旧上衣掩码（或 MediaPipe 轻量人体解析的回退掩码）得到精准的旧衣轮廓；
2. 把服装图扩成一张无透明洞的“布料纹理图”（含领口内衬处理）；
3. 用服装锚点到人体/旧衣锚点的相似变换，把整张纹理映射到旧衣区域；
4. 迁移旧衣低频明暗（褶皱阴影），按带羽化的旧衣轮廓融合，头发与皮肤不受影响。
"""
from __future__ import annotations

import cv2
import numpy as np

from .garment import anchor_pairs


def _fit_affine(src, dst, w=None):
    """最小二乘拟合仿射变换（src -> dst，Nx2），返回 2x3 矩阵。"""
    S = np.asarray(src, np.float64)
    D = np.asarray(dst, np.float64)
    if w is None:
        w = np.ones(len(S), np.float64)
    w = np.asarray(w, np.float64)
    cs = (S * w[:, None]).sum(0) / w.sum()
    cd = (D * w[:, None]).sum(0) / w.sum()
    S0 = S - cs
    D0 = D - cd
    X = np.column_stack([S0, np.ones(len(S))])
    Wm = np.sqrt(w)[:, None]
    M, *_ = np.linalg.lstsq(X * Wm, D0 * Wm, rcond=None)
    A = M[:2].T
    t = cd - A @ cs
    return np.column_stack([A, t])


def dense_garment(rgba, anchors):
    """把 RGBA 服装图填充成整幅都有布料颜色的纹理图（去透明洞、去领口内衬）。"""
    rgb = rgba[:, :, :3].astype(np.float32)
    a = rgba[:, :, 3].astype(np.float32) / 255.0
    h, w = a.shape

    solid = cv2.erode((a > 0.90).astype(np.uint8),
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))).astype(bool)
    if int(solid.sum()) < 100:
        solid = a > 0.90
    if int(solid.sum()) < 20:
        return np.full((h, w, 3), 128, np.uint8)

    # 每个背景像素取最近的“实心布料”颜色，避免边缘黑边/白底。
    inv = (~solid).astype(np.uint8)
    _, labels = cv2.distanceTransformWithLabels(
        inv, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(solid)
    lab_at = labels[ys, xs]
    col = rgb[ys, xs]
    n = int(labels.max()) + 1
    sums = np.zeros((n, 3), np.float64)
    cnt = np.zeros(n, np.float64)
    np.add.at(sums, lab_at, col)
    np.add.at(cnt, lab_at, 1.0)
    mean = np.zeros((n, 3), np.float32)
    u = cnt > 0
    mean[u] = (sums[u] / cnt[u, None]).astype(np.float32)
    mean[~u] = np.median(col, 0)
    dense = mean[labels]
    # 远离衣服轮廓的背景不要继续传播边缘暗部（袖口内侧、领口阴影），
    # 统一用布料主色填充，避免长袖等版型映射到背景时出现灰黑斑块。
    inside = a > 0.5
    band = cv2.dilate(inside.astype(np.uint8), np.ones((13, 13), np.uint8)).astype(bool)
    fabric = rgb[solid] if int(solid.sum()) else col
    fabric_med = np.median(fabric, axis=0).astype(np.float32)
    dense[~band] = fabric_med

    # 浅色/白色布料上，源衣服的灰色袖口内衬、背景边缘阴影会变成明显的脏色块；
    # 把“低亮 + 低饱和”的暗灰像素拉回布料主色，同时保留红/黑等有色印花。
    med_lum = float(0.299 * fabric_med[0] + 0.587 * fabric_med[1] + 0.114 * fabric_med[2])
    if med_lum > 150:
        d = dense.astype(np.float32)
        dl = 0.299 * d[..., 0] + 0.587 * d[..., 1] + 0.114 * d[..., 2]
        sat = d.max(axis=2) - d.min(axis=2)
        dirty = (dl < 0.76 * med_lum) & (sat < 46)
        dense[dirty] = fabric_med

    # 源服装领口里的内衬/领标不是要贴到皮肤上的布料：用胸部主色替换。
    neck_y = float(anchors.get("neck", (0, h * 0.16))[1])
    neck_w = float(anchors.get("neck_w", 0.36 * w))
    cx = float(anchors.get("center_x", w * 0.5))
    y_arm = float(anchors.get("ap_l", (0, h * 0.35))[1])
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    collar = (yy <= neck_y + 0.03 * h) & (np.abs(xx - cx) <= 1.0 * neck_w)
    band = ((a > 0.85)
            & (yy > neck_y + 0.10 * max(1.0, y_arm - neck_y))
            & (yy < max(neck_y + 20.0, 0.92 * y_arm))
            & (np.abs(xx - cx) <= 0.30 * w))
    if int(band.sum()) > 50:
        dense[collar] = np.median(rgb[band], axis=0)

    return np.ascontiguousarray(dense.astype(np.uint8))


def transfer(rgb, old_mask, garment_rgba, anchors, tg, fit=1.0, protect=None,
             fallback_mask=False):
    """返回 (合成图, 新衣 alpha, 纹理图, 仿射矩阵)。"""
    h, w = rgb.shape[:2]
    base = rgb.astype(np.float32)
    old_mask = np.clip(old_mask, 0, 1).astype(np.float32)

    dense = dense_garment(garment_rgba, anchors)
    src_pairs = dict(anchor_pairs(anchors))
    names = [n for n in src_pairs if n in tg["anchors"] and n in anchors]
    if len(names) < 4:
        raise ValueError("服装锚点不足，无法完成纹理迁移")
    sp = np.array([anchors[n] for n in names], np.float32)
    dp = np.array([tg["anchors"][n] for n in names], np.float32)

    # fit < 1 时把纹理锚点向躯干中心收一点，图案显得更修身；默认 1.0 不变。
    if abs(float(fit) - 1.0) > 1e-3:
        c = np.mean([tg["anchors"]["waist_l"], tg["anchors"]["waist_r"],
                     tg["anchors"]["ap_l"], tg["anchors"]["ap_r"]], axis=0)
        dp = c + float(fit) * (dp - c)

    M = _fit_affine(sp, dp)
    col = cv2.warpAffine(dense, M, (w, h), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE).astype(np.float32)

    # 旧衣轮廓：补齐小洞、外扩少量像素吸收旧衣边缘，再羽化。
    m = (old_mask > 0.5).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    m = cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=5)
    soft = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.0)
    if fallback_mask and protect is not None:
        soft *= (1.0 - protect)
    soft = np.clip(soft, 0, 1)

    # 迁移旧衣的低频明暗（褶皱、侧光），避免纹理像贴纸。
    lum = 0.299 * base[..., 0] + 0.587 * base[..., 1] + 0.114 * base[..., 2]
    mo = old_mask > 0.4
    if int(mo.sum()) > 400:
        med = float(np.median(lum[mo]))
        sw = float(tg["info"]["sw"])
        sig = max(7.0, 0.040 * sw)
        ls = cv2.GaussianBlur(lum, (0, 0), sig)
        shade = np.clip(ls / max(1.0, med), 0.62, 1.38)
        a_src = garment_rgba[:, :, 3]
        src_px = garment_rgba[:, :, :3][a_src > 200].astype(np.float32)
        src_med = float(np.median(src_px) if src_px.size else 128.0)
        # 深色布料可以多迁移一点褶皱，浅色/白色布料少迁移，避免旧印花阴影透出。
        wgt = 0.28 if src_med < 100 else 0.16
        shade = 1.0 + wgt * (shade - 1.0)
        shade = np.clip(shade, 0.88, 1.14)
        col *= shade[..., None]

    comp = base * (1.0 - soft[..., None]) + col * soft[..., None]
    comp = np.clip(comp, 0, 255).astype(np.uint8)
    return comp, soft, col, M
