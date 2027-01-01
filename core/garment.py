"""上装模板几何分析。

输入：去掉背景后的上装前景图（alpha 0/255）与可选的领口开孔参数。
输出：
- 挖掉领口内里后的 alpha（露出颈部/锁骨皮肤，而不是把衣领内衬糊在胸口）；
- 一组源控制点（领口、领口两侧、肩缝、腋下、腰、下摆、袖管中心/边缘）；
- 袖型（long / short / sleeveless）与关键行坐标。

约定：画面左侧记作 l_，对应人体姿态中的 right_shoulder（解剖学右侧）。
"""
from __future__ import annotations

import cv2
import numpy as np


def extract_alpha(rgb: np.ndarray, alpha: np.ndarray | None = None,
                  bg_tol: float = 16.0) -> np.ndarray:
    """从 RGB 图提取服装前景 alpha。

    有 alpha 通道直接使用；否则把图像边缘视为背景色，从边界做 Lab 距离泛洪。
    只适合纯色/浅色棚拍底；如果服装与底同色导致前景过小，会抛 ValueError。
    """
    if alpha is not None and int(np.asarray(alpha).max()) > 0:
        return np.asarray(alpha, np.uint8).copy()
    h, w = rgb.shape[:2]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    border = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]], axis=0)
    bg = np.median(border, axis=0)
    dist = np.sqrt(((lab - bg) ** 2).sum(axis=2))
    cand = (dist < bg_tol).astype(np.uint8)
    ff = np.where(cand > 0, 255, 0).astype(np.uint8)
    mask = np.zeros((h + 2, w + 2), np.uint8)
    for x in range(0, w, max(1, w // 40)):
        for y in (0, h - 1):
            if ff[y, x] == 255:
                cv2.floodFill(ff, mask, (x, y), 128)
    for y in range(0, h, max(1, h // 40)):
        for x in (0, w - 1):
            if ff[y, x] == 255:
                cv2.floodFill(ff, mask, (x, y), 128)
    out = (ff != 128).astype(np.uint8) * 255
    out = cv2.morphologyEx(out, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, comp, stats, _ = cv2.connectedComponentsWithStats((out > 127).astype(np.uint8), 8)
    if n > 1:
        keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        out = (comp == keep).astype(np.uint8) * 255
    if parse_ratio(out) < 0.06:
        raise ValueError("服装与背景颜色太接近，无法自动抠图：请上传透明底 PNG，或选用内置服装")
    return out


def parse_ratio(alpha: np.ndarray) -> float:
    return float((np.asarray(alpha) > 127).mean())


def _runs(row: np.ndarray, min_gap: int = 3) -> list[tuple[int, int]]:
    xs = np.flatnonzero(row)
    if xs.size == 0:
        return []
    cuts = np.flatnonzero(np.diff(xs) > min_gap)
    out, s = [], 0
    for c in list(cuts) + [len(xs) - 1]:
        out.append((int(xs[s]), int(xs[c])))
        s = c + 1
    return out


def _run_at(runs, x):
    for a, b in runs:
        if a <= x <= b:
            return (a, b)
    if not runs:
        return None
    return min(runs, key=lambda r: min(abs(r[0] - x), abs(r[1] - x)))


def _side_runs(runs, torso):
    left, right = [], []
    if torso is None:
        return left, right
    ta, tb = torso
    for a, b in runs:
        if b < ta - 2:
            left.append((a, b))
        elif a > tb + 2:
            right.append((a, b))
    return left, right


def _soft_cut_neck(alpha: np.ndarray, cx: float, y_top: int, width: float, depth: float) -> np.ndarray:
    """从服装顶部中央挖一个半椭圆领口，返回 uint8 alpha。"""
    h, w = alpha.shape
    a = alpha.astype(np.float32).copy()
    if width <= 2 or depth <= 2:
        return alpha.copy()
    half = width * 0.5
    y0 = max(0, int(y_top))
    y1 = min(h - 1, int(y_top + depth))
    for y in range(y0, y1 + 1):
        t = (y - y0) / max(1.0, depth)  # 0 at top ... 1 at bottom
        hw = half * np.sqrt(max(0.0, 1.0 - t * t))
        xa, xb = int(round(cx - hw)), int(round(cx + hw))
        xa, xb = max(0, xa), min(w - 1, xb)
        if xb >= xa:
            a[y, xa:xb + 1] = 0
    # 领口边缘 1px 柔化
    return np.clip(a, 0, 255).astype(np.uint8)


def analyze_garment(alpha: np.ndarray, neck_open: dict | None = None) -> dict:
    """自动推导上装结构；alpha 是原始前景（未被挖领口）。"""
    raw = (alpha > 127).astype(np.uint8)
    ys, xs = np.nonzero(raw)
    if len(xs) < 800:
        raise ValueError("服装前景太小，请上传完整、清晰的上装图")
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    H, W = raw.shape

    # 顶部边界（每列第一个前景像素）
    ytop = np.full(W, H, np.int32)
    for x in range(x0, x1 + 1):
        col = np.flatnonzero(raw[:, x])
        if col.size:
            ytop[x] = int(col[0])

    # 躯干参考行（偏下，避免袖子/胸口干扰）
    y_ref = int(round(y0 + 0.66 * bh))
    runs_ref = _runs(raw[y_ref])
    if not runs_ref:
        raise ValueError("无法分析服装主体")
    mx = (x0 + x1) * 0.5
    torso_ref = min(runs_ref, key=lambda r: abs((r[0] + r[1]) * 0.5 - mx))
    # 取与中心重叠的最大 run
    near = [r for r in runs_ref if r[0] - 0.05 * bw <= mx <= r[1] + 0.05 * bw]
    if near:
        torso_ref = max(near, key=lambda r: r[1] - r[0])
    center_x = (torso_ref[0] + torso_ref[1]) * 0.5

    torso_w_ref = torso_ref[1] - torso_ref[0]
    ws = []
    for y in range(max(y0, int(y_ref - 0.07 * bh)), min(y1, int(y_ref + 0.07 * bh)) + 1):
        r = _run_at(_runs(raw[y]), int(center_x))
        if r is not None:
            ws.append(r[1] - r[0])
    if ws:
        torso_w_ref = int(np.median(ws))

    # ---- 先计算未挖领口时的腋下、下摆、肩缝 ----
    y_armpit = None
    for y in range(y0 + int(0.10 * bh), y_ref):
        r = _run_at(_runs(raw[y]), int(center_x))
        if r is None:
            continue
        w = r[1] - r[0]
        if 0.55 * torso_w_ref <= w <= 1.15 * torso_w_ref:
            y_armpit = y
            break
    if y_armpit is None:
        y_armpit = int(y0 + 0.38 * bh)
    y_armpit = int(np.clip(y_armpit, y0 + int(0.12 * bh), y_ref))

    # 下摆：从 y_ref 往下，中央 run 连续存在且宽度足够
    hem_y = y_ref
    missing = 0
    for y in range(y_ref, y1 + 1):
        r = _run_at(_runs(raw[y]), int(center_x))
        if r is not None and (r[1] - r[0]) >= 0.5 * torso_w_ref:
            hem_y = y
            missing = 0
        else:
            missing += 1
            if missing > 4:
                break
    hem_y = int(np.clip(hem_y, y_ref + 4, y1))

    def span(y, A=None):
        A = raw if A is None else A
        r = _run_at(_runs(A[y]), int(center_x))
        return r if r is not None else (int(center_x), int(center_x))

    def c_at(y, A=None):
        r = span(y, A)
        return (r[0] + r[1]) * 0.5

    # 肩缝：领口两侧 26% 宽度处的顶部轮廓
    def top_at(xq):
        xq = int(np.clip(round(xq), x0, x1))
        xa, xb = max(x0, xq - 3), min(x1, xq + 3)
        yy = ytop[xa:xb + 1]
        yy = yy[yy < H]
        return (float(xq), float(np.median(yy)) if yy.size else float(y0))

    sh_l = top_at(center_x - 0.27 * bw)
    sh_r = top_at(center_x + 0.27 * bw)
    y_sh_top = int(round(min(sh_l[1], sh_r[1], ytop[max(x0, int(center_x - 0.1 * bw)):
                                                      min(x1, int(center_x + 0.1 * bw))].min())))

    # ---- 领口开孔 ----
    if neck_open is None:
        nw_frac, nd_frac = 0.36, 0.105
    else:
        nw_frac = float(neck_open.get("w", 0.36))
        nd_frac = float(neck_open.get("d", 0.105))
    neck_w = float(np.clip(nw_frac * bw, 0.16 * bw, 0.50 * bw))
    neck_d = float(np.clip(nd_frac * bh, 0.030 * bh, 0.20 * bh))
    # 开孔顶部：中央区域的顶部轮廓中位数，保证从领口上沿开始挖
    cx_i = int(round(center_x))
    half_i = int(round(neck_w * 0.5))
    band_top = ytop[max(x0, cx_i - half_i):min(x1, cx_i + half_i) + 1]
    band_top = band_top[band_top < H]
    y_cut_top = int(np.median(band_top)) if band_top.size else y0
    y_cut_top = max(y0, y_cut_top - 1)
    cut_alpha = _soft_cut_neck(alpha, center_x, y_cut_top, neck_w, neck_d)
    cut_bin = cut_alpha > 127
    # 领口开孔后，肩缝/腋下/下摆的几何仍用原始 alpha；仅在挖口后重新确认 ytop
    y_neck = y_cut_top + neck_d

    # ---- 控制点 ----
    A = raw
    ap = span(y_armpit, A)
    y_waist = int(round(y_armpit + 0.55 * (hem_y - y_armpit)))
    wa = span(y_waist, A)
    he = span(max(hem_y - 3, y_armpit + 4), A)
    y_chest = int(round(y_armpit + 0.22 * (hem_y - y_armpit)))
    y_mid = int(round(y_armpit + 0.62 * (hem_y - y_armpit)))
    anchors = {
        "neck": (float(center_x), float(y_neck)),
        "neck_l": (float(center_x - 0.47 * neck_w), float(y_cut_top + 0.18 * neck_d)),
        "neck_r": (float(center_x + 0.47 * neck_w), float(y_cut_top + 0.18 * neck_d)),
        "sh_l": sh_l, "sh_r": sh_r,
        "ap_l": (float(ap[0]), float(y_armpit)), "ap_r": (float(ap[1]), float(y_armpit)),
        "waist_l": (float(wa[0]), float(y_waist)), "waist_r": (float(wa[1]), float(y_waist)),
        "hem_l": (float(he[0]), float(hem_y)), "hem_r": (float(he[1]), float(hem_y)),
        "chest_c": (c_at(y_chest, A), float(y_chest)),
        "mid_c": (c_at(y_mid, A), float(y_mid)),
        "hem_c": (c_at(hem_y, A), float(hem_y)),
    }

    # ---- 袖子 ----
    # 长袖判据：腋下以下出现左右都与躯干分离的袖管 run
    sep_rows = []
    for y in range(y_armpit, min(y1, hem_y) + 1):
        runs = _runs(raw[y])
        torso = _run_at(runs, int(center_x))
        left, right = _side_runs(runs, torso)
        if left and right:
            sep_rows.append(y)
    # 袖管是否真的伸到躯干下半段（排除只有胸部外扩褶皱的情况）
    long_rows = [y for y in sep_rows if y >= y_armpit + 0.22 * (hem_y - y_armpit)]
    is_long = len(long_rows) > max(8, int(0.05 * bh))

    # 短袖轮廓：在肩线以下、腋下以上，找到最外侧 x 的范围
    if not is_long:
        # 每行左右外缘
        ext_l, ext_r = {}, {}
        for y in range(max(0, int(min(sh_l[1], sh_r[1]))), min(H, y_armpit + 3)):
            r = _run_at(_runs(raw[y]), int(center_x))
            if r is not None:
                ext_l[y] = ext_r[y] = r
        # 袖子存在的外缘：左袖外缘接近 bbox 左边界
        left_sleeve_rows = [y for y, (a, b) in ext_l.items() if a <= x0 + 0.14 * bw]
        right_sleeve_rows = [y for y, (a, b) in ext_r.items() if b >= x1 - 0.14 * bw]
        # 袖型：无袖 / 短袖
        max_ext_l = min((ext_l[y][0] for y in ext_l), default=x0)
        max_ext_r = max((ext_r[y][1] for y in ext_r), default=x1)
        sleeve_reach_l = (min(sh_l[0], center_x - (center_x - sh_l[0])) - max_ext_l) / max(1.0, bw)
        # 若外缘只比肩缝多出很少（< 7% 宽度），视为无袖
        extra_l = (sh_l[0] - max_ext_l) / max(1.0, bw)
        extra_r = (max_ext_r - sh_r[0]) / max(1.0, bw)
        sleeveless = (extra_l < 0.065 and extra_r < 0.065)
        if sleeveless:
            anchors["sleeve_type"] = "sleeveless"
        else:
            anchors["sleeve_type"] = "short"
            for side, sign, rows, ext in (
                    ("l", -1, left_sleeve_rows, ext_l),
                    ("r", 1, right_sleeve_rows, ext_r)):
                sh = np.array(anchors["sh_" + side], np.float64)
                # 肩点以下的袖管行；没有明显外扩时取肩下 10% 身高
                if rows:
                    ys_l = [y for y in rows if y >= sh[1]]
                    cuff_y = max(ys_l) if ys_l else max(rows)
                else:
                    cuff_y = min(H - 1, int(sh[1] + 0.10 * bh))
                cuff_y = max(cuff_y, int(sh[1]) + 4)
                mid_y = (int(sh[1]) + cuff_y) // 2
                # 外侧 x 由该行轮廓外缘给出；内侧 x 近似为腋下躯干边缘
                r_mid = ext.get(mid_y) or _run_at(_runs(raw[mid_y]), int(center_x))
                r_cuff = ext.get(cuff_y - 2) or ext.get(cuff_y) or r_mid
                if side == "l":
                    outer_mid, outer_cuff = r_mid[0], r_cuff[0]
                    inner_mid, inner_cuff = anchors["ap_l"][0], anchors["ap_l"][0]
                else:
                    outer_mid, outer_cuff = r_mid[1], r_cuff[1]
                    inner_mid, inner_cuff = anchors["ap_r"][0], anchors["ap_r"][0]
                anchors[f"sl_{side}_top"] = anchors["sh_" + side]
                anchors[f"sl_{side}_mid_c"] = ((outer_mid + inner_mid) * 0.5, float(mid_y))
                anchors[f"sl_{side}_mid_a"] = (float(min(outer_mid, inner_mid)), float(mid_y))
                anchors[f"sl_{side}_mid_b"] = (float(max(outer_mid, inner_mid)), float(mid_y))
                anchors[f"sl_{side}_cuff_c"] = ((outer_cuff + inner_cuff) * 0.5, float(cuff_y))
                anchors[f"sl_{side}_cuff_a"] = (float(min(outer_cuff, inner_cuff)), float(cuff_y))
                anchors[f"sl_{side}_cuff_b"] = (float(max(outer_cuff, inner_cuff)), float(cuff_y))
                anchors[f"sl_{side}_cuff_y"] = float(cuff_y)
                anchors[f"sl_{side}_mid_y"] = float(mid_y)

    if is_long:
        anchors["sleeve_type"] = "long"
        for side in ("l", "r"):
            rows = []
            for y in range(y_armpit, y1 + 1):
                runs = _runs(raw[y])
                torso = _run_at(runs, int(center_x))
                left, right = _side_runs(runs, torso)
                cand = left if side == "l" else right
                if cand:
                    r = cand[-1] if side == "l" else cand[0]
                    rows.append((y, r))
            if not rows:
                continue
            cuff_y, cuff_run = rows[-1]
            mid_y, mid_run = rows[len(rows) // 2]
            anchors[f"sl_{side}_top"] = anchors["sh_" + side]
            for nm, run, yy in (("mid", mid_run, mid_y), ("cuff", cuff_run, cuff_y)):
                anchors[f"sl_{side}_{nm}_c"] = ((run[0] + run[1]) * 0.5, float(yy))
                anchors[f"sl_{side}_{nm}_a"] = (float(run[0]), float(yy))
                anchors[f"sl_{side}_{nm}_b"] = (float(run[1]), float(yy))
            anchors[f"sl_{side}_cuff_y"] = float(cuff_y)
            anchors[f"sl_{side}_mid_y"] = float(mid_y)

    anchors.update({
        "bbox": [x0, y0, x1, y1],
        "center_x": float(center_x),
        "y0": float(y0), "y1": float(y1),
        "y_armpit": float(y_armpit), "y_hem": float(hem_y),
        "y_neck_top": float(y_cut_top), "neck_w": float(neck_w), "neck_d": float(neck_d),
        "torso_w": float(torso_w_ref),
        "bw": float(bw), "bh": float(bh),
    })
    return {"anchors": anchors, "alpha": cut_alpha}


def anchor_pairs(anchors: dict) -> list[tuple[str, tuple]]:
    names = ["neck", "neck_l", "neck_r", "sh_l", "sh_r", "ap_l", "ap_r",
             "waist_l", "waist_r", "hem_l", "hem_r", "chest_c", "mid_c", "hem_c"]
    for side in ("sl_l", "sl_r"):
        for k in ("top", "mid_c", "mid_a", "mid_b", "cuff_c", "cuff_a", "cuff_b"):
            names.append(f"{side}_{k}")
    pairs = [(n, anchors[n]) for n in names if n in anchors]
    # 胸部两侧的附加控制点：把领口压缩的影响限制在上胸，避免胸前印花被 TPS 拉弯
    if "chest_l" not in anchors and all(k in anchors for k in ("neck", "ap_l", "ap_r")):
        n = anchors["neck"]; al = anchors["ap_l"]; ar = anchors["ap_r"]
        y = 0.5 * (float(n[1]) + 0.5 * (float(al[1]) + float(ar[1])))
        cx = 0.5 * (float(al[0]) + float(ar[0]))
        hw = 0.42 * abs(float(ar[0]) - float(al[0]))
        pairs.append(("chest_l", (cx - hw, y)))
        pairs.append(("chest_r", (cx + hw, y)))
    return pairs
