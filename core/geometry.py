"""人体姿态 -> 服装目标控制点。

上半身几何全部建立在 BlazePose 关键点上：
- 肩线中点 SM → 髋线中点 HM 为躯干轴，肩宽 sw 为尺度单位；
- 领口、肩缝、腋下、腰、下摆由解剖比例推导，贴合不同身高/体型；
- 袖子沿 肩→肘→腕 的折线弧长采样，短袖取上臂 ~40%，长袖取到腕前。
"""
from __future__ import annotations

import math

import numpy as np


def _unit(v):
    v = np.asarray(v, np.float64)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else np.zeros_like(v)


def _interp(t, a, b):
    return a + (b - a) * t


def arm_point(chain, f):
    """沿肩-肘-腕折线按总弧长比例 f 采样；返回 (点, 切向, 该段半径参考)。"""
    S, E, W = chain
    l1 = float(np.linalg.norm(E - S))
    l2 = float(np.linalg.norm(W - E))
    L = max(1e-6, l1 + l2)
    d = max(0.0, min(1.0, float(f))) * L
    if d <= l1 or l2 < 1e-6:
        t = d / max(1e-6, l1)
        p = S + (E - S) * t
        return p, _unit(E - S)
    t = (d - l1) / max(1e-6, l2)
    return E + (W - E) * t, _unit(W - E)


def _arm_chain(pose, side, down, ldir, sw, torso_len, visibility=None):
    """返回稳健的三点链 S,E,W。低可见度手臂退化为自然下垂。"""
    vis = visibility or {}
    if side == "l":
        S = np.array(pose["r_shoulder"], np.float64)
        E = np.array(pose["r_elbow"], np.float64)
        W = np.array(pose["r_wrist"], np.float64)
        vis_e = vis.get("r_elbow", 1.0)
        vis_w = vis.get("r_wrist", 1.0)
    else:
        S = np.array(pose["l_shoulder"], np.float64)
        E = np.array(pose["l_elbow"], np.float64)
        W = np.array(pose["l_wrist"], np.float64)
        vis_e = vis.get("l_elbow", 1.0)
        vis_w = vis.get("l_wrist", 1.0)
    # 自然下垂的参考肘/腕：肩下 45% / 88% 躯干长，略微外展
    fallback_E = S + down * 0.45 * torso_len + ldir * 0.02 * sw
    fallback_W = S + down * 0.88 * torso_len + ldir * 0.01 * sw
    # 肘/腕明显异常（跑到肩上方或折回躯干内）时也退化
    def suspicious(p, frac):
        v = p - S
        along = float(np.dot(v, down))
        return along < 0.12 * torso_len * (1.0 if frac < 0.7 else 1.6) or along > 1.5 * torso_len
    if vis_e < 0.35 or suspicious(E, 0.5):
        E = fallback_E
    if vis_w < 0.35 or suspicious(W, 0.9):
        W = fallback_W
    # 若前臂/手腕跑到肩膀上方（举手），仍跟随关键点，否则按躯干轴校正
    return (S, E, W)


def target_geometry(pose: dict, anchors: dict, fit: float = 1.0,
                    old_hem_y: float | None = None) -> dict:
    """由服装源锚点与人体姿态生成目标锚点（dict，key 与源锚点同名）。"""
    pts = pose["points"]
    vis = pose.get("visibility", {})
    SL = np.array(pts["r_shoulder"], np.float64)  # 画面左
    SR = np.array(pts["l_shoulder"], np.float64)  # 画面右
    HL = np.array(pts["r_hip"], np.float64)
    HR = np.array(pts["l_hip"], np.float64)
    SM = (SL + SR) * 0.5
    HM = (HL + HR) * 0.5
    sw = float(np.linalg.norm(SR - SL))
    if sw < 20:
        sw = float(np.linalg.norm(HR - HL)) or 100.0
    down = _unit(HM - SM)
    if not np.isfinite(down).all() or np.linalg.norm(down) < 0.5:
        down = np.array([0.0, 1.0])
    # 侧向：与躯干轴垂直，指向画面左
    ldir = np.array([down[1], -down[0]])
    # 确保 ldir 指向 SL 一侧
    if np.dot(SL - SR, ldir) < 0:
        ldir = -ldir
    rdir = -ldir
    torso_len = float(np.linalg.norm(HM - SM))
    torso_len = max(torso_len, 1.55 * sw, 60.0)

    def C(t):
        return SM + down * (t * torso_len)

    # 垂直比例（经验值，来自 VITON-HD 正/半侧身模特）
    t_neck = 0.02
    t_arm = 0.22
    t_waist = 0.57
    if old_hem_y is not None:
        t_hem = float(np.dot(np.array([0.0, old_hem_y], np.float64) - SM, down) / torso_len)
        t_hem = float(np.clip(t_hem, 0.62, 1.02))
    else:
        t_hem = 0.86
    t_chest = t_arm + 0.22 * (t_hem - t_arm)
    t_mid = t_arm + 0.62 * (t_hem - t_arm)
    # 身体宽度：肩关节宽 sw 作单位；fit 为松紧微调
    w_arm_h = 0.53 * sw * fit
    w_waist_h = 0.455 * sw * fit
    w_hem_h = 0.50 * sw * fit

    out = {}
    out["neck"] = C(t_neck)
    # 领口两端 = 颈根两侧（略高于领口最低点）。注意必须低于肩缝，
    # 否则 TPS 会把肩颈布料上下翻转（表现为领口撕裂、印花打结）。
    out["neck_l"] = C(t_neck) - down * (0.080 * torso_len) + ldir * (0.185 * sw)
    out["neck_r"] = C(t_neck) - down * (0.080 * torso_len) - ldir * (0.185 * sw)
    # 肩缝 = 肩峰外上方；关键点在肩关节（偏低偏内），需上移并略外扩
    out["sh_l"] = SL + ldir * (0.100 * sw) - down * (0.230 * sw)
    out["sh_r"] = SR + rdir * (0.100 * sw) - down * (0.230 * sw)
    out["ap_l"] = C(t_arm) + ldir * w_arm_h
    out["ap_r"] = C(t_arm) - ldir * w_arm_h
    out["waist_l"] = C(t_waist) + ldir * w_waist_h
    out["waist_r"] = C(t_waist) - ldir * w_waist_h
    out["hem_l"] = C(t_hem) + ldir * w_hem_h
    out["hem_r"] = C(t_hem) - ldir * w_hem_h
    out["chest_c"] = C(t_chest)
    out["mid_c"] = C(t_mid)
    out["hem_c"] = C(t_hem)
    # 上胸两侧：与源服装 anchor_pairs 中的附加控制点对应，稳定胸前印花/口袋
    t_up = t_neck + 0.5 * (t_arm - t_neck)
    p_up = C(t_up)
    hw_up = 0.84 * w_arm_h
    out["chest_l"] = p_up + ldir * hw_up
    out["chest_r"] = p_up - ldir * hw_up

    # ---- 袖子 ----
    sleeve_type = anchors.get("sleeve_type", "short")
    scale_x = (2.0 * w_arm_h) / max(1.0, float(anchors.get("torso_w", 300.0)))
    if sleeve_type in ("long", "short"):
        f_cuff = 0.95 if sleeve_type == "long" else 0.40
        chain_l = _arm_chain(pts, "l", down, ldir, sw, torso_len, vis)
        chain_r = _arm_chain(pts, "r", down, rdir, sw, torso_len, vis)
        for side, sign, chain in (("l", 1, chain_l), ("r", -1, chain_r)):
            S_c, E_c, W_c = chain
            src_top = anchors.get(f"sl_{side}_top")
            src_mid_y = anchors.get(f"sl_{side}_mid_y")
            src_cuff_y = anchors.get(f"sl_{side}_cuff_y")
            if src_top is None or src_mid_y is None or src_cuff_y is None:
                continue
            span_y = max(8.0, src_cuff_y - src_top[1])
            t_mid = t_neck if False else float(np.clip((src_mid_y - src_top[1]) / span_y, 0.1, 0.95)) * f_cuff
            p_mid, tang_mid = arm_point(chain, t_mid)
            p_cuff, tang_cuff = arm_point(chain, f_cuff)
            n = np.array([-tang_cuff[1], tang_cuff[0]])
            if np.dot(n, ldir * sign) < 0:
                n = -n
            n_mid = np.array([-tang_mid[1], tang_mid[0]])
            if np.dot(n_mid, ldir * sign) < 0:
                n_mid = -n_mid

            # 袖口/中段半径：由模板真实宽度按躯干缩放，并夹在合理范围
            def src_half_width(nm):
                a = anchors.get(f"sl_{side}_{nm}_a")
                b = anchors.get(f"sl_{side}_{nm}_b")
                if a is None or b is None:
                    return None
                return abs(b[0] - a[0]) * 0.5
            hw_cuff = src_half_width("cuff")
            hw_mid = src_half_width("mid")
            if sleeve_type == "long":
                r_cuff = np.clip((hw_cuff or 0.06 * sw) * scale_x * 0.82, 0.038 * sw, 0.085 * sw)
                r_mid = np.clip((hw_mid or 0.08 * sw) * scale_x * 0.82, 0.060 * sw, 0.125 * sw)
            else:
                r_cuff = np.clip((hw_cuff or 0.14 * sw) * scale_x * 0.90, 0.085 * sw, 0.165 * sw)
                r_mid = np.clip((hw_mid or 0.16 * sw) * scale_x * 0.90, 0.090 * sw, 0.175 * sw)
            out[f"sl_{side}_top"] = out["sh_" + side]
            out[f"sl_{side}_mid_c"] = p_mid
            out[f"sl_{side}_cuff_c"] = p_cuff
            if side == "l":
                out[f"sl_{side}_mid_a"] = p_mid + n_mid * r_mid
                out[f"sl_{side}_mid_b"] = p_mid - n_mid * r_mid
                out[f"sl_{side}_cuff_a"] = p_cuff + n * r_cuff
                out[f"sl_{side}_cuff_b"] = p_cuff - n * r_cuff
            else:
                out[f"sl_{side}_mid_a"] = p_mid - n_mid * r_mid
                out[f"sl_{side}_mid_b"] = p_mid + n_mid * r_mid
                out[f"sl_{side}_cuff_a"] = p_cuff - n * r_cuff
                out[f"sl_{side}_cuff_b"] = p_cuff + n * r_cuff

    info = {
        "sw": sw, "torso_len": torso_len, "down": down, "ldir": ldir,
        "SM": SM, "HM": HM, "t_arm": t_arm, "t_waist": t_waist, "t_hem": t_hem,
        "t_neck": t_neck, "sleeve_type": sleeve_type,
        "old_hem_y": old_hem_y if old_hem_y is not None else None,
    }
    return {"anchors": out, "info": info}


def refine_targets_from_mask(pose: dict, anchors: dict, tg: dict, old_mask: np.ndarray,
                             old_hem_y: float | None = None, fit: float = 1.0) -> dict:
    """用旧上衣解析掩码校正目标锚点。

    服装是平面拍摄图，人体姿态推算的领口/肩宽/下摆常与真实旧衣轮廓不一致；
    这里把所有“应在衣物轮廓上”的锚点吸附到旧衣掩码表面，保证新衣能覆盖旧衣。
    手臂/袖口仍用姿态链，因为旧衣袖管可能被遮挡、不是完整轮廓。
    """
    info = tg["info"]
    out = dict(tg["anchors"])
    h, w = old_mask.shape[:2]
    M = old_mask > 0.5
    if int(M.sum()) < 500:
        return tg
    SM = info["SM"]; HM = info["HM"]
    sw = max(20.0, float(info["sw"]))
    torso_len = info["torso_len"]
    down = info["down"]
    ldir = info["ldir"]

    def center_x(y):
        if abs(down[1]) > 1e-3:
            dx = HM[0] - SM[0]
            dy = max(1e-6, HM[1] - SM[1])
            return float(SM[0] + dx * (y - SM[1]) / dy)
        return float(0.5 * (SM[0] + HM[0]))

    # 每个 x 的掩码上边界
    has_col = M.any(axis=0)
    top_y = np.full(w, np.nan, np.float32)
    xs = np.where(has_col)[0]
    top_y[xs] = np.argmax(M[:, xs], axis=0)

    def top_at(x, default=None):
        xi = int(np.clip(round(x), 0, w - 1))
        if not np.isfinite(top_y[xi]):
            # 在附近找最近的有效列
            lo, hi = max(0, xi - 24), min(w, xi + 25)
            seg = top_y[lo:hi]
            if not np.isfinite(seg).any():
                return default
            xi = lo + int(np.nanargmin(np.abs(np.arange(lo, hi) - x)))
        return float(top_y[xi])

    def row_run(y, cx):
        yi = int(np.clip(round(y), 0, h - 1))
        row = np.where(M[yi])[0]
        if len(row) == 0:
            return None
        # 连续段
        br = np.where(np.diff(row) > 1)[0] + 1
        runs = np.split(row, br)
        # 优先包含中心 x 的段，否则取中心最近的较大段
        for r in runs:
            if r[0] <= cx <= r[-1] and len(r) > 6:
                return float(r[0]), float(r[-1])
        best = min(runs, key=lambda r: abs(0.5 * (r[0] + r[-1]) - cx))
        if len(best) < 4:
            return None
        return float(best[0]), float(best[-1])

    # 领口最低点：中心带内上边界的最大值（U 领底部）
    c0 = center_x(0.5 * (SM[1] + HM[1]))
    band = np.arange(int(c0 - 0.07 * sw), int(c0 + 0.07 * sw) + 1)
    band = band[(band >= 0) & (band < w)]
    vals = top_y[band]
    vals = vals[np.isfinite(vals)]
    base_neck_y = float(tg["anchors"]["neck"][1])
    if len(vals) > 0:
        neck_y = float(np.percentile(vals, 65))
        # 防止测到头发/遮挡造成的极端值
        if not (base_neck_y - 0.10 * torso_len <= neck_y <= base_neck_y + 0.10 * torso_len):
            neck_y = base_neck_y
    else:
        neck_y = base_neck_y
    out["neck"] = np.array([center_x(neck_y), neck_y], np.float64)

    # 领口两端 / 肩缝：x 沿用姿态推导，y 吸附到旧衣上边界（限制在合理范围）
    for side, sx in (("l", 1), ("r", -1)):
        nkey = f"neck_{side}"
        # 领口两端高度不做 top_at 吸附：该 x 处上边界可能是肩线，会把领角抬到肩线之上，
        # 导致 TPS 在肩颈区翻转/露肩。保持与躯干轴垂直的对称关系。
        x = float(out[nkey][0])
        base = tg["anchors"][nkey]
        out[nkey] = np.array([x, float(base[1])], np.float64)
        skey = f"sh_{side}"
        # 肩缝同样不做 top_at 吸附：旧衣上边界可能被头发/袖型改变，
        # 会破坏肩-颈-领口的上下顺序；保持姿态推导的肩缝（已含肩线倾斜）。
        if f"sl_{side}_top" in out:
            out[f"sl_{side}_top"] = out[skey].copy()

    # 腰/下摆/中心线：以旧衣掩码的真实躯干轮廓为准
    hem_y = None
    if old_hem_y is not None and SM[1] + 0.35 * torso_len <= old_hem_y <= SM[1] + 1.25 * torso_len:
        hem_y = float(old_hem_y)
    # 旧衣下摆兜底：取躯干中心带内掩码最低点（排除袖口）
    if hem_y is None:
        band_x = np.arange(int(c0 - 0.22 * sw), int(c0 + 0.22 * sw) + 1)
        band_x = band_x[(band_x >= 0) & (band_x < w)]
        sub = M[:, band_x]
        ys = np.where(sub.any(axis=1))[0]
        if len(ys):
            hem_y = float(np.percentile(ys, 97))
    if hem_y is None:
        hem_y = float(out["hem_c"][1])

    y_arm = float(out["ap_l"][1])
    y_waist = y_arm + 0.62 * (hem_y - y_arm)
    # 躯干宽度取“上腹”行的掩码宽度：这里手臂通常与躯干分离，且不会被裤腰/下摆缺口干扰
    y_sample = y_arm + 0.38 * (hem_y - y_arm)
    cx_sample = center_x(y_sample)
    run = row_run(y_sample, cx_sample)
    torso_cx = cx_sample
    # 基线（姿态推算）躯干半宽
    base_half = 0.455 * sw * fit
    half_torso = base_half
    if run is not None:
        l, r = run
        hw = 0.5 * (r - l)
        if 0.24 * sw <= hw <= 0.60 * sw:
            half_torso = float(hw)
            torso_cx = 0.5 * (l + r)
        else:
            half_torso = base_half
    else:
        half_torso = base_half
    # 命名约定：*_l 是画面左侧（x 更小），与源服装锚点一致，绝不能交换！
    out["waist_l"] = np.array([torso_cx - half_torso, y_waist], np.float64)
    out["waist_r"] = np.array([torso_cx + half_torso, y_waist], np.float64)
    out["hem_l"] = np.array([torso_cx - half_torso * 1.06, hem_y], np.float64)
    out["hem_r"] = np.array([torso_cx + half_torso * 1.06, hem_y], np.float64)
    out["hem_c"] = np.array([torso_cx, hem_y], np.float64)
    # 中部中心：沿躯干中轴，跟随掩码测得的中心轻移
    for key, frac in (("chest_c", 0.30), ("mid_c", 0.62)):
        y = y_arm + frac * (hem_y - y_arm)
        cx = center_x(y) + (torso_cx - cx_sample) * min(1.0, max(0.0, (y - y_arm) / max(1.0, hem_y - y_arm) + 0.3))
        run2 = row_run(y, cx)
        if run2 is not None and 0.20 * sw <= 0.5 * (run2[1] - run2[0]) <= 0.65 * sw:
            cx = 0.5 * (run2[0] + run2[1])
        out[key] = np.array([cx, y], np.float64)
    # 腋下高度也按旧衣下摆重排，避免与腰位置重叠
    if hem_y > y_arm + 0.2 * torso_len:
        t_arm_new = (y_arm - SM[1]) / max(1.0, torso_len)
        info["t_arm"] = float(np.clip(t_arm_new, 0.10, 0.40))
    info["old_hem_y"] = hem_y
    info["t_hem"] = float(np.clip((hem_y - SM[1]) / max(1.0, torso_len), 0.55, 1.10))
    info["mask_refined"] = True
    return {"anchors": out, "info": info}

