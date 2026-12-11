"""核心流水线：人体检测 / 关键点 / 人像分割 / 服装贴图 / 置信度评估。

用到的模型（均为公开开源项目，CPU 即可推理）：
  - OpenCV HOG + SVM          多人候选框（本课程第 10 章目标检测同源方法）
  - MediaPipe BlazePose       33 点人体关键点（含可见度 visibility）
  - MediaPipe SelfieSegment   人像前后景分割
  - 自研 TPS 形变 + 色调匹配   把二维服装模板贴合到人体
"""
from __future__ import annotations

import time

import cv2
import mediapipe as mp
import numpy as np

from .tps import warp_rgba

mp_pose = mp.solutions.pose
mp_seg = mp.solutions.selfie_segmentation

# MediaPipe 关键点编号
NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 2, 5, 7, 8
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 11, 12, 13, 14, 15, 16
L_HIP, R_HIP = 23, 24

# 服装模板锚点顺序（与 garments.json 保持一致）
ANCHOR_KEYS = [
    "L_SH", "R_SH", "NECK", "CHEST",
    "L_SLEEVE", "R_SLEEVE", "L_MID", "R_MID",
    "L_HEM", "R_HEM", "HEM_MID",
]


def _unit(v):
    n = np.linalg.norm(v) + 1e-9
    return v / n


class TryOnEngine:
    def __init__(self, max_people: int = 3):
        self.pose = mp_pose.Pose(
            static_image_mode=True,
            model_complexity=1,
            smooth_landmarks=True,
            min_detection_confidence=0.4,
            min_tracking_confidence=0.4,
        )
        # 摄像头实时模式用的轻量姿态模型
        self.pose_fast = mp_pose.Pose(
            static_image_mode=True,
            model_complexity=0,
            smooth_landmarks=True,
            min_detection_confidence=0.35,
        )
        self.seg = mp_seg.SelfieSegmentation(model_selection=1)
        self.max_people = max_people
        self._hog = cv2.HOGDescriptor()
        self._hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self._last_people = 0

    # ------------------------------------------------------------------ 预处理
    @staticmethod
    def auto_gain(bgr: np.ndarray):
        """过暗 / 过亮 / 低对比度图像自动增益（CLAHE + 伽马）。"""
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        mean, std = float(gray.mean()), float(gray.std())
        need = std < 45.0 or mean > 195.0 or mean < 45.0
        if not need:
            return bgr, False, {"mean": round(mean, 1), "std": round(std, 1), "gain": False}

        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(l)
        if mean < 60:
            gamma = 0.75
        elif mean > 195:
            gamma = 1.35
        else:
            gamma = 1.0
        if gamma != 1.0:
            lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)]).astype(np.uint8)
            l = cv2.LUT(l, lut)
        out = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
        return out, True, {"mean": round(mean, 1), "std": round(std, 1), "gain": True}

    # ------------------------------------------------------------------ 分割
    def person_mask(self, bgr: np.ndarray) -> np.ndarray:
        res = self.seg.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        m = res.segmentation_mask
        if m is None:
            return np.zeros(bgr.shape[:2], np.float32)
        m = m.astype(np.float32)
        m = cv2.bilateralFilter(m, 5, 40, 40)          # 保边平滑，保护浅色衣物边缘
        m = np.clip((m - 0.32) / 0.40, 0.0, 1.0)        # 拉陡过渡带
        k = np.ones((3, 3), np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
        return m

    def person_mask_in_box(self, bgr: np.ndarray, box, pad_ratio: float = 0.06) -> np.ndarray:
        """只在个体框内做分割，框外强制为 0。

        多人时用它可以避免服装按到旁边那个人身上（整图分割只区分人/背景，
        不区分是谁）。
        """
        h, w = bgr.shape[:2]
        x0, y0, x1, y1 = [int(v) for v in box]
        pad = int(pad_ratio * max(x1 - x0, y1 - y0))
        x0 = max(0, x0 - pad); y0 = max(0, y0 - pad)
        x1 = min(w, x1 + pad); y1 = min(h, y1 + pad)
        out = np.zeros((h, w), np.float32)
        if x1 - x0 < 16 or y1 - y0 < 16:
            return out

        crop = bgr[y0:y1, x0:x1]
        res = self.seg.process(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        m = res.segmentation_mask
        if m is None:
            return out
        m = np.clip((m.astype(np.float32) - 0.32) / 0.40, 0.0, 1.0)
        out[y0:y1, x0:x1] = cv2.GaussianBlur(m, (0, 0), 1.2)
        return out

    # ------------------------------------------------------------------ 人体
    def _pose_on(self, img_bgr, fast: bool = False):
        net = self.pose_fast if fast else self.pose
        res = net.process(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        if not res.pose_landmarks:
            return None
        return res.pose_landmarks.landmark

    def detect_people(self, img: np.ndarray, multi: bool = False, fast: bool = False,
                      mask: np.ndarray | None = None):
        """返回 [{landmarks: [(x,y,vis)...], box: (x0,y0,x1,y1)}]"""
        h, w = img.shape[:2]
        people = []

        if multi:
            scale = 640.0 / max(w, 1)
            small = cv2.resize(img, (int(w * scale), int(h * scale))) if scale < 1 else img
            boxes, weights = self._hog.detectMultiScale(
                cv2.cvtColor(small, cv2.COLOR_BGR2GRAY),
                winStride=(8, 8), padding=(8, 8), scale=1.06,
            )
            boxes = list(boxes)
            # OpenCV 在无检测结果时返回空 tuple，这里统一成与 boxes 等长的得分数组
            scores = np.asarray(weights, np.float64).ravel() if len(weights) else np.zeros(0)
            if len(scores) != len(boxes):
                scores = np.ones(len(boxes), np.float64)
            cands = [(tuple(int(v / scale) for v in b), float(s))
                     for b, s in zip(boxes, scores) if s > 0.25]
            cands = self._nms(cands, 0.45)[: self.max_people]
            for (x, y, bw, bh), _ in cands:
                pad = int(0.08 * bh)
                x0 = max(0, x - pad); y0 = max(0, y - pad)
                x1 = min(w, x + bw + pad); y1 = min(h, y + bh + pad)
                crop = img[y0:y1, x0:x1]
                if crop.size == 0:
                    continue
                lms = self._pose_on(crop, fast)
                if not lms:
                    continue
                pts = [(lm.x * (x1 - x0) + x0, lm.y * (y1 - y0) + y0, lm.visibility) for lm in lms]
                people.append({"landmarks": pts, "box": (x0, y0, x1, y1)})

            # HOG 只认全身直立行人，半身合影常常只得 0~1 人；
            # 此时用前景掩码的列投影把画面切成若干竖条来补足候选。
            if len(people) < 2 and mask is not None:
                for bx in self._split_candidates(mask):
                    if len(people) >= self.max_people:
                        break
                    if any(self._iou(bx, p["box"]) > 0.35 for p in people):
                        continue
                    x0, y0, x1, y1 = bx
                    pad = int(0.05 * (y1 - y0))
                    x0 = max(0, x0 - pad); y0 = max(0, y0 - pad)
                    x1 = min(w, x1 + pad); y1 = min(h, y1 + pad)
                    crop = img[y0:y1, x0:x1]
                    if crop.size == 0 or y1 - y0 < 40:
                        continue
                    lms = self._pose_on(crop, fast)
                    if not lms:
                        continue
                    pts = [(lm.x * (x1 - x0) + x0, lm.y * (y1 - y0) + y0, lm.visibility) for lm in lms]
                    people.append({"landmarks": pts, "box": (x0, y0, x1, y1)})

            if people:
                self._last_people = len(people)
                return people

        lms = self._pose_on(img, fast)
        if lms:
            pts = [(lm.x * w, lm.y * h, lm.visibility) for lm in lms]
            xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
            box = (max(0, int(min(xs))), max(0, int(min(ys))),
                   min(w, int(max(xs))), min(h, int(max(ys))))
            people.append({"landmarks": pts, "box": box})
        self._last_people = len(people)
        return people

    @staticmethod
    def _iou(a, b) -> float:
        ax0, ay0, ax1, ay1 = a
        bx0, by0, bx1, by1 = b
        iw = max(0, min(ax1, bx1) - max(ax0, bx0))
        ih = max(0, min(ay1, by1) - max(ay0, by0))
        inter = iw * ih
        union = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter + 1e-6
        return inter / union

    def _split_candidates(self, mask: np.ndarray, min_ratio: float = 0.10,
                          gap_ratio: float = 0.02):
        """按前景掩码的列投影切出若干个竖直条带，作为多人候选框。

        HOG 对半身、坐姿、近景几乎不响应，这里用连通的前景列区间粗分人体，
        对并肩站立的合影最有效。
        """
        h, w = mask.shape[:2]
        col = (mask > 0.5).sum(axis=0).astype(np.float32)
        if col.max() <= 0:
            return []
        col = cv2.GaussianBlur(col.reshape(1, -1), (0, 0), max(2, w // 120)).ravel()

        active = col > col.max() * 0.18
        segs: list[list[int]] = []
        start = None
        for x, flag in enumerate(active):
            if flag and start is None:
                start = x
            elif not flag and start is not None:
                segs.append([start, x]); start = None
        if start is not None:
            segs.append([start, w])

        gap = max(2, int(gap_ratio * w))
        merged: list[list[int]] = []
        for seg in segs:
            if merged and seg[0] - merged[-1][1] <= gap:
                merged[-1][1] = seg[1]
            else:
                merged.append([seg[0], seg[1]])

        out = []
        for x0, x1 in merged:
            if x1 - x0 < min_ratio * w:
                continue
            rows = np.where((mask[:, x0:x1] > 0.5).any(axis=1))[0]
            if rows.size == 0:
                continue
            out.append((int(x0), int(rows.min()), int(x1), int(rows.max()) + 1))
        return out

    @staticmethod
    def _nms(cands, thr):
        cands = sorted(cands, key=lambda c: -c[1])
        keep = []
        while cands:
            best = cands.pop(0)
            keep.append(best)
            bx, by, bw, bh = best[0]
            rest = []
            for c in cands:
                x, y, w_, h_ = c[0]
                ix = max(0, min(bx + bw, x + w_) - max(bx, x))
                iy = max(0, min(by + bh, y + h_) - max(by, y))
                inter = ix * iy
                union = bw * bh + w_ * h_ - inter + 1e-6
                if inter / union < thr:
                    rest.append(c)
            cands = rest
        return keep

    # ------------------------------------------------------------------ 锚点
    def _anchors(self, pts, w, h):
        """由关键点推算服装模板 11 个锚点在图中的位置。

        对半身照（胯部不可见）与手臂遮挡/弯曲都有回退策略，
        避免服装被拉成畸形形状。
        """
        P = np.array([[p[0], p[1]] for p in pts], np.float32)
        V = np.array([p[2] for p in pts], np.float32)

        lsh, rsh = P[L_SH], P[R_SH]
        lhip, rhip = P[L_HIP], P[R_HIP]
        lel, rel = P[L_EL], P[R_EL]

        sw = float(np.linalg.norm(lsh - rsh)) + 1e-6
        mid_sh = (lsh + rsh) / 2.0
        lat = _unit(lsh - rsh)                    # 指向人体左侧

        if V[L_HIP] > 0.35 and V[R_HIP] > 0.35:
            mid_hip = (lhip + rhip) / 2.0
            up = _unit(mid_sh - mid_hip)
        else:
            mid_hip = None
            up = np.array([-lat[1], lat[0]], np.float32)
            if up[1] > 0:
                up = -up

        neck = mid_sh + up * 0.20 * sw
        if V[NOSE] > 0.3:
            # 用鼻尖到肩线的距离约束领口位置，避免近景特写时领口跑到脸上
            face_d = float(np.linalg.norm(mid_sh - P[NOSE]))
            neck = mid_sh + up * min(0.40 * face_d, 0.22 * sw)

        def sleeve(sh, elbow, wrist, v_el, v_wr, side):
            d_wr = wrist - sh
            wrist_ok = (v_wr > 0.45
                        and float(np.dot(d_wr, lat * side)) > 0.18 * sw
                        and float(np.dot(d_wr, -up)) > 0.5 * sw)
            if wrist_ok:
                return (elbow + (wrist - elbow) * 0.80,
                        sh + (wrist - sh) * 0.45 + lat * side * 0.10 * sw)
            d_el = elbow - sh
            straight_out = float(np.dot(d_el, lat * side)) > 0.12 * sw
            if v_el > 0.35 and np.linalg.norm(d_el) > 0.30 * sw and straight_out:
                return elbow + d_el * 0.55, sh + d_el * 0.5 + lat * side * 0.10 * sw
            # 手臂下垂或被身体遮挡：袖子沿身体侧面垂直向下
            return (sh + lat * side * 0.30 * sw - up * 0.95 * sw,
                    sh + lat * side * 0.26 * sw - up * 0.48 * sw)

        l_end, l_mid = sleeve(lsh, lel, P[L_WR], V[L_EL], V[L_WR], +1)
        r_end, r_mid = sleeve(rsh, rel, P[R_WR], V[R_EL], V[R_WR], -1)

        if mid_hip is not None:
            l_hem = lhip + lat * 0.05 * sw - up * 0.02 * sw
            r_hem = rhip - lat * 0.05 * sw - up * 0.02 * sw
        else:
            base = mid_sh - up * 1.15 * sw        # 半身照：按肩宽推算下摆
            l_hem = base + lat * 0.24 * sw
            r_hem = base - lat * 0.24 * sw
        hem_mid = (l_hem + r_hem) / 2.0
        # 三个下摆锚点对齐到同一水平线，避免 TPS 把下摆拉成锯齿
        hy = float(max(l_hem[1], r_hem[1], hem_mid[1]))
        l_hem[1] = r_hem[1] = hem_mid[1] = hy
        chest = mid_sh * 0.55 + hem_mid * 0.45

        anchors = np.array([lsh, rsh, neck, chest, l_end, r_end, l_mid, r_mid,
                            l_hem, r_hem, hem_mid], np.float32)
        return anchors, sw, lat, up, mid_sh

    # ------------------------------------------------------------------ 主流程
    def tryon(self, bgr: np.ndarray, garment: dict, opts: dict | None = None):
        opts = opts or {}
        t0 = time.perf_counter()

        img, gained, gain_info = self.auto_gain(bgr) if opts.get("auto_gain", True) else (bgr, False, {})
        fast = bool(opts.get("fast", False))
        h, w = img.shape[:2]
        mask = self.person_mask(img)
        people = self.detect_people(img, multi=bool(opts.get("multi", False)),
                                    fast=fast, mask=mask)
        multi_info = {"requested": bool(opts.get("multi", False)), "detected": len(people)}
        if multi_info["requested"] and len(people) < 2:
            multi_info["note"] = "未找到第二个人，已按单人处理"

        result = img.astype(np.float32).copy()
        canvas = img.astype(np.float32).copy()
        info_people = []

        g_rgba = garment["image"]
        g_src = np.array([garment["anchors"][k] for k in ANCHOR_KEYS], np.float32)

        for person in people:
            pts = person["landmarks"]
            vis = [p[2] for p in pts]
            dst, sw, lat, up, mid_sh = self._anchors(pts, w, h)

            # 多人时按个体框单独分割，避免服装越界贴到旁人身上
            pmask = self.person_mask_in_box(img, person["box"]) if len(people) > 1 else mask

            pad = 0.35 * sw
            bbox = (dst[:, 0].min() - pad, dst[:, 1].min() - pad,
                    dst[:, 0].max() + pad, dst[:, 1].max() + pad)

            color, alpha = warp_rgba(g_rgba, g_src, dst, (h, w), bbox)
            if color is None:
                continue

            alpha = (alpha / 255.0).astype(np.float32)
            alpha = (alpha * pmask).astype(np.float32)  # 不画到背景上
            alpha = (alpha * self._body_region((h, w), dst, sw)).astype(np.float32)
            # 颈部以上不覆盖（保护脸与头发）
            neck_y = float(dst[2][1])
            nose_y = float(pts[NOSE][1]) if vis[NOSE] > 0.3 else neck_y - 0.55 * sw
            margin = 0.18 * max(1.0, neck_y - nose_y)
            cut_base = neck_y - margin
            cut = np.clip((np.arange(h, dtype=np.float32)[:, None] - cut_base) / (0.04 * sw + 1e-6), 0, 1)
            alpha = (alpha * cut).astype(np.float32)
            if fast:
                alpha = cv2.GaussianBlur(alpha, (0, 0), 1.0)
            else:
                alpha = cv2.bilateralFilter(np.ascontiguousarray(alpha), 7, 45, 45)
                alpha = cv2.GaussianBlur(alpha, (0, 0), 1.1)

            color = color if fast else self._harmonize(color, alpha, canvas, pmask)

            # 服装在身体上的投影阴影，减轻“贴纸感”
            shadow = cv2.GaussianBlur(np.roll(alpha, 9, axis=0), (0, 0), 11)
            result = result * (1.0 - 0.28 * np.clip(shadow, 0, 1)[:, :, None])

            a3 = alpha[:, :, None]
            result = result * (1 - a3) + color * a3

            # 还原双手：仅当手腕在身体外侧时重贴，且只贴回肤色像素
            for idx in (L_WR, R_WR):
                if vis[idx] > 0.5:
                    wr = np.array(pts[idx][:2], np.float32)
                    rel_v = wr - mid_sh
                    inside = (abs(float(np.dot(rel_v, lat))) < 0.40 * sw
                              and -0.12 * sw < float(np.dot(rel_v, -up)) < 1.15 * sw)
                    if not inside:
                        self._restore_circle(result, canvas, wr[0], wr[1],
                                             max(6, int(0.075 * sw)))

            # 单人置信度
            need = [L_SH, R_SH, L_HIP, R_HIP]
            pose_conf = float(np.mean([vis[i] for i in need]))
            solid = float((alpha > 0.5).sum() / max(1, (alpha > 0.02).sum()))
            # 真正有意义的指标：服装实际落在人体上的比例
            on_body = float(((alpha > 0.5) & (pmask > 0.5)).sum() / max(1, (alpha > 0.5).sum()))
            info_people.append({
                "pose_conf": round(pose_conf, 3),
                "coverage": round(on_body, 3),
                "solidity": round(solid, 3),
                "shoulder_px": round(sw, 1),
                # 肩宽占图像短边的比例，用于与分辨率无关的尺度评价
                "scale_ratio": round(sw / max(1.0, float(min(w, h))), 4),
            })

        result = np.clip(result, 0, 255).astype(np.uint8)

        if opts.get("show_skeleton", False):
            self._draw_skeleton(result, people)
        if opts.get("show_mask", False):
            self._draw_mask(result, mask)

        ms = int((time.perf_counter() - t0) * 1000)
        conf = self._confidence(info_people, len(people))
        return result, {
            "confidence": conf,
            "persons": len(people),
            "multi": multi_info,
            "persons_detail": info_people,
            "gain": gain_info,
            "ms": ms,
            "size": [w, h],
        }

    # ------------------------------------------------------------------ 融合
    @staticmethod
    def _body_region(shape, anchors, sw):
        """躯干四边形 + 双臂管状区域，用来裁掉 TPS 拉出来的腋下楔形。"""
        h, w = shape
        m = np.zeros((h, w), np.uint8)
        poly = np.array([anchors[0], anchors[1], anchors[9], anchors[8]], np.int32)
        cv2.fillConvexPoly(m, poly, 255)
        th = max(8, int(0.38 * sw))
        for sh, end in ((anchors[0], anchors[4]), (anchors[1], anchors[5])):
            cv2.line(m, tuple(np.int32(sh)), tuple(np.int32(end)), 255, th)
            cv2.circle(m, tuple(np.int32(end)), th // 2 + 2, 255, -1)
        m = cv2.GaussianBlur(m, (0, 0), 4.0).astype(np.float32) / 255.0
        return np.clip(m * 1.15, 0, 1)

    @staticmethod
    def _harmonize(color: np.ndarray, alpha: np.ndarray, base: np.ndarray, mask: np.ndarray):
        sel = alpha > 0.6
        if sel.sum() < 200:
            return color
        lab_c = cv2.cvtColor(np.clip(color, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
        lab_b = cv2.cvtColor(np.clip(base, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
        ref = sel & (mask > 0.55)
        if ref.sum() < 200:
            return color
        d = lab_b[ref].mean(0) - lab_c[sel].mean(0)
        lab_c[..., 0] = np.where(sel, lab_c[..., 0] + d[0] * 0.25, lab_c[..., 0])
        lab_c[..., 1] = np.where(sel, lab_c[..., 1] + d[1] * 0.45, lab_c[..., 1])
        lab_c[..., 2] = np.where(sel, lab_c[..., 2] + d[2] * 0.45, lab_c[..., 2])
        out = cv2.cvtColor(np.clip(lab_c, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
        return out.astype(np.float32)

    @staticmethod
    def _restore_circle(dst: np.ndarray, src: np.ndarray, cx, cy, r):
        """把手部区域贴回原图，但只贴肤色像素，避免在衣服上打洞。"""
        h, w = dst.shape[:2]
        x0, x1 = max(0, int(cx - r)), min(w, int(cx + r))
        y0, y1 = max(0, int(cy - r)), min(h, int(cy + r))
        if x1 <= x0 or y1 <= y0:
            return
        yy, xx = np.mgrid[y0:y1, x0:x1]
        d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        a = np.clip((r - d) / (0.35 * r + 1e-6), 0, 1).astype(np.float32)

        patch = src[y0:y1, x0:x1].astype(np.uint8)
        ycc = cv2.cvtColor(patch, cv2.COLOR_BGR2YCrCb)
        skin = ((ycc[..., 1] > 133) & (ycc[..., 1] < 182) &
                (ycc[..., 2] > 80) & (ycc[..., 2] < 140)).astype(np.float32)
        skin = cv2.GaussianBlur(skin, (5, 5), 2.0)
        a = (a * skin)[:, :, None]

        dst[y0:y1, x0:x1] = dst[y0:y1, x0:x1] * (1 - a) + patch * a

    @staticmethod
    def _confidence(detail, n_people):
        if not detail:
            return {"overall": 0.0, "pose": 0.0, "fit": 0.0, "coverage": 0.0, "level": "未检出人体"}
        pose = float(np.mean([d["pose_conf"] for d in detail]))
        cover = float(np.mean([d["coverage"] for d in detail]))
        # 尺度项按“肩宽/图像短边”的比例评价，保证同一构图换分辨率得分不变；
        # 0.20 视为构图合理，低于该值（人太远）线性扣分。
        fit = float(np.mean([min(1.0, d.get("scale_ratio", 0.0) / 0.20) for d in detail]))
        overall = 0.55 * pose + 0.30 * cover + 0.15 * fit
        level = "高" if overall >= 0.75 else ("中" if overall >= 0.5 else "低")
        return {
            "overall": round(overall, 3),
            "pose": round(pose, 3),
            "coverage": round(cover, 3),
            "fit": round(fit, 3),
            "level": level,
            "persons": n_people,
        }

    # ------------------------------------------------------------------ 可视化
    @staticmethod
    def _draw_skeleton(img, people):
        edges = mp_pose.POSE_CONNECTIONS
        for p in people:
            pts = p["landmarks"]
            for a, b in edges:
                if a < len(pts) and b < len(pts):
                    pa = (int(pts[a][0]), int(pts[a][1]))
                    pb = (int(pts[b][0]), int(pts[b][1]))
                    cv2.line(img, pa, pb, (99, 199, 255), 2, cv2.LINE_AA)
            for x, y, v in pts:
                if v > 0.4:
                    cv2.circle(img, (int(x), int(y)), 3, (58, 122, 255), -1, cv2.LINE_AA)

    @staticmethod
    def _draw_mask(img, mask):
        overlay = img.copy()
        overlay[mask > 0.5] = (120, 220, 190)
        cv2.addWeighted(overlay, 0.35, img, 0.65, 0, img)
