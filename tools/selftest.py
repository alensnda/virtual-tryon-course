"""自检脚本：批量跑演示图，输出对比拼图与置信度指标。

用法：
    python tools/selftest.py
"""
from __future__ import annotations

import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.garments import GarmentLibrary          # noqa: E402
from core.pipeline import TryOnEngine             # noqa: E402

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "output", "selftest")
os.makedirs(OUT, exist_ok=True)


def side_by_side(a, b, h=720):
    def fit(im):
        s = h / im.shape[0]
        return cv2.resize(im, (int(im.shape[1] * s), h))
    a, b = fit(a), fit(b)
    gap = np.full((h, 12, 3), 255, np.uint8)
    return np.hstack([a, gap, b])


def main():
    lib = GarmentLibrary(os.path.join(BASE, "assets", "garments"))
    eng = TryOnEngine()
    print(f"服装库 {len(lib.garments)} 套，引擎已加载")

    files = sorted(f for f in os.listdir(os.path.join(BASE, "assets"))
                   if f.startswith("demo_") and f.lower().endswith((".jpg", ".png")))
    if not files:
        print("assets 下未找到 demo_*.jpg")
        return

    rows = []
    for f in files:
        img = cv2.imread(os.path.join(BASE, "assets", f))
        for g in lib.garments:
            t0 = time.perf_counter()
            res, info = eng.tryon(img, g, {"auto_gain": True})
            dt = (time.perf_counter() - t0) * 1000
            c = info["confidence"]
            tag = f"{os.path.splitext(f)[0]}_{g['id']}"
            cv2.imwrite(os.path.join(OUT, tag + ".jpg"), res, [cv2.IMWRITE_JPEG_QUALITY, 92])
            cv2.imwrite(os.path.join(OUT, tag + "_cmp.jpg"), side_by_side(img, res))
            rows.append((f, g["name"], info["persons"], c["overall"], c["pose"],
                         c["coverage"], round(dt)))
            print(f"{f:14s} {g['name']:8s} 人数={info['persons']} "
                  f"综合={c['overall']:.3f} 关键点={c['pose']:.3f} "
                  f"覆盖={c['coverage']:.3f} {dt:.0f}ms")

    print("\n汇总")
    print(f"{'图片':<14}{'服装':<10}{'人数':>4}{'综合':>8}{'关键点':>9}{'覆盖':>8}{'耗时':>8}")
    for r in rows:
        print(f"{r[0]:<14}{r[1]:<10}{r[2]:>4}{r[3]:>8.3f}{r[4]:>9.3f}{r[5]:>8.3f}{r[6]:>7}ms")
    conf = [r[3] for r in rows if r[3] > 0]
    if conf:
        print(f"\n平均综合置信度 {np.mean(conf):.3f} · 最低 {np.min(conf):.3f}")
    print("对比图输出目录:", OUT)


if __name__ == "__main__":
    main()
