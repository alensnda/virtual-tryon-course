"""生成通用虚构职业制服模板（上半身单装）。

注意：全部为程序化绘制的虚构款式，不对应任何真实单位/现役制服。
"""
from __future__ import annotations

import json
import os

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFilter

W, H = 512, 768
S = 2  # 超采样倍数

ANCHORS = {
    "L_SH": [362, 206],
    "R_SH": [150, 206],
    "NECK": [256, 180],
    "CHEST": [256, 400],
    "L_SLEEVE": [436, 436],
    "R_SLEEVE": [76, 436],
    "L_MID": [412, 310],
    "R_MID": [100, 310],
    "L_HEM": [352, 655],
    "R_HEM": [160, 655],
    "HEM_MID": [256, 655],
}


def _p(pts):
    return [(x * S, y * S) for x, y in pts]


SILHOUETTE = [
    (214, 196), (140, 202), (110, 250), (96, 320), (76, 424), (74, 440),
    (120, 458), (168, 330), (158, 470), (152, 660), (360, 660), (354, 470),
    (344, 330), (392, 458), (438, 440), (436, 424), (416, 320), (402, 250),
    (372, 202), (298, 196), (256, 228),
]


def _base_layer():
    img = Image.new("RGBA", (W * S, H * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.polygon(_p(SILHOUETTE), fill=(255, 255, 255, 255))
    # 圆角化轮廓（模糊后二值化，得到柔和的版型边）
    a = img.split()[3].filter(ImageFilter.GaussianBlur(5 * S / 2))
    img.putalpha(a.point(lambda v: 255 if v > 120 else 0))
    return img


def _shade(img, strength=0.10):
    arr = np.asarray(img).astype(np.float32)
    h, w = arr.shape[:2]
    x = np.linspace(-1, 1, w)[None, :]
    y = np.linspace(-1, 1, h)[:, None]
    shade = 1.0 + strength * (-0.55 * x - 0.75 * y)
    arr[:, :, :3] = np.clip(arr[:, :, :3] * shade[:, :, None], 0, 255)
    return Image.fromarray(arr.astype(np.uint8))


def _texture(img, amp=4.5):
    """织物纹理：细噪声 + 竖向褶皱，避免纯色“贴纸感”。"""
    arr = np.asarray(img).astype(np.float32)
    h, w = arr.shape[:2]
    rng = np.random.default_rng(7)
    noise = cv2.GaussianBlur(rng.normal(0, amp, (h, w)).astype(np.float32), (0, 0), 1.3)
    folds = (np.sin(np.linspace(0, 9 * np.pi, w)) * 3.0)[None, :]
    arr[:, :, :3] = np.clip(arr[:, :, :3] + noise[:, :, None] + folds[:, :, None], 0, 255)
    return Image.fromarray(arr.astype(np.uint8))


def _draw(style):
    img = _base_layer()
    d = ImageDraw.Draw(img)
    base, dark, light, accent = style["base"], style["dark"], style["light"], style["accent"]

    # 主体填色
    mask = img.split()[3]
    body = Image.new("RGBA", img.size, base + (255,))
    img = Image.composite(body, Image.new("RGBA", img.size, (0, 0, 0, 0)), mask)
    d = ImageDraw.Draw(img)

    # 领口（V 形）：先画深色内衬，再画白色衬衫三角
    d.polygon(_p([(214, 196), (298, 196), (256, 300)]), fill=dark + (255,))
    d.polygon(_p([(228, 202), (284, 202), (256, 262)]), fill=(236, 238, 242, 255))

    # 门襟
    d.line(_p([(256, 236), (256, 652)]), fill=light + (255,), width=int(5 * S))
    # 纽扣
    for y in range(int(258), 640, 56):
        d.ellipse(_p([(249, y), (263, y + 14)]), fill=accent + (255,))

    # 肩章
    for x0 in (300, 156):
        d.rounded_rectangle(_p([(x0, 200), (x0 + 54, 222)]), radius=4 * S, fill=dark + (255,))
        d.line(_p([(x0 + 8, 211), (x0 + 46, 211)]), fill=accent + (255,), width=int(3 * S))

    # 徽标（左胸，观者右侧）
    d.ellipse(_p([(300, 320), (334, 354)]), fill=dark + (255,))
    d.ellipse(_p([(306, 326), (328, 348)]), fill=accent + (255,))

    # 口袋
    for x0 in (170, 300):
        d.rounded_rectangle(_p([(x0, 470), (x0 + 62, 520)]), radius=4 * S,
                            outline=dark + (255,), width=int(3 * S))

    # 反光条
    if style.get("stripe"):
        for y in (540, 596):
            d.rectangle(_p([(150, y), (362, y + 24)]), fill=accent + (255,))
            d.rectangle(_p([(150, y + 9), (362, y + 14)]), fill=(255, 255, 255, 255))

    # 白大褂式前襟（沿中线的窄滚边，避免出现大色块）
    if style.get("coat"):
        d.line(_p([(256, 300), (256, 660)]), fill=dark + (255,), width=int(3 * S))
        for x in (228, 284):
            d.line(_p([(x, 306), (x, 650)]), fill=light + (255,), width=int(2 * S))

    # 领带
    if style.get("tie"):
        d.polygon(_p([(256, 250), (268, 262), (262, 300), (250, 300)]), fill=accent + (255,))
        d.polygon(_p([(250, 300), (262, 300), (266, 430), (256, 452), (246, 430)]), fill=accent + (255,))

    img = _texture(img)
    img = _shade(img, 0.12 if not style.get("coat") else 0.06)
    return img.resize((W, H), Image.LANCZOS)


STYLES = [
    dict(id="guard", name="通用安保制服", tag="深藏青 · 肩章",
         base=(43, 58, 85), dark=(28, 38, 58), light=(62, 82, 116), accent=(198, 172, 112),
         desc="虚构通用安保款式，深藏青底、金属扣与肩章，含反光条。"),
    dict(id="fire", name="通用应急救援服", tag="橙红 · 高亮反光",
         base=(194, 84, 44), dark=(140, 56, 28), light=(224, 116, 70), accent=(244, 226, 120),
         stripe=True, desc="虚构通用救援款式，橙红主色配双道高亮反光条。"),
    dict(id="traffic", name="通用交通协管服", tag="荧光黄绿 · 反光",
         base=(186, 198, 74), dark=(122, 132, 42), light=(214, 224, 120), accent=(236, 240, 244),
         stripe=True, desc="虚构通用协管款式，荧光黄绿底、灰色反光带。"),
    dict(id="medic", name="通用医护白袍", tag="米白 · 内领蓝",
         base=(240, 242, 245), dark=(196, 205, 214), light=(252, 253, 255), accent=(96, 140, 186),
         coat=True, desc="虚构通用医护款式，浅色长袍配蓝色内领，用于浅色图像检测演示。"),
    dict(id="legal", name="通用律政正装", tag="炭黑 · 领带",
         base=(38, 42, 52), dark=(24, 27, 34), light=(56, 62, 76), accent=(122, 34, 48),
         tie=True, desc="虚构通用正装款式，炭黑西装 + 酒红领带。"),
    dict(id="ceremony", name="通用礼宾制服", tag="墨绿 · 金色滚边",
         base=(47, 74, 60), dark=(30, 48, 38), light=(66, 98, 80), accent=(206, 178, 116),
         desc="虚构通用礼宾款式，墨绿底配金色滚边与胸标。"),
]


def build(out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    items = []
    for st in STYLES:
        img = _draw(st)
        png = os.path.join(out_dir, st["id"] + ".png")
        img.save(png)

        card = Image.new("RGB", (W, H), (244, 245, 247))
        card.paste(img, (0, 0), img)
        card.resize((320, 480), Image.LANCZOS).save(
            os.path.join(out_dir, st["id"] + "_thumb.jpg"), quality=90)

        items.append({
            "id": st["id"], "name": st["name"], "tag": st["tag"],
            "desc": st["desc"], "file": st["id"] + ".png",
            "thumb": st["id"] + "_thumb.jpg",
            "accent": "#%02x%02x%02x" % st["base"],
        })
        print("生成", st["name"], "->", png)

    meta = {"anchors": ANCHORS, "garments": items}
    with open(os.path.join(out_dir, "garments.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("锚点与索引写入 garments.json，共", len(items), "套")


if __name__ == "__main__":
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    build(os.path.join(here, "assets", "garments"))
