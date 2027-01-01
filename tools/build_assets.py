"""从 VITON-HD 原始数据重建新项目的干净素材（服装 + 示例模特）。

用法：python tools/build_assets.py --archive C:\\Users\\liziq\\Desktop\\archive
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from core.garment import analyze_garment  # noqa: E402

# viton_XX -> (train cloth 文件名, 名称, 描述, 袖型, 领口开孔宽/高占服装包围盒比例)
GARMENTS = [
    ("00000_00", "Levi's 白色短袖", "白色水洗棉 · 红色字母印花", "short", 0.36, 0.135),
    ("00001_00", "极简黑色短袖", "修身黑色圆领 T 恤", "short", 0.37, 0.080),
    ("00002_00", "黑色长袖打底", "黑色修身长袖 · 圆领", "long", 0.32, 0.085),
    ("00003_00", "藏青口袋短袖", "藏青色短袖 · 左胸贴袋", "short", 0.34, 0.130),
    ("00005_00", "Levi's 白色印花短袖", "白色短袖 · 红色 Logo", "short", 0.34, 0.110),
    ("00007_00", "藕粉三条纹短袖", "藕粉色 Adidas 运动短袖", "short", 0.31, 0.080),
    # ---- 扩展服装（来自 archive/train/cloth，全部只选上装） ----
    ("07556_00", "黑白细条纹短袖", "经典圆领 · 黑白横条纹", "short", 0.36, 0.100),
    ("02644_00", "FILA 粉黑拼色短袖", "粉色肩部 · 黑色衣身 · 白色 Logo", "short", 0.36, 0.100),
    ("09057_00", "拼色横条纹短袖", "奶白、藏青与红色撞色条纹", "short", 0.36, 0.100),
    ("01533_00", "藏青小标短袖", "深藏青圆领 · 胸前小标", "short", 0.36, 0.090),
    ("11194_00", "浅粉圆领短袖", "柔和浅粉 · 修身圆领", "short", 0.36, 0.100),
    ("01037_00", "浅紫 Polo 短袖", "翻领门襟 · 淡紫色", "short", 0.30, 0.080),
    ("01419_00", "奶油蕾丝短袖", "圆领 · 肩袖拼接蕾丝", "short", 0.36, 0.110),
    ("02467_00", "波点条纹短袖", "黑白波点 · 黄黑下摆条纹", "short", 0.36, 0.100),
    ("03810_00", "薄荷绿圆领短袖", "薄荷绿 · 微宽松圆领", "short", 0.38, 0.120),
    ("02119_00", "茱萸粉无袖衬衫", "无袖 V 领 · 宽松垂感", "sleeveless", 0.34, 0.130),
    ("03196_00", "祖母绿无袖上衣", "深绿无袖 · 圆领直筒", "sleeveless", 0.34, 0.130),
    ("10040_00", "雾蓝背心", "浅雾蓝 · U 领无袖", "sleeveless", 0.32, 0.130),
    ("02170_00", "奶茶高领打底", "奶茶色 · 高领修身长袖", "long", 0.16, 0.030),
    ("02343_00", "GAP 灰色卫衣", "浅灰卫衣 · 白色字母印花", "long", 0.36, 0.110),
    ("00022_00", "豹纹长袖", "黑白豹纹 · 圆领长袖", "long", 0.22, 0.040),
    ("08392_00", "复古花卉长袖", "奶白底 · 红绿复古花卉", "long", 0.20, 0.040),
    ("13081_00", "白色长袖打底", "纯白圆领 · 修身长袖", "long", 0.34, 0.140),
]
PERSONS = [
    ("00006_00", "黑色长袖 · 白裤"),
    ("00008_00", "红色运动长袖"),
    ("00013_00", "粉色短袖 · 白裤"),
    ("00017_00", "酒红宽松短袖"),
    ("00034_00", "粉色无袖衬衫"),
    ("00035_00", "藏青长袖印花"),
]


def load_rgb(path):
    with Image.open(path) as im:
        return im.convert("RGB")


def save_rgba(path: Path, rgb: Image.Image, mask: Image.Image, max_side=720):
    """裁到服装 bbox（2% 留边），限制边长，保存 RGBA。"""
    a = np.asarray(mask.convert("L"))
    ys, xs = np.nonzero(a > 127)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    pad = int(0.02 * max(x1 - x0, y1 - y0))
    w, h = rgb.size
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(w, x1 + pad), min(h, y1 + pad)
    rgb_c = rgb.crop((x0, y0, x1, y1))
    a_c = mask.crop((x0, y0, x1, y1))
    cw, ch = rgb_c.size
    scale = min(1.0, max_side / max(cw, ch))
    if scale < 1.0:
        nw, nh = max(1, round(cw * scale)), max(1, round(ch * scale))
        rgb_c = rgb_c.resize((nw, nh), Image.LANCZOS)
        a_c = a_c.resize((nw, nh), Image.LANCZOS)
    rgba = rgb_c.convert("RGBA")
    rgba.putalpha(a_c)
    path.parent.mkdir(parents=True, exist_ok=True)
    rgba.save(path)


def save_thumb(src: Path, dst: Path, width=220):
    with Image.open(src) as im:
        im = im.convert("RGBA")
        im.thumbnail((width, width * 2), Image.LANCZOS)
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, (0, 0), im)
        bg.save(dst, quality=88)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", default=r"C:\Users\liziq\Desktop\archive")
    args = ap.parse_args()
    archive = Path(args.archive)
    gdir = BASE / "assets" / "garments"
    pdir = BASE / "assets" / "persons"
    gdir.mkdir(parents=True, exist_ok=True)
    pdir.mkdir(parents=True, exist_ok=True)

    garments = []
    for i, (cid, name, desc, sleeve, neck_w, neck_d) in enumerate(GARMENTS):
        cloth = archive / "train" / "cloth" / f"{cid}.jpg"
        mask = archive / "train" / "cloth-mask" / f"{cid}.jpg"
        if not cloth.exists() or not mask.exists():
            print("missing", cloth, mask)
            continue
        gid = f"viton_{i:02d}"
        out = gdir / f"{gid}.png"
        rgb = load_rgb(cloth)
        m = Image.open(mask).convert("L")
        # 服装掩码只保留前景，去掉微小噪点
        a = np.asarray(m)
        a = (a > 127).astype(np.uint8) * 255
        m = Image.fromarray(a)
        save_rgba(out, rgb, m)
        # 用服装真实轮廓分析锚点，并挖掉领口内里，避免把衣领内衬糊在胸口
        with Image.open(out) as im:
            solid = np.asarray(im)
        result = analyze_garment(solid[:, :, 3], {"w": neck_w, "d": neck_d})
        # 袖型以人工标注为准：自动判断只依赖行 run，条纹/拼接/无袖容易误判
        result["anchors"]["sleeve_type"] = sleeve
        rgba2 = solid.copy()
        rgba2[:, :, 3] = result["alpha"]
        Image.fromarray(rgba2).save(out)
        save_thumb(out, gdir / f"{gid}_thumb.jpg")
        garments.append({
            "id": gid, "file": f"{gid}.png", "thumb": f"{gid}_thumb.jpg",
            "name": name, "desc": desc, "sleeve_type": sleeve,
            "accent": "#3b5bfd", "source": cid,
            "anchors": result["anchors"],
        })
        print("garment", gid, cid, name, Image.open(out).size,
              "sleeve", sleeve,
              "neck", result["anchors"]["neck"], "armpit", result["anchors"]["y_armpit"],
              "hem", result["anchors"]["y_hem"], "torso_w", result["anchors"]["torso_w"])

    persons = []
    for i, (cid, label) in enumerate(PERSONS):
        src = archive / "test" / "image" / f"{cid}.jpg"
        if not src.exists():
            print("missing", src)
            continue
        pid = f"person_{i:02d}"
        out = pdir / f"{pid}.jpg"
        img = load_rgb(src)
        img.save(out, quality=95, subsampling=0)
        save_thumb(out, pdir / f"{pid}_thumb.jpg", 360)
        persons.append({
            "id": pid, "file": f"{pid}.jpg", "thumb": f"{pid}_thumb.jpg",
            "name": f"示例 {i + 1}", "desc": label, "source": cid,
            "parse_upper": str(archive / "test" / "image-parse-v3" / f"{cid}.png"),
        })
        print("person", pid, cid, Image.open(out).size)

    meta = {"garments": garments, "persons": persons}
    (BASE / "assets" / "catalog.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    # 清理已从清单移除的旧服装文件，避免界面或静态目录残留过期素材
    keep = {g["file"] for g in garments} | {g["thumb"] for g in garments}
    for old in gdir.iterdir():
        if old.is_file() and (old.name.startswith("viton_")) and old.name not in keep:
            old.unlink()


if __name__ == "__main__":
    main()
