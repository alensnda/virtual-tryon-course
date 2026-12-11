"""服装库加载：读取 assets/garments 下的模板图片与锚点定义。"""
from __future__ import annotations

import json
import os

import cv2
import numpy as np


class GarmentLibrary:
    def __init__(self, root: str):
        self.root = root
        self.meta_path = os.path.join(root, "garments.json")
        self.garments: list[dict] = []
        self.anchors: dict = {}
        self.reload()

    def reload(self):
        self.garments = []
        if not os.path.exists(self.meta_path):
            return
        with open(self.meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        self.anchors = meta.get("anchors", {})
        for item in meta.get("garments", []):
            path = os.path.join(self.root, item["file"])
            img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if img is None:
                continue
            if img.ndim == 3 and img.shape[2] == 3:
                img = np.dstack([img, np.full(img.shape[:2], 255, np.uint8)])
            item = dict(item)
            item["image"] = img                      # BGRA
            item["anchors"] = dict(self.anchors)
            item["path"] = path
            self.garments.append(item)

    def get(self, gid: str) -> dict | None:
        for g in self.garments:
            if g["id"] == gid:
                return g
        return self.garments[0] if self.garments else None

    def public_list(self):
        return [
            {k: g[k] for k in ("id", "name", "tag", "thumb", "accent", "desc") if k in g}
            for g in self.garments
        ]
