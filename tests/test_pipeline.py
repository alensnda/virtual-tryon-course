"""核心链路冒烟测试：python -m unittest discover -s tests -v"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

from core.pipeline import TryOnEngine  # noqa: E402


class TestTryOn(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = TryOnEngine(BASE)
        cls.rgb, cls.pose, cls.seg, cls.parse = cls.engine.person("person_02")

    def test_catalog(self):
        self.assertGreaterEqual(len(self.engine.garments), 20)
        self.assertGreaterEqual(len(self.engine.persons), 6)
        types = set()
        for gid, meta in self.engine.garments.items():
            self.assertIn("sleeve_type", meta["anchors"])
            types.add(meta["anchors"]["sleeve_type"])
            self.assertEqual(meta["anchors"]["sleeve_type"], meta["sleeve_type"], gid)
            self.assertTrue((BASE / "assets" / "garments" / meta["file"]).exists(), gid)
            self.assertTrue((BASE / "assets" / "garments" / meta["thumb"]).exists(), gid)
        self.assertEqual(types, {"short", "long", "sleeveless"})

    def test_preset_tryon(self):
        res = self.engine.try_on_preset("person_02", "viton_04")
        self.assertEqual(res["image"].shape, self.rgb.shape)
        self.assertEqual(res["mask_source"], "official-parse")
        for k in ("composite", "keypoint", "fit", "protect", "old_removed"):
            self.assertIn(k, res["metrics"])
            self.assertGreaterEqual(res["metrics"][k], 0.0)
        self.assertIsNotNone(res["debug"]["alpha"])

    def test_upload_with_official_parse(self):
        res = self.engine.try_on_upload(self.rgb, "viton_00", parse_rgb=self.parse)
        self.assertEqual(res["image"].shape, self.rgb.shape)
        self.assertEqual(res["mask_source"], "official-parse")

    def test_upload_without_parse(self):
        res = self.engine.try_on_upload(self.rgb, "viton_00")
        self.assertEqual(res["image"].shape, self.rgb.shape)
        self.assertIn(res["mask_source"], ("onnx-cloth", "multiclass-fallback"))
        # 模型就绪时必须走预训练上装分割，而不是启发式回退
        if self.engine.clothseg is not None and self.engine.clothseg.ready:
            self.assertEqual(res["mask_source"], "onnx-cloth")

    def test_fit_changes_texture(self):
        a = self.engine.try_on_preset("person_02", "viton_04", fit=0.94)["image"]
        b = self.engine.try_on_preset("person_02", "viton_04", fit=1.06)["image"]
        self.assertFalse(np.array_equal(a, b))

    def test_new_garments_render(self):
        """扩展的短袖、长袖、无袖各抽一件，确认都能完整生成。"""
        for gid in ("viton_06", "viton_15", "viton_18"):
            res = self.engine.try_on_preset("person_02", gid)
            self.assertEqual(res["image"].shape, self.rgb.shape)

    def test_guided_filter_keeps_shape(self):
        from core.clothseg import guided_refine
        img = np.zeros((120, 160, 3), np.uint8)
        img[:, :] = (200, 200, 200)
        img[30:90, 40:120] = (40, 80, 180)
        p = np.zeros((120, 160), np.float32)
        p[30:90, 40:120] = 1.0
        q = guided_refine(img, p, radius=6)
        self.assertEqual(q.shape, (120, 160))
        self.assertGreater(float(q.max()), 0.8)
        self.assertLess(float(q.min()), 0.2)


if __name__ == "__main__":
    unittest.main()
