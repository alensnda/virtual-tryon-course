"""MediaPipe BlazePose 人体关键点（CPU 推理）。"""
from __future__ import annotations

import numpy as np


class PoseError(RuntimeError):
    pass


IDX = {
    "nose": 0,
    "l_shoulder": 11, "r_shoulder": 12,
    "l_elbow": 13, "r_elbow": 14,
    "l_wrist": 15, "r_wrist": 16,
    "l_hip": 23, "r_hip": 24,
    "l_ear": 7, "r_ear": 8,
}


class PoseEstimator:
    def __init__(self, model_complexity: int = 1):
        import mediapipe as mp
        self._mp = mp
        self._pose = mp.solutions.pose.Pose(
            static_image_mode=True, model_complexity=model_complexity,
            enable_segmentation=False, min_detection_confidence=0.5,
        )

    def estimate(self, img_rgb: np.ndarray) -> dict:
        h, w = img_rgb.shape[:2]
        res = self._pose.process(img_rgb)
        if res.pose_landmarks is None:
            raise PoseError("未检测到完整人体：请上传正面、半身或全身清晰照片")
        pts = {}
        for name, i in IDX.items():
            lm = res.pose_landmarks.landmark[i]
            pts[name] = (float(lm.x * w), float(lm.y * h))
        # 可见性单独返回，便于给前端提示
        vis = {name: float(res.pose_landmarks.landmark[i].visibility) for name, i in IDX.items()}
        out = {"points": pts, "visibility": vis, "width": w, "height": h}
        # 基础合理性校验
        try:
            sw = np.hypot(pts["l_shoulder"][0] - pts["r_shoulder"][0],
                          pts["l_shoulder"][1] - pts["r_shoulder"][1])
            out["shoulder_width"] = float(sw)
            if sw < 0.08 * w:
                raise PoseError("人物太小或侧身角度过大：请换一张肩部完整的正/半侧身照片")
        except KeyError:
            raise PoseError("关键点缺失，无法建立服装几何")
        return out

    def close(self):
        try:
            self._pose.close()
        except Exception:
            pass
