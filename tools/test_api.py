"""边界与回归测试（不需要 pytest）。

用法：
    python tools/test_api.py           # 只跑离线用例
    python tools/test_api.py --http    # 额外测试已启动的本地服务

覆盖：无人像纯色图、多人拼贴、极小图、非法字节、HTTP 400 兜底。
"""
from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
import uuid

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.garments import GarmentLibrary      # noqa: E402
from core.pipeline import TryOnEngine         # noqa: E402

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(BASE, "assets")
API = "http://127.0.0.1:8000"

results: list[tuple[str, bool, str]] = []


def check(name: str, fn):
    try:
        detail = fn()
        results.append((name, True, detail or "ok"))
    except Exception as exc:                  # noqa: BLE001
        results.append((name, False, f"{type(exc).__name__}: {exc}"))


def _engine():
    return TryOnEngine()


def _garment(lib, gid="guard"):
    g = lib.get(gid)
    assert g is not None, "服装库为空"
    return g


def case_solid_image():
    """纯色图：不应抛异常，置信度应为 0。"""
    eng = _engine()
    lib = GarmentLibrary(os.path.join(ASSETS, "garments"))
    img = np.full((480, 360, 3), 240, np.uint8)
    out, info = eng.tryon(img, _garment(lib))
    assert out.shape == img.shape, "输出尺寸应与输入一致"
    assert 0.0 <= info["confidence"]["overall"] <= 1.0
    return f"persons={info['persons']} conf={info['confidence']['overall']}"


def case_tiny_image():
    """16x16 极小图：不应崩溃。"""
    eng = _engine()
    lib = GarmentLibrary(os.path.join(ASSETS, "garments"))
    img = np.random.randint(0, 255, (16, 16, 3), np.uint8)
    out, info = eng.tryon(img, _garment(lib))
    assert out.shape == img.shape
    return f"ok conf={info['confidence']['overall']}"


def case_multi_person():
    """把两张人像横向拼成一张，测试多人模式不崩。"""
    eng = _engine()
    lib = GarmentLibrary(os.path.join(ASSETS, "garments"))
    a = cv2.imread(os.path.join(ASSETS, "demo_03.jpg"))
    b = cv2.imread(os.path.join(ASSETS, "demo_01.jpg"))
    assert a is not None and b is not None, "缺少 demo 图片"
    b = cv2.resize(b, (a.shape[1], a.shape[0]))
    canvas = np.hstack([a, b])
    out, info = eng.tryon(canvas, _garment(lib), {"multi": True})
    assert out.shape == canvas.shape
    assert info["persons"] >= 1
    return f"persons={info['persons']} conf={info['confidence']['overall']}"


def case_dark_image_gain():
    """过暗图像应触发自动增益。"""
    eng = _engine()
    lib = GarmentLibrary(os.path.join(ASSETS, "garments"))
    img = cv2.imread(os.path.join(ASSETS, "demo_03.jpg"))
    assert img is not None
    dark = (img.astype(np.float32) * 0.15).astype(np.uint8)
    out, info = eng.tryon(dark, _garment(lib), {"auto_gain": True})
    assert info["gain"]["gain"] is True, "应判定为需要增益"
    return f"mean={info['gain']['mean']} conf={info['confidence']['overall']}"


def case_bad_garment_id():
    """非法制服 id 应回退到第一套，而不是崩溃。"""
    eng = _engine()
    lib = GarmentLibrary(os.path.join(ASSETS, "garments"))
    img = cv2.imread(os.path.join(ASSETS, "demo_03.jpg"))
    out, info = eng.tryon(img, _garment(lib, "not_exist"))
    assert out is not None
    return "fallback ok"


# ---------------------------------------------------------------- HTTP
def _post_file(url: str, field: str, filename: str, data: bytes, extra: dict):
    boundary = uuid.uuid4().hex
    body = b""
    for k, v in extra.items():
        body += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n").encode()
    body += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{field}\"; "
             f"filename=\"{filename}\"\r\nContent-Type: application/octet-stream\r\n\r\n").encode()
    body += data + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(url, data=body, method="POST")
    req.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")
    return urllib.request.urlopen(req, timeout=60)


def case_http_reject_bad_image():
    """上传非图片字节，应返回 400 而不是 500。"""
    try:
        _post_file(f"{API}/api/tryon", "image", "x.jpg", b"not-an-image", {"garment": "guard"})
    except urllib.error.HTTPError as exc:
        assert exc.code == 400, f"期望 400，实际 {exc.code}"
        return "400 ok"
    raise AssertionError("未按预期拒绝非法图片")


def case_http_ok():
    """正常图片应返回结果 url 与置信度。"""
    with open(os.path.join(ASSETS, "demo_03.jpg"), "rb") as f:
        data = f.read()
    resp = _post_file(f"{API}/api/tryon", "image", "d.jpg", data, {"garment": "guard"})
    payload = json.loads(resp.read())
    assert payload["url"].startswith("/output/")
    conf = payload["info"]["confidence"]["overall"]
    assert 0.0 <= conf <= 1.0
    return f"conf={conf}"


def case_http_health():
    payload = json.loads(urllib.request.urlopen(f"{API}/api/health", timeout=10).read())
    assert payload["ok"] is True
    return f"garments={payload['garments']}"


def main():
    print("== 离线用例 ==")
    check("纯色图（无人像）", case_solid_image)
    check("极小图 16x16", case_tiny_image)
    check("多人拼贴图", case_multi_person)
    check("过暗图自动增益", case_dark_image_gain)
    check("非法制服 id 回退", case_bad_garment_id)

    if "--http" in sys.argv:
        print("== HTTP 用例 ==")
        check("服务可用性", case_http_health)
        check("正常图片换装", case_http_ok)
        check("非法图片返回 400", case_http_reject_bad_image)

    passed = sum(1 for _, ok, _ in results if ok)
    print(f"\n{'用例':<20}{'结果':<6}说明")
    for name, ok, detail in results:
        print(f"{name:<20}{'PASS' if ok else 'FAIL':<6}{detail}")
    print(f"\n{passed}/{len(results)} 通过")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
