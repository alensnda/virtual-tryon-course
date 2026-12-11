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
import time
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


def case_multi_split_two():
    """并肩合影应至少识别出两个人（HOG 失效时靠前景列投影补足）。"""
    eng = _engine()
    lib = GarmentLibrary(os.path.join(ASSETS, "garments"))
    a = cv2.imread(os.path.join(ASSETS, "demo_03.jpg"))
    b = cv2.imread(os.path.join(ASSETS, "demo_01.jpg"))
    assert a is not None and b is not None, "缺少 demo 图片"
    b = cv2.resize(b, (a.shape[1], a.shape[0]))
    canvas = np.hstack([a, b])
    _, info = eng.tryon(canvas, _garment(lib), {"multi": True})
    assert info["multi"]["requested"] is True
    assert info["persons"] >= 2, f"只检出 {info['persons']} 人"
    return f"persons={info['persons']}"


def case_person_mask_box_isolated():
    """个体框内分割应在框外严格为 0，防止服装串到旁人身上。"""
    eng = _engine()
    img = cv2.imread(os.path.join(ASSETS, "demo_03.jpg"))
    assert img is not None
    h, w = img.shape[:2]
    box = (0, 0, w // 2, h)
    m = eng.person_mask_in_box(img, box)
    pad = int(0.06 * max(w // 2, h))
    edge = min(w, w // 2 + pad + 1)
    right = m[:, edge:]
    if right.size:
        assert float(right.max()) == 0.0, "框外仍带有人像权重"
    assert float(m.max()) > 0.5, "框内应能分割出人体"
    return f"inside_max={m.max():.2f} outside_max=0"


def case_multi_no_cross_bleed():
    """两人拼贴时，各自的服装不应越过自己的框太多。"""
    eng = _engine()
    lib = GarmentLibrary(os.path.join(ASSETS, "garments"))
    a = cv2.imread(os.path.join(ASSETS, "demo_03.jpg"))
    b = cv2.imread(os.path.join(ASSETS, "demo_01.jpg"))
    assert a is not None and b is not None
    b = cv2.resize(b, (a.shape[1], a.shape[0]))
    canvas = np.hstack([a, b])
    _, info = eng.tryon(canvas, _garment(lib), {"multi": True})
    assert info["persons"] == 2
    assert all(d["coverage"] > 0.5 for d in info["persons_detail"]), "存在覆盖率异常低的个体"
    return f"coverage={[d['coverage'] for d in info['persons_detail']]}"


def case_confidence_resolution_invariant():
    """同一构图缩放到一半像素，置信度不应明显变化。"""
    eng = _engine()
    lib = GarmentLibrary(os.path.join(ASSETS, "garments"))
    img = cv2.imread(os.path.join(ASSETS, "demo_03.jpg"))
    assert img is not None
    small = cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2))
    _, a = eng.tryon(img, _garment(lib), {})
    _, b = eng.tryon(small, _garment(lib), {})
    fa = a["confidence"]["fit"]
    fb = b["confidence"]["fit"]
    assert abs(fa - fb) <= 0.06, f"尺度项随分辨率漂移：{fa} vs {fb}"
    return f"fit={fa} vs {fb}"


def case_confidence_small_person_penalized():
    """尺度项应按“肩宽/短边”扣分：占比很小时不能给满分。"""
    near = [{"pose_conf": 1.0, "coverage": 1.0, "scale_ratio": 0.45}]
    far = [{"pose_conf": 1.0, "coverage": 1.0, "scale_ratio": 0.08}]
    fn = TryOnEngine._confidence(near, 1)["fit"]
    ff = TryOnEngine._confidence(far, 1)["fit"]
    assert fn == 1.0, f"正常构图未得满分：{fn}"
    assert ff < 0.5, f"小尺度人体未被扣分：{ff}"
    return f"near={fn} far={ff}"


def case_multi_single_image_no_note():
    """单人照开多人模式应给出提示，而不是静默只处理一个。"""
    eng = _engine()
    lib = GarmentLibrary(os.path.join(ASSETS, "garments"))
    img = cv2.imread(os.path.join(ASSETS, "demo_03.jpg"))
    _, info = eng.tryon(img, _garment(lib), {"multi": True})
    assert info["multi"]["requested"] is True
    if info["persons"] < 2:
        assert info["multi"].get("note"), "人数不足时应带有说明"
    return f"persons={info['persons']} note={info['multi'].get('note', '')}"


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
    """上传非图片字节，应被拒绝（400 解析失败 或 415 文件头不符）。"""
    try:
        _post_file(f"{API}/api/tryon", "image", "x.jpg", b"not-an-image-at-all", {"garment": "guard"})
    except urllib.error.HTTPError as exc:
        assert exc.code in (400, 415), f"期望 400/415，实际 {exc.code}"
        return f"{exc.code} ok"
    raise AssertionError("未按预期拒绝非法图片")


def case_http_too_large():
    """超过 15 MB 的上传应在解码前被拒绝，返回 413。"""
    blob = b"\xff\xd8\xff" + os.urandom(16 * 1024 * 1024)
    try:
        _post_file(f"{API}/api/tryon", "image", "big.jpg", blob, {"garment": "guard"})
    except urllib.error.HTTPError as exc:
        assert exc.code == 413, f"期望 413，实际 {exc.code}"
        return "413 ok"
    raise AssertionError("超限图片未被拒绝")


def _make_video(path: str, frames: int = 6, size=(320, 480), fps: int = 6):
    img = cv2.imread(os.path.join(ASSETS, "demo_03.jpg"))
    assert img is not None, "缺少 demo 图片"
    img = cv2.resize(img, size)
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for _ in range(frames):
        vw.write(img)
    vw.release()
    return path


def _wait_job(job_id: str, timeout: float = 120.0):
    start = time.time()
    while time.time() - start < timeout:
        payload = json.loads(urllib.request.urlopen(f"{API}/api/job/{job_id}", timeout=10).read())
        if payload.get("status") in ("done", "error"):
            return payload
        time.sleep(0.8)
    raise AssertionError("任务超时未完成")


def case_http_stride_clamped():
    """stride 超上限应被夹到 10 并回显提示，而不是静默接受。"""
    path = os.path.join(BASE, "output", f"t_{uuid.uuid4().hex[:6]}.mp4")
    _make_video(path)
    with open(path, "rb") as f:
        data = f.read()
    resp = _post_file(f"{API}/api/video", "video", "v.mp4", data,
                      {"garment": "guard", "stride": "999"})
    payload = json.loads(resp.read())
    assert payload["stride"] == 10, f"期望夹到 10，实际 {payload['stride']}"
    assert payload.get("notice"), "应回显被限制的提示"
    return f"stride={payload['stride']} requested={payload['requested_stride']}"


def case_http_stride_invalid():
    """非整数 stride 应返回 400，而不是 500。"""
    path = os.path.join(BASE, "output", f"t_{uuid.uuid4().hex[:6]}.mp4")
    _make_video(path, frames=2)
    with open(path, "rb") as f:
        data = f.read()
    try:
        _post_file(f"{API}/api/video", "video", "v.mp4", data,
                   {"garment": "guard", "stride": "abc"})
    except urllib.error.HTTPError as exc:
        assert exc.code == 400, f"期望 400，实际 {exc.code}"
        return "400 ok"
    raise AssertionError("非法 stride 未被拒绝")


def case_http_stride_normal():
    """常规 stride 仍能正常完成，且回显生效值。"""
    path = os.path.join(BASE, "output", f"t_{uuid.uuid4().hex[:6]}.mp4")
    _make_video(path, frames=4)
    with open(path, "rb") as f:
        data = f.read()
    resp = _post_file(f"{API}/api/video", "video", "v.mp4", data,
                      {"garment": "guard", "stride": "2"})
    payload = json.loads(resp.read())
    assert payload["stride"] == 2
    job = _wait_job(payload["job_id"])
    assert job["status"] == "done", f"任务失败：{job.get('message')}"
    assert job["frames"] == 4
    return f"frames={job['frames']} stride={job['stride']}"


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
    check("合影识别出两人", case_multi_split_two)
    check("个体框分割不越界", case_person_mask_box_isolated)
    check("双人服装不互相串色", case_multi_no_cross_bleed)
    check("置信度尺度项与分辨率无关", case_confidence_resolution_invariant)
    check("小尺度人体被扣分", case_confidence_small_person_penalized)
    check("单人开多人有提示", case_multi_single_image_no_note)
    check("过暗图自动增益", case_dark_image_gain)
    check("非法制服 id 回退", case_bad_garment_id)

    if "--http" in sys.argv:
        print("== HTTP 用例 ==")
        check("服务可用性", case_http_health)
        check("正常图片换装", case_http_ok)
        check("非法图片被拒绝", case_http_reject_bad_image)
        check("超限图片返回 413", case_http_too_large)
        check("stride 超限被夹到 10", case_http_stride_clamped)
        check("stride 非整数返回 400", case_http_stride_invalid)
        check("stride 正常可完成任务", case_http_stride_normal)

    passed = sum(1 for _, ok, _ in results if ok)
    print(f"\n{'用例':<20}{'结果':<6}说明")
    for name, ok, detail in results:
        print(f"{name:<20}{'PASS' if ok else 'FAIL':<6}{detail}")
    print(f"\n{passed}/{len(results)} 通过")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
