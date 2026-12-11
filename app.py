"""虚拟试衣 · 职业换装交互系统（FastAPI + MediaPipe，纯 CPU 可跑）。

启动：
    python app.py
然后浏览器打开 http://127.0.0.1:8000
"""
from __future__ import annotations

import io
import os
import platform
import threading
import time
import uuid

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from core.garments import GarmentLibrary
from core.pipeline import TryOnEngine

BASE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(BASE, "web")
OUT = os.path.join(BASE, "output")
ASSETS = os.path.join(BASE, "assets", "garments")
os.makedirs(OUT, exist_ok=True)

app = FastAPI(title="虚拟试衣 · 职业换装")

library = GarmentLibrary(ASSETS)
engine = TryOnEngine()
lock = threading.Lock()
jobs: dict[str, dict] = {}
MAX_JOBS = 20


def _prune_output(hours: float = 24.0):
    """启动时清理过期的结果文件，避免 output 目录无限增长。"""
    now = time.time()
    for name in os.listdir(OUT):
        path = os.path.join(OUT, name)
        if os.path.isdir(path):
            continue
        try:
            if now - os.path.getmtime(path) > hours * 3600:
                os.remove(path)
        except OSError:
            pass


_prune_output()

app.mount("/web", StaticFiles(directory=WEB), name="web")
app.mount("/output", StaticFiles(directory=OUT), name="output")
app.mount("/garments", StaticFiles(directory=ASSETS), name="garments")


@app.get("/")
def index():
    return FileResponse(os.path.join(WEB, "index.html"))


@app.get("/api/health")
def health():
    return {
        "ok": True,
        "engine": "MediaPipe BlazePose + SelfieSegmentation + HOG-SVM",
        "garments": len(library.garments),
        "os": platform.platform(),
        "python": platform.python_version(),
    }


@app.get("/api/garments")
def api_garments():
    return {"items": library.public_list()}


def _decode(data: bytes):
    arr = np.frombuffer(data, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


MAX_IMAGE_BYTES = 15 * 1024 * 1024      # 单张图片上限 15 MB
MAX_STRIDE = 10                          # 视频帧间隔上限
_CHUNK = 1024 * 1024


async def _read_limited(upload: UploadFile, limit: int) -> bytes | None:
    """分块读取上传体，超过上限立刻放弃，返回 None。"""
    size = getattr(upload, "size", None)
    if isinstance(size, int) and size > limit:
        return None
    chunks, total = [], 0
    while True:
        chunk = await upload.read(_CHUNK)
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            return None
        chunks.append(chunk)
    return b"".join(chunks)


def _sniff_image(head: bytes) -> bool:
    """按文件头判断是否为可解码的位图，不依赖客户端给的 content-type。"""
    if head.startswith(b"\xff\xd8\xff"):                  # JPEG
        return True
    if head.startswith(b"\x89PNG\r\n\x1a\n"):             # PNG
        return True
    if head.startswith(b"BM"):                            # BMP
        return True
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":      # WebP
        return True
    return False


def _flags(form):
    return {
        "auto_gain": form.get("auto_gain", "1") == "1",
        "multi": form.get("multi", "0") == "1",
        "show_skeleton": form.get("show_skeleton", "0") == "1",
        "show_mask": form.get("show_mask", "0") == "1",
    }


@app.post("/api/tryon")
async def api_tryon(
    image: UploadFile = File(...),
    garment: str = Form("guard"),
    auto_gain: str = Form("1"),
    multi: str = Form("0"),
    show_skeleton: str = Form("0"),
    show_mask: str = Form("0"),
):
    data = await _read_limited(image, MAX_IMAGE_BYTES)
    if data is None:
        return JSONResponse(
            {"error": f"图片超过 {MAX_IMAGE_BYTES // (1024 * 1024)} MB 上限，请压缩后再试"},
            status_code=413,
        )
    if len(data) < 12 or not _sniff_image(data[:12]):
        return JSONResponse({"error": "仅支持 JPG / PNG / BMP / WebP 图片"}, status_code=415)

    bgr = _decode(data)
    if bgr is None:
        return JSONResponse({"error": "无法解析该图片"}, status_code=400)
    g = library.get(garment)
    if g is None:
        return JSONResponse({"error": "服装库为空，请先运行 tools/make_assets.py"}, status_code=500)

    opts = _flags({"auto_gain": auto_gain, "multi": multi,
                   "show_skeleton": show_skeleton, "show_mask": show_mask})
    with lock:
        result, info = engine.tryon(bgr, g, opts)

    name = f"result_{int(time.time() * 1000)}.jpg"
    cv2.imwrite(os.path.join(OUT, name), result, [cv2.IMWRITE_JPEG_QUALITY, 93])
    return {"url": f"/output/{name}", "original": None, "info": info}


def _process_video(job_id: str, path: str, gid: str, opts: dict, stride: int):
    job = jobs[job_id]
    g = library.get(gid)
    cap = cv2.VideoCapture(path)
    writer = None
    try:
        if not cap.isOpened():
            job.update(status="error", message="视频无法打开")
            return

        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        scale = min(1.0, 960.0 / max(w, 1))
        ow, oh = int(w * scale), int(h * scale)

        out_name = f"video_{job_id}.mp4"
        # 每一帧都会写入，因此必须沿用原始帧率，否则时长会被拉长 stride 倍
        writer = cv2.VideoWriter(os.path.join(OUT, out_name),
                                 cv2.VideoWriter_fourcc(*"mp4v"),
                                 max(1.0, fps), (ow, oh))

        idx = 0
        conf_sum, conf_n = 0.0, 0
        last = None
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if scale < 1.0:
                frame = cv2.resize(frame, (ow, oh))
            if idx % stride == 0:
                with lock:
                    res, info = engine.tryon(frame, g, opts)
                last = res
                c = info["confidence"]["overall"]
                if c > 0:
                    conf_sum += c
                    conf_n += 1
            else:
                res = last if last is not None else frame
            writer.write(res)
            idx += 1
            job["progress"] = round(idx / total * 100, 1) if total else 0
            job["processed"] = idx

        job.update(
            status="done",
            progress=100.0,
            url=f"/output/{out_name}",
            avg_confidence=round(conf_sum / conf_n, 3) if conf_n else 0.0,
            frames=idx,
        )
    except Exception as exc:
        job.update(status="error", message=f"处理失败：{exc}")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        try:
            os.remove(path)
        except OSError:
            pass


@app.post("/api/video")
async def api_video(
    video: UploadFile = File(...),
    garment: str = Form("guard"),
    stride: str = Form("3"),
    auto_gain: str = Form("1"),
    multi: str = Form("0"),
):
    data = await video.read()
    try:
        requested = int(str(stride).strip())
    except (TypeError, ValueError):
        return JSONResponse({"error": "帧间隔必须是整数"}, status_code=400)
    # 上限保护：间隔过大时绝大多数帧会复用同一结果，输出近似静止画面
    effective = max(1, min(requested, MAX_STRIDE))

    job_id = uuid.uuid4().hex[:10]
    tmp = os.path.join(OUT, f"upload_{job_id}.mp4")
    with open(tmp, "wb") as f:
        f.write(data)

    opts = _flags({"auto_gain": auto_gain, "multi": multi})
    jobs[job_id] = {"status": "running", "progress": 0.0, "processed": 0,
                    "started": time.time(), "stride": effective}
    if len(jobs) > MAX_JOBS:
        for old in sorted(jobs, key=lambda k: jobs[k].get("started", 0))[: len(jobs) - MAX_JOBS]:
            if old != job_id:
                jobs.pop(old, None)
    threading.Thread(target=_process_video,
                     args=(job_id, tmp, garment, opts, effective),
                     daemon=True).start()

    resp = {"job_id": job_id, "stride": effective, "requested_stride": requested}
    if effective != requested:
        resp["notice"] = f"帧间隔已从 {requested} 限制为 {MAX_STRIDE}，否则几乎不会处理任何帧"
    return resp


@app.get("/api/job/{job_id}")
def api_job(job_id: str):
    job = jobs.get(job_id)
    if not job:
        return JSONResponse({"error": "任务不存在"}, status_code=404)
    return job


@app.websocket("/ws/camera")
async def ws_camera(ws: WebSocket):
    await ws.accept()
    gid = "guard"
    opts = {"auto_gain": True, "multi": False, "show_skeleton": False, "show_mask": False}
    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            data = msg.get("bytes")
            if data is None:
                text = msg.get("text") or ""
                if text.startswith("{"):
                    import json
                    cfg = json.loads(text)
                    gid = cfg.get("garment", gid)
                    opts.update({k: bool(v) for k, v in cfg.get("opts", {}).items()})
                continue

            frame = _decode(data)
            if frame is None:
                continue
            hh, ww = frame.shape[:2]
            if ww > 440:                       # 实时模式降分辨率换取帧率
                s = 440.0 / ww
                frame = cv2.resize(frame, (440, int(hh * s)))
            g = library.get(gid)
            opts_fast = dict(opts)
            opts_fast["fast"] = True
            with lock:
                res, info = engine.tryon(frame, g, opts_fast)
            ok, buf = cv2.imencode(".jpg", res, [cv2.IMWRITE_JPEG_QUALITY, 82])
            if ok:
                await ws.send_bytes(buf.tobytes())
                await ws.send_text('{"conf": %.3f, "ms": %d}' % (
                    info["confidence"]["overall"], info["ms"]))
    except WebSocketDisconnect:
        pass
    except Exception as exc:  # 摄像头断开等
        print("摄像头会话结束:", exc)


if __name__ == "__main__":
    print(f"OpenCV {cv2.__version__} · 服装库 {len(library.garments)} 套")
    print("打开浏览器访问 http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
