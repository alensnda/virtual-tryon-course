"""虚拟试衣 Web 服务（FastAPI）。

运行：
    python app.py            # http://127.0.0.1:8000
    python app.py --port 8010
"""
from __future__ import annotations

import argparse
import asyncio
import io
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

from core.io import write_rgb
from core.pipeline import TryOnEngine, TryOnError

BASE = Path(__file__).resolve().parent
WEB = BASE / "web"
RUNS = BASE / "runs"
RUNS.mkdir(exist_ok=True)
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MAX_SIDE = 1280


class NoCacheStaticFiles(StaticFiles):
    """前端脚本与样式禁用浏览器缓存，避免改版后刷新仍加载旧文件。"""

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-store, max-age=0"
        return response


app = FastAPI(title="衣镜 · 虚拟试衣", version="1.0")
engine = TryOnEngine(BASE)
_lock = asyncio.Lock()

app.mount("/static", NoCacheStaticFiles(directory=str(WEB)), name="static")
app.mount("/assets", StaticFiles(directory=str(BASE / "assets")), name="assets")
app.mount("/runs", StaticFiles(directory=str(RUNS)), name="runs")


def _decode_image(data: bytes, what: str) -> np.ndarray:
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"{what}过大（上限 15 MB）")
    try:
        im = Image.open(io.BytesIO(data))
        # 手机自拍通常带 EXIF 旋转标记；先按 EXIF 摆正，再做后续姿态与分割。
        im = ImageOps.exif_transpose(im)
        im = im.convert("RGB")
        arr = np.asarray(im)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"{what}不是可读取的图片：{exc}") from exc
    h, w = arr.shape[:2]
    scale = min(1.0, MAX_SIDE / max(h, w))
    if scale < 1.0:
        arr = cv2.resize(arr, (max(1, round(w * scale)), max(1, round(h * scale))),
                         interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(arr)


def _save_result(res: dict) -> dict:
    name = f"{time.strftime('%Y%m%d-%H%M%S')}_{uuid.uuid4().hex[:8]}.jpg"
    write_rgb(RUNS / name, res["image"], quality=92)
    h, w = res["image"].shape[:2]
    return {
        "image_url": f"/runs/{name}?v={uuid.uuid4().hex[:6]}",
        "width": w,
        "height": h,
        "elapsed_ms": res["elapsed_ms"],
        "metrics": res["metrics"],
        "notes": res["notes"],
        "mask_source": res["mask_source"],
    }


@app.get("/")
def index():
    return FileResponse(
        WEB / "index.html",
        media_type="text/html; charset=utf-8",
        headers={"Cache-Control": "no-store, max-age=0"},
    )


@app.get("/api/health")
def health():
    return {"ok": True, "garments": len(engine.garments), "persons": len(engine.persons)}


@app.get("/api/catalog")
def catalog():
    return JSONResponse({
        "garments": [
            {"id": g["id"], "name": g["name"], "desc": g.get("desc", ""),
             "sleeve_type": g.get("sleeve_type", "short"),
             "thumb": f"/assets/garments/{g['thumb']}", "accent": g.get("accent", "#5b6cff")}
            for g in engine.catalog["garments"]
        ],
        "persons": [
            {"id": p["id"], "name": p.get("name", p["id"]), "desc": p.get("desc", ""),
             "thumb": f"/assets/persons/{p['thumb']}", "image": f"/assets/persons/{p['file']}"}
            for p in engine.catalog["persons"]
        ],
        "defaults": {"garment": "viton_04", "person": "person_02"},
    })


@app.post("/api/tryon")
async def tryon(payload: dict):
    person_id = str(payload.get("person_id", ""))
    garment_id = str(payload.get("garment_id", ""))
    fit = float(payload.get("fit", 1.0) or 1.0)
    if person_id not in engine.persons:
        raise HTTPException(status_code=400, detail="未知的示例模特")
    if garment_id not in engine.garments:
        raise HTTPException(status_code=400, detail="未知的服装")
    fit = min(1.12, max(0.88, fit))
    try:
        async with _lock:
            res = await run_in_threadpool(engine.try_on_preset, person_id, garment_id, fit)
    except TryOnError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"处理失败：{exc}") from exc
    return _save_result(res)


@app.post("/api/tryon/upload")
async def tryon_upload(
    person: UploadFile = File(...),
    garment_id: str = Form(...),
    fit: float = Form(1.0),
    parse: UploadFile | None = File(None),
):
    if garment_id not in engine.garments:
        raise HTTPException(status_code=400, detail="未知的服装")
    fit = min(1.12, max(0.88, float(fit)))
    rgb = _decode_image(await person.read(), "人像照片")
    parse_rgb = None
    if parse is not None and parse.filename:
        parse_rgb = _decode_image(await parse.read(), "人体解析图")
        if parse_rgb.shape[:2] != rgb.shape[:2]:
            parse_rgb = cv2.resize(parse_rgb, (rgb.shape[1], rgb.shape[0]),
                                   interpolation=cv2.INTER_NEAREST)
    try:
        async with _lock:
            res = await run_in_threadpool(engine.try_on_upload, rgb, garment_id, fit, parse_rgb)
    except TryOnError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"处理失败：{exc}") from exc
    return _save_result(res)


def main():
    parser = argparse.ArgumentParser(description="虚拟试衣 Web 服务")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
