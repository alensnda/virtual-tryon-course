#!/usr/bin/env python3
"""衣镜 · 虚拟试衣 一键部署脚本（Windows / 本机或局域网）。

用法：
    python deploy.py                 # 本机启动并自动打开浏览器
    python deploy.py --lan           # 局域网可访问，打印局域网地址
    python deploy.py --port 8010     # 指定端口
    python deploy.py --no-browser    # 不自动打开浏览器

脚本会自动：
1. 检查依赖；缺失时创建 .venv 并安装 requirements.txt；
2. 检查 ONNX 上装分割模型；缺失时自动下载（失败则回退 MediaPipe）；
3. 检查服装目录；缺失时运行 tools/build_assets.py；
4. 寻找可用端口，启动 app.py，等待 /api/health 通过后打开浏览器。

说明：这是本机/局域网一键部署；公网访问需要公网服务器或内网穿透。
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

BASE = Path(__file__).resolve().parent
VENV_DIR = BASE / ".venv"
REQUIREMENTS = BASE / "requirements.txt"
MODEL_PATH = BASE / "models" / "u2net_cloth_seg.onnx"
MODEL_URL = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net_cloth_seg.onnx"
CATALOG_PATH = BASE / "assets" / "catalog.json"
REQUIRED_DISTS = [
    "fastapi",
    "uvicorn",
    "python-multipart",
    "numpy",
    "opencv-python",
    "pillow",
    "mediapipe",
    "onnxruntime",
]


def log(message: str) -> None:
    print(f"[衣镜] {message}", flush=True)


def warn(message: str) -> None:
    print(f"[衣镜][警告] {message}", flush=True)


def fail(message: str) -> int:
    print(f"[衣镜][错误] {message}", file=sys.stderr, flush=True)
    return 1


def venv_python() -> Path:
    if os.name == "nt":
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


def in_venv() -> bool:
    try:
        return Path(sys.prefix).resolve() == VENV_DIR.resolve()
    except OSError:
        return False


def missing_dependencies() -> list[str]:
    import importlib.metadata as metadata

    missing: list[str] = []
    for dist in REQUIRED_DISTS:
        try:
            metadata.version(dist)
        except metadata.PackageNotFoundError:
            missing.append(dist)
    return missing


def ensure_dependencies() -> None:
    missing = missing_dependencies()
    if not missing:
        return
    log("检测到缺少依赖：" + ", ".join(missing))
    python = venv_python()
    if not in_venv() and not python.exists():
        log(f"创建虚拟环境 {VENV_DIR} ...")
        subprocess.check_call([sys.executable, "-m", "venv", str(VENV_DIR)])
        python = venv_python()
    if not in_venv():
        log("安装依赖到虚拟环境（首次可能较慢）...")
        subprocess.check_call([str(python), "-m", "pip", "install", "-r", str(REQUIREMENTS)])
        log("依赖安装完成，切换到虚拟环境继续启动...")
        os.execv(str(python), [str(python), str(Path(__file__).resolve()), *sys.argv[1:]])
    else:
        log("在虚拟环境中安装依赖...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", str(REQUIREMENTS)])


def ensure_model(no_download: bool) -> bool:
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 10_000_000:
        return True
    if no_download:
        warn("未找到 u2net_cloth_seg.onnx，且已禁用下载；自拍上传将回退 MediaPipe 启发式掩码。")
        return False
    log("未找到上装分割模型，开始下载（约 176 MB，仅首次）...")
    tmp = MODEL_PATH.with_suffix(".part")
    try:
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(MODEL_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=30) as response, open(tmp, "wb") as target:
            total = int(response.headers.get("Content-Length") or 0)
            received = 0
            next_report = 20_000_000
            while True:
                chunk = response.read(256 * 1024)
                if not chunk:
                    break
                target.write(chunk)
                received += len(chunk)
                if received >= next_report:
                    if total:
                        log(f"  已下载 {received / 1e6:.0f} / {total / 1e6:.0f} MB")
                    else:
                        log(f"  已下载 {received / 1e6:.0f} MB")
                    next_report += 20_000_000
        if tmp.stat().st_size < 50_000_000:
            raise RuntimeError("下载文件大小异常")
        os.replace(tmp, MODEL_PATH)
        log("模型下载完成。")
        return True
    except Exception as exc:  # noqa: BLE001
        warn(f"模型下载失败（{exc}）；继续启动，自拍上传回退 MediaPipe 启发式掩码。")
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        return False


def ensure_catalog() -> None:
    if CATALOG_PATH.exists():
        return
    log("未找到 assets/catalog.json，尝试从素材重建...")
    builder = BASE / "tools" / "build_assets.py"
    if not builder.exists():
        raise RuntimeError("缺少 tools/build_assets.py，无法重建服装目录")
    subprocess.check_call([sys.executable, str(builder)], cwd=str(BASE))


def get_health(port: int, host: str = "127.0.0.1") -> dict | None:
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/api/health", timeout=1.2) as response:
            if response.status != 200:
                return None
            data = json.loads(response.read().decode("utf-8"))
            return data if isinstance(data, dict) and data.get("ok") else None
    except (urllib.error.URLError, OSError, TimeoutError, ValueError):
        return None


def port_free(port: int, host: str) -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if os.name == "nt":
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        sock.bind((host, port))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def lan_addresses() -> list[str]:
    found: set[str] = set()
    try:
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            probe.connect(("8.8.8.8", 80))
            found.add(probe.getsockname()[0])
        finally:
            probe.close()
    except OSError:
        pass
    try:
        for item in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = item[4][0]
            if not ip.startswith("127.") and not ip.startswith("169.254."):
                found.add(ip)
    except OSError:
        pass
    return sorted(found)


def resolve_port(requested: int, lan: bool) -> tuple[int, bool]:
    """返回 (端口, 是否复用已有服务)。"""
    bind_host = "0.0.0.0" if lan else "127.0.0.1"
    for port in range(requested, requested + 50):
        health = get_health(port)
        if health is not None:
            if not lan:
                log(f"检测到端口 {port} 已有服务在运行（服装 {health.get('garments', '?')} 套），直接复用。")
                return port, True
            # 已有服务可能只绑定了 127.0.0.1，局域网模式再找空闲端口
            continue
        if port_free(port, bind_host):
            return port, False
    raise RuntimeError(f"从 {requested} 起连续 50 个端口均不可用")


def open_browser(url: str) -> None:
    try:
        webbrowser.open(url, new=2)
    except Exception as exc:  # noqa: BLE001
        warn(f"未能自动打开浏览器（{exc}），请手动访问 {url}")


def wait_for_server(process: subprocess.Popen, port: int, timeout: float) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if process.poll() is not None:
            return False
        if get_health(port) is not None:
            return True
        time.sleep(0.4)
    return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="衣镜 · 虚拟试衣一键部署")
    parser.add_argument("--port", type=int, default=8000, help="起始端口（默认 8000）")
    parser.add_argument("--lan", action="store_true", help="绑定 0.0.0.0，允许局域网访问")
    parser.add_argument("--no-browser", action="store_true", help="启动后不自动打开浏览器")
    parser.add_argument("--no-download", action="store_true", help="缺少模型时不要联网下载")
    parser.add_argument("--timeout", type=float, default=150.0, help="等待服务就绪的秒数")
    args = parser.parse_args(argv)

    if sys.version_info < (3, 10):
        return fail(f"需要 Python 3.10 及以上，当前为 {sys.version.split()[0]}")

    try:
        ensure_dependencies()
        ensure_model(args.no_download)
        ensure_catalog()
    except subprocess.CalledProcessError as exc:
        return fail(f"准备阶段失败（命令退出码 {exc.returncode}）")
    except Exception as exc:  # noqa: BLE001
        return fail(str(exc))

    try:
        port, reused = resolve_port(args.port, args.lan)
    except RuntimeError as exc:
        return fail(str(exc))

    local_url = f"http://127.0.0.1:{port}/"
    if reused:
        log(f"服务已在运行：{local_url}")
        if not args.no_browser:
            open_browser(local_url)
        return 0

    bind_host = "0.0.0.0" if args.lan else "127.0.0.1"
    if args.lan:
        log("局域网模式：若 Windows 弹出防火墙提示，请允许“专用网络”访问。")
    log(f"启动服务（{bind_host}:{port}）...")
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    cmd = [sys.executable, str(BASE / "app.py"), "--host", bind_host, "--port", str(port)]
    process = subprocess.Popen(cmd, cwd=str(BASE), env=env)

    if not wait_for_server(process, port, args.timeout):
        code = process.poll()
        if code is None:
            process.terminate()
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                process.kill()
        return fail(f"服务未能在 {args.timeout:.0f} 秒内就绪"
                    + (f"（app.py 退出码 {code}）" if code is not None else ""))

    log("部署完成。")
    log(f"  本机访问：{local_url}")
    if args.lan:
        ips = lan_addresses()
        if ips:
            for ip in ips:
                log(f"  局域网访问：http://{ip}:{port}/")
        else:
            log("  未检测到局域网 IP；请用 ipconfig 查看本机 IPv4 地址并拼接端口。")
    log("  关闭本窗口或按 Ctrl+C 可停止服务。")
    if not args.no_browser:
        open_browser(local_url)

    try:
        while True:
            try:
                code = process.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                continue
            if code != 0:
                return fail(f"服务进程意外退出（退出码 {code}）")
            return 0
    except KeyboardInterrupt:
        log("正在停止服务...")
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                process.kill()
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
