# 衣镜 · 虚拟试衣（纯 CPU / 离线）

《计算机视觉基础》课程项目。基于 **MediaPipe Pose + 官方人体解析 / 预训练上装分割 + 服装锚点仿射对齐 + 纹理迁移** 的 CPU 换装系统，带本地 Web 可视化界面，无需 GPU、无需联网、不调用任何生成式模型。

> 本目录即课程项目目录 `D:\PycharmProjects\PythonProject5\virtual_tryon`，已合入重写改进版；原 TRAE 版本备份在 `D:\PycharmProjects\PythonProject5\virtual_tryon_backup_TRAE_20261228`。

## 效果预览

![示例：粉色短袖 → 白色印花短袖](docs/preview/person_02_viton_04_before_after.jpg)

同一输入（`00006_00` + 白色 Levi's 服装）下，旧 TRAE 输出与重写版对比：

![旧版与新版对比](docs/preview/person_00_viton_00_old_vs_new.jpg)

更多示例见 `docs/preview/`。

扩展后的 17 件新上衣（全部来自 `archive/train/cloth`，只选上装）：

![扩展服装目录](docs/preview/new_garments_catalog.jpg)

界面已支持按短袖 / 长袖 / 无袖筛选、按名称/颜色/版型搜索，以及 6 件一页的分页选择（1–4 页）；同时换用了柔和的粉紫渐变背景：

![23 套服装与筛选界面](docs/preview/ui_catalog_23.png)

## 为什么这样设计

旧项目的根因不是“模型不够强”，而是纯传统方法强行走 **整件衣服轮廓变形**：
- TPS 把人像上的旧衣拉伸成新衣服形状，领口、腋下、袖管极易错位；
- 旧衣与合成衣服的轮廓对不上，就出现“肤色破洞 / 残余袖子 / 矩形布片”；
- 对短袖换长袖、长袖换短袖还要“凭空生成手臂皮肤”，纯 CPU 下没有可靠解。

本项目改为 **纹理迁移（texture transfer）**：保留人物原有衣服的准确轮廓与褶皱光影，只替换新衣服的颜色、印花和面料质感。课程里作为“传统视觉方法在有限算力下的工程取舍”来阐述，比硬做生成式更诚实、也更好看。

### 处理链路

1. **人体解析**：官方 `image-parse-v3` 的颜色编码解析图 → 旧上衣（Upper-clothes）精确掩码、皮肤/头发保护；没有解析图（自拍/摄像头）时，用预训练 **U-2-Net 服装分割 ONNX** 取“上装”通道，再经引导滤波（Guided Filter）对齐衣边，并用 MediaPipe 人体/皮肤/头发掩码去掉背景光晕与误检。
2. **姿态估计**：MediaPipe Pose 取肩、肘、腕、髋、鼻等关键点，估计躯干中心与肩宽。
3. **服装锚点**：服装图经 `tools/build_assets.py` 清洗 alpha、去掉领口内衬，自动得到领口、肩缝、腋下、腰侧、下摆、袖口等锚点；人工可覆盖。
4. **布料纹理图**：对源服装 alpha 外的区域做稠密填充，远处背景统一用布料主色，避免袖口/领口暗部扩散；领口内衬替换成胸部主色，得到一张没有透明洞的矩形纹理。
5. **仿射对齐**：用服装锚点 → 目标旧衣锚点做最小二乘仿射变换（`core/texture.py`），把纹理整幅映射到人物身上。使用仿射而不是 TPS，是为了让 Logo 保持刚性、不弯折。
6. **光影融合**：从旧衣提取低频亮度（褶皱、侧光）乘到新纹理上；旧衣 mask 膨胀 5px + 羽化后与新纹理做 alpha 融合，头发和皮肤不被覆盖。

## 功能

- 23 套上衣：短袖 14 件、长袖 6 件、无袖 3 件，均从 `archive/train/cloth` + `cloth-mask` 清洗后纳入目录；界面支持按袖型筛选、按名称/颜色/版型搜索与分页浏览（每页 6 件，共 4 页）；分页页码标签位于服装工具栏内（搜索框下方），无需滚到列表底部即可翻页。
- 6 位示例模特（均来自 VITON-HD 测试集），切换即自动生成。
- 上传人像（JPG / PNG / WebP，≤15 MB），可附带官方解析图（`archive\test\image-parse-v3\<id>.png`）获得最干净边缘。
- 摄像头拍照（浏览器 `getUserMedia`，支持前后摄像头切换）。
- 自拍/摄像头照片走 ONNX 上装分割路径（不再依赖官方解析图），自动识别旧上衣下摆与长短袖；手机照片自动按 EXIF 摆正。
- 拖动分割线对比原图与换装效果。
- 图案比例滑杆（94%–106%）：调整纹理缩放；注意它不改变衣服外轮廓。
- 指标面板与中文提示、遮挡/失败反馈。
- FastAPI 接口，自动保存生成结果到 `runs/`。

## 快速开始

环境：Windows + Anaconda Python 3.12（本机已验证）。模型文件：`models/u2net_cloth_seg.onnx`（约 176 MB，来自 rembg 发布的 `u2net_cloth_seg.onnx`：<https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net_cloth_seg.onnx>），缺失时自拍照会自动退回 MediaPipe 启发式掩码。

### PyCharm 中运行

项目已配置项目内虚拟环境 `.venv`（解释器为 `.venv\Scripts\python.exe`，Python 3.12）和 PyCharm 项目配置 `.idea/`。用 PyCharm 打开 `D:\PycharmProjects\PythonProject5\virtual_tryon` 后，右下角解释器应显示 `Python 3.12 (virtual_tryon)`；如未自动选中，可在 `Settings → Project: virtual_tryon → Python Interpreter` 选择 `Add Interpreter → Existing → .venv\Scripts\python.exe`。

运行方式：

- 右上角运行配置选择 `衣镜-本地启动`，点击 Run；或在 PyCharm 中直接右键运行 `app.py`。
- 在终端执行 `\.venv\Scripts\python.exe deploy.py` 可自动检查依赖、模型、端口并打开浏览器。
- 运行单元测试：右键运行 `tests/test_pipeline.py`，或执行 `\.venv\Scripts\python.exe -m unittest discover -s tests -v`。
- 依赖清单固定在 `requirements.txt`；虚拟环境使用本机已有的 Python 3.12 科学计算包，并通过 `--system-site-packages` 复用已安装依赖。

### 一键部署（Windows，推荐）

双击项目根目录的 `一键部署.bat` 即可。脚本会自动完成：

1. 定位可用 Python 3.10+（优先本机 Anaconda，其次 `py -3.12/3.13/3.11/3.10`）；
2. 检查并安装 `requirements.txt` 依赖（缺依赖时自动创建 `.venv` 安装）；
3. 检查 ONNX 上装分割模型，缺失时自动下载（下载失败会继续启动并回退 MediaPipe）；
4. 检查 `assets/catalog.json`，缺失时调用 `tools/build_assets.py` 重建；
5. 自动避开被占用的端口，启动 `app.py`，等待 `/api/health` 就绪后打开浏览器。

关闭该命令行窗口或按 `Ctrl+C` 即停止服务。命令行等价用法：

```powershell
cd 'D:\PycharmProjects\PythonProject5\virtual_tryon'
& '.\.venv\Scripts\python.exe' deploy.py               # 本机部署并自动打开浏览器
& '.\.venv\Scripts\python.exe' deploy.py --lan         # 局域网可访问
& '.\.venv\Scripts\python.exe' deploy.py --port 8010   # 指定起始端口
```

**局域网演示**：在项目目录执行 `一键部署.bat --lan`（或 `python deploy.py --lan`），按 Windows 防火墙提示允许“专用网络”，把窗口里打印的 `http://<本机IP>:8000/` 发给同一局域网的同学即可访问。

> 注意：一键部署为本机 / 局域网部署。公网访问需要公网服务器或内网穿透服务，不在本脚本范围内。

```powershell
cd 'D:\PycharmProjects\PythonProject5\virtual_tryon'
& '.\.venv\Scripts\python.exe' app.py
```

打开 <http://127.0.0.1:8000>。首次启动加载 MediaPipe 模型约 2–4 秒。

安装依赖（通常无需重装）：

```powershell
& '.\.venv\Scripts\python.exe' -m pip install -r requirements.txt
```

运行测试：

```powershell
& '.\.venv\Scripts\python.exe' -m unittest discover -s tests -v
```

## 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/` | Web 页面 |
| GET | `/api/health` | 健康检查与数量 |
| GET | `/api/catalog` | 服装/模特目录 |
| POST | `/api/tryon` | JSON：`{person_id, garment_id, fit}` |
| POST | `/api/tryon/upload` | multipart：`person`、`garment_id`、`fit`、可选 `parse` |
| GET | `/runs/{file}` | 已生成结果图 |

## 目录

```
virtual_tryon/
├── app.py                 FastAPI 服务与页面路由
├── deploy.py              一键部署：依赖/模型/端口/启动/浏览器
├── 一键部署.bat           Windows 双击入口（调用 deploy.py）
├── core/
│   ├── io.py              中文路径安全读写
│   ├── pose.py            MediaPipe Pose
│   ├── seg.py             MediaPipe 自拍分割 + 官方 parse 解码
│   ├── clothseg.py        U-2-Net 上装分割（ONNX）+ 引导滤波 + 自拍旧衣 mask 后处理
│   ├── geometry.py        目标服装几何（供仿射对齐）
│   ├── garment.py         服装 alpha 清洗、锚点分析
│   ├── texture.py         纹理迁移核心（dense 纹理 + 仿射 + 光影融合）
│   └── pipeline.py        单人换装主流程、指标与提示
├── web/                   index.html / app.js / styles.css
├── assets/
│   ├── garments/          23 套服装 PNG + 缩略图
│   ├── persons/           6 位模特 + 解析图 + 缩略图
│   └── catalog.json
├── tools/build_assets.py  从 archive 数据集重建 assets
├── tests/test_pipeline.py 核心烟雾测试
├── docs/preview/          效果对比图
├── models/                MediaPipe 模型 + u2net_cloth_seg.onnx（离线）
├── runs/                  服务生成的结果
└── requirements.txt
```

## 数据与素材

- 人像、服装均来自桌面 `archive`（VITON-HD 公开数据集，课程实验用途）。
- `assets/garments` 是从 `train/cloth` + `train/cloth-mask` 重新清洗的 RGBA 服装图（旧项目直接用错误 alpha 的抠图是“整块白布”的根源之一）。
- 需要重建素材时：`python tools/build_assets.py`；数据集路径可在脚本顶部按需修改。

## 已知限制（写在报告里比藏着好）

1. **版型不变**：纹理迁移保留原衣的袖长、领型和下摆，只改变颜色/印花/质感；若需要“短袖变长袖、上衣变连衣裙”，本方案不提供。
2. 无官方解析图时，旧衣 mask 由 ONNX 上装分割 + 引导滤波 + 几何裁剪得到，比 MediaPipe 启发式干净得多，但在“上下装完全同色”的运动套装、超长/不对称垂摆 T 恤或极端侧身时仍可能多切/少切少量腰线或衣摆布料；这是纯分割方法的边界。
3. 长发覆盖在衣服上的区域按解析结果保留头发；头发与衣服交接处可能留下小块旧衣颜色。
4. 服装印花会随人体姿态做整幅仿射，极端侧身/抬手时 Logo 位置仍可能偏移。
5. 不生成人体，不做换脸/换背景，适合正面或微侧身的半身照。

## 性能

本机（CPU，无 GPU）：预设人像换装约 **0.3–0.8 s**；上传人像走 ONNX 上装分割时约 **2.8–3.1 s**（其中 ONNX 约 2.5 s，MediaPipe 约 0.3 s）；内存占用约数百 MB。

## 验证记录

- `python -m unittest discover -s tests -v`：目录（23 件、三种袖型齐全）、预设换装、新服装三类抽查、上传带解析图、上传不带解析图、fit 改变纹理、引导滤波形状共 7 项测试。
- 服装目录扩至 23 件后，原 6 套预设组合与新增服装抽样组合均正常生成；单次约 0.25–0.55 s（CPU）。
- 6 位模特模拟“仅上传人像（不带解析图）”：ONNX 上装分割路径全部生成成功，单次约 2.8–3.1 s。
- 模拟半身自拍（裁剪 `00017_00` 画面上 780 行）走不带解析图的上传路径：ONNX 上装分割成功、结果可生成；未在真实摄像头硬件上验证取景，使用前请确认浏览器已授权摄像头权限。
- 浏览器端已实测页面加载、预置换装、筛选（长袖 = 6 件，仍为 1 页）、搜索（“白” = 10 件，拆为 2 页）、分页（第 2 页显示 6 件、第 4 页显示 5 件）、筛选/搜索后自动回到第 1 页、第 4 页选择 `viton_20` 并成功生成，以及上传人像后界面显示“解析 · ONNX 上装”；页面已截图核验。
- 本地服务实测：`/`、`/static/app.js`、`/static/styles.css`、`/api/health`、`/api/catalog`、`/api/tryon` 均返回 200，生成的 `/runs/...jpg` 可立即访问。
- 首页与 `/static/*` 已返回 `Cache-Control: no-store`，且 `index.html` 引用带版本号的 `styles.css?v=...` / `app.js?v=...`；重启服务并在 Chrome 中新窗口打开后，服务端日志确认加载到了最新脚本与目录。
- 前端 `app.js` 经 `node --check` 语法检查；页面内 `$()` 绑定的 DOM id 均能在 `web/index.html` 中找到。
- 一键部署实测：`一键部署.bat --help`、本机部署（8000 端口 `/api/health` 与 `/api/tryon` 均 200）、重复执行时复用已有服务、`--lan` 绑定 `0.0.0.0` 并通过本机局域网 IP 访问 `/api/health` 均通过；单元测试 7/7 通过。

## 参考

- VITON-HD: High-Resolution Virtual Try-On with Misalignment and Occlusion-Handled Conditions (ECCV 2022)
- MediaPipe Pose / Selfie Multiclass
- OpenCV、FastAPI
