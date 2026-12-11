/* 前端交互：图片 / 视频 / 摄像头 三种输入 */
const S = {
  mode: "image",
  garment: null,
  file: null,
  videoFile: null,
  ws: null,
  stream: null,
  busy: false,
  frames: 0,
  fps: 0,
  lastT: performance.now(),
  raf: null,
  timer: null,
};

const $ = (id) => document.getElementById(id);
const el = (tag, cls, html) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (html !== undefined) n.innerHTML = html;
  return n;
};

/* ---------------- 初始化 ---------------- */
async function boot() {
  try {
    const h = await (await fetch("/api/health")).json();
    $("engineStatus").textContent = `模型就绪 · 服装 ${h.garments} 套`;
  } catch {
    $("engineStatus").textContent = "服务未连接";
  }

  const { items } = await (await fetch("/api/garments")).json();
  renderGarments(items);
  if (items.length) selectGarment(items[0].id);

  document.querySelectorAll(".tab").forEach((t) => {
    t.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((x) => x.classList.remove("active"));
      t.classList.add("active");
      S.mode = t.dataset.mode;
      stopCamera();
      renderMode();
    });
  });

  renderMode();
}

function renderGarments(items) {
  const grid = $("garmentGrid");
  grid.innerHTML = "";
  items.forEach((it) => {
    const c = el("div", "gcard");
    c.dataset.id = it.id;
    c.innerHTML = `<img src="/garments/${it.thumb}" alt="${it.name}">
      <div class="gname">${it.name}</div><div class="gtag">${it.tag}</div>`;
    c.title = it.desc || "";
    c.addEventListener("click", () => selectGarment(it.id));
    grid.appendChild(c);
  });
}

function selectGarment(id) {
  const changed = S.garment !== id;
  S.garment = id;
  document.querySelectorAll(".gcard").forEach((c) =>
    c.classList.toggle("active", c.dataset.id === id));
  if (S.ws && S.ws.readyState === 1) sendConfig();
  // 已上传图片时，换制服直接重跑，不用再点按钮
  if (changed && S.mode === "image" && S.file && $("runBtn") && !$("runBtn").disabled) {
    runImage();
  }
}

function opts() {
  return {
    auto_gain: $("optGain").checked,
    multi: $("optMulti").checked,
    show_skeleton: $("optSkeleton").checked,
    show_mask: $("optMask").checked,
  };
}

/* ---------------- 模式切换 ---------------- */
function renderMode() {
  const block = $("modeBlock");
  const body = $("stageBody");
  const title = $("stageTitle");
  const actions = $("stageActions");
  block.innerHTML = "";
  actions.innerHTML = "";
  $("metrics").innerHTML = "";

  if (S.mode === "image") {
    title.textContent = "图片试衣";
    block.innerHTML = `
      <div class="block-title"><span>上传照片</span></div>
      <div class="drop" id="drop">
        <strong>点击选择或拖入人像</strong>
        <span>JPG / PNG，建议上半身正面</span>
      </div>
      <div class="file-name" id="fileName"></div>
      <button class="btn" id="runBtn" disabled>生成换装结果</button>
      <div class="hint">识别顺序：人体框 → 33 关键点 → 人像分割 → 服装 TPS 贴合 → 色调融合</div>`;
    body.innerHTML = `<div class="empty" id="empty">
        <div class="empty-ring"></div>
        <p>在左侧选择制服并上传一张人像照片</p>
        <span>支持 JPG / PNG，建议全身或上半身正面照</span></div>`;
    bindImage();
  } else if (S.mode === "video") {
    title.textContent = "视频试衣";
    block.innerHTML = `
      <div class="block-title"><span>上传视频</span></div>
      <div class="drop" id="drop2">
        <strong>点击选择或拖入视频</strong>
        <span>MP4 / AVI，建议 10 秒以内</span>
      </div>
      <div class="file-name" id="fileName"></div>
      <div class="row"><label>帧间隔</label>
        <select id="stride">
          <option value="5">每 5 帧处理（最快）</option>
          <option value="3" selected>每 3 帧处理（均衡）</option>
          <option value="1">逐帧处理（最精细）</option>
        </select>
      </div>
      <button class="btn" id="runBtn" disabled>开始处理</button>
      <div class="progress"><i id="bar"></i></div>
      <div class="hint" id="vHint">逐帧推理在本机约 8–15 FPS，请耐心等待。</div>`;
    body.innerHTML = `<div class="empty" id="empty">
        <div class="empty-ring"></div>
        <p>上传视频后开始逐帧换装</p>
        <span>处理完成后可直接在页面播放结果</span></div>`;
    bindVideo();
  } else {
    title.textContent = "摄像头实时试衣";
    block.innerHTML = `
      <div class="block-title"><span>实时预览</span></div>
      <button class="btn" id="camBtn">开启摄像头</button>
      <div class="hint">浏览器会请求摄像头权限。画面在本地推理，不上传服务器外网。</div>`;
    body.innerHTML = `<div class="empty" id="empty">
        <div class="empty-ring"></div>
        <p>点击左侧「开启摄像头」开始实时换装</p>
        <span>建议距离摄像头 1–1.5 米，露出肩膀</span></div>`;
    bindCamera();
  }
}

/* ---------------- 图片 ---------------- */
function bindImage() {
  const drop = $("drop");
  const input = el("input");
  input.type = "file";
  input.accept = "image/*";

  drop.addEventListener("click", () => input.click());
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", (e) => {
    e.preventDefault(); drop.classList.remove("over");
    const f = e.dataTransfer.files[0];
    if (f) setImageFile(f);
  });
  input.addEventListener("change", () => input.files[0] && setImageFile(input.files[0]));

  $("runBtn").addEventListener("click", runImage);

  function setImageFile(f) {
    S.file = f;
    $("fileName").textContent = f.name;
    $("runBtn").disabled = false;
    showComparePreview(f);
  }
}

function showComparePreview(file) {
  const url = URL.createObjectURL(file);
  $("stageBody").innerHTML = `<div class="compare" id="cmp">
      <img class="before" src="${url}" alt="原图">
      <img class="after" src="${url}" style="clip-path: inset(0 100% 0 0);" alt="结果">
      <div class="slider" id="slider" style="left:50%"></div>
      <span class="tag-l">换装结果</span><span class="tag-r">原图</span>
    </div>`;
  bindSlider();
}

let sliderDrag = null;

function bindSlider() {
  if (sliderDrag) {                       // 注销上一次的全局监听，避免累积
    window.removeEventListener("pointermove", sliderDrag.move);
    window.removeEventListener("pointerup", sliderDrag.up);
    sliderDrag = null;
  }
  const cmp = $("cmp"), slider = $("slider"), after = cmp.querySelector(".after");
  const state = { drag: false };
  const move = (e) => {
    if (!state.drag) return;
    const r = cmp.getBoundingClientRect();
    const x = Math.min(Math.max((e.clientX ?? e.touches[0].clientX) - r.left, 0), r.width);
    const p = (x / r.width) * 100;
    slider.style.left = p + "%";
    after.style.clipPath = `inset(0 ${100 - p}% 0 0)`;
  };
  const up = () => { state.drag = false; };
  slider.addEventListener("pointerdown", () => (state.drag = true));
  window.addEventListener("pointermove", move);
  window.addEventListener("pointerup", up);
  cmp.addEventListener("pointerdown", (e) => { state.drag = true; move(e); });
  sliderDrag = { move, up };
}

async function runImage() {
  if (!S.file) return;
  const btn = $("runBtn");
  btn.disabled = true;
  btn.innerHTML = '<span class="spin"></span>推理中';
  const fd = new FormData();
  fd.append("image", S.file);
  fd.append("garment", S.garment);
  const o = opts();
  fd.append("auto_gain", o.auto_gain ? "1" : "0");
  fd.append("multi", o.multi ? "1" : "0");
  fd.append("show_skeleton", o.show_skeleton ? "1" : "0");
  fd.append("show_mask", o.show_mask ? "1" : "0");

  try {
    const r = await fetch("/api/tryon", { method: "POST", body: fd });
    const j = await r.json();
    if (j.error) throw new Error(j.error);

    const before = $("cmp").querySelector(".before").src;
    $("stageBody").innerHTML = `<div class="compare" id="cmp">
        <img class="before" src="${before}" alt="原图">
        <img class="after" src="${j.url}?t=${Date.now()}" alt="结果">
        <div class="slider" id="slider" style="left:50%"></div>
        <span class="tag-l">换装结果</span><span class="tag-r">原图</span>
      </div>`;
    bindSlider();
    showMetrics(j.info);
  } catch (e) {
    alert("处理失败：" + e.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "生成换装结果";
  }
}

/* ---------------- 视频 ---------------- */
function bindVideo() {
  const drop = $("drop2");
  const input = el("input");
  input.type = "file";
  input.accept = "video/*";
  drop.addEventListener("click", () => input.click());
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", (e) => {
    e.preventDefault(); drop.classList.remove("over");
    if (e.dataTransfer.files[0]) setVideo(e.dataTransfer.files[0]);
  });
  input.addEventListener("change", () => input.files[0] && setVideo(input.files[0]));

  function setVideo(f) {
    S.videoFile = f;
    $("fileName").textContent = f.name;
    $("runBtn").disabled = false;
    $("stageBody").innerHTML = `<video src="${URL.createObjectURL(f)}" controls></video>`;
  }

  $("runBtn").addEventListener("click", runVideo);
}

async function runVideo() {
  if (!S.videoFile) return;
  const btn = $("runBtn");
  btn.disabled = true;
  btn.innerHTML = '<span class="spin"></span>处理中';
  const fd = new FormData();
  fd.append("video", S.videoFile);
  fd.append("garment", S.garment);
  fd.append("stride", $("stride").value);
  const o = opts();
  fd.append("auto_gain", o.auto_gain ? "1" : "0");
  fd.append("multi", o.multi ? "1" : "0");

  try {
    const res = await fetch("/api/video", { method: "POST", body: fd });
    const payload = await res.json();
    if (payload.error) throw new Error(payload.error);
    if (payload.notice) $("vHint").textContent = payload.notice;
    await pollJob(payload.job_id);
  } catch (e) {
    alert("处理失败：" + e.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "开始处理";
  }
}

async function pollJob(id) {
  while (true) {
    await new Promise((r) => setTimeout(r, 700));
    const j = await (await fetch(`/api/job/${id}`)).json();
    if (j.error) throw new Error(j.error);
    $("bar").style.width = (j.progress || 0) + "%";
    $("vHint").textContent = `已处理 ${j.processed || 0} 帧 · ${(j.progress || 0).toFixed(1)}%`;
    if (j.status === "done") {
      $("stageBody").innerHTML = `<video src="${j.url}?t=${Date.now()}" controls autoplay loop></video>`;
      $("vHint").textContent = `完成 · 共 ${j.frames} 帧`;
      $("metrics").innerHTML = metricHtml([
        ["平均置信度", j.avg_confidence, true],
        ["处理帧数", j.frames, false],
        ["服装", S.garment, false],
        ["状态", "完成", false],
      ]);
      return;
    }
    if (j.status === "error") throw new Error(j.message || "处理失败");
  }
}

/* ---------------- 摄像头 ---------------- */
function bindCamera() {
  const btn = $("camBtn");
  btn.addEventListener("click", async () => {
    if (S.stream) {
      stopCamera();
      btn.textContent = "开启摄像头";
      return;
    }
    await startCamera();
    btn.textContent = "停止摄像头";
  });
}

async function startCamera() {
  try {
    S.stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 960 }, height: { ideal: 720 } }, audio: false,
    });
  } catch (e) {
    alert("无法访问摄像头：" + e.message);
    return;
  }

  $("stageBody").innerHTML = `
    <video id="preview" autoplay playsinline muted style="display:none"></video>
    <canvas class="view" id="view"></canvas>`;
  const preview = $("preview");
  preview.srcObject = S.stream;

  const cap = document.createElement("canvas");
  const view = $("view");
  const ctx = view.getContext("2d");

  S.ws = new WebSocket((location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/ws/camera");
  S.ws.binaryType = "blob";
  S.ws.onopen = () => sendConfig();
  S.ws.onclose = () => { S.busy = false; S.ws = null; };
  S.ws.onerror = () => { S.busy = false; };
  S.ws.onmessage = async (ev) => {
    if (typeof ev.data === "string") {
      try {
        const j = JSON.parse(ev.data);
        $("metrics").innerHTML = metricHtml([
          ["实时置信度", j.conf, true],
          ["推理耗时", j.ms + " ms", false],
          ["帧率", S.fps + " FPS", false],
          ["模式", "摄像头", false],
        ]);
      } catch {}
      S.busy = false;
      return;
    }
    const bmp = await createImageBitmap(ev.data);
    view.width = bmp.width;
    view.height = bmp.height;
    ctx.drawImage(bmp, 0, 0);
    S.frames++;
    const now = performance.now();
    if (now - S.lastT > 1000) {
      S.fps = Math.round((S.frames * 1000) / (now - S.lastT));
      S.frames = 0;
      S.lastT = now;
    }
  };

  const loop = () => {
    if (!S.stream) return;
    if (!S.busy && S.ws.readyState === 1 && preview.videoWidth) {
      S.busy = true;
      const w = 560;
      const h = Math.round((preview.videoHeight / preview.videoWidth) * w);
      cap.width = w; cap.height = h;
      cap.getContext("2d").drawImage(preview, 0, 0, w, h);
      cap.toBlob((b) => b && S.ws.send(b), "image/jpeg", 0.72);
    }
    S.raf = requestAnimationFrame(loop);
  };
  loop();
}

function sendConfig() {
  if (!S.ws || S.ws.readyState !== 1) return;
  S.ws.send(JSON.stringify({ garment: S.garment, opts: opts() }));
}

function stopCamera() {
  if (S.raf) cancelAnimationFrame(S.raf);
  S.raf = null;
  if (S.ws) { try { S.ws.close(); } catch {} S.ws = null; }
  if (S.stream) { S.stream.getTracks().forEach((t) => t.stop()); S.stream = null; }
  S.busy = false;
  if (S.mode === "camera") renderMode();
}

/* ---------------- 指标 ---------------- */
function metricHtml(items) {
  return items.map(([k, v, bar]) => {
    const pct = typeof v === "number" ? Math.round(v * 100) : 0;
    const text = typeof v === "number" && bar ? (v * 100).toFixed(1) + "%" : v;
    return `<div class="metric"><div class="k">${k}</div>
      <div class="v">${text}</div>
      ${bar ? `<div class="bar"><i style="width:${pct}%"></i></div>` : ""}</div>`;
  }).join("");
}

function showMetrics(info) {
  const c = info.confidence;
  const chips = [
    `<span class="chip">人数 <b>${info.persons}</b></span>`,
    `<span class="chip">${info.size[0]}×${info.size[1]}</span>`,
    `<span class="chip">${info.gain.gain ? "已自动增益" : "无需增益"}</span>`,
  ];
  if (info.multi && info.multi.requested && info.multi.detected < 2) {
    chips.push(`<span class="chip" title="${info.multi.note || ""}">多人未生效 · 已按单人</span>`);
  }
  $("stageActions").innerHTML = chips.join("");

  if (info.persons === 0) {
    $("stageBody").innerHTML = `<div class="empty">
        <div class="empty-ring"></div>
        <p>未检出人体</p>
        <span>请正对镜头、露出双肩，或换一张光线更均匀的照片</span></div>`;
  }

  $("metrics").innerHTML = metricHtml([
    ["综合置信度", c.overall, true],
    ["关键点置信度", c.pose, true],
    ["服装覆盖率", c.coverage, true],
    ["推理耗时", info.ms + " ms", false],
  ]);
}

boot();
