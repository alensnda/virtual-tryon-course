/* 衣镜 · 虚拟试衣 前端逻辑 */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const state = {
    catalog: null,
    garment: null,
    person: null,
    fit: 1.0,
    uploadFile: null,
    uploadUrl: null,
    parseFile: null,
    result: null,
    busy: false,
    cameraStream: null,
    facing: "user",
    garmentFilter: "all",
    garmentQuery: "",
    garmentPage: 1,
    garmentPageSize: 6,
    garmentTotalPages: 1,
  };

  const els = {
    statusPill: $("statusPill"), statusText: $("statusText"),
    garmentGrid: $("garmentGrid"), garmentHint: $("garmentHint"), garmentCount: $("garmentCount"),
    garmentFilters: $("garmentFilters"), garmentSearch: $("garmentSearch"), garmentPager: $("garmentPager"),
    personRow: $("personRow"), dropZone: $("dropZone"), fileInput: $("fileInput"),
    chooseFile: $("chooseFile"), openCamera: $("openCamera"),
    uploadFile: $("uploadFile"), uploadThumb: $("uploadThumb"), uploadName: $("uploadName"), uploadInfo: $("uploadInfo"),
    clearUpload: $("clearUpload"), parseInput: $("parseInput"), parseName: $("parseName"),
    fitRange: $("fitRange"), fitLabel: $("fitLabel"), generateBtn: $("generateBtn"), generateText: $("generateText"), spinner: $("spinner"),
    beforeImg: $("beforeImg"), afterImg: $("afterImg"), afterLayer: $("afterLayer"), stageEmpty: $("stageEmpty"),
    compareRange: $("compareRange"), compareHandle: $("compareHandle"), badgeAfter: $("badgeAfter"),
    chipSize: $("chipSize"), chipTime: $("chipTime"), chipSource: $("chipSource"),
    notesList: $("notesList"), notesBox: $("notesBox"),
    cameraModal: $("cameraModal"), cameraVideo: $("cameraVideo"), closeCamera: $("closeCamera"),
    switchCamera: $("switchCamera"), snapBtn: $("snapBtn"),
  };

  /* ---------------- 状态 ---------------- */
  function setStatus(text, mode = "ok") {
    els.statusText.textContent = text;
    els.statusPill.classList.toggle("loading", mode === "loading");
    els.statusPill.classList.toggle("error", mode === "error");
  }

  function setBusy(busy) {
    state.busy = busy;
    els.generateBtn.disabled = busy;
    els.generateBtn.classList.toggle("busy", busy);
    els.generateText.textContent = busy ? "正在生成…" : "生成换装结果";
  }

  /* ---------------- 目录渲染 ---------------- */
  async function loadCatalog() {
    setStatus("正在连接服务", "loading");
    try {
      const res = await fetch("/api/catalog");
      if (!res.ok) throw new Error("目录接口返回 " + res.status);
      state.catalog = await res.json();
      state.garment = state.catalog.defaults.garment;
      state.person = state.catalog.defaults.person;
      els.garmentCount.textContent = state.catalog.garments.length;
      updateFilterLabels();
      renderGarments();
      renderPersons();
      applyPresetImage();
      setStatus("模型就绪", "ok");
      // 首次自动生成一张默认示例
      setTimeout(() => runTryOn(true), 120);
    } catch (err) {
      setStatus("服务不可用", "error");
      showNotes(["无法加载试衣服务：" + err.message, "请确认已运行 python app.py 并刷新页面。"], true);
      els.stageEmpty.querySelector("b").textContent = "无法加载服务";
      els.stageEmpty.querySelector("span").textContent = "请先启动本地 Web 服务";
    }
  }

  function garmentById(id) { return state.catalog.garments.find((g) => g.id === id); }
  function personById(id) { return state.catalog.persons.find((p) => p.id === id); }

  const FILTER_LABELS = { all: "全部", short: "短袖", long: "长袖", sleeveless: "无袖" };

  function filteredGarments() {
    const q = state.garmentQuery.trim().toLowerCase();
    return state.catalog.garments.filter((g) => {
      const byType = state.garmentFilter === "all" || g.sleeve_type === state.garmentFilter;
      const hay = `${g.name} ${g.desc || ""}`.toLowerCase();
      return byType && (!q || hay.includes(q));
    });
  }

  function updateFilterLabels() {
    const all = state.catalog.garments;
    for (const chip of els.garmentFilters.querySelectorAll(".filter-chip")) {
      const f = chip.dataset.filter;
      const n = f === "all" ? all.length : all.filter((g) => g.sleeve_type === f).length;
      chip.innerHTML = `${FILTER_LABELS[f] || f}<i class="filter-count">${n}</i>`;
    }
  }

  function renderGarments() {
    els.garmentGrid.innerHTML = "";
    const list = filteredGarments();
    const pageSize = state.garmentPageSize;
    const totalPages = Math.max(1, Math.ceil(list.length / pageSize));
    const page = Math.min(Math.max(1, state.garmentPage), totalPages);
    state.garmentPage = page;
    state.garmentTotalPages = totalPages;
    if (!list.length) {
      const empty = document.createElement("div");
      empty.className = "garment-empty";
      empty.textContent = "没有匹配的服装，换个关键词或筛选条件试试。";
      els.garmentGrid.appendChild(empty);
      renderGarmentPager(0, totalPages, page);
      updateGarmentHint();
      return;
    }
    const pageItems = list.slice((page - 1) * pageSize, page * pageSize);
    for (const g of pageItems) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "garment-card" + (g.id === state.garment ? " active" : "");
      btn.dataset.id = g.id;
      btn.innerHTML = `
        <div class="garment-thumb"><img src="${escapeAttr(g.thumb)}" alt="${escapeAttr(g.name)}" loading="lazy"></div>
        <div class="garment-name">${escapeHtml(g.name)}</div>
        <div class="garment-desc">${escapeHtml(g.desc || "")}</div>`;
      btn.addEventListener("click", () => {
        if (state.busy || state.garment === g.id) return;
        state.garment = g.id;
        renderGarments();
        updateGarmentHint();
        clearResult();
        runTryOn(true);
      });
      els.garmentGrid.appendChild(btn);
    }
    renderGarmentPager(list.length, totalPages, page);
    updateGarmentHint();
  }

  function renderGarmentPager(total, totalPages, page) {
    if (!total) {
      els.garmentPager.innerHTML = "";
      return;
    }
    const tabs = [];
    tabs.push(`<button type="button" class="page-btn arrow" data-page="${page - 1}" aria-label="上一页" ${page <= 1 ? "disabled" : ""}>‹</button>`);
    for (let i = 1; i <= totalPages; i++) {
      tabs.push(`<button type="button" class="page-btn ${i === page ? "active" : ""}" data-page="${i}" aria-label="第 ${i} 页" aria-current="${i === page ? "page" : "false"}">${i}</button>`);
    }
    tabs.push(`<button type="button" class="page-btn arrow" data-page="${page + 1}" aria-label="下一页" ${page >= totalPages ? "disabled" : ""}>›</button>`);
    els.garmentPager.innerHTML = `<span class="page-info">第 ${page} / ${totalPages} 页 · 共 ${total} 件</span><div class="page-tabs" role="navigation" aria-label="服装翻页">${tabs.join("")}</div>`;
  }

  function updateGarmentHint() {
    const g = garmentById(state.garment);
    const label = { short: "短袖", long: "长袖", sleeveless: "无袖" };
    els.garmentHint.textContent = g ? (label[g.sleeve_type] || "服装") : "服装";
  }

  function renderPersons() {
    els.personRow.innerHTML = "";
    for (const p of state.catalog.persons) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "person-card" + (state.person === p.id ? " active" : "");
      btn.dataset.id = p.id;
      btn.title = p.desc || p.name;
      btn.innerHTML = `
        <div class="person-avatar"><img src="${escapeAttr(p.thumb)}" alt="${escapeAttr(p.name)}" loading="lazy"></div>
        <span class="person-label">${escapeHtml((p.name || "").split("·").pop().trim() || p.name)}</span>`;
      btn.addEventListener("click", () => {
        if (state.busy || state.person === p.id) return;
        selectPresetPerson(p.id);
      });
      els.personRow.appendChild(btn);
    }
  }

  function selectPresetPerson(id) {
    state.person = id;
    state.uploadFile = null;
    state.parseFile = null;
    els.parseInput.value = "";
    els.parseName.textContent = "未选择";
    els.uploadFile.hidden = true;
    document.querySelectorAll(".person-card").forEach((el) => el.classList.toggle("active", el.dataset.id === id));
    applyPresetImage();
    clearResult();
    runTryOn(true);
  }

  function applyPresetImage() {
    const p = personById(state.person);
    if (p) els.beforeImg.src = p.image;
  }

  /* ---------------- 上传 / 摄像头 ---------------- */
  function useUploadFile(file, label) {
    if (!file || !file.type.startsWith("image/")) {
      showNotes(["请选择 JPG / PNG / WebP 图片。"], true);
      return;
    }
    if (state.uploadUrl) URL.revokeObjectURL(state.uploadUrl);
    state.uploadFile = file;
    state.uploadUrl = URL.createObjectURL(file);
    state.person = "upload";
    state.parseFile = null;
    els.parseInput.value = "";
    els.parseName.textContent = "未选择";
    document.querySelectorAll(".person-card").forEach((el) => el.classList.remove("active"));
    els.uploadFile.hidden = false;
    els.uploadThumb.src = state.uploadUrl;
    els.uploadName.textContent = label || file.name || "camera.jpg";
    els.uploadInfo.textContent = `${(file.size / 1024).toFixed(0)} KB · 本地图片`;
    els.beforeImg.src = state.uploadUrl;
    els.stageEmpty.querySelector("b").textContent = "点击「生成换装结果」开始试衣";
    els.stageEmpty.querySelector("span").textContent = "首次推理会加载模型，约 1–3 秒";
    clearResult();
  }

  function handleFiles(files) {
    const f = files && files[0];
    if (f) useUploadFile(f);
  }

  async function openCamera() {
    els.cameraModal.hidden = false;
    await startCamera();
  }

  async function startCamera() {
    stopCamera();
    try {
      state.cameraStream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: state.facing,
          width: { ideal: 1280 },
          height: { ideal: 960 },
        },
        audio: false,
      });
      els.cameraVideo.srcObject = state.cameraStream;
      await els.cameraVideo.play().catch(() => {});
    } catch (err) {
      showNotes(["无法打开摄像头：" + err.message, "请检查浏览器权限，或改用「选择照片」上传人像。"], true);
      closeCamera();
    }
  }

  function stopCamera() {
    if (state.cameraStream) {
      state.cameraStream.getTracks().forEach((t) => t.stop());
      state.cameraStream = null;
    }
    els.cameraVideo.srcObject = null;
  }

  function closeCamera() {
    stopCamera();
    els.cameraModal.hidden = true;
  }

  function snapCamera() {
    const video = els.cameraVideo;
    if (!video.videoWidth) {
      showNotes(["摄像头画面尚未就绪，请稍候再拍。"], true);
      return;
    }
    const maxSide = 1280;
    const scale = Math.min(1, maxSide / Math.max(video.videoWidth, video.videoHeight));
    const w = Math.round(video.videoWidth * scale);
    const h = Math.round(video.videoHeight * scale);
    const canvas = document.createElement("canvas");
    canvas.width = w; canvas.height = h;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(video, 0, 0, w, h);
    canvas.toBlob((blob) => {
      if (!blob) return;
      const file = new File([blob], `camera_${Date.now()}.jpg`, { type: "image/jpeg" });
      useUploadFile(file, "摄像头照片");
      closeCamera();
    }, "image/jpeg", 0.92);
  }

  /* ---------------- 试衣请求 ---------------- */
  async function runTryOn(auto = false) {
    if (state.busy) return;
    if (!state.garment) return;
    const isUpload = state.person === "upload" || !!state.uploadFile;
    if (isUpload && !state.uploadFile) {
      if (!auto) showNotes(["请先选择或拍摄一张人像照片。"], true);
      return;
    }
    setBusy(true);
    setStatus("正在推理", "loading");
    els.stageEmpty.querySelector("b").textContent = "正在生成换装结果";
    els.stageEmpty.querySelector("span").textContent = "CPU 推理通常需要 1–3 秒";
    els.stageEmpty.classList.remove("hidden");
    els.chipTime.textContent = "耗时 –";
    els.chipSource.textContent = "解析 –";

    try {
      let data;
      if (isUpload) {
        const fd = new FormData();
        fd.append("person", state.uploadFile, state.uploadFile.name || "person.jpg");
        fd.append("garment_id", state.garment);
        fd.append("fit", String(state.fit));
        if (state.parseFile) fd.append("parse", state.parseFile, state.parseFile.name);
        const resp = await fetch("/api/tryon/upload", { method: "POST", body: fd });
        data = await resp.json();
        if (!resp.ok) throw new Error(data.detail || "试衣处理失败");
      } else {
        const resp = await fetch("/api/tryon", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ person_id: state.person, garment_id: state.garment, fit: state.fit }),
        });
        data = await resp.json();
        if (!resp.ok) throw new Error(data.detail || "试衣处理失败");
      }
      await showResult(data, isUpload);
      setStatus("模型就绪", "ok");
    } catch (err) {
      setStatus("处理失败", "error");
      showNotes([String(err.message || err), "可尝试：换一张正面半身照、手臂自然下垂，或换一套服装。"], true);
      els.stageEmpty.classList.remove("hidden");
      els.stageEmpty.querySelector("b").textContent = "这次没有生成成功";
      els.stageEmpty.querySelector("span").textContent = "请查看下方提示后重试";
    } finally {
      setBusy(false);
    }
  }

  function showResult(data, isUpload) {
    return new Promise((resolve) => {
      state.result = data;
      els.afterImg.onload = () => {
        els.afterLayer.classList.remove("ready");
        setCompare(50);
        els.afterLayer.classList.add("ready");
        els.afterLayer.style.display = "";
        els.stageEmpty.classList.add("hidden");
        els.badgeAfter.hidden = false;
        els.compareRange.hidden = false;
        els.compareRange.disabled = false;
        els.compareHandle.hidden = false;
        resolve();
      };
      els.afterImg.onerror = () => resolve();
      els.afterImg.src = data.image_url;
      els.chipSize.textContent = `${data.width} × ${data.height}`;
      els.chipTime.textContent = `耗时 ${data.elapsed_ms} ms`;
      const sourceLabels = {
        "official-parse": "解析 · 官方图",
        "onnx-cloth": "解析 · ONNX 上装",
        "multiclass-fallback": "解析 · 轻量回退",
      };
      els.chipSource.textContent = sourceLabels[data.mask_source] || "解析 · 人体分割";
      updateMetrics(data.metrics || {});
      const notes = data.notes && data.notes.length ? data.notes : ["生成完成，可拖动对比条查看原图与换装效果。"];
      if (isUpload && data.mask_source !== "onnx-cloth") {
        notes.push("上传照片未提供解析图时，旧衣识别依赖轻量人体解析，边缘可能稍粗。");
      }
      showNotes(notes, false);
    });
  }

  function clearResult() {
    state.result = null;
    els.afterImg.removeAttribute("src");
    els.afterLayer.style.display = "none";
    els.badgeAfter.hidden = true;
    els.compareRange.hidden = true;
    els.compareRange.disabled = true;
    els.compareHandle.hidden = true;
    els.stageEmpty.classList.remove("hidden");
    els.chipSize.textContent = "未生成";
    els.chipTime.textContent = "耗时 –";
    els.chipSource.textContent = "解析 –";
    for (const k of ["Composite", "Keypoint", "Fit", "Removed", "Protect"]) {
      $("m" + k).textContent = "–";
      $("b" + k).style.width = "0%";
    }
  }

  function updateMetrics(m) {
    const map = {
      Composite: m.composite ?? 0, Keypoint: m.keypoint ?? 0, Fit: m.fit ?? 0,
      Removed: m.old_removed ?? 0, Protect: m.protect ?? 0,
    };
    for (const [k, v] of Object.entries(map)) {
      $("m" + k).textContent = Number(v).toFixed(1) + "%";
      $("b" + k).style.width = Math.max(0, Math.min(100, Number(v))) + "%";
    }
  }

  function showNotes(items, isError) {
    els.notesBox.style.background = isError ? "linear-gradient(180deg, #fff4f4, #fffafa)" : "";
    els.notesBox.style.borderColor = isError ? "#ffd6d6" : "";
    els.notesList.innerHTML = items.map((s) => `<li>${escapeHtml(String(s))}</li>`).join("");
  }

  function setCompare(pct) {
    const p = Math.max(0, Math.min(100, Number(pct)));
    els.compareRange.value = String(p);
    els.afterLayer.style.clipPath = `inset(0 0 0 ${p}%)`;
    els.compareHandle.style.left = p + "%";
  }

  /* ---------------- 工具 ---------------- */
  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }
  function escapeAttr(s) { return escapeHtml(s).replace(/`/g, "&#96;"); }

  /* ---------------- 事件绑定 ---------------- */
  els.chooseFile.addEventListener("click", (e) => { e.stopPropagation(); els.fileInput.click(); });
  els.fileInput.addEventListener("change", () => { handleFiles(els.fileInput.files); els.fileInput.value = ""; });
  els.uploadFile.querySelector("img").addEventListener("click", () => els.fileInput.click());
  els.dropZone.addEventListener("click", (e) => {
    if (e.target.closest("button")) return;
    els.fileInput.click();
  });
  els.dropZone.addEventListener("dragover", (e) => { e.preventDefault(); els.dropZone.classList.add("dragover"); });
  els.dropZone.addEventListener("dragleave", () => els.dropZone.classList.remove("dragover"));
  els.dropZone.addEventListener("drop", (e) => {
    e.preventDefault(); els.dropZone.classList.remove("dragover");
    handleFiles(e.dataTransfer.files);
  });
  els.clearUpload.addEventListener("click", () => {
    if (state.uploadUrl) URL.revokeObjectURL(state.uploadUrl);
    state.uploadUrl = null; state.uploadFile = null; state.parseFile = null;
    els.uploadFile.hidden = true; els.fileInput.value = ""; els.parseInput.value = ""; els.parseName.textContent = "未选择";
    const p = state.catalog && state.catalog.persons[0];
    if (p) selectPresetPerson(p.id);
  });
  els.parseInput.addEventListener("change", () => {
    state.parseFile = els.parseInput.files && els.parseInput.files[0] || null;
    els.parseName.textContent = state.parseFile ? state.parseFile.name : "未选择";
  });
  els.fitRange.addEventListener("input", () => {
    const v = Number(els.fitRange.value);
    state.fit = v / 100;
    els.fitLabel.textContent = v === 100 ? "标准" : (v < 100 ? `收紧 ${v}%` : `放大 ${v}%`);
  });
  els.generateBtn.addEventListener("click", () => runTryOn(false));
  els.compareRange.addEventListener("input", () => setCompare(els.compareRange.value));
  els.garmentFilters.addEventListener("click", (e) => {
    const chip = e.target.closest(".filter-chip");
    if (!chip) return;
    state.garmentFilter = chip.dataset.filter || "all";
    state.garmentPage = 1;
    for (const c of els.garmentFilters.querySelectorAll(".filter-chip")) {
      c.classList.toggle("active", c === chip);
      c.setAttribute("aria-selected", c === chip ? "true" : "false");
    }
    renderGarments();
  });
  els.garmentSearch.addEventListener("input", () => {
    state.garmentQuery = els.garmentSearch.value || "";
    state.garmentPage = 1;
    renderGarments();
  });
  els.garmentPager.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-page]");
    if (!btn || btn.disabled) return;
    const page = Number(btn.dataset.page);
    if (!Number.isFinite(page)) return;
    state.garmentPage = Math.min(Math.max(1, page), state.garmentTotalPages);
    renderGarments();
  });

  // 在结果图上拖动比较
  const stage = $("stage");
  let dragging = false;
  function stagePct(clientX) {
    const r = stage.getBoundingClientRect();
    return ((clientX - r.left) / r.width) * 100;
  }
  function startDrag(e) {
    if (!state.result) return;
    dragging = true;
    if (e.pointerId != null) stage.setPointerCapture?.(e.pointerId);
    setCompare(stagePct(e.clientX));
  }
  function moveDrag(e) { if (dragging && state.result) setCompare(stagePct(e.clientX)); }
  function endDrag() { dragging = false; }
  stage.addEventListener("pointerdown", startDrag);
  stage.addEventListener("pointermove", moveDrag);
  stage.addEventListener("pointerup", endDrag);
  stage.addEventListener("pointercancel", endDrag);

  els.openCamera.addEventListener("click", openCamera);
  els.closeCamera.addEventListener("click", closeCamera);
  els.snapBtn.addEventListener("click", snapCamera);
  els.switchCamera.addEventListener("click", async () => {
    state.facing = state.facing === "user" ? "environment" : "user";
    await startCamera();
  });
  els.cameraModal.addEventListener("click", (e) => { if (e.target === els.cameraModal) closeCamera(); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !els.cameraModal.hidden) closeCamera(); });
  window.addEventListener("beforeunload", () => { stopCamera(); if (state.uploadUrl) URL.revokeObjectURL(state.uploadUrl); });

  loadCatalog();
})();
