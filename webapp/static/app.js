(() => {
  const state = {
    clips: [],
    presets: [],
    navPresets: [],
    meta: null,
    t0List: [],
    tIndex: 0,
    cameraOrder: [0, 1, 2, 6],
    cameraLabels: {},
    busy: false,
    boxes: [],
    detCam: 1,
  };

  const PLACEHOLDER = "选择时间点后点击「预测轨迹」或「提问」，推理文本会显示在这里。";

  const el = {
    clipSelect: document.getElementById("clipSelect"),
    status: document.getElementById("status"),
    cameraGrid: document.getElementById("cameraGrid"),
    tSlider: document.getElementById("tSlider"),
    tIndex: document.getElementById("tIndex"),
    tStamp: document.getElementById("tStamp"),
    btnTraj: document.getElementById("btnTraj"),
    btnVqa: document.getElementById("btnVqa"),
    btnClearNav: document.getElementById("btnClearNav"),
    navPresets: document.getElementById("navPresets"),
    navInput: document.getElementById("navInput"),
    vqaPresets: document.getElementById("vqaPresets"),
    vqaInput: document.getElementById("vqaInput"),
    busyBanner: document.getElementById("busyBanner"),
    textOut: document.getElementById("textOut"),
    bevCanvas: document.getElementById("bevCanvas"),
    detPanel: document.getElementById("detPanel"),
    detCamSelect: document.getElementById("detCamSelect"),
    detBaseSelect: document.getElementById("detBaseSelect"),
    detCanvas: document.getElementById("detCanvas"),
    detMeta: document.getElementById("detMeta"),
    lightbox: document.getElementById("lightbox"),
    lightboxImg: document.getElementById("lightboxImg"),
    lightboxOverlay: document.getElementById("lightboxOverlay"),
    lightboxCaption: document.getElementById("lightboxCaption"),
    lightboxClose: document.getElementById("lightboxClose"),
  };

  function setTextOut(text, { placeholder = false } = {}) {
    el.textOut.textContent = text;
    el.textOut.classList.toggle("is-placeholder", placeholder);
    el.textOut.classList.toggle("has-content", !placeholder);
  }

  function setBusy(busy) {
    state.busy = busy;
    el.btnTraj.disabled = busy;
    el.btnVqa.disabled = busy;
    el.busyBanner.classList.toggle("hidden", !busy);
    el.status.textContent = busy ? "推理中…" : "就绪";
  }

  async function api(path, opts) {
    const res = await fetch(path, opts);
    if (!res.ok) {
      let detail = res.statusText;
      try {
        const j = await res.json();
        detail = j.detail || JSON.stringify(j);
      } catch (_) {}
      throw new Error(detail);
    }
    const ct = res.headers.get("content-type") || "";
    if (ct.includes("application/json")) return res.json();
    return res;
  }

  function currentT0() {
    return state.t0List[state.tIndex];
  }

  function currentNavText() {
    const t = (el.navInput.value || "").trim();
    return t || null;
  }

  function fillChips(container, items, onPick) {
    container.innerHTML = "";
    for (const q of items) {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "chip";
      chip.textContent = q.length > 36 ? q.slice(0, 34) + "…" : q;
      chip.title = q;
      chip.addEventListener("click", () => onPick(q));
      container.appendChild(chip);
    }
  }

  /** Parse normalized boxes like [x1,y1,x2,y2] from model text. */
  function parseBoxes(text) {
    if (!text) return [];
    const boxes = [];
    const re = /\[\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*\]/g;
    let m;
    while ((m = re.exec(text)) !== null) {
      let nums = m.slice(1, 5).map(Number);
      if (nums.some((n) => Number.isNaN(n))) continue;
      // If values look like 0-1000 absolute, normalize; if >1 and <=1000 treat as /1000 (Qwen style)
      const maxAbs = Math.max(...nums.map(Math.abs));
      if (maxAbs > 1.5 && maxAbs <= 1000) {
        nums = nums.map((n) => n / 1000);
      } else if (maxAbs > 1000) {
        // skip pixel coords without image size
        continue;
      }
      let [x1, y1, x2, y2] = nums;
      if (x2 < x1) [x1, x2] = [x2, x1];
      if (y2 < y1) [y1, y2] = [y2, y1];
      x1 = Math.max(0, Math.min(1, x1));
      y1 = Math.max(0, Math.min(1, y1));
      x2 = Math.max(0, Math.min(1, x2));
      y2 = Math.max(0, Math.min(1, y2));
      if (x2 - x1 < 1e-4 || y2 - y1 < 1e-4) continue;
      boxes.push([x1, y1, x2, y2]);
    }
    return boxes;
  }

  function drawBoxesOnCanvas(ctx, boxes, w, h, { lineWidth = 3 } = {}) {
    boxes.forEach((box, i) => {
      const [x1, y1, x2, y2] = box;
      const px = x1 * w;
      const py = y1 * h;
      const bw = (x2 - x1) * w;
      const bh = (y2 - y1) * h;
      ctx.strokeStyle = i % 2 === 0 ? "#ff3b5c" : "#00c2a8";
      ctx.lineWidth = lineWidth;
      ctx.strokeRect(px, py, bw, bh);
      ctx.fillStyle = ctx.strokeStyle;
      ctx.font = `${Math.max(14, Math.round(w / 60))}px IBM Plex Mono, monospace`;
      const label = `#${i + 1} [${x1.toFixed(3)}, ${y1.toFixed(3)}, ${x2.toFixed(3)}, ${y2.toFixed(3)}]`;
      const ty = Math.max(16, py - 6);
      ctx.fillText(label, px + 2, ty);
    });
  }

  function loadImage(src) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error("image load failed: " + src));
      img.src = src;
    });
  }

  function originalSrc(clipId, t0, cam) {
    return `/api/clips/${encodeURIComponent(clipId)}/preview?t0_us=${t0}&cam=${cam}&original=1`;
  }

  function modelInputSrc(clipId, t0, cam) {
    return `/api/clips/${encodeURIComponent(clipId)}/preview?t0_us=${t0}&cam=${cam}&model_input=1&_=${Date.now()}`;
  }

  async function renderDetOverlay() {
    if (!state.boxes.length) {
      el.detPanel.classList.add("hidden");
      return;
    }
    const clipId = el.clipSelect.value;
    const t0 = currentT0();
    const cam = Number(el.detCamSelect.value || state.detCam);
    const base = el.detBaseSelect ? el.detBaseSelect.value : "model";
    state.detCam = cam;
    if (!clipId || t0 == null) return;

    el.detPanel.classList.remove("hidden");
    const src = base === "original" ? originalSrc(clipId, t0, cam) : modelInputSrc(clipId, t0, cam);
    const img = await loadImage(src);
    const maxW = Math.min(1280, img.naturalWidth);
    const scale = maxW / img.naturalWidth;
    const w = Math.round(img.naturalWidth * scale);
    const h = Math.round(img.naturalHeight * scale);
    el.detCanvas.width = w;
    el.detCanvas.height = h;
    const ctx = el.detCanvas.getContext("2d");
    ctx.drawImage(img, 0, 0, w, h);
    drawBoxesOnCanvas(ctx, state.boxes, w, h, { lineWidth: Math.max(2, Math.round(w / 400)) });
    const label = state.cameraLabels[cam] || `cam ${cam}`;
    const baseLabel = base === "original" ? "原图" : "模型输入图(送进 VLM 前的 1920×1080)";
    el.detMeta.textContent =
      `${state.boxes.length} box(es) · ${label} · ${baseLabel} · ${img.naturalWidth}×${img.naturalHeight}\n` +
      `坐标按归一化 xyxy。同宽高比下原图与模型输入几何一致；VLM 还会再压到 ~590×330，细定位天然粗糙。`;
  }

  function syncLightboxOverlay() {
    const canvas = el.lightboxOverlay;
    if (!state.boxes.length || !el.lightboxImg.naturalWidth) {
      canvas.classList.add("hidden");
      return;
    }
    const rect = el.lightboxImg.getBoundingClientRect();
    const dispW = rect.width;
    const dispH = rect.height;
    if (!dispW || !dispH) {
      canvas.classList.add("hidden");
      return;
    }
    canvas.width = Math.round(dispW);
    canvas.height = Math.round(dispH);
    canvas.style.width = `${dispW}px`;
    canvas.style.height = `${dispH}px`;
    // Center overlay over object-fit:contain image
    const stage = el.lightboxImg.parentElement.getBoundingClientRect();
    const left = rect.left - stage.left;
    const top = rect.top - stage.top;
    canvas.style.left = `${left}px`;
    canvas.style.top = `${top}px`;
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    drawBoxesOnCanvas(ctx, state.boxes, canvas.width, canvas.height, {
      lineWidth: Math.max(2, Math.round(dispW / 350)),
    });
    canvas.classList.remove("hidden");
  }

  function openLightbox(src, caption, cam) {
    el.lightboxImg.onload = () => {
      if (cam != null) state.detCam = cam;
      syncLightboxOverlay();
    };
    el.lightboxImg.src = src;
    el.lightboxCaption.textContent = caption || "";
    el.lightbox.classList.remove("hidden");
    document.body.style.overflow = "hidden";
  }

  function closeLightbox() {
    el.lightbox.classList.add("hidden");
    el.lightboxImg.removeAttribute("src");
    el.lightboxOverlay.classList.add("hidden");
    document.body.style.overflow = "";
  }

  function fillDetCamSelect() {
    el.detCamSelect.innerHTML = "";
    for (const cam of state.cameraOrder) {
      const opt = document.createElement("option");
      opt.value = cam;
      opt.textContent = state.cameraLabels[cam] || `cam ${cam}`;
      el.detCamSelect.appendChild(opt);
    }
    el.detCamSelect.value = String(state.detCam);
  }

  function clearBoxes() {
    state.boxes = [];
    el.detPanel.classList.add("hidden");
    el.lightboxOverlay.classList.add("hidden");
  }

  function renderCameraGrid() {
    el.cameraGrid.innerHTML = "";
    const clipId = el.clipSelect.value;
    const t0 = currentT0();
    if (!clipId || t0 == null) return;
    for (const cam of state.cameraOrder) {
      const card = document.createElement("div");
      card.className = "cam-card";
      const labelText = state.cameraLabels[cam] || `cam ${cam}`;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "cam-btn";
      btn.title = `点击放大 · ${labelText}`;
      const img = document.createElement("img");
      img.alt = labelText;
      const thumbSrc = `/api/clips/${encodeURIComponent(clipId)}/preview?t0_us=${t0}&cam=${cam}&_=${Date.now()}`;
      const fullSrc = `/api/clips/${encodeURIComponent(clipId)}/preview?t0_us=${t0}&cam=${cam}&original=1`;
      img.src = thumbSrc;
      btn.appendChild(img);
      btn.addEventListener("click", () => {
        openLightbox(fullSrc, `${clipId} · ${labelText} · t0=${t0} · 原图`, cam);
      });
      const label = document.createElement("div");
      label.className = "label";
      label.textContent = labelText;
      card.appendChild(btn);
      card.appendChild(label);
      el.cameraGrid.appendChild(card);
    }
  }

  function updateTimelineLabels() {
    const n = state.t0List.length;
    el.tIndex.textContent = n ? `${state.tIndex + 1} / ${n}` : "0 / 0";
    const t0 = currentT0();
    el.tStamp.textContent = t0 != null ? `t0=${t0}` : "t0=—";
  }

  function clearBev() {
    const ctx = el.bevCanvas.getContext("2d");
    const w = el.bevCanvas.width;
    const h = el.bevCanvas.height;
    ctx.fillStyle = "#f7fbff";
    ctx.fillRect(0, 0, w, h);

    ctx.strokeStyle = "#d7e3ef";
    ctx.lineWidth = 1;
    const step = 40;
    for (let x = step; x < w; x += step) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, h);
      ctx.stroke();
    }
    for (let y = step; y < h; y += step) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }

    ctx.strokeStyle = "#9eb6cc";
    ctx.beginPath();
    ctx.moveTo(w / 2, 0);
    ctx.lineTo(w / 2, h);
    ctx.moveTo(0, h / 2);
    ctx.lineTo(w, h / 2);
    ctx.stroke();

    ctx.fillStyle = "#5b7088";
    ctx.font = "12px IBM Plex Sans, sans-serif";
    ctx.fillText("ego frame · +x forward", 12, 18);
  }

  function drawBev(predXy) {
    const ctx = el.bevCanvas.getContext("2d");
    const w = el.bevCanvas.width;
    const h = el.bevCanvas.height;
    clearBev();
    if (!predXy || !predXy.length) return;

    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const traj of predXy) {
      for (const p of traj) {
        minX = Math.min(minX, p[0]);
        maxX = Math.max(maxX, p[0]);
        minY = Math.min(minY, p[1]);
        maxY = Math.max(maxY, p[1]);
      }
    }
    const pad = 2.0;
    minX = Math.min(minX, -pad);
    maxX = Math.max(maxX, pad);
    minY = Math.min(minY, -pad);
    maxY = Math.max(maxY, pad);
    const spanX = Math.max(maxX - minX, 4);
    const spanY = Math.max(maxY - minY, 4);
    const span = Math.max(spanX, spanY);
    const cx = (minX + maxX) / 2;
    const cy = (minY + maxY) / 2;
    const scale = (0.8 * Math.min(w, h)) / span;

    const toPix = (x, y) => {
      const px = w / 2 + (y - cy) * scale * -1;
      const py = h / 2 - (x - cx) * scale;
      return [px, py];
    };

    ctx.fillStyle = "#0078d4";
    ctx.beginPath();
    ctx.arc(w / 2, h / 2, 5, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "rgba(0, 120, 212, 0.35)";
    ctx.lineWidth = 6;
    ctx.beginPath();
    ctx.arc(w / 2, h / 2, 5, 0, Math.PI * 2);
    ctx.stroke();

    const colors = ["#0f9d8a", "#d97706", "#c53d4a", "#6366f1"];
    predXy.forEach((traj, k) => {
      ctx.strokeStyle = colors[k % colors.length];
      ctx.lineWidth = 2.5;
      ctx.lineJoin = "round";
      ctx.lineCap = "round";
      ctx.beginPath();
      traj.forEach((p, i) => {
        const [px, py] = toPix(p[0], p[1]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
    });
  }

  async function loadClip(clipId) {
    el.status.textContent = "读取 clip…";
    state.meta = await api(`/api/clips/${encodeURIComponent(clipId)}/meta`);
    state.t0List = state.meta.t0_us_list || [];
    state.cameraOrder = state.meta.camera_order || [0, 1, 2, 6];
    state.cameraLabels = state.meta.camera_labels || {};
    state.tIndex = Math.min(
      Math.floor(state.t0List.length / 2),
      Math.max(0, state.t0List.length - 1)
    );
    el.tSlider.min = 0;
    el.tSlider.max = Math.max(0, state.t0List.length - 1);
    el.tSlider.value = state.tIndex;
    updateTimelineLabels();
    fillDetCamSelect();
    renderCameraGrid();
    clearBev();
    clearBoxes();
    setTextOut(PLACEHOLDER, { placeholder: true });
    el.status.textContent = `就绪 · ${state.t0List.length} frames · ${Number(
      state.meta.duration_s
    ).toFixed(1)}s`;
  }

  async function init() {
    clearBev();
    setTextOut(PLACEHOLDER, { placeholder: true });
    const health = await api("/api/health");
    if (!health.model_loaded) {
      el.status.textContent = "模型未加载";
    }
    const data = await api("/api/clips");
    state.clips = data.clips || [];
    state.presets = data.vqa_presets || [];
    state.navPresets = data.nav_presets || [];
    el.clipSelect.innerHTML = "";
    for (const c of state.clips) {
      const opt = document.createElement("option");
      opt.value = c.clip_id;
      opt.textContent = `${c.clip_id} (${c.num_t0} t0)`;
      el.clipSelect.appendChild(opt);
    }
    fillChips(el.vqaPresets, state.presets, (q) => {
      el.vqaInput.value = q;
    });
    fillChips(el.navPresets, state.navPresets, (q) => {
      el.navInput.value = q;
    });
    if (state.presets.length) el.vqaInput.value = state.presets[0];
    el.navInput.value = "";

    if (!state.clips.length) {
      el.status.textContent = "无可用缓存，请先运行 prepare_clip_cache.py";
      return;
    }
    await loadClip(state.clips[0].clip_id);
  }

  el.clipSelect.addEventListener("change", () => loadClip(el.clipSelect.value));
  el.tSlider.addEventListener("input", () => {
    state.tIndex = Number(el.tSlider.value);
    updateTimelineLabels();
    renderCameraGrid();
    if (state.boxes.length) renderDetOverlay().catch(() => {});
  });

  el.detCamSelect.addEventListener("change", () => {
    state.detCam = Number(el.detCamSelect.value);
    renderDetOverlay().catch((err) => {
      el.detMeta.textContent = "叠加失败: " + err.message;
    });
  });
  if (el.detBaseSelect) {
    el.detBaseSelect.addEventListener("change", () => {
      renderDetOverlay().catch((err) => {
        el.detMeta.textContent = "叠加失败: " + err.message;
      });
    });
  }

  window.addEventListener("resize", () => {
    if (!el.lightbox.classList.contains("hidden")) syncLightboxOverlay();
  });

  el.lightboxClose.addEventListener("click", closeLightbox);
  el.lightbox.addEventListener("click", (ev) => {
    if (ev.target === el.lightbox) closeLightbox();
  });
  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape" && !el.lightbox.classList.contains("hidden")) {
      closeLightbox();
    }
  });

  el.btnClearNav.addEventListener("click", () => {
    el.navInput.value = "";
  });

  el.btnTraj.addEventListener("click", async () => {
    if (state.busy) return;
    setBusy(true);
    const navText = currentNavText();
    try {
      const body = {
        clip_id: el.clipSelect.value,
        t0_us: currentT0(),
        num_traj_samples: 1,
      };
      if (navText) body.nav_text = navText;
      const out = await api("/api/infer/trajectory", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      drawBev(out.pred_xy);
      const navLine = out.nav_text
        ? `【导航指令】\n${out.nav_text}\n\n`
        : "【导航指令】\n(无 · 自由预测)\n\n";
      setTextOut(
        `${navLine}【轨迹推理 · CoC】\n\n${out.cot || "(empty CoC)"}\n\nclip: ${out.clip_id}\nt0: ${out.t0_us}`
      );
    } catch (err) {
      setTextOut("轨迹推理失败: " + err.message);
    } finally {
      setBusy(false);
    }
  });

  el.btnVqa.addEventListener("click", async () => {
    if (state.busy) return;
    const question = el.vqaInput.value.trim();
    if (!question) return;
    setBusy(true);
    try {
      const out = await api("/api/infer/vqa", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          clip_id: el.clipSelect.value,
          t0_us: currentT0(),
          question,
        }),
      });
      const coc = out.cot ? `\n\n【CoC】\n${out.cot}` : "";
      const answer = out.answer || "(empty)";
      const camsUsed = out.cameras_used || [1];
      state.boxes = parseBoxes(`${answer}\n${out.cot || ""}`);
      state.detCam = Number(camsUsed[0]);
      if (el.detCamSelect.querySelector(`option[value="${state.detCam}"]`)) {
        el.detCamSelect.value = String(state.detCam);
      }
      let boxNote = "";
      if (state.boxes.length) {
        boxNote =
          `\n\n【解析到 ${state.boxes.length} 个框】\n` +
          state.boxes.map((b, i) => `#${i + 1} [${b.map((v) => v.toFixed(3)).join(", ")}]`).join("\n") +
          `\nVQA 使用相机: ${camsUsed.join(", ")}（官方默认仅 Front）。框按该相机原图叠加。`;
        await renderDetOverlay();
      } else {
        clearBoxes();
        boxNote = `\n\nVQA 使用相机: ${camsUsed.join(", ")}`;
      }
      setTextOut(`【VQA】\n\nQ: ${out.question}\n\nA: ${answer}${coc}${boxNote}`);
    } catch (err) {
      setTextOut("VQA 失败: " + err.message);
    } finally {
      setBusy(false);
    }
  });

  init().catch((err) => {
    el.status.textContent = "启动失败: " + err.message;
  });
})();
