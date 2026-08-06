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
    lightbox: document.getElementById("lightbox"),
    lightboxImg: document.getElementById("lightboxImg"),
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

  function openLightbox(src, caption) {
    el.lightboxImg.src = src;
    el.lightboxCaption.textContent = caption || "";
    el.lightbox.classList.remove("hidden");
    document.body.style.overflow = "hidden";
  }

  function closeLightbox() {
    el.lightbox.classList.add("hidden");
    el.lightboxImg.removeAttribute("src");
    document.body.style.overflow = "";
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
        openLightbox(fullSrc, `${clipId} · ${labelText} · t0=${t0} · 原图`);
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
    renderCameraGrid();
    clearBev();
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
      setTextOut(`【VQA】\n\nQ: ${out.question}\n\nA: ${out.answer || "(empty)"}${coc}`);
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
