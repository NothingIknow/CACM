/* ==========================================================================
   CACM Interactive Project Page — Controller & Inline Data
   All numbers strictly match CameraReady_v2.zip (AAAI 2027)
   ========================================================================== */

(() => {
  "use strict";

  /* ------------------------------------------------------------------------
     1. Real Held-Out Cross-Camera Scenes (from good_sample/manifest.json)
     ------------------------------------------------------------------------ */
  const SCENES = [
    {
      id: "canon1d_8D5U5565",
      title: "Garden Steps & Hydrangeas",
      subtitle: "Held-out Canon 1D · 12.04° → 0.37°",
      camera: "Canon 1D",
      thumb: "assets/scenes/canon1d_8D5U5565/thumb.jpg",
      gt_swatch: "#c9ffee",
      steps: {
        original: { img: "assets/scenes/canon1d_8D5U5565/original.jpg", err_deg: 12.04, swatch: "#ffffff" },
        step1:    { img: "assets/scenes/canon1d_8D5U5565/step1.jpg",    err_deg: 0.77,  swatch: "#ccffef" },
        step2:    { img: "assets/scenes/canon1d_8D5U5565/step2.jpg",    err_deg: 0.41,  swatch: "#caffef" },
        step3:    { img: "assets/scenes/canon1d_8D5U5565/step3.jpg",    err_deg: 0.37,  swatch: "#caffef" }
      }
    },
    {
      id: "canon5d_IMG_0365",
      title: "Wildflower Meadow",
      subtitle: "Held-out Canon 5D · 15.47° → 0.12°",
      camera: "Canon 5D",
      thumb: "assets/scenes/canon5d_IMG_0365/thumb.jpg",
      gt_swatch: "#beffd7",
      steps: {
        original: { img: "assets/scenes/canon5d_IMG_0365/original.jpg", err_deg: 15.47, swatch: "#ffffff" },
        step1:    { img: "assets/scenes/canon5d_IMG_0365/step1.jpg",    err_deg: 1.29,  swatch: "#bdffdc" },
        step2:    { img: "assets/scenes/canon5d_IMG_0365/step2.jpg",    err_deg: 0.24,  swatch: "#bdffd8" },
        step3:    { img: "assets/scenes/canon5d_IMG_0365/step3.jpg",    err_deg: 0.12,  swatch: "#bdffd7" }
      }
    },
    {
      id: "canon5d_IMG_0397",
      title: "Tree-Lined Brick Street",
      subtitle: "Held-out Canon 5D · 16.74° → 0.20°",
      camera: "Canon 5D",
      thumb: "assets/scenes/canon5d_IMG_0397/thumb.jpg",
      gt_swatch: "#b7ffd8",
      steps: {
        original: { img: "assets/scenes/canon5d_IMG_0397/original.jpg", err_deg: 16.74, swatch: "#ffffff" },
        step1:    { img: "assets/scenes/canon5d_IMG_0397/step1.jpg",    err_deg: 0.42,  swatch: "#b8ffda" },
        step2:    { img: "assets/scenes/canon5d_IMG_0397/step2.jpg",    err_deg: 0.24,  swatch: "#b7ffd9" },
        step3:    { img: "assets/scenes/canon5d_IMG_0397/step3.jpg",    err_deg: 0.20,  swatch: "#b7ffd9" }
      }
    },
    {
      id: "canon5d_IMG_0523",
      title: "Chromatic Bins & Foliage",
      subtitle: "Held-out Canon 5D · 16.88° → 0.03°",
      camera: "Canon 5D",
      thumb: "assets/scenes/canon5d_IMG_0523/thumb.jpg",
      gt_swatch: "#b3ffe4",
      steps: {
        original: { img: "assets/scenes/canon5d_IMG_0523/original.jpg", err_deg: 16.88, swatch: "#ffffff" },
        step1:    { img: "assets/scenes/canon5d_IMG_0523/step1.jpg",    err_deg: 1.60,  swatch: "#b2ffea" },
        step2:    { img: "assets/scenes/canon5d_IMG_0523/step2.jpg",    err_deg: 0.07,  swatch: "#b3ffe4" },
        step3:    { img: "assets/scenes/canon5d_IMG_0523/step3.jpg",    err_deg: 0.03,  swatch: "#b3ffe4" }
      }
    },
    {
      id: "canon5d_IMG_0489",
      title: "Navy Steel Gate & Timber",
      subtitle: "Held-out Canon 5D · 18.08° → 0.26°",
      camera: "Canon 5D",
      thumb: "assets/scenes/canon5d_IMG_0489/thumb.jpg",
      gt_swatch: "#b2ffd5",
      steps: {
        original: { img: "assets/scenes/canon5d_IMG_0489/original.jpg", err_deg: 18.08, swatch: "#ffffff" },
        step1:    { img: "assets/scenes/canon5d_IMG_0489/step1.jpg",    err_deg: 1.67,  swatch: "#b5ffdb" },
        step2:    { img: "assets/scenes/canon5d_IMG_0489/step2.jpg",    err_deg: 0.30,  swatch: "#b3ffd6" },
        step3:    { img: "assets/scenes/canon5d_IMG_0489/step3.jpg",    err_deg: 0.26,  swatch: "#b3ffd5" }
      }
    }
  ];

  const STEP_LABELS = {
    original: "Input (Unbalanced)",
    step1: "CACM · Step 1",
    step2: "CACM · Step 2",
    step3: "CACM · Step 3"
  };

  /* ------------------------------------------------------------------------
     2. Hero Interactive Split Slider & Step Playback
     ------------------------------------------------------------------------ */
  let currentSceneIdx = 0;
  let currentStep = "step3";
  let splitPct = 50;
  let playTimer = null;

  const stage = document.getElementById("compare-stage");
  const beforeWrap = document.getElementById("compare-before-wrap");
  const handle = document.getElementById("compare-handle");
  const imgBefore = document.getElementById("img-before");
  const imgAfter = document.getElementById("img-after");

  function setSplit(pct) {
    splitPct = Math.max(0, Math.min(100, pct));
    beforeWrap.style.clipPath = `inset(0 ${100 - splitPct}% 0 0)`;
    handle.style.left = `${splitPct}%`;
    stage.setAttribute("aria-valuenow", String(Math.round(splitPct)));
  }

  function updateDemoUI() {
    const s = SCENES[currentSceneIdx];
    const orig = s.steps.original;
    const curr = s.steps[currentStep];

    document.getElementById("demo-camera").textContent = `${s.camera} (Unseen)`;
    document.getElementById("demo-title").textContent = s.title;
    document.getElementById("demo-subtitle").textContent = s.subtitle;

    document.getElementById("swatch-pred").style.backgroundColor = curr.swatch;
    document.getElementById("swatch-gt").style.backgroundColor = s.gt_swatch;

    document.getElementById("demo-err-orig").textContent = `${orig.err_deg.toFixed(2)}°`;
    document.getElementById("demo-err-curr").textContent = `${curr.err_deg.toFixed(2)}°`;

    document.getElementById("badge-left-err").textContent = `${orig.err_deg.toFixed(2)}°`;
    document.getElementById("badge-right-step").textContent = STEP_LABELS[currentStep];
    document.getElementById("badge-right-err").textContent = `${curr.err_deg.toFixed(2)}°`;

    imgBefore.src = orig.img;
    imgAfter.src = curr.img;

    document.querySelectorAll(".step-btn").forEach((btn) => {
      const k = btn.dataset.step;
      btn.classList.toggle("active", k === currentStep);
      const errSpan = btn.querySelector(".step-err");
      if (errSpan) errSpan.textContent = `${s.steps[k].err_deg.toFixed(2)}°`;
    });

    document.querySelectorAll(".scene-thumb").forEach((el, idx) => {
      el.classList.toggle("active", idx === currentSceneIdx);
    });
  }

  function buildSceneStrip() {
    const strip = document.getElementById("scene-strip");
    strip.innerHTML = "";
    SCENES.forEach((s, idx) => {
      const btn = document.createElement("button");
      btn.className = "scene-thumb" + (idx === currentSceneIdx ? " active" : "");
      btn.innerHTML = `
        <img src="${s.thumb}" alt="${s.title}" loading="lazy" />
        <div class="scene-thumb-info">
          <div class="scene-thumb-name">${s.title}</div>
          <div class="scene-thumb-err mono">${s.camera} · ${s.steps.step3.err_deg.toFixed(2)}°</div>
        </div>`;
      btn.addEventListener("click", () => {
        stopPlayback();
        currentSceneIdx = idx;
        currentStep = "step3";
        updateDemoUI();
      });
      strip.appendChild(btn);
    });
  }

  function stopPlayback() {
    if (playTimer) {
      clearInterval(playTimer);
      playTimer = null;
    }
    const btn = document.getElementById("play-steps-btn");
    btn.classList.remove("playing");
    document.getElementById("play-label").textContent = "Play T=0→3";
  }

  function togglePlayback() {
    if (playTimer) {
      stopPlayback();
      return;
    }
    const order = ["original", "step1", "step2", "step3"];
    let i = 0;
    const btn = document.getElementById("play-steps-btn");
    btn.classList.add("playing");
    document.getElementById("play-label").textContent = "Stop";
    setSplit(12); // reveal right side clearly during playback
    currentStep = order[0];
    updateDemoUI();
    playTimer = setInterval(() => {
      i = (i + 1) % order.length;
      currentStep = order[i];
      updateDemoUI();
    }, 1150);
  }

  // Pointer drag events
  let dragging = false;
  function updateSplitFromClientX(clientX) {
    const rect = stage.getBoundingClientRect();
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setSplit(pct);
  }

  stage.addEventListener("pointerdown", (e) => {
    dragging = true;
    stage.setPointerCapture(e.pointerId);
    updateSplitFromClientX(e.clientX);
  });
  stage.addEventListener("pointermove", (e) => {
    if (!dragging) return;
    updateSplitFromClientX(e.clientX);
  });
  stage.addEventListener("pointerup", () => { dragging = false; });
  stage.addEventListener("pointercancel", () => { dragging = false; });
  stage.addEventListener("keydown", (e) => {
    if (e.key === "ArrowLeft") { setSplit(splitPct - 4); e.preventDefault(); }
    if (e.key === "ArrowRight") { setSplit(splitPct + 4); e.preventDefault(); }
  });

  document.querySelectorAll(".step-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      stopPlayback();
      currentStep = btn.dataset.step;
      updateDemoUI();
    });
  });
  document.getElementById("play-steps-btn").addEventListener("click", togglePlayback);

  /* ------------------------------------------------------------------------
     3. Insight Section — Log-Chromaticity Shift Explorer
     ------------------------------------------------------------------------ */
  const CAM_SHIFTS = [
    { name: "Source Cam", offsets: [[0,0], [0,0], [0,0], [0,0], [0,0]] },
    { name: "Nikon D810", offsets: [[0,0], [22,-16], [-18,20], [16,18], [-22,-14]] },
    { name: "Sony A7R",   offsets: [[0,0], [-20,-18], [24,14], [-14,22], [18,-20]] },
    { name: "Fuji X-T4",  offsets: [[0,0], [14,22], [-24,-12], [20,-18], [-16,18]] }
  ];

  const SURFACES = [
    { label: "Achromatic (Gray)", x: 252, y: 129, color: "#64748B", neutral: true },
    { label: "Red Surface",       x: 370, y: 84,  color: "#DC2626", neutral: false },
    { label: "Blue Surface",      x: 138, y: 66,  color: "#2563EB", neutral: false },
    { label: "Green Foliage",     x: 158, y: 186, color: "#16A34A", neutral: false },
    { label: "Warm Yellow",       x: 354, y: 184, color: "#D97706", neutral: false }
  ];

  function renderShiftExplorer(camIdx) {
    const layer = document.getElementById("shift-dynamic-layer");
    const cam = CAM_SHIFTS[camIdx];
    let html = "";

    // Illuminant anchor label
    html += `<text x="252" y="108" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="11" font-weight="600" fill="#475569">θ (Illuminant · m = 0)</text>`;

    SURFACES.forEach((s, idx) => {
      const [dx, dy] = cam.offsets[idx];
      const tx = s.x + dx;
      const ty = s.y + dy;

      if (s.neutral) {
        html += `
          <circle cx="${s.x}" cy="${s.y}" r="18" fill="rgba(100,116,139,0.12)" stroke="#94A3B8" stroke-dasharray="3 3" />
          <circle cx="${s.x}" cy="${s.y}" r="8" fill="#64748B" stroke="#FFFFFF" stroke-width="2.5" />
          <text x="${s.x}" y="${s.y + 30}" text-anchor="middle" font-size="11" font-weight="600" fill="#334155">Pinned across all cameras</text>
        `;
      } else {
        // Source ghost dot
        html += `<circle cx="${s.x}" cy="${s.y}" r="5.5" fill="${s.color}" opacity="${camIdx === 0 ? 0.95 : 0.25}" />`;
        if (camIdx !== 0) {
          html += `<line x1="${s.x}" y1="${s.y}" x2="${tx - Math.sign(dx)*6}" y2="${ty - Math.sign(dy)*6}" stroke="#DC2626" stroke-width="1.8" stroke-dasharray="3 2" marker-end="url(#arrowRed)" />`;
          html += `<circle cx="${tx}" cy="${ty}" r="7" fill="${s.color}" stroke="#FFFFFF" stroke-width="2" />`;
          html += `<text x="${tx}" y="${ty - 12}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10" font-weight="600" fill="#DC2626">Δm</text>`;
        } else {
          html += `<text x="${s.x}" y="${s.y - 12}" text-anchor="middle" font-size="10.5" font-weight="500" fill="#4B5563">${s.label}</text>`;
        }
      }
    });

    // Camera status pill inside SVG
    html += `
      <rect x="330" y="28" width="118" height="24" rx="6" fill="#FFFFFF" stroke="#E5E7EB" />
      <text x="389" y="44" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="11" font-weight="600" fill="#111827">${cam.name}</text>
    `;
    layer.innerHTML = html;
  }

  document.querySelectorAll("#camera-sim-pills .mini-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#camera-sim-pills .mini-pill").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      renderShiftExplorer(Number(btn.dataset.cam));
    });
  });

  /* ------------------------------------------------------------------------
     4. Insight Section — Achromatic Tertile Bar Chart (Fig. 1 neutral_v5)
     ------------------------------------------------------------------------ */
  const NEUTRAL_DATA = [
    { group: "Low",    wo: 2.25, w: 2.05, delta: "-0.20°", pct: "-9.1%" },
    { group: "Medium", wo: 1.45, w: 1.33, delta: "-0.12°", pct: "-8.1%" },
    { group: "High",   wo: 1.12, w: 1.04, delta: "-0.08°", pct: "-7.0%" },
    { group: "All",    wo: 1.60, w: 1.47, delta: "-0.13°", pct: "-8.3%" }
  ];

  function renderNeutralChart() {
    const svg = document.getElementById("neutral-chart-svg");
    const tooltip = document.getElementById("neutral-tooltip");
    const padL = 48, padR = 18, padT = 36, padB = 46;
    const W = 480, H = 280;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const maxY = 2.8;

    const yPos = (v) => padT + plotH * (1 - v / maxY);

    let html = `
      <defs>
        <pattern id="hatchPattern" width="6" height="6" patternTransform="rotate(45 0 0)" patternUnits="userSpaceOnUse">
          <rect width="6" height="6" fill="#E2E8F0"/>
          <line x1="0" y1="0" x2="0" y2="6" stroke="#94A3B8" stroke-width="2" />
        </pattern>
      </defs>
    `;

    // Horizontal grid
    [0, 0.5, 1.0, 1.5, 2.0, 2.5].forEach((tick) => {
      const y = yPos(tick);
      html += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#E5E7EB" stroke-dasharray="${tick === 0 ? "" : "3 3"}" />`;
      html += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" class="svg-axis">${tick.toFixed(1)}</text>`;
    });

    // Legend
    html += `
      <rect x="210" y="8" width="12" height="10" rx="2" fill="url(#hatchPattern)" stroke="#94A3B8"/>
      <text x="227" y="17" font-size="11" fill="#4B5563">w/o color mapping</text>
      <rect x="342" y="8" width="12" height="10" rx="2" fill="#1D4ED8"/>
      <text x="359" y="17" font-size="11" font-weight="600" fill="#111827">w/ CACM</text>
    `;

    const groupW = plotW / NEUTRAL_DATA.length;
    const barW = 28;

    // Divider before "All"
    const divX = padL + groupW * 3 - 4;
    html += `<line x1="${divX}" y1="${padT}" x2="${divX}" y2="${padT + plotH}" stroke="#D1D5DB" stroke-dasharray="3 3" />`;

    NEUTRAL_DATA.forEach((d, i) => {
      const cx = padL + groupW * (i + 0.5);
      const x1 = cx - barW - 3;
      const x2 = cx + 3;
      const y1 = yPos(d.wo);
      const y2 = yPos(d.w);
      const h1 = padT + plotH - y1;
      const h2 = padT + plotH - y2;

      html += `
        <g class="bar-group" data-idx="${i}" style="cursor:pointer;">
          <rect x="${x1}" y="${y1}" width="${barW}" height="${h1}" rx="4" fill="url(#hatchPattern)" stroke="#94A3B8" stroke-width="1" />
          <rect x="${x2}" y="${y2}" width="${barW}" height="${h2}" rx="4" fill="#1D4ED8" />
          <text x="${cx}" y="${Math.min(y1, y2) - 18}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="11" font-weight="700" fill="#1D4ED8">${d.delta}</text>
          <text x="${cx}" y="${Math.min(y1, y2) - 6}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10" font-weight="600" fill="#64748B">(${d.pct})</text>
          <text x="${cx}" y="${padT + plotH + 18}" text-anchor="middle" font-size="12" font-weight="600" fill="#1F2937">${d.group}</text>
        </g>
      `;
    });

    html += `<text x="${padL + plotW / 2}" y="${H - 6}" text-anchor="middle" class="svg-axis">Achromatic-surface fraction (equal-sized tertiles)</text>`;
    html += `<text x="14" y="${padT + plotH / 2}" text-anchor="middle" transform="rotate(-90 14 ${padT + plotH / 2})" class="svg-axis">Mean angular error (deg)</text>`;
    svg.innerHTML = html;

    svg.querySelectorAll(".bar-group").forEach((g) => {
      g.addEventListener("mouseenter", (e) => {
        const d = NEUTRAL_DATA[Number(g.dataset.idx)];
        tooltip.innerHTML = `<strong>${d.group} achromatic</strong><br/>w/o mapping: ${d.wo.toFixed(2)}°<br/>w/ CACM: ${d.w.toFixed(2)}° (${d.pct})`;
        tooltip.hidden = false;
      });
      g.addEventListener("mousemove", (e) => {
        const wrap = svg.parentElement.getBoundingClientRect();
        tooltip.style.left = `${e.clientX - wrap.left + 12}px`;
        tooltip.style.top = `${e.clientY - wrap.top - 48}px`;
      });
      g.addEventListener("mouseleave", () => { tooltip.hidden = true; });
    });
  }

  /* ------------------------------------------------------------------------
     5. Method 3-Stage Diagrams (Clean Editorial Vector SVGs)
     ------------------------------------------------------------------------ */
  function renderMethodDiagrams() {
    document.getElementById("diagram-stage-1").innerHTML = `
      <svg viewBox="0 0 520 260" role="img" aria-label="Stage 1: Training Cross-Camera Color Mapping">
        <rect x="12" y="16" width="138" height="92" rx="10" fill="#FFFFFF" stroke="#D1D5DB"/>
        <text x="81" y="38" text-anchor="middle" font-size="11.5" font-weight="700" fill="#111827">Source Camera a</text>
        <text x="81" y="56" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10.5" fill="#6B7280">CM¹, CM², FM¹, FM²</text>
        <rect x="28" y="68" width="106" height="24" rx="5" fill="#FEF3C7" stroke="#F59E0B"/>
        <text x="81" y="84" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10.5" font-weight="600" fill="#92400E">Source Illum ℓₐ</text>

        <rect x="370" y="16" width="138" height="92" rx="10" fill="#FFFFFF" stroke="#D1D5DB"/>
        <text x="439" y="38" text-anchor="middle" font-size="11.5" font-weight="700" fill="#111827">Target Camera b</text>
        <text x="439" y="56" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10.5" fill="#6B7280">CM¹, CM², FM¹, FM²</text>
        <rect x="386" y="68" width="106" height="24" rx="5" fill="#CFFAFE" stroke="#06B6D4"/>
        <text x="439" y="84" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10.5" font-weight="600" fill="#155E75">Target Illum ℓ_b</text>

        <rect x="190" y="24" width="140" height="76" rx="12" fill="#EFF6FF" stroke="#1D4ED8" stroke-width="1.8"/>
        <text x="260" y="50" text-anchor="middle" font-size="12.5" font-weight="700" fill="#1D4ED8">Color Mapping MLP</text>
        <text x="260" y="68" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10.5" fill="#3B82F6">~21K params (Train)</text>
        <text x="260" y="86" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10" fill="#1E40AF">W = g(Cₐ, C_b, ℓₐ, ℓ_b)</text>

        <line x1="150" y1="62" x2="186" y2="62" stroke="#1D4ED8" stroke-width="1.8" marker-end="url(#arrowBlue)"/>
        <line x1="370" y1="62" x2="334" y2="62" stroke="#1D4ED8" stroke-width="1.8" marker-end="url(#arrowBlue)"/>
        <line x1="260" y1="100" x2="260" y2="138" stroke="#1D4ED8" stroke-width="1.8" marker-end="url(#arrowBlue)"/>

        <rect x="172" y="142" width="176" height="44" rx="8" fill="#111827"/>
        <text x="260" y="162" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="11.5" font-weight="700" fill="#FFFFFF">M = M₀ + P W  (6×3)</text>
        <text x="260" y="177" text-anchor="middle" font-size="10" fill="#93C5FD">Exact neutral-axis constraint</text>

        <rect x="24" y="206" width="130" height="38" rx="8" fill="#FFFFFF" stroke="#D1D5DB"/>
        <text x="89" y="229" text-anchor="middle" font-size="11.5" font-weight="600" fill="#111827">Source Patches ρₐ</text>

        <rect x="195" y="206" width="130" height="38" rx="8" fill="#EFF6FF" stroke="#1D4ED8"/>
        <text x="260" y="229" text-anchor="middle" font-size="11.5" font-weight="700" fill="#1D4ED8">Mapped Mᵀφ(ρₐ)</text>

        <rect x="366" y="206" width="130" height="38" rx="8" fill="#ECFDF5" stroke="#059669"/>
        <text x="431" y="229" text-anchor="middle" font-size="11.5" font-weight="600" fill="#065F46">Target Patches ρ_b</text>

        <line x1="154" y1="225" x2="191" y2="225" stroke="#1D4ED8" stroke-width="1.6" marker-end="url(#arrowBlue)"/>
        <line x1="260" y1="186" x2="260" y2="202" stroke="#1D4ED8" stroke-width="1.6" marker-end="url(#arrowBlue)"/>
        <line x1="366" y1="225" x2="329" y2="225" stroke="#DC2626" stroke-width="1.6" stroke-dasharray="4 3" marker-end="url(#arrowRed)"/>
        <text x="347" y="218" text-anchor="middle" font-size="9.5" font-weight="700" fill="#DC2626">L2</text>
      </svg>`;

    document.getElementById("diagram-stage-2").innerHTML = `
      <svg viewBox="0 0 520 260" role="img" aria-label="Stage 2: 804-Camera Online Augmentation">
        <rect x="16" y="20" width="150" height="94" rx="10" fill="#FFFFFF" stroke="#D1D5DB"/>
        <text x="91" y="42" text-anchor="middle" font-size="11.5" font-weight="700" fill="#111827">804 Adobe DNG Pool</text>
        <text x="91" y="60" text-anchor="middle" font-size="10.5" fill="#6B7280">Real public cameras</text>
        <text x="91" y="75" text-anchor="middle" font-size="10" fill="#059669" font-weight="600">✓ Test cameras excluded</text>
        <rect x="30" y="84" width="122" height="20" rx="5" fill="#F3F4F6"/>
        <text x="91" y="98" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9.8" fill="#374151">+ Random ℓ_b ∈ [0°,18°]</text>

        <rect x="16" y="136" width="150" height="104" rx="10" fill="#FFFFFF" stroke="#D1D5DB"/>
        <text x="91" y="160" text-anchor="middle" font-size="11.5" font-weight="700" fill="#111827">Training Raw Image</text>
        <rect x="34" y="172" width="114" height="52" rx="6" fill="#D1FAE5" stroke="#6EE7B7"/>
        <text x="91" y="202" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10.5" fill="#065F46">Source (Cₐ, ℓₐ)</text>

        <rect x="200" y="28" width="132" height="78" rx="12" fill="#F0F9FF" stroke="#0284C7" stroke-width="1.6"/>
        <text x="266" y="52" text-anchor="middle" font-size="12" font-weight="700" fill="#0369A1">Frozen MLP ❄</text>
        <text x="266" y="70" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10" fill="#0284C7">+ Perturb α=0.01</text>
        <text x="266" y="88" text-anchor="middle" font-size="10" fill="#475569">Virtual camera responses</text>

        <rect x="200" y="148" width="132" height="80" rx="10" fill="#EFF6FF" stroke="#1D4ED8" stroke-width="1.6"/>
        <text x="266" y="174" text-anchor="middle" font-size="11.5" font-weight="700" fill="#1D4ED8">Augmented Image</text>
        <text x="266" y="193" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10" fill="#1E40AF">Diverse sensor hue</text>
        <text x="266" y="211" text-anchor="middle" font-size="10" fill="#059669" font-weight="600">Exact GT = ℓ_b</text>

        <rect x="366" y="140" width="138" height="96" rx="12" fill="#ECFDF5" stroke="#059669" stroke-width="1.8"/>
        <text x="435" y="168" text-anchor="middle" font-size="12.5" font-weight="700" fill="#065F46">DINOv3 ViT-L</text>
        <text x="435" y="187" text-anchor="middle" font-size="10.5" fill="#047857">Illuminant Estimator</text>
        <text x="435" y="207" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10" fill="#065F46">Angular Error Loss</text>

        <line x1="166" y1="67" x2="196" y2="67" stroke="#1D4ED8" stroke-width="1.8" marker-end="url(#arrowBlue)"/>
        <line x1="266" y1="106" x2="266" y2="144" stroke="#1D4ED8" stroke-width="1.8" marker-end="url(#arrowBlue)"/>
        <line x1="166" y1="188" x2="196" y2="188" stroke="#1D4ED8" stroke-width="1.8" marker-end="url(#arrowBlue)"/>
        <line x1="332" y1="188" x2="362" y2="188" stroke="#1D4ED8" stroke-width="1.8" marker-end="url(#arrowBlue)"/>
      </svg>`;

    document.getElementById("diagram-stage-3").innerHTML = `
      <svg viewBox="0 0 520 260" role="img" aria-label="Stage 3: 3-Step Iterative Inference">
        <rect x="16" y="94" width="114" height="74" rx="10" fill="#FFFFFF" stroke="#D1D5DB"/>
        <text x="73" y="122" text-anchor="middle" font-size="11.5" font-weight="700" fill="#111827">Unseen Raw I⁽⁰⁾</text>
        <text x="73" y="140" text-anchor="middle" font-size="10" fill="#059669" font-weight="600">No camera info</text>
        <text x="73" y="155" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10" fill="#6B7280">Init ℓ̂⁽⁰⁾ neutral</text>

        <rect x="166" y="88" width="144" height="86" rx="12" fill="#EFF6FF" stroke="#1D4ED8" stroke-width="1.8"/>
        <text x="238" y="116" text-anchor="middle" font-size="12.5" font-weight="700" fill="#1D4ED8">Estimator f(·) ❄</text>
        <text x="238" y="135" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10.5" fill="#1E40AF">p⁽ᵗ⁾ = f(I⁽ᵗ⁻¹⁾)</text>
        <text x="238" y="155" text-anchor="middle" font-size="10" fill="#475569">Predicts residual cast</text>

        <rect x="348" y="94" width="154" height="74" rx="10" fill="#ECFDF5" stroke="#059669" stroke-width="1.8"/>
        <text x="425" y="120" text-anchor="middle" font-size="12" font-weight="700" fill="#065F46">White-Balanced I⁽ᵗ⁾</text>
        <text x="425" y="139" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10.5" fill="#047857">I⁽ᵗ⁾ = I⁽⁰⁾ ⊘ ℓ̂⁽ᵗ⁾</text>
        <text x="425" y="156" text-anchor="middle" font-size="10" fill="#065F46">Output at T = 3</text>

        <line x1="130" y1="131" x2="162" y2="131" stroke="#1D4ED8" stroke-width="1.8" marker-end="url(#arrowBlue)"/>
        <line x1="310" y1="131" x2="344" y2="131" stroke="#1D4ED8" stroke-width="1.8" marker-end="url(#arrowBlue)"/>

        <!-- Feedback Loop -->
        <path d="M 425 94 L 425 44 L 238 44 L 238 84" fill="none" stroke="#1D4ED8" stroke-width="1.8" stroke-dasharray="5 3" marker-end="url(#arrowBlue)"/>
        <rect x="276" y="30" width="112" height="26" rx="13" fill="#1D4ED8"/>
        <text x="332" y="47" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="11" font-weight="700" fill="#FFFFFF">Repeat T = 3×</text>

        <!-- Convergence Strip -->
        <rect x="66" y="202" width="388" height="40" rx="8" fill="#FFFFFF" stroke="#E5E7EB"/>
        <text x="128" y="226" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="11.5" fill="#6B7280">T=1: 2.14°</text>
        <text x="196" y="226" text-anchor="middle" font-size="12" fill="#9CA3AF">→</text>
        <text x="260" y="226" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="11.5" fill="#1E40AF" font-weight="600">T=2: 1.50°</text>
        <text x="324" y="226" text-anchor="middle" font-size="12" fill="#9CA3AF">→</text>
        <text x="392" y="226" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="12" fill="#1D4ED8" font-weight="700">T=3: 1.47° ✓</text>
      </svg>`;
  }

  document.querySelectorAll(".stage-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      const stageNum = tab.dataset.stage;
      document.querySelectorAll(".stage-tab").forEach((t) => {
        t.classList.toggle("active", t === tab);
        t.setAttribute("aria-selected", String(t === tab));
      });
      document.querySelectorAll(".stage-panel").forEach((p) => {
        p.classList.toggle("active", p.dataset.stagePanel === stageNum);
      });
    });
  });

  /* ------------------------------------------------------------------------
     6. Interactive 24-Patch ColorChecker Heatmap (Exact values from Fig. 4)
     ------------------------------------------------------------------------ */
  const CC_PATCHES = [
    // Row 1 (Chromatic)
    { name: "Dark Skin",     hex: "#735244", diag: 2.3, ours: 1.8, type: "Chromatic" },
    { name: "Light Skin",    hex: "#C29682", diag: 1.8, ours: 1.5, type: "Chromatic" },
    { name: "Blue Sky",      hex: "#627A9D", diag: 1.7, ours: 1.4, type: "Chromatic" },
    { name: "Foliage",       hex: "#576C43", diag: 2.4, ours: 1.8, type: "Chromatic" },
    { name: "Blue Flower",   hex: "#8580B1", diag: 1.9, ours: 1.5, type: "Chromatic" },
    { name: "Bluish Green",  hex: "#67BDAA", diag: 2.0, ours: 1.5, type: "Chromatic" },
    // Row 2 (Chromatic)
    { name: "Orange",        hex: "#D67E2C", diag: 3.8, ours: 2.3, type: "Chromatic" },
    { name: "Purplish Blue", hex: "#505BA6", diag: 3.3, ours: 2.1, type: "Chromatic" },
    { name: "Moderate Red",  hex: "#C15A63", diag: 4.1, ours: 2.4, type: "Chromatic" },
    { name: "Purple",        hex: "#5E3C6C", diag: 3.2, ours: 2.5, type: "Chromatic" },
    { name: "Yellow Green",  hex: "#9DBC40", diag: 2.7, ours: 1.7, type: "Chromatic" },
    { name: "Orange Yellow", hex: "#E0A32E", diag: 3.5, ours: 2.1, type: "Chromatic" },
    // Row 3 (Chromatic)
    { name: "Blue",          hex: "#383D96", diag: 4.0, ours: 2.6, type: "Chromatic" },
    { name: "Green",         hex: "#469449", diag: 3.1, ours: 2.1, type: "Chromatic" },
    { name: "Red",           hex: "#AF363C", diag: 5.0, ours: 3.8, type: "Chromatic" },
    { name: "Yellow",        hex: "#E7C71F", diag: 2.8, ours: 1.7, type: "Chromatic" },
    { name: "Magenta",       hex: "#BB5695", diag: 4.3, ours: 2.5, type: "Chromatic" },
    { name: "Cyan",          hex: "#0885A1", diag: 2.7, ours: 1.8, type: "Chromatic" },
    // Row 4 (Achromatic Gray)
    { name: "White",         hex: "#F3F3F2", diag: 0.6, ours: 0.6, type: "Achromatic" },
    { name: "Neutral 8",     hex: "#C8C8C8", diag: 0.9, ours: 1.0, type: "Achromatic" },
    { name: "Neutral 6.5",   hex: "#A0A0A0", diag: 1.1, ours: 1.1, type: "Achromatic" },
    { name: "Neutral 5",     hex: "#7A7A79", diag: 1.2, ours: 1.2, type: "Achromatic" },
    { name: "Neutral 3.5",   hex: "#555555", diag: null, ours: null, type: "Excluded (Dark)" },
    { name: "Black",         hex: "#343434", diag: null, ours: null, type: "Excluded (Dark)" }
  ];

  let ccMode = "cacm";

  function errorHeatColor(val) {
    if (val === null) return { bg: "#F3F4F6", fg: "#9CA3AF" };
    // Smooth warm terracotta ramp matching mapping_cc_v2.pdf (0.5° -> 5.0°)
    const t = Math.max(0, Math.min(1, (val - 0.5) / 4.5));
    const r = Math.round(252 - t * (252 - 122));
    const g = Math.round(244 - t * (244 - 28));
    const b = Math.round(240 - t * (240 - 18));
    return { bg: `rgb(${r},${g},${b})`, fg: t > 0.52 ? "#FFFFFF" : "#111827" };
  }

  function inspectPatch(idx) {
    const p = CC_PATCHES[idx];
    document.getElementById("cc-insp-swatch").style.background = p.hex;
    document.getElementById("cc-insp-name").textContent = p.name;
    document.getElementById("cc-insp-type").textContent = `${p.type} patch (#${idx + 1})`;
    if (p.diag === null) {
      document.getElementById("cc-insp-diag").textContent = "—";
      document.getElementById("cc-insp-ours").textContent = "—";
      document.getElementById("cc-insp-gain").textContent = "Excluded";
    } else {
      const pct = ((p.ours - p.diag) / p.diag) * 100;
      document.getElementById("cc-insp-diag").textContent = `${p.diag.toFixed(1)}°`;
      document.getElementById("cc-insp-ours").textContent = `${p.ours.toFixed(1)}°`;
      document.getElementById("cc-insp-gain").textContent = `${pct <= 0 ? "" : "+"}${pct.toFixed(1)}%`;
    }
  }

  function renderColorChecker() {
    const refGrid = document.getElementById("cc-reference-grid");
    const errGrid = document.getElementById("cc-error-grid");
    document.getElementById("cc-heatmap-title").textContent =
      ccMode === "cacm" ? "Angular Error Heatmap · Ours (CACM)" : "Angular Error Heatmap · Diagonal Relighting";

    refGrid.innerHTML = "";
    errGrid.innerHTML = "";

    CC_PATCHES.forEach((p, idx) => {
      const rDiv = document.createElement("div");
      rDiv.className = "cc-patch" + (p.diag === null ? " excluded" : "");
      rDiv.style.backgroundColor = p.hex;
      rDiv.title = p.name;
      if (p.diag === null) {
        rDiv.style.color = "#D1D5DB";
        rDiv.textContent = "×";
      }

      const val = ccMode === "cacm" ? p.ours : p.diag;
      const heat = errorHeatColor(val);
      const eDiv = document.createElement("div");
      eDiv.className = "cc-patch" + (val === null ? " excluded" : "");
      eDiv.style.backgroundColor = heat.bg;
      eDiv.style.color = heat.fg;
      eDiv.textContent = val === null ? "—" : val.toFixed(1);
      eDiv.title = `${p.name}: ${val === null ? "Excluded" : val.toFixed(1) + "°"}`;

      const onEnter = () => {
        rDiv.classList.add("is-hovered");
        eDiv.classList.add("is-hovered");
        inspectPatch(idx);
      };
      const onLeave = () => {
        rDiv.classList.remove("is-hovered");
        eDiv.classList.remove("is-hovered");
      };

      rDiv.addEventListener("mouseenter", onEnter);
      rDiv.addEventListener("mouseleave", onLeave);
      eDiv.addEventListener("mouseenter", onEnter);
      eDiv.addEventListener("mouseleave", onLeave);

      refGrid.appendChild(rDiv);
      errGrid.appendChild(eDiv);
    });
  }

  document.querySelectorAll(".cc-mode-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      ccMode = btn.dataset.ccMode;
      document.querySelectorAll(".cc-mode-btn").forEach((b) => b.classList.toggle("active", b === btn));
      renderColorChecker();
    });
  });

  /* ------------------------------------------------------------------------
     7. Convergence Curve SVG (Fig. 3 iter_v4.pdf)
     ------------------------------------------------------------------------ */
  const ITER_VLM = [4.74, 3.92, 3.40, 2.83, 2.61, 2.28, 2.11, 1.94, 1.84, 1.77, 1.69, 1.68, 1.64, 1.62, 1.62, 1.60, 1.60, 1.60, 1.60, 1.60];
  const ITER_CACM = [2.14, 1.50, 1.47, 1.47, 1.47, 1.47, 1.47, 1.47, 1.47, 1.47, 1.47, 1.47, 1.47, 1.47, 1.47, 1.47, 1.47, 1.47, 1.47, 1.47];

  function renderIterChart() {
    const svg = document.getElementById("iter-chart-svg");
    const badge = document.getElementById("iter-hover-badge");
    const padL = 48, padR = 20, padT = 26, padB = 42;
    const W = 520, H = 300;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const minY = 1.2, maxY = 5.0;

    const xOf = (t) => padL + ((t - 1) / 19) * plotW;
    const yOf = (v) => padT + plotH * (1 - (v - minY) / (maxY - minY));

    let html = "";
    // Horizontal grid
    [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0].forEach((tick) => {
      const y = yOf(tick);
      html += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#E5E7EB" stroke-dasharray="3 3" />`;
      html += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" class="svg-axis">${tick.toFixed(1)}</text>`;
    });

    // T=3 vertical guide
    const x3 = xOf(3);
    html += `<line x1="${x3}" y1="${padT}" x2="${x3}" y2="${padT + plotH}" stroke="#1D4ED8" stroke-width="1.3" stroke-dasharray="3 3" opacity="0.65" />`;
    html += `<text x="${x3 + 6}" y="${padT + 14}" font-family="JetBrains Mono, monospace" font-size="10.5" font-weight="700" fill="#1D4ED8">Default T=3 (1.47°)</text>`;

    // VLM-CC line
    const vlmPts = ITER_VLM.map((v, i) => `${xOf(i + 1)},${yOf(v)}`).join(" ");
    html += `<polyline points="${vlmPts}" fill="none" stroke="#64748B" stroke-width="2.4" />`;

    // CACM solid line (T=1..3) and dashed stability line (T=3..20)
    const cacmSolid = ITER_CACM.slice(0, 3).map((v, i) => `${xOf(i + 1)},${yOf(v)}`).join(" ");
    const cacmDash = ITER_CACM.slice(2).map((v, i) => `${xOf(i + 3)},${yOf(v)}`).join(" ");
    html += `<polyline points="${cacmSolid}" fill="none" stroke="#1D4ED8" stroke-width="3" />`;
    html += `<polyline points="${cacmDash}" fill="none" stroke="#1D4ED8" stroke-width="2" stroke-dasharray="5 4" opacity="0.55" />`;

    // Points
    ITER_VLM.forEach((v, i) => {
      html += `<circle cx="${xOf(i + 1)}" cy="${yOf(v)}" r="3.5" fill="#64748B" />`;
    });
    ITER_CACM.forEach((v, i) => {
      if (i < 3) {
        html += `<rect x="${xOf(i + 1) - 4}" y="${yOf(v) - 4}" width="8" height="8" rx="1.5" fill="#1D4ED8" />`;
      } else {
        html += `<rect x="${xOf(i + 1) - 3.2}" y="${yOf(v) - 3.2}" width="6.4" height="6.4" rx="1" fill="#FFFFFF" stroke="#1D4ED8" stroke-width="1.5" opacity="0.7" />`;
      }
    });

    // X-axis ticks
    [1, 3, 5, 10, 15, 20].forEach((t) => {
      html += `<text x="${xOf(t)}" y="${padT + plotH + 18}" text-anchor="middle" class="svg-axis">${t}</text>`;
    });

    // Legend
    html += `
      <rect x="304" y="34" width="188" height="46" rx="8" fill="#FFFFFF" stroke="#E5E7EB" />
      <line x1="316" y1="49" x2="336" y2="49" stroke="#64748B" stroke-width="2.4" />
      <circle cx="326" cy="49" r="3" fill="#64748B" />
      <text x="344" y="53" font-size="11" fill="#4B5563">VLM-CC (23× params)</text>
      <line x1="316" y1="67" x2="336" y2="67" stroke="#1D4ED8" stroke-width="2.8" />
      <rect x="323" y="64" width="6" height="6" fill="#1D4ED8" />
      <text x="344" y="71" font-size="11" font-weight="700" fill="#111827">Ours (CACM)</text>
    `;

    // Axis titles
    html += `<text x="${padL + plotW / 2}" y="${H - 6}" text-anchor="middle" class="svg-axis">Inference Iteration T</text>`;
    html += `<text x="14" y="${padT + plotH / 2}" text-anchor="middle" transform="rotate(-90 14 ${padT + plotH / 2})" class="svg-axis">Mean angular error (deg)</text>`;

    // Hover columns
    html += `<line id="iter-hover-line" x1="${x3}" y1="${padT}" x2="${x3}" y2="${padT + plotH}" stroke="#111827" stroke-width="1" opacity="0" />`;
    for (let t = 1; t <= 20; t++) {
      const cx = xOf(t);
      const colW = plotW / 19;
      html += `<rect class="iter-hit" data-t="${t}" x="${cx - colW / 2}" y="${padT}" width="${colW}" height="${plotH}" fill="transparent" style="cursor:crosshair;" />`;
    }

    svg.innerHTML = html;
    const hoverLine = document.getElementById("iter-hover-line");
    svg.querySelectorAll(".iter-hit").forEach((r) => {
      r.addEventListener("mouseenter", () => {
        const t = Number(r.dataset.t);
        hoverLine.setAttribute("x1", xOf(t));
        hoverLine.setAttribute("x2", xOf(t));
        hoverLine.setAttribute("opacity", "0.28");
        badge.textContent = `T=${t} · CACM ${ITER_CACM[t - 1].toFixed(2)}° vs VLM-CC ${ITER_VLM[t - 1].toFixed(2)}°`;
      });
    });
    svg.addEventListener("mouseleave", () => {
      hoverLine.setAttribute("opacity", "0");
      badge.textContent = "T=3 · 1.47° vs 3.40°";
    });
  }

  /* ------------------------------------------------------------------------
     8. Benchmark & Ablation Tables (Exact numbers from CameraReady_v2.zip)
     ------------------------------------------------------------------------ */
  const BENCHMARKS = {
    gehler: {
      meta: "Train: Cube+, NUS-8, Intel-TAU → Test: Gehler-Shi (Leave-One-Out)",
      rows: [
        { m: "Gray-World",         v: ["4.74", "3.60", "3.91", "0.97", "10.44"] },
        { m: "Grayness Index",     v: ["3.07", "1.87", "2.16", "0.43", "7.62"] },
        { m: "FFCC",               v: ["2.95", "2.19", "2.35", "0.57", "6.75"] },
        { m: "SIIE",               v: ["2.77", "1.93", "—",    "0.55", "6.53"] },
        { m: "C5 (m=7)",           v: ["2.36", "1.61", "1.74", "0.44", "5.60"] },
        { m: "CCMNet",             v: ["2.23", "1.53", "1.62", "0.36*", "5.46"] },
        { m: "VLM-CC† (1B)",       v: ["1.60_", "1.21_", "1.27_", "0.44", "3.44_"] },
        { m: "Ours (CACM)",        v: ["1.47*", "1.14*", "1.18*", "0.40_", "3.15*"], ours: true }
      ]
    },
    cube: {
      meta: "Train: Gehler-Shi, NUS-8, Intel-TAU → Test: Cube+ (Leave-One-Out)",
      rows: [
        { m: "Gray-World",         v: ["3.52", "2.55", "2.82", "0.60", "7.98"] },
        { m: "FFCC",               v: ["2.69", "1.89", "2.08", "0.46", "6.31"] },
        { m: "DMCC",               v: ["2.23", "1.63", "1.78", "0.49", "4.95"] },
        { m: "SIIE",               v: ["2.14", "1.44", "—",    "0.44", "5.06"] },
        { m: "C5 (m=7)",           v: ["1.87", "1.27", "1.40", "0.41_", "4.36"] },
        { m: "CCMNet",             v: ["1.68", "1.16*", "1.26_", "0.38*", "3.89"] },
        { m: "VLM-CC† (1B)",       v: ["1.64_", "1.32", "1.37", "0.46", "3.39_"] },
        { m: "Ours (CACM)",        v: ["1.53*", "1.19_", "1.25*", "0.44", "3.22*"], ours: true }
      ]
    },
    nus: {
      meta: "Train: NUS-8 → Test: Gehler-Shi (Low-Data Cross-Camera Transfer)",
      rows: [
        { m: "GI",                 v: ["3.07", "1.87", "2.16", "0.43*", "7.62"] },
        { m: "C4",                 v: ["2.73", "2.20", "2.28", "0.72", "5.69"] },
        { m: "C5",                 v: ["3.34", "2.57", "2.68", "0.78", "7.39"] },
        { m: "GCC",                v: ["2.35", "2.02", "2.06", "0.78", "4.57"] },
        { m: "CCMNet",             v: ["2.38", "1.74*", "1.88*", "0.46_", "5.62"] },
        { m: "VLM-CC† (1B)",       v: ["2.18_", "1.86_", "1.91_", "0.62", "4.32_"] },
        { m: "Ours (CACM)",        v: ["2.14*", "1.89", "1.92", "0.68", "4.04*"], ours: true }
      ]
    },
    threefold: {
      meta: "Train: Gehler-Shi → Test: Gehler-Shi (Three-Fold Cross-Validation)",
      rows: [
        { m: "FFCC-2 channels",    v: ["1.61", "0.86*", "1.02", "0.23*", "4.27"] },
        { m: "SqueezeNet-FC4",     v: ["1.65", "1.18", "1.27", "0.38", "3.78"] },
        { m: "C4",                 v: ["1.35*", "0.88_", "0.99*", "0.28", "3.21*"] },
        { m: "CLCC",               v: ["1.44", "0.92", "1.04", "0.27_", "3.48"] },
        { m: "GCC",                v: ["1.91", "1.80", "1.84", "0.60", "3.46"] },
        { m: "VLM-CC† (1B)",       v: ["1.45", "1.02", "1.08", "0.31", "3.40"] },
        { m: "Ours (CACM)",        v: ["1.38_", "0.91", "1.01_", "0.30", "3.26_"], ours: true }
      ]
    },
    ablation: {
      meta: "Comprehensive Ablation Study · Gehler-Shi Leave-One-Out",
      rows: [
        { group: "(a) Camera Augmentation" },
        { m: "Diagonal relighting",       v: ["1.60", "1.24", "1.33", "0.47", "3.32"] },
        { m: "Cross-camera mapping",      v: ["1.47*", "1.14*", "1.18*", "0.40*", "3.15*"], ours: true },
        { group: "(b) Perturbation Scale α" },
        { m: "α = 0 (deterministic)",     v: ["1.54", "1.19", "1.27", "0.44", "3.22"] },
        { m: "α = 0.01 (default)",        v: ["1.47*", "1.14*", "1.18*", "0.40*", "3.15*"], ours: true },
        { m: "α = 0.02",                  v: ["1.49", "1.16", "1.22", "0.40*", "3.16"] },
        { group: "(c) Target Camera Pool" },
        { m: "Test camera (oracle)",      v: ["1.51", "1.16", "1.23", "0.41", "3.19"] },
        { m: "Adobe 804-camera pool",     v: ["1.47*", "1.14*", "1.18*", "0.40*", "3.15*"], ours: true },
        { group: "(d) Inference Iterations" },
        { m: "T = 1",                     v: ["2.14", "1.55", "1.71", "0.54", "4.70"] },
        { m: "T = 2",                     v: ["1.50", "1.16", "1.21", "0.43", "3.16"] },
        { m: "T = 3 (default)",           v: ["1.47*", "1.14*", "1.18*", "0.40*", "3.15*"], ours: true }
      ]
    }
  };

  function renderBenchTable(key) {
    const data = BENCHMARKS[key];
    document.getElementById("bench-meta").textContent = data.meta;
    const tbody = document.getElementById("bench-tbody");
    tbody.innerHTML = data.rows.map((r) => {
      if (r.group) {
        return `<tr class="row-group"><td colspan="6">${r.group}</td></tr>`;
      }
      const cells = r.v.map((raw) => {
        if (raw.endsWith("*")) return `<td class="cell-best">${raw.slice(0, -1)}</td>`;
        if (raw.endsWith("_")) return `<td class="cell-second">${raw.slice(0, -1)}</td>`;
        return `<td>${raw}</td>`;
      }).join("");
      return `<tr class="${r.ours ? "row-ours" : ""}"><td>${r.m}</td>${cells}</tr>`;
    }).join("");
  }

  document.querySelectorAll(".bench-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      document.querySelectorAll(".bench-tab").forEach((t) => t.classList.toggle("active", t === tab));
      renderBenchTable(tab.dataset.bench);
    });
  });

  /* ------------------------------------------------------------------------
     9. BibTeX Copy
     ------------------------------------------------------------------------ */
  document.getElementById("copy-bib-btn").addEventListener("click", async () => {
    const text = document.getElementById("bib-text").textContent;
    const label = document.getElementById("copy-bib-label");
    try {
      await navigator.clipboard.writeText(text);
      label.textContent = "Copied!";
    } catch {
      const ta = document.createElement("textarea");
      ta.value = text;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      ta.remove();
      label.textContent = "Copied!";
    }
    setTimeout(() => { label.textContent = "Copy BibTeX"; }, 1800);
  });

  /* ------------------------------------------------------------------------
     10. Initialize All Modules
     ------------------------------------------------------------------------ */
  buildSceneStrip();
  setSplit(50);
  updateDemoUI();
  renderShiftExplorer(1); // Start on Nikon D810 so Δm chromatic shift is immediately visible!
  document.querySelectorAll("#camera-sim-pills .mini-pill").forEach((b) => {
    b.classList.toggle("active", b.dataset.cam === "1");
  });
  renderNeutralChart();
  renderMethodDiagrams();
  renderColorChecker();
  renderIterChart();
  renderBenchTable("gehler");
})();
