// NeuroStruct-AI Interactive Frontend Logic

// Configurable backend API base URL (override via web/config.js or window.API_BASE_URL)
const API_BASE_URL = (window.API_BASE_URL || "http://localhost:8000").replace(/\/+$/, "");

function apiUrl(path) {
  if (!path) return "";
  if (/^https?:\/\//i.test(path)) return path;
  return `${API_BASE_URL}${path.startsWith("/") ? "" : "/"}${path}`;
}

let currentOverlayMode = "segmentation";
let latestResult = null;
let fftChart = null;
let shapChart = null;
let uploadedImageFile = null;
let webcamStream = null;

document.addEventListener("DOMContentLoaded", () => {
  lucide.createIcons();
  initSplitSlider();
  initDropzone();
  initCharts();
  initActions();

  checkBackendHealth();
  // Auto-run severe bridge pier demo on load so the dashboard is immediately alive
  runPreset("severe");
  loadAblationMetrics();
});

async function checkBackendHealth() {
  const pill = document.getElementById("api-status-pill");
  if (!pill) return;
  try {
    const res = await fetch(apiUrl("/health"));
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    pill.innerHTML = `
      <span class="w-2 h-2 rounded-full bg-emerald-400 animate-pulse"></span>
      <span>Engine Ready${data.version ? " v" + data.version : ""}</span>
    `;
  } catch (err) {
    console.warn("Backend health check failed:", err);
    pill.innerHTML = `
      <span class="w-2 h-2 rounded-full bg-amber-400"></span>
      <span>Backend Waking / Offline</span>
    `;
  }
}

function initSplitSlider() {
  const range = document.getElementById("split-range");
  const overlayWrap = document.getElementById("split-overlay-wrap");
  const divider = document.getElementById("split-divider");
  const handle = document.getElementById("split-handle");

  const update = (val) => {
    overlayWrap.style.clipPath = `inset(0 0 0 ${val}%)`;
    divider.style.left = `${val}%`;
    handle.style.left = `${val}%`;
  };
  range.addEventListener("input", (e) => update(e.target.value));
  update(50);
}

function initDropzone() {
  const dz = document.getElementById("dropzone");
  const inp = document.getElementById("image-input");
  const label = document.getElementById("selected-image-name");

  dz.addEventListener("click", () => inp.click());
  dz.addEventListener("dragover", (e) => {
    e.preventDefault();
    dz.classList.add("dropzone-active");
  });
  dz.addEventListener("dragleave", () => dz.classList.remove("dropzone-active"));
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    dz.classList.remove("dropzone-active");
    if (e.dataTransfer.files.length) {
      uploadedImageFile = e.dataTransfer.files[0];
      label.textContent = `Selected: ${uploadedImageFile.name}`;
    }
  });
  inp.addEventListener("change", () => {
    if (inp.files.length) {
      uploadedImageFile = inp.files[0];
      label.textContent = `Selected: ${uploadedImageFile.name}`;
    }
  });
}

function initCharts() {
  const fftCtx = document.getElementById("fft-chart").getContext("2d");
  fftChart = new Chart(fftCtx, {
    type: "line",
    data: {
      labels: [],
      datasets: [{
        label: "Vertical Accel FFT (g)",
        data: [],
        borderColor: "#22d3ee",
        backgroundColor: "rgba(34, 211, 238, 0.16)",
        borderWidth: 2,
        fill: true,
        tension: 0.25,
        pointRadius: 0,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: "#cbd5e1", font: { size: 11 } } } },
      scales: {
        x: { ticks: { color: "#94a3b8", maxTicksLimit: 10 }, grid: { color: "rgba(148,163,184,0.08)" }, title: { display: true, text: "Frequency (Hz)", color: "#94a3b8" } },
        y: { ticks: { color: "#94a3b8" }, grid: { color: "rgba(148,163,184,0.08)" } },
      },
    },
  });

  const shapCtx = document.getElementById("shap-chart").getContext("2d");
  shapChart = new Chart(shapCtx, {
    type: "bar",
    data: {
      labels: [],
      datasets: [{
        label: "SHAP RUL Impact (Days)",
        data: [],
        backgroundColor: [],
        borderRadius: 6,
      }],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: "#94a3b8" }, grid: { color: "rgba(148,163,184,0.08)" } },
        y: { ticks: { color: "#e2e8f0", font: { size: 11 } }, grid: { display: false } },
      },
    },
  });
}

function initActions() {
  document.getElementById("btn-analyze").addEventListener("click", () => runInspection(null));

  document.getElementById("mode-seg").addEventListener("click", () => {
    currentOverlayMode = "segmentation";
    updateOverlayModeButtons();
  });
  document.getElementById("mode-cam").addEventListener("click", () => {
    currentOverlayMode = "gradcam";
    updateOverlayModeButtons();
  });

  document.getElementById("btn-ask-rag").addEventListener("click", askRagCopilot);
  document.getElementById("btn-download-pdf").addEventListener("click", downloadPdfReport);
  document.getElementById("btn-refresh-ablation").addEventListener("click", loadAblationMetrics);

  // Webcam capture
  const btnCam = document.getElementById("btn-webcam");
  const camBox = document.getElementById("webcam-box");
  const video = document.getElementById("webcam-video");
  btnCam.addEventListener("click", async () => {
    if (!camBox.classList.contains("hidden")) {
      if (webcamStream) webcamStream.getTracks().forEach((t) => t.stop());
      camBox.classList.add("hidden");
      return;
    }
    try {
      webcamStream = await navigator.mediaDevices.getUserMedia({ video: true });
      video.srcObject = webcamStream;
      camBox.classList.remove("hidden");
    } catch (err) {
      alert("Webcam unavailable: " + err.message);
    }
  });

  document.getElementById("btn-capture-cam").addEventListener("click", () => {
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth || 256;
    canvas.height = video.videoHeight || 256;
    canvas.getContext("2d").drawImage(video, 0, 0);
    canvas.toBlob((blob) => {
      uploadedImageFile = new File([blob], "webcam_capture.png", { type: "image/png" });
      document.getElementById("selected-image-name").textContent = "Captured: webcam_capture.png";
      if (webcamStream) webcamStream.getTracks().forEach((t) => t.stop());
      camBox.classList.add("hidden");
    }, "image/png");
  });
}

function updateOverlayModeButtons() {
  const segBtn = document.getElementById("mode-seg");
  const camBtn = document.getElementById("mode-cam");
  if (currentOverlayMode === "segmentation") {
    segBtn.className = "px-3 py-1 rounded-lg bg-cyan-500/20 border border-cyan-400/50 text-cyan-300 font-semibold cursor-pointer";
    camBtn.className = "px-3 py-1 rounded-lg bg-slate-800 border border-slate-700 text-slate-300 cursor-pointer";
  } else {
    camBtn.className = "px-3 py-1 rounded-lg bg-amber-500/20 border border-amber-400/50 text-amber-300 font-semibold cursor-pointer";
    segBtn.className = "px-3 py-1 rounded-lg bg-slate-800 border border-slate-700 text-slate-300 cursor-pointer";
  }
  if (latestResult && latestResult.overlay_urls) {
    document.getElementById("img-after").src = apiUrl(
      currentOverlayMode === "segmentation"
        ? latestResult.overlay_urls.segmentation
        : latestResult.overlay_urls.gradcam
    );
  }
}

async function runPreset(preset) {
  await runInspection(preset);
}

async function runInspection(demoPreset) {
  const laser = document.getElementById("laser-beam");
  laser.classList.remove("hidden");

  const formData = new FormData();
  if (demoPreset) {
    formData.append("demo_preset", demoPreset);
  } else if (uploadedImageFile) {
    formData.append("image", uploadedImageFile);
  } else {
    formData.append("demo_preset", "severe");
  }

  const sensorInp = document.getElementById("sensor-input");
  if (!demoPreset && sensorInp.files.length) {
    formData.append("sensor_csv", sensorInp.files[0]);
  }

  formData.append("exposure_condition", document.getElementById("exposure-select").value);
  formData.append("mm_per_pixel", document.getElementById("mm-per-px").value);
  formData.append("structure_name", document.getElementById("structure-name").value);

  try {
    const res = await fetch(apiUrl("/analyze-structure"), { method: "POST", body: formData });
    if (!res.ok) throw new Error(`API error (${res.status})`);
    const data = await res.json();
    latestResult = data;
    renderInspectionResult(data);
  } catch (err) {
    console.error("Inspection error:", err);
  } finally {
    setTimeout(() => laser.classList.add("hidden"), 450);
  }
}

function renderInspectionResult(data) {
  // Latency
  document.getElementById("hero-latency").textContent = `${data.latency_ms.total.toFixed(0)} ms`;

  // Split slider images
  document.getElementById("img-before").src = apiUrl(data.overlay_urls.original);
  document.getElementById("img-after").src = apiUrl(
    currentOverlayMode === "segmentation"
      ? data.overlay_urls.segmentation
      : data.overlay_urls.gradcam
  );

  // Radial Health Gauge
  const score = data.structural_health_score;
  const ring = document.getElementById("gauge-health-ring");
  const circumference = 201.06;
  const offset = circumference - (score / 100) * circumference;
  ring.style.strokeDashoffset = offset;
  ring.style.stroke = score >= 70 ? "#10b981" : score >= 45 ? "#f59e0b" : "#f43f5e";
  document.getElementById("gauge-health-text").textContent = `${Math.round(score)}`;

  const sev = data.ml_prognostics.severity_label;
  const sevBadge = document.getElementById("severity-badge");
  sevBadge.textContent = sev;
  sevBadge.className = `text-sm font-bold mt-0.5 ${
    sev === "Healthy" ? "text-emerald-400" : sev.includes("Moderate") ? "text-amber-400" : "text-rose-400"
  }`;
  document.getElementById("rul-text").textContent = `RUL: ${data.ml_prognostics.predicted_rul_days} days`;

  // Metrology
  const met = data.cv_metrology;
  const rag = data.aci_compliance;
  document.getElementById("metric-max-width").textContent = `${met.max_crack_width_mm.toFixed(3)} mm`;
  document.getElementById("metric-aci-limit").textContent = `ACI Limit: ${rag.aci_tolerable_limit_mm.toFixed(2)} mm`;
  document.getElementById("metric-stiffness").textContent = `${data.dl_anomaly.estimated_stiffness_loss_pct}%`;
  document.getElementById("metric-crack-len").textContent = `Length: ${met.crack_length_mm.toFixed(1)} mm`;

  const banner = document.getElementById("compliance-banner");
  banner.textContent = `${rag.compliance_status} (${rag.exposure_condition})`;
  banner.className = `p-3 rounded-xl border text-xs font-semibold ${
    rag.exceeds_aci_limit
      ? "bg-rose-950/60 border-rose-500/40 text-rose-200"
      : "bg-emerald-950/60 border-emerald-500/40 text-emerald-200"
  }`;

  // FFT Chart
  if (data.fft_spectrum) {
    fftChart.data.labels = data.fft_spectrum.frequencies_hz;
    fftChart.data.datasets[0].data = data.fft_spectrum.magnitudes;
    fftChart.update();
  }
  document.getElementById("tel-dom-freq").textContent = `${data.vibration_summary.dominant_freq_hz} Hz`;
  document.getElementById("tel-rms").textContent = `${data.vibration_summary.rms_resultant_g} g`;
  document.getElementById("tel-anomaly").textContent = data.dl_anomaly.anomaly_detected ? "ANOMALY DETECTED" : "NORMAL";

  // SHAP Chart
  const drivers = data.ml_prognostics.shap_top_drivers || [];
  shapChart.data.labels = drivers.map((d) => d.feature);
  shapChart.data.datasets[0].data = drivers.map((d) => d.impact_days);
  shapChart.data.datasets[0].backgroundColor = drivers.map((d) =>
    d.impact_days >= 0 ? "rgba(16, 185, 129, 0.75)" : "rgba(244, 63, 94, 0.75)"
  );
  shapChart.update();

  // Remediation & Citations
  const remList = document.getElementById("remediation-list");
  remList.innerHTML = rag.remediation_plan
    .map((r, i) => `<div class="p-3 rounded-xl bg-slate-900/75 border border-slate-800"><span class="text-cyan-400 font-bold mr-1">${i + 1}.</span>${r}</div>`)
    .join("");

  const chips = document.getElementById("citation-chips");
  const uniqueCits = [...new Set(rag.citations)];
  chips.innerHTML = uniqueCits
    .map((c) => `<span class="px-2.5 py-1 rounded-full text-[11px] bg-cyan-500/10 border border-cyan-400/30 text-cyan-300">${c}</span>`)
    .join("");
}

async function loadSensorStream(mode) {
  try {
    const res = await fetch(apiUrl(`/sensor-stream?mode=${encodeURIComponent(mode)}`));
    if (!res.ok) throw new Error(`API error (${res.status})`);
    const data = await res.json();
    fftChart.data.labels = data.fft_spectrum.frequencies_hz;
    fftChart.data.datasets[0].data = data.fft_spectrum.magnitudes;
    fftChart.update();
    document.getElementById("tel-dom-freq").textContent = `${data.dominant_freq_hz} Hz`;
    document.getElementById("tel-rms").textContent = `${data.rms_mag} g`;
    document.getElementById("tel-anomaly").textContent = data.dl_anomaly.anomaly_detected ? "ANOMALY DETECTED" : "NORMAL";
  } catch (err) {
    console.error("Sensor stream error:", err);
  }
}

async function askRagCopilot() {
  const q = document.getElementById("rag-input").value.trim();
  if (!q) return;
  const box = document.getElementById("rag-answer-box");
  box.textContent = "Retrieving grounded ACI clauses...";
  try {
    const res = await fetch(apiUrl("/query-code"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: q }),
    });
    if (!res.ok) throw new Error(`API error (${res.status})`);
    const data = await res.json();
    box.textContent = data.answer;
  } catch (err) {
    console.error("RAG query error:", err);
    box.textContent = `Unable to reach ACI RAG backend at ${API_BASE_URL}.`;
  }
}

async function downloadPdfReport() {
  const name = document.getElementById("structure-name").value;
  try {
    const res = await fetch(apiUrl("/generate-pdf-report"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ structure_name: name }),
    });
    if (!res.ok) throw new Error(`API error (${res.status})`);
    const data = await res.json();
    window.open(apiUrl(data.download_url), "_blank");
  } catch (err) {
    console.error("PDF generation error:", err);
    alert("Failed to generate PDF report. Please verify the backend API connection.");
  }
}

async function loadAblationMetrics() {
  const wrap = document.getElementById("ablation-table-wrap");
  try {
    const res = await fetch(apiUrl("/ablation-metrics"));
    if (!res.ok) throw new Error(`API error (${res.status})`);
    const data = await res.json();
    if (!data.experiments || !data.experiments.length) {
      wrap.innerHTML = `<p class="text-slate-400">${data.message}</p>`;
      return;
    }
    const rows = data.experiments
      .map(
        (e) => `
      <tr class="border-b border-slate-800 hover:bg-slate-900/60">
        <td class="py-2.5 px-3 font-semibold text-cyan-300">${e.configuration}</td>
        <td class="py-2.5 px-3">${e.modalities}</td>
        <td class="py-2.5 px-3">${e.severity_f1.toFixed(4)}</td>
        <td class="py-2.5 px-3">${e.rul_mae_days !== null ? e.rul_mae_days.toFixed(1) + " d" : "—"}</td>
        <td class="py-2.5 px-3">${e.compliance_citation_acc.toFixed(2)}</td>
        <td class="py-2.5 px-3 font-bold text-emerald-400">${e.overall_f1.toFixed(4)}</td>
      </tr>`
      )
      .join("");
    wrap.innerHTML = `
      <table class="w-full text-left border-collapse">
        <thead>
          <tr class="border-b border-slate-700 text-slate-400 uppercase text-[11px]">
            <th class="py-2 px-3">Configuration</th>
            <th class="py-2 px-3">Modalities</th>
            <th class="py-2 px-3">Severity F1</th>
            <th class="py-2 px-3">RUL MAE</th>
            <th class="py-2 px-3">ACI Citation Acc</th>
            <th class="py-2 px-3">Composite F1</th>
          </tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>`;
  } catch (err) {
    wrap.innerHTML = `<p class="text-rose-400">Failed to load ablation metrics.</p>`;
  }
}
