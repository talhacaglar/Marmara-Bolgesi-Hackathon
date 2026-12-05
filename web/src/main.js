import "./style.css";
import { checkVisionHealth, reconstructHead } from "./api/visionClient.js";
import { mountNoseTools } from "./tools/noseTools.js";
import { UploadView } from "./upload/UploadView.js";
import { HeadViewer } from "./viewer/HeadViewer.js";
import { STANDARD_VIEWS, VIEW_BY_ID } from "./viewer/views.js";

const tabUpload = document.getElementById("tab-upload");
const tabModel = document.getElementById("tab-model");
const pageUpload = document.getElementById("page-upload");
const pageModel = document.getElementById("page-model");
const viewBar = document.getElementById("view-bar");

const btnServerPopover = document.getElementById("btn-server-popover");
const serverBar = document.getElementById("server-bar");
const btnCloseServerBar = document.getElementById("btn-close-server-bar");
const apiUrlInput = document.getElementById("api-url");
const apiTokenInput = document.getElementById("api-token");
const btnCheckHealth = document.getElementById("btn-check-health");
const serverDot = document.getElementById("server-dot");
const serverStatusText = document.getElementById("server-status-text");
const healthDetail = document.getElementById("health-detail");

const viewportStage = document.getElementById("viewport-stage");
const canvasHost = document.getElementById("canvas-host");
const emptyOverlay = document.getElementById("empty-overlay");
const viewportHud = document.getElementById("viewport-hud");
const hudViewLabel = document.getElementById("hud-view-label");
const hudMeshMeta = document.getElementById("hud-mesh-meta");
const hudTiming = document.getElementById("hud-timing");

const glbInput = document.getElementById("glb-input");
const btnDemoHead = document.getElementById("btn-demo-head");
const btnGoUpload = document.getElementById("btn-go-upload");
const btnBackUpload = document.getElementById("btn-back-upload");
const btnResetCam = document.getElementById("btn-reset-cam");

const metaSource = document.getElementById("meta-source");
const metaCounts = document.getElementById("meta-counts");
const metaBbox = document.getElementById("meta-bbox");
const metaTexture = document.getElementById("meta-texture");
const metaFlame = document.getElementById("meta-flame");
const timingBlock = document.getElementById("timing-block");
const metaElapsed = document.getElementById("meta-elapsed");
const metaFallback = document.getElementById("meta-fallback");
const metaTimings = document.getElementById("meta-timings");

// Oturum içi sunucu adresi hatırlama (repoya yazılmaz)
const savedUrl = sessionStorage.getItem("vision_api_url");
const savedToken = sessionStorage.getItem("vision_api_token");
apiUrlInput.value = savedUrl || import.meta.env.VITE_VISION_API_URL || "http://localhost:8000";
apiTokenInput.value = savedToken || "";

apiUrlInput.addEventListener("change", () => {
  sessionStorage.setItem("vision_api_url", apiUrlInput.value.trim());
});
apiTokenInput.addEventListener("change", () => {
  sessionStorage.setItem("vision_api_token", apiTokenInput.value.trim());
});

const appState = {
  activeTab: "upload",
  originalGlbBuffer: null,
  lastTimings: null,
  lastFallback: null,
  lastElapsedSec: null,
};

const viewButtons = new Map();

function syncActiveView(viewId) {
  for (const [id, btn] of viewButtons.entries()) {
    btn.setAttribute("aria-pressed", String(id === viewId));
  }
  const view = VIEW_BY_ID[viewId];
  if (view) {
    hudViewLabel.textContent = `${view.label} · ${view.badge}`;
  }
}

const viewer = new HeadViewer(canvasHost, {
  onViewChange: syncActiveView,
});
const loadNoseTools = mountNoseTools(pageModel.querySelector(".side-panel"), viewer);

for (const view of STANDARD_VIEWS) {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "view-btn";
  btn.dataset.viewId = view.id;
  btn.setAttribute("aria-pressed", String(view.id === "front"));
  btn.innerHTML = `<span>${view.label}</span><span class="deg">${view.badge}</span>`;
  btn.addEventListener("click", () => viewer.setView(view.id));
  viewBar.appendChild(btn);
  viewButtons.set(view.id, btn);
}

function switchTab(tab) {
  appState.activeTab = tab;
  const isModel = tab === "model";
  tabUpload.setAttribute("aria-pressed", String(!isModel));
  tabModel.setAttribute("aria-pressed", String(isModel));
  pageUpload.hidden = isModel;
  pageModel.hidden = !isModel;
  viewBar.hidden = !isModel;
}

tabUpload.addEventListener("click", () => switchTab("upload"));
tabModel.addEventListener("click", () => switchTab("model"));
btnGoUpload.addEventListener("click", () => switchTab("upload"));
btnBackUpload.addEventListener("click", () => switchTab("upload"));

btnServerPopover.addEventListener("click", () => {
  serverBar.hidden = !serverBar.hidden;
});
btnCloseServerBar.addEventListener("click", () => {
  serverBar.hidden = true;
});

function renderModelMeta(info, { elapsedSec = null, timings = null, fallback = null, sample = false } = {}) {
  emptyOverlay.hidden = true;
  viewportHud.hidden = false;

  metaSource.textContent = info.label;
  metaCounts.textContent = `${info.vertexCount.toLocaleString("tr-TR")} / ${info.triangleCount.toLocaleString("tr-TR")}`;
  metaBbox.textContent = `${info.bboxMm.x} × ${info.bboxMm.y} × ${info.bboxMm.z}`;
  metaTexture.textContent = info.hasTexture ? "Yüklü" : "Yok (dokusuz)";
  metaFlame.textContent = info.flameIdAttrName ? `Var (${info.flameIdAttrName})` : "Yok";
  hudMeshMeta.textContent = `${info.vertexCount.toLocaleString("tr-TR")} vtx · ${info.bboxMm.y} mm`;
  void loadNoseTools({ sample });

  if (elapsedSec !== null) {
    timingBlock.hidden = false;
    hudTiming.hidden = false;
    const bonusTag = elapsedSec < 60 ? " · <1 dk" : "";
    metaElapsed.textContent = `${elapsedSec.toFixed(1)} sn${bonusTag}`;
    hudTiming.textContent = `${elapsedSec.toFixed(1)} sn`;
    metaFallback.textContent = fallback || "—";
    if (timings && typeof timings === "object") {
      metaTimings.textContent = Object.entries(timings)
        .map(([k, v]) => `${k}:${v}s`)
        .join(" · ");
    } else {
      metaTimings.textContent = "—";
    }
  } else {
    timingBlock.hidden = true;
    hudTiming.hidden = true;
  }
}

async function handleGlbFile(file) {
  if (!file) return;
  try {
    const buffer = await file.arrayBuffer();
    appState.originalGlbBuffer = buffer;
    switchTab("model");
    const info = await viewer.loadGlbArrayBuffer(buffer, file.name);
    renderModelMeta(info);
  } catch (err) {
    uploadView.showWarnings([`GLB dosyası açılamadı: ${err.message}`], "Model yükleme hatası");
  }
}

function openDemoHead() {
  appState.originalGlbBuffer = null;
  switchTab("model");
  const info = viewer.loadSampleHead();
  renderModelMeta(info, { sample: true });
}

const uploadView = new UploadView(pageUpload, {
  onDemoHead: openDemoHead,
  onReconstruct: async (files) => {
    const url = apiUrlInput.value.trim();
    const token = apiTokenInput.value.trim();
    const t0 = performance.now();
    uploadView.setBusy(true, "Fotoğraflar doğrulanıyor ve 3D kafa üretiliyor...");

    try {
      const res = await reconstructHead(url, token, files);
      const elapsedSec = (performance.now() - t0) / 1000;

      if (!res.ok && res.status === 422) {
        uploadView.setBusy(false);
        uploadView.showWarnings(res.warnings, "Fotoğraf kontrol uyarısı");
        return;
      }

      appState.originalGlbBuffer = res.glbBuffer.slice(0);
      appState.lastTimings = res.timings;
      appState.lastFallback = res.fallback;
      appState.lastElapsedSec = elapsedSec;

      uploadView.setBusy(false);
      switchTab("model");
      const info = await viewer.loadGlbArrayBuffer(res.glbBuffer, "Üretilen 3D kafa");
      renderModelMeta(info, {
        elapsedSec,
        timings: res.timings,
        fallback: res.fallback,
      });
    } catch (err) {
      uploadView.setBusy(false);
      uploadView.showWarnings(
        [
          err.message,
          "Vision sunucusunun çalıştığını ve üst çubuktaki adres / X-Token bilgisinin doğru olduğunu kontrol edin.",
        ],
        "Sunucu bağlantısı başarısız"
      );
      serverBar.hidden = false;
    }
  },
});

glbInput.addEventListener("change", (e) => {
  const file = e.target.files?.[0];
  handleGlbFile(file);
  glbInput.value = "";
});

btnDemoHead.addEventListener("click", openDemoHead);
btnResetCam.addEventListener("click", () => viewer.resetCamera());

// Model ekranına sürükle-bırak GLB yükleme
viewportStage.addEventListener("dragover", (e) => {
  e.preventDefault();
  viewportStage.classList.add("drag-over");
});
viewportStage.addEventListener("dragleave", () => {
  viewportStage.classList.remove("drag-over");
});
viewportStage.addEventListener("drop", (e) => {
  e.preventDefault();
  viewportStage.classList.remove("drag-over");
  const file = e.dataTransfer?.files?.[0];
  if (file) handleGlbFile(file);
});

async function runHealthCheck() {
  const url = apiUrlInput.value.trim();
  const token = apiTokenInput.value.trim();
  serverDot.className = "status-dot";
  serverStatusText.textContent = "Kontrol ediliyor...";
  healthDetail.className = "hint-text";

  try {
    const res = await checkVisionHealth(url, token);
    serverDot.className = "status-dot ok";
    serverStatusText.textContent = `Hazır (${res.device})`;
    healthDetail.className = "hint-text ok";
    healthDetail.textContent = `Bağlantı başarılı · ${res.device} · ${res.latencyMs} ms`;
  } catch (err) {
    serverDot.className = "status-dot err";
    serverStatusText.textContent = "Bağlantı yok";
    healthDetail.className = "hint-text err";
    healthDetail.textContent = `Erişilemedi (${err.message})`;
  }
}

btnCheckHealth.addEventListener("click", runHealthCheck);

window.addEventListener("keydown", (e) => {
  if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
  if (appState.activeTab !== "model") return;
  const match = STANDARD_VIEWS.find((v) => v.key === e.key);
  if (match) {
    viewer.setView(match.id);
    return;
  }
  if (e.key === "r" || e.key === "R") {
    viewer.resetCamera();
  }
});

// Açılışta sessizce sunucu durumunu kontrol et
runHealthCheck();

window.__headViewer = viewer;
window.__appState = appState;
