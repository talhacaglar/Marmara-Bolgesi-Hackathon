import "./style.css";
import { checkVisionHealth, reconstructHead } from "./api/visionClient.js";
import { ToolsPanel } from "./controls/ToolsPanel.js";
import {
  downloadChangesJson,
  downloadGlbBuffer,
  fixFlameIdName,
  sanitizePrefix,
} from "./export/exporter.js";
import { UploadView } from "./upload/UploadView.js";
import { DEFAULT_SOZLESME_TOOLS, loadToolsConfig } from "./viewer/deformBridge.js";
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
const compareOverlay = document.getElementById("compare-overlay");
const splitDivider = document.getElementById("split-divider");
const curtainLine = document.getElementById("curtain-line");
const compareButtons = Array.from(document.querySelectorAll(".compare-btn[data-compare]"));
const btnPhotoMode = document.getElementById("btn-photo-mode");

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

const toolsPanelEl = document.getElementById("tools-panel");
const exportPrefixInput = document.getElementById("export-prefix");
const btnExpOrig = document.getElementById("btn-exp-orig");
const btnExpEdited = document.getElementById("btn-exp-edited");
const btnExpJson = document.getElementById("btn-exp-json");
const btnExpAll = document.getElementById("btn-exp-all");
const exportStatus = document.getElementById("export-status");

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
  compareMode: "single",
  curtainRatio: 0.5,
  hasModel: false,
  originalGlbBuffer: null,
  toolsConfigSource: "fallback",
  hasGeometryWeights: false,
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

// Araç paneli (F6, F7, F11)
const toolsPanel = new ToolsPanel(toolsPanelEl, {
  tools: DEFAULT_SOZLESME_TOOLS,
  onToolFocus: (tool) => {
    if (appState.hasModel && tool.view) {
      viewer.setView(tool.view, { animate: true });
    }
  },
  onValuesChange: (values) => {
    applyCurrentTools(values);
  },
});

function applyCurrentTools(values = toolsPanel.getValues()) {
  if (!appState.hasModel) return;
  const res = viewer.applyTools(toolsPanel.getTools(), values);
  if (res.mode === "waiting-tools-json") {
    toolsPanel.setNotice(
      "Kaydırıcılar hazır; gerçek modelde deformasyon için web/public/tools.json (Enes) bekleniyor."
    );
  } else if (res.mode === "sample-preview") {
    toolsPanel.setNotice("Örnek test kafası önizleme modu (gerçek FLAME için tools.json bekleniyor).");
  } else {
    toolsPanel.setNotice("");
  }
}

// Enes'in web/public/tools.json dosyası varsa otomatik yükle
loadToolsConfig("/tools.json").then((cfg) => {
  appState.toolsConfigSource = cfg.source;
  appState.hasGeometryWeights = cfg.hasGeometryWeights;
  toolsPanel.setTools(cfg.tools);
  if (appState.hasModel) applyCurrentTools();
});

// Karşılaştırma modları (F8 Yan yana, F9 Kaydırmalı perde)
function setCompareMode(mode) {
  appState.compareMode = mode;
  viewer.setCompareMode(mode);
  for (const btn of compareButtons) {
    btn.setAttribute("aria-pressed", String(btn.dataset.compare === mode));
  }
  const showOverlay = appState.hasModel && mode !== "single";
  compareOverlay.hidden = !showOverlay;
  splitDivider.hidden = mode !== "side-by-side";
  curtainLine.hidden = mode !== "curtain";
  if (mode === "curtain") {
    updateCurtainPosition(appState.curtainRatio);
  }
}

function updateCurtainPosition(ratio) {
  const clamped = Math.min(Math.max(ratio, 0.05), 0.95);
  appState.curtainRatio = clamped;
  viewer.setCurtainRatio(clamped);
  const pct = Math.round(clamped * 100);
  curtainLine.style.left = `${clamped * 100}%`;
  curtainLine.setAttribute("aria-valuenow", String(pct));
}

for (const btn of compareButtons) {
  btn.addEventListener("click", () => setCompareMode(btn.dataset.compare));
}

btnPhotoMode.addEventListener("click", () => {
  viewer.setPhotoMode(!viewer.photoMode);
  btnPhotoMode.setAttribute("aria-pressed", String(viewer.photoMode));
});

// Perde sürükleme (OrbitControls ile çakışmadan)
let draggingCurtain = false;
curtainLine.addEventListener("pointerdown", (e) => {
  e.preventDefault();
  e.stopPropagation();
  draggingCurtain = true;
  curtainLine.setPointerCapture(e.pointerId);
});

curtainLine.addEventListener("pointermove", (e) => {
  if (!draggingCurtain) return;
  e.stopPropagation();
  const rect = viewportStage.getBoundingClientRect();
  if (rect.width <= 0) return;
  updateCurtainPosition((e.clientX - rect.left) / rect.width);
});

const stopCurtainDrag = (e) => {
  if (!draggingCurtain) return;
  draggingCurtain = false;
  if (curtainLine.hasPointerCapture(e.pointerId)) {
    curtainLine.releasePointerCapture(e.pointerId);
  }
};
curtainLine.addEventListener("pointerup", stopCurtainDrag);
curtainLine.addEventListener("pointercancel", stopCurtainDrag);

curtainLine.addEventListener("keydown", (e) => {
  if (e.key === "ArrowLeft") {
    e.preventDefault();
    updateCurtainPosition(appState.curtainRatio - 0.03);
  } else if (e.key === "ArrowRight") {
    e.preventDefault();
    updateCurtainPosition(appState.curtainRatio + 0.03);
  }
});

// Sekme geçişi
function switchTab(tab) {
  appState.activeTab = tab;
  const isModel = tab === "model";
  tabUpload.setAttribute("aria-pressed", String(!isModel));
  tabModel.setAttribute("aria-pressed", String(isModel));
  pageUpload.hidden = isModel;
  pageModel.hidden = !isModel;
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

function setExportEnabled(enabled) {
  btnExpOrig.disabled = !enabled;
  btnExpEdited.disabled = !enabled;
  btnExpJson.disabled = !enabled;
  btnExpAll.disabled = !enabled;
}

function renderModelMeta(info, { elapsedSec = null, timings = null, fallback = null } = {}) {
  appState.hasModel = true;
  emptyOverlay.hidden = true;
  viewportHud.hidden = false;
  setExportEnabled(true);
  exportStatus.className = "hint-text";
  exportStatus.textContent = "";

  metaSource.textContent = info.label;
  metaCounts.textContent = `${info.vertexCount.toLocaleString("tr-TR")} / ${info.triangleCount.toLocaleString("tr-TR")}`;
  metaBbox.textContent = `${info.bboxMm.x} × ${info.bboxMm.y} × ${info.bboxMm.z}`;
  metaTexture.textContent = info.hasTexture ? "Yüklü" : "Yok (dokusuz)";
  metaFlame.textContent = info.flameIdAttrName
    ? `Var (${info.flameIdAttrName} · ${info.uniqueFlameIdCount.toLocaleString("tr-TR")} benzersiz)`
    : "Yok";
  const flameHudPart =
    info.uniqueFlameIdCount > 0 ? ` · ${info.uniqueFlameIdCount.toLocaleString("tr-TR")} ID` : "";
  hudMeshMeta.textContent = `${info.vertexCount.toLocaleString("tr-TR")} vtx${flameHudPart} · ${info.bboxMm.y} mm`;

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

  toolsPanel.clearHistoryAndZero();
  applyCurrentTools();
  setCompareMode(appState.compareMode);
}

// Dışa aktarma işlemleri (SOZLESME.md Bölüm 5 · F12)
function getPrefix() {
  return sanitizePrefix(exportPrefixInput.value);
}

async function handleExportOriginal() {
  try {
    const prefix = getPrefix();
    const buf = appState.originalGlbBuffer
      ? fixFlameIdName(appState.originalGlbBuffer)
      : await viewer.exportOriginalGlb();
    downloadGlbBuffer(buf, `${prefix}.glb`);
    exportStatus.className = "hint-text ok";
    exportStatus.textContent = `${prefix}.glb indirildi.`;
  } catch (err) {
    exportStatus.className = "hint-text err";
    exportStatus.textContent = `Orijinal GLB hatası: ${err.message}`;
  }
}

async function handleExportEdited() {
  try {
    const prefix = getPrefix();
    const buf = await viewer.exportEditedGlb();
    downloadGlbBuffer(buf, `${prefix}_sonrasi.glb`);
    exportStatus.className = "hint-text ok";
    exportStatus.textContent = `${prefix}_sonrasi.glb indirildi.`;
  } catch (err) {
    exportStatus.className = "hint-text err";
    exportStatus.textContent = `Düzenlenmiş GLB hatası: ${err.message}`;
  }
}

function handleExportJson() {
  const prefix = getPrefix();
  const payload = downloadChangesJson({
    prefix,
    tools: toolsPanel.getTools(),
    values: toolsPanel.getValues(),
  });
  exportStatus.className = "hint-text ok";
  exportStatus.textContent = `${prefix}_degisiklikler.json indirildi (${payload.changes.length} değişiklik).`;
}

async function handleExportAll() {
  await handleExportOriginal();
  await handleExportEdited();
  handleExportJson();
  const prefix = getPrefix();
  exportStatus.className = "hint-text ok";
  exportStatus.textContent = `${prefix}.glb, ${prefix}_sonrasi.glb ve ${prefix}_degisiklikler.json indirildi.`;
}

btnExpOrig.addEventListener("click", handleExportOriginal);
btnExpEdited.addEventListener("click", handleExportEdited);
btnExpJson.addEventListener("click", handleExportJson);
btnExpAll.addEventListener("click", handleExportAll);

async function handleGlbFile(file) {
  if (!file) return;
  try {
    const buffer = await file.arrayBuffer();
    appState.originalGlbBuffer = buffer.slice(0);
    const stem = file.name.replace(/\.(glb|gltf)$/i, "");
    exportPrefixInput.value = sanitizePrefix(stem);
    switchTab("model");
    const info = await viewer.loadGlbArrayBuffer(buffer, file.name);
    renderModelMeta(info);
  } catch (err) {
    uploadView.showWarnings([`GLB dosyası açılamadı: ${err.message}`], "Model yükleme hatası");
  }
}

function openDemoHead() {
  appState.originalGlbBuffer = null;
  exportPrefixInput.value = "ornek_kafa";
  switchTab("model");
  const info = viewer.loadSampleHead();
  renderModelMeta(info);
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
      exportPrefixInput.value = "kisi1";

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

  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
    e.preventDefault();
    toolsPanel.undo();
    return;
  }

  const match = STANDARD_VIEWS.find((v) => v.key === e.key);
  if (match) {
    viewer.setView(match.id);
    return;
  }
  if (e.key === "r" || e.key === "R") {
    viewer.resetCamera();
  }
});

runHealthCheck();

window.__headViewer = viewer;
window.__toolsPanel = toolsPanel;
window.__appState = appState;
