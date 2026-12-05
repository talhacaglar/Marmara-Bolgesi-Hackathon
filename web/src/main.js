import "./style.css";
import { checkVisionHealth } from "./api/visionClient.js";
import { HeadViewer } from "./viewer/HeadViewer.js";
import { STANDARD_VIEWS, VIEW_BY_ID } from "./viewer/views.js";

const viewBar = document.getElementById("view-bar");
const viewportStage = document.getElementById("viewport-stage");
const canvasHost = document.getElementById("canvas-host");
const emptyOverlay = document.getElementById("empty-overlay");
const viewportHud = document.getElementById("viewport-hud");
const hudViewLabel = document.getElementById("hud-view-label");
const hudMeshMeta = document.getElementById("hud-mesh-meta");

const glbInput = document.getElementById("glb-input");
const btnDemoHead = document.getElementById("btn-demo-head");
const btnCheckHealth = document.getElementById("btn-check-health");
const btnResetCam = document.getElementById("btn-reset-cam");

const apiUrlInput = document.getElementById("api-url");
const apiTokenInput = document.getElementById("api-token");
const serverDot = document.getElementById("server-dot");
const serverStatusText = document.getElementById("server-status-text");
const healthDetail = document.getElementById("health-detail");

const metaSource = document.getElementById("meta-source");
const metaCounts = document.getElementById("meta-counts");
const metaBbox = document.getElementById("meta-bbox");
const metaTexture = document.getElementById("meta-texture");
const metaFlame = document.getElementById("meta-flame");

const defaultApiUrl = import.meta.env.VITE_VISION_API_URL || "http://localhost:8000";
apiUrlInput.value = defaultApiUrl;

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

// 6 standart görünüm çubuğunu oluştur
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

function renderModelMeta(info) {
  emptyOverlay.hidden = true;
  viewportHud.hidden = false;

  metaSource.textContent = info.label;
  metaCounts.textContent = `${info.vertexCount.toLocaleString("tr-TR")} / ${info.triangleCount.toLocaleString("tr-TR")}`;
  metaBbox.textContent = `${info.bboxMm.x} × ${info.bboxMm.y} × ${info.bboxMm.z}`;
  metaTexture.textContent = info.hasTexture ? "Yüklü" : "Yok (dokusuz)";
  metaFlame.textContent = info.flameIdAttrName ? `Var (${info.flameIdAttrName})` : "Yok";
  hudMeshMeta.textContent = `${info.vertexCount.toLocaleString("tr-TR")} vtx · ${info.bboxMm.y} mm`;
}

async function handleGlbFile(file) {
  if (!file) return;
  try {
    metaSource.textContent = "Yükleniyor...";
    const buffer = await file.arrayBuffer();
    const info = await viewer.loadGlbArrayBuffer(buffer, file.name);
    renderModelMeta(info);
  } catch (err) {
    metaSource.textContent = "GLB okunamadı";
    healthDetail.className = "hint-text err";
    healthDetail.textContent = `Model yükleme hatası: ${err.message}`;
  }
}

glbInput.addEventListener("change", (e) => {
  const file = e.target.files?.[0];
  handleGlbFile(file);
  glbInput.value = "";
});

btnDemoHead.addEventListener("click", () => {
  const info = viewer.loadSampleHead();
  renderModelMeta(info);
});

btnResetCam.addEventListener("click", () => viewer.resetCamera());

// Sürükle-bırak GLB yükleme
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

// Vision sunucusu sağlık kontrolü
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
    healthDetail.textContent = `Bağlantı başarılı · Cihaz: ${res.device} · ${res.latencyMs} ms`;
  } catch (err) {
    serverDot.className = "status-dot err";
    serverStatusText.textContent = "Bağlantı yok";
    healthDetail.className = "hint-text err";
    healthDetail.textContent = `Sunucuya ulaşılamadı (${err.message}). Yerel test için vision/ sunucusunu başlatın.`;
  }
}

btnCheckHealth.addEventListener("click", runHealthCheck);

// Klavye kısayolları (1-6 standart açılar, R sıfırla)
window.addEventListener("keydown", (e) => {
  if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
  const match = STANDARD_VIEWS.find((v) => v.key === e.key);
  if (match) {
    viewer.setView(match.id);
    return;
  }
  if (e.key === "r" || e.key === "R") {
    viewer.resetCamera();
  }
});

// Hata ayıklama ve Enes'in araç entegrasyonu için pencere kancası
window.__headViewer = viewer;
