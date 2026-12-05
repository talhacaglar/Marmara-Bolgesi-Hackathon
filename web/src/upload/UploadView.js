import { POSE_SVGS } from "./poseIcons.js";

export const REQUIRED_SLOTS = [
  {
    key: "front",
    label: "Ön fotoğraf",
    angle: "0°",
    guide: "Yüz kameraya dönük, nötr ifade",
  },
  {
    key: "right",
    label: "Sağ çapraz",
    angle: "+45°",
    guide: "Baş sağa yaklaşık 45° dönük",
  },
  {
    key: "left",
    label: "Sol çapraz",
    angle: "−45°",
    guide: "Baş sola yaklaşık 45° dönük",
  },
];

export const OPTIONAL_SLOTS = [
  { key: "right_profile", label: "Sağ profil", angle: "+90°", accept: "image/*", isVideo: false },
  { key: "left_profile", label: "Sol profil", angle: "−90°", accept: "image/*", isVideo: false },
  { key: "video", label: "Kısa video (5–10 sn)", angle: "+5 bonus", accept: "video/*", isVideo: true },
];

function readImageDimensions(file) {
  return new Promise((resolve) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      resolve({ width: img.naturalWidth, height: img.naturalHeight, url });
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      resolve({ width: 0, height: 0, url: null });
    };
    img.src = url;
  });
}

/**
 * F1–F2 fotoğraf/video yükleme ve F18 canlı süre ekranı.
 * SOZLESME.md Bölüm 3'teki alan adlarını (front, right, left, right_profile, left_profile, video)
 * birebir kullanır.
 */
export class UploadView {
  constructor(rootEl, { onReconstruct, onQuickGlb, onDemoHead, onTestHealth }) {
    this.root = rootEl;
    this.callbacks = { onReconstruct, onQuickGlb, onDemoHead, onTestHealth };
    this.files = {
      front: null,
      right: null,
      left: null,
      right_profile: null,
      left_profile: null,
      video: null,
    };
    this.previews = {};
    this.dimensions = {};
    this.busy = false;
    this.timerId = null;
    this.startTs = 0;

    this._render();
  }

  _render() {
    this.root.innerHTML = `
      <div class="upload-shell">
        <div class="upload-header">
          <div>
            <h1>Fotoğrafları yükle ve 3D kafa üret</h1>
            <p class="upload-sub">
              Telefon kamerası, eşit ışık, nötr ifade, alın açık ve gözlüksüz çekim en yüksek benzerliği verir.
            </p>
          </div>
          <div class="upload-shortcuts">
            <button type="button" class="btn btn-secondary" id="u-btn-demo">Örnek test kafası</button>
            <label class="btn btn-ghost" for="glb-input">Hazır GLB aç</label>
          </div>
        </div>

        <div class="alert-box" id="u-alerts" role="alert" hidden>
          <div class="alert-title" id="u-alert-title">Fotoğrafları kontrol et</div>
          <ul class="alert-list" id="u-alert-list"></ul>
        </div>

        <div class="slot-grid" id="u-required-grid"></div>

        <details class="optional-panel">
          <summary>İsteğe bağlı ek girdiler (profil ±90° ve 5–10 sn video)</summary>
          <div class="optional-grid" id="u-optional-grid"></div>
        </details>

        <div class="upload-footer">
          <div class="progress-wrap">
            <div class="progress-row">
              <span class="progress-label" id="u-progress-label">3 zorunlu fotoğraf bekleniyor (0 / 3)</span>
              <span class="mono progress-timer" id="u-timer">0.0 sn</span>
            </div>
            <div class="progress-track">
              <div class="progress-fill" id="u-progress-fill"></div>
            </div>
          </div>

          <div class="upload-cta">
            <button type="button" class="btn btn-secondary" id="u-btn-clear">Temizle</button>
            <button type="button" class="btn btn-primary btn-lg" id="u-btn-submit">
              3D kafa üret
            </button>
          </div>
        </div>
      </div>
    `;

    this.alertsBox = this.root.querySelector("#u-alerts");
    this.alertTitle = this.root.querySelector("#u-alert-title");
    this.alertList = this.root.querySelector("#u-alert-list");
    this.requiredGrid = this.root.querySelector("#u-required-grid");
    this.optionalGrid = this.root.querySelector("#u-optional-grid");
    this.progressLabel = this.root.querySelector("#u-progress-label");
    this.timerEl = this.root.querySelector("#u-timer");
    this.progressFill = this.root.querySelector("#u-progress-fill");
    this.submitBtn = this.root.querySelector("#u-btn-submit");
    this.clearBtn = this.root.querySelector("#u-btn-clear");

    this.root.querySelector("#u-btn-demo").addEventListener("click", () => {
      this.callbacks.onDemoHead?.();
    });
    this.clearBtn.addEventListener("click", () => this.clearAll());
    this.submitBtn.addEventListener("click", () => this._handleSubmit());

    this.slotEls = new Map();
    for (const slot of REQUIRED_SLOTS) {
      this._buildRequiredCard(slot);
    }
    for (const slot of OPTIONAL_SLOTS) {
      this._buildOptionalRow(slot);
    }
    this._refreshSummary();
  }

  _buildRequiredCard(slot) {
    const card = document.createElement("div");
    card.className = "photo-card";
    card.dataset.slot = slot.key;

    const inputId = `file-slot-${slot.key}`;
    card.innerHTML = `
      <div class="photo-card-head">
        <div class="photo-card-title">
          <span class="slot-name">${slot.label}</span>
          <span class="slot-angle mono">${slot.angle}</span>
        </div>
        <span class="slot-badge">Zorunlu</span>
      </div>

      <label class="dropzone" for="${inputId}">
        <div class="dropzone-empty">
          <div class="pose-guide">${POSE_SVGS[slot.key]}</div>
          <span class="dropzone-guide">${slot.guide}</span>
          <span class="dropzone-cta">Fotoğraf seç veya sürükle</span>
        </div>
        <div class="dropzone-preview" hidden>
          <img alt="${slot.label} önizleme" />
        </div>
      </label>
      <input id="${inputId}" type="file" accept="image/*" hidden />

      <div class="photo-card-foot">
        <span class="slot-meta mono">Henüz seçilmedi</span>
        <button type="button" class="link-btn slot-remove" hidden>Kaldır</button>
      </div>
    `;

    const input = card.querySelector("input");
    const dropzone = card.querySelector(".dropzone");
    const removeBtn = card.querySelector(".slot-remove");

    input.addEventListener("change", (e) => {
      const f = e.target.files?.[0];
      if (f) this._setFile(slot.key, f, false);
      input.value = "";
    });

    dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      card.classList.add("drag-over");
    });
    dropzone.addEventListener("dragleave", () => card.classList.remove("drag-over"));
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      card.classList.remove("drag-over");
      const f = e.dataTransfer?.files?.[0];
      if (f) this._setFile(slot.key, f, false);
    });

    removeBtn.addEventListener("click", () => this._clearSlot(slot.key));

    this.requiredGrid.appendChild(card);
    this.slotEls.set(slot.key, {
      card,
      emptyEl: card.querySelector(".dropzone-empty"),
      previewEl: card.querySelector(".dropzone-preview"),
      imgEl: card.querySelector(".dropzone-preview img"),
      metaEl: card.querySelector(".slot-meta"),
      removeBtn,
      isOptional: false,
    });
  }

  _buildOptionalRow(slot) {
    const row = document.createElement("div");
    row.className = "optional-card";
    const inputId = `file-slot-${slot.key}`;
    row.innerHTML = `
      <div class="optional-info">
        <div class="photo-card-title">
          <span class="slot-name">${slot.label}</span>
          <span class="slot-angle mono">${slot.angle}</span>
        </div>
        <span class="slot-meta mono">Seçilmedi</span>
      </div>
      <div class="optional-actions">
        <label class="btn btn-secondary btn-sm" for="${inputId}">Seç</label>
        <button type="button" class="link-btn slot-remove" hidden>Kaldır</button>
      </div>
      <input id="${inputId}" type="file" accept="${slot.accept}" hidden />
    `;

    const input = row.querySelector("input");
    const removeBtn = row.querySelector(".slot-remove");
    input.addEventListener("change", (e) => {
      const f = e.target.files?.[0];
      if (f) this._setFile(slot.key, f, slot.isVideo);
      input.value = "";
    });
    removeBtn.addEventListener("click", () => this._clearSlot(slot.key));

    this.optionalGrid.appendChild(row);
    this.slotEls.set(slot.key, {
      card: row,
      metaEl: row.querySelector(".slot-meta"),
      removeBtn,
      isOptional: true,
    });
  }

  async _setFile(key, file, isVideo) {
    if (!isVideo && !file.type.startsWith("image/")) {
      this.showWarnings(["Lütfen yalnızca fotoğraf dosyası (JPG, PNG, WebP) seçin."]);
      return;
    }
    if (isVideo && !file.type.startsWith("video/")) {
      this.showWarnings(["Kısa video alanı için geçerli bir video dosyası (MP4, MOV, WebM) seçin."]);
      return;
    }

    if (this.previews[key]) {
      URL.revokeObjectURL(this.previews[key]);
      delete this.previews[key];
    }

    this.files[key] = file;
    const ui = this.slotEls.get(key);
    const sizeKb = Math.max(1, Math.round(file.size / 1024));

    if (!isVideo) {
      const dims = await readImageDimensions(file);
      this.dimensions[key] = dims;
      if (dims.url) this.previews[key] = dims.url;

      if (!ui.isOptional) {
        ui.imgEl.src = dims.url || "";
        ui.emptyEl.hidden = true;
        ui.previewEl.hidden = false;
      }
      ui.metaEl.textContent = dims.width
        ? `${dims.width}×${dims.height} · ${sizeKb} KB`
        : `${file.name} · ${sizeKb} KB`;

      if (dims.width > 0 && Math.min(dims.width, dims.height) < 480) {
        const label = REQUIRED_SLOTS.find((s) => s.key === key)?.label || key;
        this.showWarnings([
          `${label} çözünürlüğü düşük (${dims.width}×${dims.height}). Daha net sonuç için yakın telefon çekimi önerilir.`,
        ]);
      } else {
        this.hideWarnings();
      }
    } else {
      const sizeMb = (file.size / (1024 * 1024)).toFixed(1);
      ui.metaEl.textContent = `${file.name} · ${sizeMb} MB`;
      this.hideWarnings();
    }

    ui.card.classList.add("has-file");
    ui.removeBtn.hidden = false;
    this._refreshSummary();
  }

  _clearSlot(key) {
    if (this.previews[key]) {
      URL.revokeObjectURL(this.previews[key]);
      delete this.previews[key];
    }
    this.files[key] = null;
    delete this.dimensions[key];
    const ui = this.slotEls.get(key);
    if (!ui.isOptional) {
      ui.imgEl.removeAttribute("src");
      ui.emptyEl.hidden = false;
      ui.previewEl.hidden = true;
      ui.metaEl.textContent = "Henüz seçilmedi";
    } else {
      ui.metaEl.textContent = "Seçilmedi";
    }
    ui.card.classList.remove("has-file");
    ui.removeBtn.hidden = true;
    this._refreshSummary();
  }

  clearAll() {
    if (this.busy) return;
    for (const key of Object.keys(this.files)) {
      this._clearSlot(key);
    }
    this.hideWarnings();
    this.timerEl.textContent = "0.0 sn";
  }

  _refreshSummary() {
    const count = REQUIRED_SLOTS.filter((s) => Boolean(this.files[s.key])).length;
    if (!this.busy) {
      this.progressLabel.textContent =
        count === 3
          ? "3 zorunlu fotoğraf hazır · 3D kafa üretilebilir"
          : `3 zorunlu fotoğraf bekleniyor (${count} / 3)`;
      this.progressFill.style.width = `${Math.round((count / 3) * 100)}%`;
      this.progressFill.classList.remove("indeterminate");
    }
  }

  showWarnings(warnings, title = "Fotoğrafları kontrol et") {
    this.alertTitle.textContent = title;
    this.alertList.innerHTML = "";
    for (const msg of warnings) {
      const li = document.createElement("li");
      li.textContent = msg;
      this.alertList.appendChild(li);
    }
    this.alertsBox.hidden = false;
  }

  hideWarnings() {
    this.alertsBox.hidden = true;
    this.alertList.innerHTML = "";
  }

  setBusy(isBusy, label = "3D kafa üretiliyor...") {
    this.busy = isBusy;
    this.submitBtn.disabled = isBusy;
    this.clearBtn.disabled = isBusy;
    this.submitBtn.textContent = isBusy ? "Üretiliyor..." : "3D kafa üret";

    if (isBusy) {
      this.startTs = performance.now();
      this.progressLabel.textContent = label;
      this.progressFill.style.width = "100%";
      this.progressFill.classList.add("indeterminate");
      this.timerEl.textContent = "0.0 sn";
      this.timerId = window.setInterval(() => {
        const sec = (performance.now() - this.startTs) / 1000;
        this.timerEl.textContent = `${sec.toFixed(1)} sn`;
      }, 100);
    } else {
      if (this.timerId) {
        clearInterval(this.timerId);
        this.timerId = null;
      }
      this.progressFill.classList.remove("indeterminate");
      this._refreshSummary();
    }
  }

  _handleSubmit() {
    if (this.busy) return;
    const missing = REQUIRED_SLOTS.filter((s) => !this.files[s.key]).map((s) => s.label);
    if (missing.length > 0) {
      this.showWarnings([
        `Eksik zorunlu fotoğraf(lar): ${missing.join(", ")}. Üretime başlamak için üç zorunlu açıyı da yükleyin.`,
      ]);
      return;
    }
    this.hideWarnings();
    this.callbacks.onReconstruct?.({ ...this.files });
  }
}
