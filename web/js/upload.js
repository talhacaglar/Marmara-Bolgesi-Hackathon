import { createJob, fetchJobStatus, normalizeWarnings } from './api.js';

const STAGE_LABELS = {
  upload: 'Fotoğraflar alındı',
  preprocess: 'EXIF ve görüntü hazırlığı',
  checks: 'Kalite ve poz denetimi',
  landmarks: 'Yüz noktaları çıkarılıyor',
  fit: 'Çok görüşlü 3D kafa oturtuluyor (FLAME)',
  silhouette: 'Profil silüetiyle burun düzeltiliyor',
  nose_refine: 'Burun profili ince ayarı yapılıyor',
  video: 'Video kareleri ekleniyor',
  texture: 'Çok görüşlü yüz dokusu işleniyor',
  export: 'GLB modeli hazırlanıyor',
  done: 'Model hazır',
};

export function formatDuration(seconds) {
  const safe = Math.max(0, Number(seconds) || 0);
  const mins = Math.floor(safe / 60);
  const secs = Math.floor(safe % 60);
  const tenths = Math.floor((safe * 10) % 10);
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}.${tenths}`;
}

export class UploadController {
  constructor({ onJobReady, onLocalGlbSelected, onError }) {
    this.onJobReady = onJobReady;
    this.onLocalGlbSelected = onLocalGlbSelected;
    this.onError = onError;

    this.slots = {
      front: null,
      right45: null,
      left45: null,
      right90: null,
      left90: null,
      video: null,
    };
    this.multiFiles = [];
    this._previewUrls = new Map();

    this._abortController = null;
    this._timerRaf = 0;
    this._startPerfMs = 0;
    this._running = false;

    this._bindElements();
    this._bindEvents();
    this._updateSubmitState();
  }

  _bindElements() {
    this.elDropzone = document.getElementById('unifiedDropzone');
    this.elInputMulti = document.getElementById('inputMultiFiles');
    this.elBtnPickMulti = document.getElementById('btnPickMulti');
    this.elMultiQueue = document.getElementById('multiQueueBar');
    this.elMultiTitle = document.getElementById('multiQueueTitle');
    this.elMultiThumbs = document.getElementById('multiQueueThumbs');
    this.elBtnClearMulti = document.getElementById('btnClearMulti');
    this.elInputLocalGlb = document.getElementById('inputLocalGlb');
    this.elBtnStart = document.getElementById('btnStartJob');
    this.elErrorBox = document.getElementById('uploadErrorBox');

    this.elOverlay = document.getElementById('progressOverlay');
    this.elStageTitle = document.getElementById('progressStageTitle');
    this.elTimer = document.getElementById('progressTimer');
    this.elSpeedTag = document.getElementById('progressSpeedTag');
    this.elBarFill = document.getElementById('progressBarFill');
    this.elStages = document.getElementById('progressStages');
    this.elProgWarnings = document.getElementById('progressWarnings');
    this.elLevelInfo = document.getElementById('progressLevelInfo');
    this.elBtnCancel = document.getElementById('btnCancelJob');

    this.slotEls = Array.from(document.querySelectorAll('.pose-slot'));
  }

  _bindEvents() {
    // Unified multi-file dropzone
    this.elBtnPickMulti.addEventListener('click', (e) => {
      e.stopPropagation();
      this.elInputMulti.click();
    });
    this.elDropzone.addEventListener('click', () => this.elInputMulti.click());
    this.elDropzone.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        this.elInputMulti.click();
      }
    });

    this.elInputMulti.addEventListener('change', () => {
      if (this.elInputMulti.files && this.elInputMulti.files.length > 0) {
        this._setMultiFiles(Array.from(this.elInputMulti.files));
      }
      this.elInputMulti.value = '';
    });

    this.elDropzone.addEventListener('dragover', (e) => {
      e.preventDefault();
      this.elDropzone.classList.add('drag-over');
    });
    this.elDropzone.addEventListener('dragleave', () => {
      this.elDropzone.classList.remove('drag-over');
    });
    this.elDropzone.addEventListener('drop', (e) => {
      e.preventDefault();
      this.elDropzone.classList.remove('drag-over');
      const files = Array.from(e.dataTransfer?.files || []);
      if (files.length === 1 && /\.(glb|gltf)$/i.test(files[0].name)) {
        this.onLocalGlbSelected(files[0]);
        return;
      }
      if (files.length > 0) {
        this._setMultiFiles(files);
      }
    });

    this.elBtnClearMulti.addEventListener('click', () => {
      this._clearMultiFiles();
    });

    // Individual labeled slots
    for (const slotEl of this.slotEls) {
      const slotKey = slotEl.dataset.slot;
      const input = slotEl.querySelector('input[type="file"]');
      const clearBtn = slotEl.querySelector('.pose-clear');

      slotEl.addEventListener('click', (e) => {
        if (e.target === clearBtn) return;
        input.click();
      });

      input.addEventListener('change', () => {
        if (input.files && input.files[0]) {
          this._clearMultiFiles();
          this._setSlotFile(slotKey, slotEl, input.files[0]);
        }
        input.value = '';
      });

      clearBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        this._clearSlotFile(slotKey, slotEl);
      });

      slotEl.addEventListener('dragover', (e) => {
        e.preventDefault();
        slotEl.classList.add('drag-over');
      });
      slotEl.addEventListener('dragleave', () => {
        slotEl.classList.remove('drag-over');
      });
      slotEl.addEventListener('drop', (e) => {
        e.preventDefault();
        slotEl.classList.remove('drag-over');
        const file = e.dataTransfer?.files?.[0];
        if (file) {
          this._clearMultiFiles();
          this._setSlotFile(slotKey, slotEl, file);
        }
      });
    }

    // Local GLB quick loader
    this.elInputLocalGlb.addEventListener('change', () => {
      const file = this.elInputLocalGlb.files?.[0];
      if (file) {
        this.onLocalGlbSelected(file);
      }
      this.elInputLocalGlb.value = '';
    });

    this.elBtnStart.addEventListener('click', () => this.startJob());
    this.elBtnCancel.addEventListener('click', () => this.cancelJob());
  }

  _setSlotFile(slotKey, slotEl, file) {
    this.slots[slotKey] = file;
    slotEl.classList.add('filled');
    const svg = slotEl.querySelector('.pose-svg');
    const clearBtn = slotEl.querySelector('.pose-clear');
    svg.classList.add('hidden');
    clearBtn.classList.remove('hidden');

    if (slotKey === 'video') {
      const pill = slotEl.querySelector('.video-pill');
      pill.textContent = file.name;
      pill.classList.remove('hidden');
    } else {
      const img = slotEl.querySelector('.pose-preview');
      const prevUrl = this._previewUrls.get(slotKey);
      if (prevUrl) URL.revokeObjectURL(prevUrl);
      const url = URL.createObjectURL(file);
      this._previewUrls.set(slotKey, url);
      img.src = url;
      img.classList.remove('hidden');
    }

    this._clearError();
    this._updateSubmitState();
  }

  _clearSlotFile(slotKey, slotEl) {
    this.slots[slotKey] = null;
    slotEl.classList.remove('filled');
    slotEl.querySelector('.pose-svg').classList.remove('hidden');
    slotEl.querySelector('.pose-clear').classList.add('hidden');

    if (slotKey === 'video') {
      const pill = slotEl.querySelector('.video-pill');
      pill.textContent = '';
      pill.classList.add('hidden');
    } else {
      const img = slotEl.querySelector('.pose-preview');
      img.classList.add('hidden');
      img.removeAttribute('src');
      const prevUrl = this._previewUrls.get(slotKey);
      if (prevUrl) {
        URL.revokeObjectURL(prevUrl);
        this._previewUrls.delete(slotKey);
      }
    }

    this._updateSubmitState();
  }

  _setMultiFiles(files) {
    this.multiFiles = files;
    this.elMultiThumbs.innerHTML = '';
    this.elMultiTitle.textContent = `${files.length} dosya seçildi (sunucu açıları otomatik atayacak)`;

    for (const file of files) {
      const item = document.createElement('div');
      item.className = 'multi-thumb';
      if (file.type.startsWith('image/')) {
        const img = document.createElement('img');
        img.src = URL.createObjectURL(file);
        img.alt = file.name;
        img.onload = () => URL.revokeObjectURL(img.src);
        item.appendChild(img);
      } else {
        item.textContent = file.name;
      }
      this.elMultiThumbs.appendChild(item);
    }

    this.elMultiQueue.classList.remove('hidden');
    this._clearError();
    this._updateSubmitState();
  }

  _clearMultiFiles() {
    this.multiFiles = [];
    this.elMultiThumbs.innerHTML = '';
    this.elMultiQueue.classList.add('hidden');
    this._updateSubmitState();
  }

  _hasReadyInputs() {
    if (this.multiFiles.length >= 1) return true;
    return Boolean(this.slots.front && this.slots.right45 && this.slots.left45);
  }

  _updateSubmitState() {
    this.elBtnStart.disabled = !this._hasReadyInputs() || this._running;
  }

  _showError(message) {
    this.elErrorBox.textContent = message;
    this.elErrorBox.classList.remove('hidden');
  }

  _clearError() {
    this.elErrorBox.textContent = '';
    this.elErrorBox.classList.add('hidden');
  }

  _startLiveTimer() {
    this._startPerfMs = performance.now();
    const tick = () => {
      if (!this._running) return;
      const elapsedS = (performance.now() - this._startPerfMs) / 1000;
      this.elTimer.textContent = formatDuration(elapsedS);

      if (elapsedS < 60) {
        this.elSpeedTag.textContent = '< 1 dk hedef';
        this.elSpeedTag.className = 'speed-tag speed-fast';
      } else if (elapsedS < 180) {
        this.elSpeedTag.textContent = '< 3 dk bandı';
        this.elSpeedTag.className = 'speed-tag speed-fast';
      } else if (elapsedS < 300) {
        this.elSpeedTag.textContent = '< 5 dk bütçe';
        this.elSpeedTag.className = 'speed-tag speed-mid';
      } else {
        this.elSpeedTag.textContent = '> 5 dk (10 dk sınır)';
        this.elSpeedTag.className = 'speed-tag speed-slow';
      }

      this._timerRaf = requestAnimationFrame(tick);
    };
    this._timerRaf = requestAnimationFrame(tick);
  }

  _stopLiveTimer() {
    cancelAnimationFrame(this._timerRaf);
  }

  _renderJobProgress(data) {
    const stageKey = data.stage || 'fit';
    this.elStageTitle.textContent = STAGE_LABELS[stageKey] || stageKey;
    this.elLevelInfo.textContent = `Basamak: ${data.level || 'L0'}`;

    const stages = Array.isArray(data.stages) ? data.stages : [];
    this.elStages.innerHTML = '';
    for (let i = 0; i < stages.length; i += 1) {
      const st = stages[i];
      const row = document.createElement('div');
      row.className = `stage-row${i === stages.length - 1 && data.status === 'running' ? ' active' : ''}`;
      const label = STAGE_LABELS[st.name] || st.name;
      const secs = typeof st.seconds === 'number' ? `${st.seconds.toFixed(1)} s` : '…';
      row.innerHTML = `<span class="stage-name"><span class="stage-dot"></span>${label}</span><span class="mono">${secs}</span>`;
      this.elStages.appendChild(row);
    }

    const pct = data.status === 'done'
      ? 100
      : Math.min(92, 16 + stages.length * 16);
    this.elBarFill.style.width = `${pct}%`;

    const warnings = normalizeWarnings(data.warnings);
    if (warnings.length > 0) {
      this.elProgWarnings.innerHTML = warnings
        .map((w) => `<div>• ${w.message}</div>`)
        .join('');
      this.elProgWarnings.classList.remove('hidden');
    } else {
      this.elProgWarnings.classList.add('hidden');
    }
  }

  async startJob() {
    if (!this._hasReadyInputs() || this._running) return;
    this._clearError();
    this._running = true;
    this._updateSubmitState();

    this._abortController = new AbortController();
    this.elOverlay.classList.remove('hidden');
    this.elStageTitle.textContent = 'Fotoğraflar sunucuya gönderiliyor…';
    this.elBarFill.style.width = '10%';
    this.elStages.innerHTML = '';
    this.elProgWarnings.classList.add('hidden');
    this.elLevelInfo.textContent = 'Basamak: L0';
    this._startLiveTimer();

    try {
      const created = await createJob({
        slots: this.slots,
        multiFiles: this.multiFiles,
      });
      const jobId = created.job_id;
      if (!jobId) {
        throw new Error('Sunucu geçerli bir iş numarası (job_id) döndürmedi.');
      }

      // Poll GET /api/jobs/{id}
      while (this._running) {
        const statusData = await fetchJobStatus(jobId, this._abortController.signal);
        this._renderJobProgress(statusData);

        const warnings = normalizeWarnings(statusData.warnings);
        const blocking = warnings.filter((w) => w.blocking);

        if (statusData.status === 'error' || blocking.length > 0) {
          const msg = blocking.length > 0
            ? blocking.map((w) => w.message).join(' ')
            : (statusData.error || statusData.message || 'Model oluşturulurken bir hata oluştu.');
          throw new Error(msg);
        }

        if (statusData.status === 'done') {
          const elapsedS = typeof statusData.elapsed_s === 'number' && statusData.elapsed_s > 0
            ? statusData.elapsed_s
            : (performance.now() - this._startPerfMs) / 1000;
          this._finishOverlay();
          await this.onJobReady({
            jobId,
            jobData: statusData,
            elapsedS,
            warnings,
          });
          return;
        }

        await new Promise((r) => setTimeout(r, 650));
      }
    } catch (err) {
      this._finishOverlay();
      if (err && err.name === 'AbortError') return;
      const message = err?.message || 'Sunucuya bağlanılamadı.';
      this._showError(message);
      if (this.onError) this.onError(message);
    }
  }

  cancelJob() {
    if (this._abortController) {
      this._abortController.abort();
    }
    this._finishOverlay();
  }

  _finishOverlay() {
    this._running = false;
    this._stopLiveTimer();
    this.elOverlay.classList.add('hidden');
    this._updateSubmitState();
  }
}
