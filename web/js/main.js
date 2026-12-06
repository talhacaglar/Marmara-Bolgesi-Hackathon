import { NoseViewer, CAMERA_PRESETS } from './viewer.js';
import { FlameDeformer } from './deformer.js';
import { HeatmapOverlay, MeasurementOverlay } from './overlays.js';
import { UploadController, formatDuration } from './upload.js';
import { exportSixViewSheet } from './sheet.js';
import { fetchArrayBuffer, fetchToolsSpec } from './api.js';
import {
  PRESET_INTENSITIES,
  RHINOPLASTY_PRESETS,
  formatPresetTooltip,
  resolvePresetValues,
} from './presets.js';

const MAX_HISTORY = 50;

class App {
  constructor() {
    this.viewer = null;
    this.deformer = new FlameDeformer();
    this.heatmap = null;
    this.measurements = null;
    this.upload = null;

    this.toolsSpec = null;
    this.values = {};
    this.history = [];
    this.historyIdx = -1;

    this.rawGlbBuffer = null;
    this.modelFilename = 'model.glb';
    this.session = {
      jobId: null,
      elapsedS: 0,
      level: 'L0',
      overlays: [],
      videoFrames: [],
      warnings: [],
    };

    this.ui = this._queryElements();
    this._sliderRefs = new Map();
    this._presetBtns = new Map();
    this._intensityBtns = new Map();
    this.activePresetId = null;
    this.presetIntensity = 'standard';
    this._animFrameId = 0;
    this._toastTimer = 0;

    this._init();
  }

  _queryElements() {
    return {
      uploadScreen: document.getElementById('uploadScreen'),
      workspaceScreen: document.getElementById('workspaceScreen'),
      viewportStage: document.getElementById('viewportStage'),
      canvas: document.getElementById('webglCanvas'),
      viewportStatus: document.getElementById('viewportStatus'),

      sessionMeta: document.getElementById('sessionMeta'),
      metaTimer: document.getElementById('metaTimer'),
      metaLevel: document.getElementById('metaLevel'),
      metaVideo: document.getElementById('metaVideo'),

      btnNewSession: document.getElementById('btnNewSession'),
      editHistoryGroup: document.getElementById('editHistoryGroup'),
      btnUndo: document.getElementById('btnUndo'),
      btnRedo: document.getElementById('btnRedo'),
      btnResetAll: document.getElementById('btnResetAll'),

      exportGroup: document.getElementById('exportGroup'),
      btnExportSheet: document.getElementById('btnExportSheet'),
      btnExportBundle: document.getElementById('btnExportBundle'),
      exportDropdown: document.getElementById('exportDropdown'),
      btnDownloadBoth: document.getElementById('btnDownloadBoth'),
      btnDownloadGlb: document.getElementById('btnDownloadGlb'),
      btnDownloadJson: document.getElementById('btnDownloadJson'),
      btnDownloadSheetMenu: document.getElementById('btnDownloadSheetMenu'),

      warningBanner: document.getElementById('warningBanner'),
      warningBannerList: document.getElementById('warningBannerList'),
      btnDismissWarnings: document.getElementById('btnDismissWarnings'),

      badgeBefore: document.getElementById('badgeBefore'),
      badgeAfter: document.getElementById('badgeAfter'),
      splitDivider: document.getElementById('splitDivider'),
      curtainHandle: document.getElementById('curtainHandle'),

      measurementLabelsLayer: document.getElementById('measurementLabelsLayer'),
      measurementCard: document.getElementById('measurementCard'),
      metricsTableBody: document.getElementById('metricsTableBody'),
      heatmapLegend: document.getElementById('heatmapLegend'),

      camBtns: Array.from(document.querySelectorAll('.cam-btn')),
      modeBtns: Array.from(document.querySelectorAll('.mode-btn')),
      toggleMeasurements: document.getElementById('toggleMeasurements'),
      toggleHeatmap: document.getElementById('toggleHeatmap'),
      toggleLighting: document.getElementById('toggleLighting'),
      btnPhotoVerify: document.getElementById('btnPhotoVerify'),

      chkAutoCamera: document.getElementById('chkAutoCamera'),
      toolsStatusText: document.getElementById('toolsStatusText'),
      presetsSection: document.getElementById('presetsSection'),
      presetIntensityGroup: document.getElementById('presetIntensityGroup'),
      procedurePresetsGrid: document.getElementById('procedurePresetsGrid'),
      profilePresetsGrid: document.getElementById('profilePresetsGrid'),
      activePresetInfo: document.getElementById('activePresetInfo'),
      coreToolsList: document.getElementById('coreToolsList'),
      extraToolsDetails: document.getElementById('extraToolsDetails'),
      extraToolsCount: document.getElementById('extraToolsCount'),
      extraToolsList: document.getElementById('extraToolsList'),
      activeEditsCount: document.getElementById('activeEditsCount'),
      deformTiming: document.getElementById('deformTiming'),

      videoEvidenceSection: document.getElementById('videoEvidenceSection'),
      videoFramesStrip: document.getElementById('videoFramesStrip'),

      verifyModal: document.getElementById('verifyModal'),
      verifyTabs: document.getElementById('verifyTabs'),
      verifyImage: document.getElementById('verifyImage'),
      btnCloseVerify: document.getElementById('btnCloseVerify'),

      toast: document.getElementById('toast'),
    };
  }

  async _init() {
    this.upload = new UploadController({
      onJobReady: (payload) => this._handleJobReady(payload),
      onLocalGlbSelected: (file) => this._handleLocalGlb(file),
      onError: (msg) => this.showToast(msg),
    });

    this._bindWorkspaceEvents();
    this._bindCurtainDrag();
    this._bindKeyboardShortcuts();

    // Preload tools.json if available
    this.toolsSpec = await fetchToolsSpec();
    if (this.toolsSpec) {
      this.deformer.setSpec(this.toolsSpec);
      this._buildToolSliders();
    } else {
      this._renderMissingToolsNotice();
    }

    // Optional URL query auto-load (e.g. ?glb=/api/jobs/123/model.glb or ?job=123)
    const params = new URLSearchParams(window.location.search);
    const glbParam = params.get('glb');
    if (glbParam) {
      try {
        const buf = await fetchArrayBuffer(glbParam);
        this._openWorkspaceWithBuffer(buf, glbParam.split('/').pop() || 'model.glb');
      } catch (err) {
        this.showToast(`Model yüklenemedi: ${err.message}`);
      }
    }
  }

  _ensureViewerInitialized() {
    if (this.viewer) return;
    this.viewer = new NoseViewer(this.ui.canvas, this.ui.viewportStage);
    this.heatmap = new HeatmapOverlay(this.viewer);
    this.measurements = new MeasurementOverlay(this.viewer, this.ui.measurementLabelsLayer);

    this.viewer.onResize = (w, h) => {
      if (this.measurements) {
        this.measurements.updateResolution(w, h);
      }
    };
    this.viewer.onAfterRender = (camera, mode, w, h) => {
      if (this.measurements) {
        this.measurements.updateProjectedLabels(camera, mode, w, h);
      }
    };
  }

  _bindWorkspaceEvents() {
    this.ui.btnNewSession.addEventListener('click', () => {
      this.ui.workspaceScreen.classList.add('hidden');
      this.ui.uploadScreen.classList.remove('hidden');
      this.ui.btnNewSession.classList.add('hidden');
      this.ui.editHistoryGroup.classList.add('hidden');
      this.ui.exportGroup.classList.add('hidden');
      this.ui.sessionMeta.classList.add('hidden');
    });

    this.ui.btnDismissWarnings.addEventListener('click', () => {
      this.ui.warningBanner.classList.add('hidden');
    });

    // 6 Standard Cameras
    for (const btn of this.ui.camBtns) {
      btn.addEventListener('click', () => {
        const viewId = btn.dataset.view;
        this._setCameraView(viewId);
      });
    }

    // Comparison Modes
    for (const btn of this.ui.modeBtns) {
      btn.addEventListener('click', () => {
        this._setComparisonMode(btn.dataset.mode);
      });
    }

    // Overlays & Lighting
    this.ui.toggleMeasurements.addEventListener('click', () => {
      const next = !this.measurements?.visible;
      this._setMeasurementsVisible(next);
    });

    this.ui.toggleHeatmap.addEventListener('click', () => {
      const next = !this.heatmap?.visible;
      this._setHeatmapVisible(next);
    });

    this.ui.toggleLighting.addEventListener('click', () => {
      if (!this.viewer) return;
      const next = this.viewer.lightingMode === 'natural' ? 'studio' : 'natural';
      this.viewer.setLightingMode(next);
      this.ui.toggleLighting.textContent = next === 'natural' ? 'Işık: Doğal' : 'Işık: Stüdyo';
      this.ui.toggleLighting.classList.toggle('active', next === 'studio');
      this.ui.toggleLighting.setAttribute('aria-pressed', String(next === 'studio'));
    });

    // Undo / Redo / Reset
    this.ui.btnUndo.addEventListener('click', () => this._undo());
    this.ui.btnRedo.addEventListener('click', () => this._redo());
    this.ui.btnResetAll.addEventListener('click', () => this._resetAllTools());

    // Export dropdown & buttons
    this.ui.btnExportBundle.addEventListener('click', (e) => {
      e.stopPropagation();
      this.ui.exportDropdown.classList.toggle('hidden');
    });
    document.addEventListener('click', () => {
      this.ui.exportDropdown.classList.add('hidden');
    });

    this.ui.btnDownloadBoth.addEventListener('click', () => {
      this._downloadGlb();
      setTimeout(() => this._downloadChangesJson(), 180);
      this.showToast('model.glb ve değişiklikler.json indiriliyor');
    });
    this.ui.btnDownloadGlb.addEventListener('click', () => this._downloadGlb());
    this.ui.btnDownloadJson.addEventListener('click', () => this._downloadChangesJson());

    const runSheetExport = async () => {
      if (!this.viewer) return;
      this.showToast('6 görünümlük pafta oluşturuluyor…');
      await exportSixViewSheet({
        viewer: this.viewer,
        toolsSpec: this.toolsSpec,
        values: this.values,
        baseMetrics: this.deformer.baseMetrics,
        curMetrics: this.deformer.curMetrics,
        elapsedS: this.session.elapsedS,
        level: this.session.level,
      });
      this.showToast('Pafta (PNG) indirildi');
    };
    this.ui.btnExportSheet.addEventListener('click', runSheetExport);
    this.ui.btnDownloadSheetMenu.addEventListener('click', runSheetExport);

    // Photo Verification Modal
    this.ui.btnPhotoVerify.addEventListener('click', () => this._openVerifyModal());
    this.ui.btnCloseVerify.addEventListener('click', () => {
      this.ui.verifyModal.classList.add('hidden');
    });
    this.ui.verifyModal.addEventListener('click', (e) => {
      if (e.target === this.ui.verifyModal) {
        this.ui.verifyModal.classList.add('hidden');
      }
    });
  }

  _bindCurtainDrag() {
    const handle = this.ui.curtainHandle;
    let dragging = false;

    const updateFromClientX = (clientX) => {
      const rect = this.ui.viewportStage.getBoundingClientRect();
      const ratio = Math.min(0.96, Math.max(0.04, (clientX - rect.left) / rect.width));
      this._applyCurtainRatio(ratio);
    };

    handle.addEventListener('pointerdown', (e) => {
      e.preventDefault();
      e.stopPropagation();
      dragging = true;
      handle.setPointerCapture(e.pointerId);
      if (this.viewer) this.viewer.setControlsEnabled(false);
      updateFromClientX(e.clientX);
    });

    handle.addEventListener('pointermove', (e) => {
      if (!dragging) return;
      updateFromClientX(e.clientX);
    });

    const stopDrag = (e) => {
      if (!dragging) return;
      dragging = false;
      try {
        handle.releasePointerCapture(e.pointerId);
      } catch {
        // ignore
      }
      if (this.viewer) this.viewer.setControlsEnabled(true);
    };
    handle.addEventListener('pointerup', stopDrag);
    handle.addEventListener('pointercancel', stopDrag);

    // Keyboard support for curtain slider
    handle.addEventListener('keydown', (e) => {
      if (!this.viewer || this.viewer.mode !== 'curtain') return;
      if (e.key === 'ArrowLeft') {
        e.preventDefault();
        this._applyCurtainRatio(this.viewer.curtainRatio - 0.03);
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        this._applyCurtainRatio(this.viewer.curtainRatio + 0.03);
      }
    });
  }

  _applyCurtainRatio(ratio) {
    const clamped = Math.min(0.96, Math.max(0.04, ratio));
    if (this.viewer) this.viewer.setCurtainRatio(clamped);
    const pct = (clamped * 100).toFixed(2);
    this.ui.curtainHandle.style.left = `${pct}%`;
    this.ui.curtainHandle.setAttribute('aria-valuenow', String(Math.round(clamped * 100)));
    this.ui.badgeBefore.style.opacity = clamped < 0.14 ? '0.25' : '1';
    this.ui.badgeAfter.style.opacity = clamped > 0.86 ? '0.25' : '1';
  }

  _bindKeyboardShortcuts() {
    window.addEventListener('keydown', (e) => {
      if (this.ui.workspaceScreen.classList.contains('hidden')) return;
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
        e.preventDefault();
        if (e.shiftKey) this._redo();
        else this._undo();
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'y') {
        e.preventDefault();
        this._redo();
      } else if (e.key === 'Escape') {
        this.ui.verifyModal.classList.add('hidden');
        this.ui.exportDropdown.classList.add('hidden');
      }
    });
  }

  async _handleJobReady({ jobId, jobData, elapsedS, warnings }) {
    this.session = {
      jobId,
      elapsedS,
      level: jobData.level || 'L0',
      overlays: Array.isArray(jobData.overlays) ? jobData.overlays : [],
      videoFrames: Array.isArray(jobData.video_frames) ? jobData.video_frames : [],
      warnings: warnings || [],
    };

    const glbUrl = jobData.glb_url || `/api/jobs/${encodeURIComponent(jobId)}/model.glb`;
    const buf = await fetchArrayBuffer(glbUrl);

    // Refresh tools.json in case backend/Enes published it after page load
    if (!this.toolsSpec) {
      this.toolsSpec = await fetchToolsSpec();
      if (this.toolsSpec) {
        this.deformer.setSpec(this.toolsSpec);
        this._buildToolSliders();
      }
    }

    await this._openWorkspaceWithBuffer(buf, 'model.glb');
    this._renderWarningsBanner(this.session.warnings);
    this._renderSessionMeta();
  }

  async _handleLocalGlb(file) {
    try {
      const buf = await file.arrayBuffer();
      this.session = {
        jobId: null,
        elapsedS: 0,
        level: 'Yerel',
        overlays: [],
        videoFrames: [],
        warnings: [],
      };
      if (!this.toolsSpec) {
        this.toolsSpec = await fetchToolsSpec();
        if (this.toolsSpec) {
          this.deformer.setSpec(this.toolsSpec);
          this._buildToolSliders();
        }
      }
      await this._openWorkspaceWithBuffer(buf, file.name || 'model.glb');
      this._renderWarningsBanner([]);
      this._renderSessionMeta();
      this.showToast(`${file.name} yüklendi`);
    } catch (err) {
      this.showToast(`GLB yüklenemedi: ${err.message}`);
    }
  }

  async _openWorkspaceWithBuffer(arrayBuffer, filename) {
    // Keep pristine raw copy of unedited GLB for lossless competition export
    this.rawGlbBuffer = arrayBuffer.slice(0);
    this.modelFilename = filename;

    this.ui.uploadScreen.classList.add('hidden');
    this.ui.workspaceScreen.classList.remove('hidden');
    this.ui.btnNewSession.classList.remove('hidden');
    this.ui.editHistoryGroup.classList.remove('hidden');
    this.ui.exportGroup.classList.remove('hidden');
    this.ui.sessionMeta.classList.remove('hidden');

    this._ensureViewerInitialized();
    this.viewer.resize();

    this.ui.viewportStatus.textContent = '3D model hazırlanıyor…';
    this.ui.viewportStatus.classList.remove('hidden');

    const info = await this.viewer.loadGlbBuffer(arrayBuffer);
    this.ui.viewportStatus.classList.add('hidden');

    this.deformer.attachMeshes(info.beforeMesh, info.afterMesh, {
      metersToMesh: info.metersToMesh,
      meshToMeters: info.meshToMeters,
    });
    this.heatmap.attach(info.afterMesh, this.deformer.deltaMmPerGlbVert);
    this.measurements.attachDeformer(this.deformer);

    this._resetStateToZero();
    this._setComparisonMode('side-by-side');
    this._setCameraView('front', false);
    this._updateMetricsTable();
  }

  _renderSessionMeta() {
    this.ui.metaTimer.textContent = formatDuration(this.session.elapsedS);
    this.ui.metaLevel.textContent = this.session.level || 'L0';

    const hasVideo = this.session.videoFrames.length > 0;
    this.ui.metaVideo.classList.toggle('hidden', !hasVideo);
    if (hasVideo) {
      this.ui.metaVideo.textContent = `Video · ${this.session.videoFrames.length} kare`;
      this.ui.videoFramesStrip.innerHTML = '';
      for (const src of this.session.videoFrames) {
        const img = document.createElement('img');
        img.src = src;
        img.alt = 'Video karesi';
        img.loading = 'lazy';
        this.ui.videoFramesStrip.appendChild(img);
      }
      this.ui.videoEvidenceSection.classList.remove('hidden');
    } else {
      this.ui.videoEvidenceSection.classList.add('hidden');
    }

    const hasOverlays = this.session.overlays.length > 0;
    this.ui.btnPhotoVerify.classList.toggle('hidden', !hasOverlays);
  }

  _renderWarningsBanner(warnings) {
    const nonBlocking = (warnings || []).filter((w) => !w.blocking);
    if (nonBlocking.length === 0) {
      this.ui.warningBanner.classList.add('hidden');
      return;
    }
    this.ui.warningBannerList.innerHTML = nonBlocking
      .map((w) => `<span>• ${w.message}</span>`)
      .join('');
    this.ui.warningBanner.classList.remove('hidden');
  }

  _setCameraView(viewId, animate = true) {
    if (!this.viewer) return;
    this.viewer.setCameraPreset(viewId, animate);
    for (const btn of this.ui.camBtns) {
      btn.classList.toggle('active', btn.dataset.view === viewId);
    }
  }

  _setComparisonMode(mode) {
    if (!this.viewer) return;
    this.viewer.setComparisonMode(mode);

    for (const btn of this.ui.modeBtns) {
      btn.classList.toggle('active', btn.dataset.mode === mode);
    }

    const isSplit = mode === 'side-by-side';
    const isCurtain = mode === 'curtain';

    this.ui.badgeBefore.classList.toggle('hidden', mode === 'single');
    this.ui.badgeAfter.classList.toggle('hidden', mode === 'single');
    this.ui.badgeBefore.style.opacity = '1';
    this.ui.badgeAfter.style.opacity = '1';

    this.ui.splitDivider.classList.toggle('hidden', !isSplit);
    this.ui.curtainHandle.classList.toggle('hidden', !isCurtain);
    if (isCurtain) {
      this._applyCurtainRatio(this.viewer.curtainRatio);
    }
  }

  _setMeasurementsVisible(visible) {
    if (!this.measurements) return;
    this.measurements.setVisible(visible);
    this.ui.toggleMeasurements.classList.toggle('active', visible);
    this.ui.toggleMeasurements.setAttribute('aria-pressed', String(visible));
    this.ui.measurementCard.classList.toggle('hidden', !visible);
    if (visible) this._updateMetricsTable();
  }

  _setHeatmapVisible(visible) {
    if (!this.heatmap) return;
    this.heatmap.setVisible(visible);
    this.ui.toggleHeatmap.classList.toggle('active', visible);
    this.ui.toggleHeatmap.setAttribute('aria-pressed', String(visible));
    this.ui.heatmapLegend.classList.toggle('hidden', !visible);
  }

  _renderMissingToolsNotice() {
    if (this.ui.presetsSection) {
      this.ui.presetsSection.classList.add('hidden');
    }
    this.ui.coreToolsList.innerHTML = `
      <div class="tools-empty-notice">
        <strong>tools.json bekleniyor</strong><br />
        Burun araçları tanımları (<code>/tools.json</code>) yüklendiğinde kaydırıcılar burada görünecektir.
      </div>
    `;
    this.ui.extraToolsDetails.classList.add('hidden');
  }

  _getIntensityScale() {
    const found = PRESET_INTENSITIES.find((x) => x.id === this.presetIntensity);
    return found ? found.scale : 1.0;
  }

  _buildPresetButtons() {
    if (!this.ui.presetsSection || !this.ui.procedurePresetsGrid || !this.ui.profilePresetsGrid) return;
    this.ui.presetsSection.classList.remove('hidden');
    this._presetBtns.clear();
    this._intensityBtns.clear();
    this.ui.presetIntensityGroup.innerHTML = '';
    this.ui.procedurePresetsGrid.innerHTML = '';
    this.ui.profilePresetsGrid.innerHTML = '';

    for (const item of PRESET_INTENSITIES) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'intensity-btn';
      btn.textContent = item.label;
      btn.dataset.intensity = item.id;
      btn.classList.toggle('active', item.id === this.presetIntensity);
      btn.setAttribute('aria-pressed', String(item.id === this.presetIntensity));
      btn.addEventListener('click', () => {
        if (this.presetIntensity === item.id) return;
        this.presetIntensity = item.id;
        for (const [id, b] of this._intensityBtns.entries()) {
          const isAct = id === item.id;
          b.classList.toggle('active', isAct);
          b.setAttribute('aria-pressed', String(isAct));
        }
        this._refreshPresetTooltips();
        if (this.activePresetId) {
          this._applyPreset(this.activePresetId, { forceApply: true });
        }
      });
      this.ui.presetIntensityGroup.appendChild(btn);
      this._intensityBtns.set(item.id, btn);
    }

    for (const preset of RHINOPLASTY_PRESETS) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'preset-btn';
      btn.dataset.presetId = preset.id;
      btn.setAttribute('aria-pressed', 'false');
      btn.innerHTML = `
        <span class="preset-btn-name">${preset.name}</span>
        <span class="preset-btn-sub">${preset.subtitle}</span>
      `;
      btn.addEventListener('click', () => this._applyPreset(preset.id));
      const container =
        preset.group === 'procedure' ? this.ui.procedurePresetsGrid : this.ui.profilePresetsGrid;
      container.appendChild(btn);
      this._presetBtns.set(preset.id, { preset, btn });
    }

    this._refreshPresetTooltips();
    this._syncPresetActiveUI();
  }

  _refreshPresetTooltips() {
    if (!this.toolsSpec) return;
    const scale = this._getIntensityScale();
    for (const { preset, btn } of this._presetBtns.values()) {
      btn.title = formatPresetTooltip(preset, this.toolsSpec, scale);
    }
  }

  _syncPresetActiveUI() {
    for (const [id, { btn }] of this._presetBtns.entries()) {
      const isAct = id === this.activePresetId;
      btn.classList.toggle('active', isAct);
      btn.setAttribute('aria-pressed', String(isAct));
    }
    if (!this.ui.activePresetInfo) return;
    if (!this.activePresetId) {
      this.ui.activePresetInfo.classList.add('hidden');
      this.ui.activePresetInfo.innerHTML = '';
      return;
    }
    const entry = this._presetBtns.get(this.activePresetId);
    if (!entry) {
      this.ui.activePresetInfo.classList.add('hidden');
      return;
    }
    const intensityObj = PRESET_INTENSITIES.find((x) => x.id === this.presetIntensity);
    const intensityLabel = intensityObj ? intensityObj.label : 'Standart';
    this.ui.activePresetInfo.innerHTML = `<strong>${entry.preset.name} (${intensityLabel}):</strong> ${entry.preset.description}`;
    this.ui.activePresetInfo.classList.remove('hidden');
  }

  _detectMatchingPreset() {
    if (!this.toolsSpec) return null;
    const scale = this._getIntensityScale();
    for (const preset of RHINOPLASTY_PRESETS) {
      const target = resolvePresetValues(preset, this.toolsSpec, scale);
      let allMatch = true;
      for (const [id, tv] of Object.entries(target)) {
        const cur = Number(this.values[id]) || 0;
        if (Math.abs(cur - tv) > 1e-3) {
          allMatch = false;
          break;
        }
      }
      if (allMatch) return preset.id;
    }
    return null;
  }

  _cancelPresetAnimation() {
    if (this._animFrameId) {
      cancelAnimationFrame(this._animFrameId);
      this._animFrameId = 0;
    }
  }

  _animateValuesTo(targetValues, onComplete) {
    this._cancelPresetAnimation();
    const startValues = { ...this.values };
    const keys = new Set([...Object.keys(startValues), ...Object.keys(targetValues)]);
    const durationMs = 240;
    const t0 = performance.now();

    const step = (now) => {
      const rawT = Math.min(1, (now - t0) / durationMs);
      // Smooth ease-out cubic
      const k = 1 - Math.pow(1 - rawT, 3);
      for (const id of keys) {
        const a = Number(startValues[id]) || 0;
        const b = Number(targetValues[id]) || 0;
        this.values[id] = rawT >= 1 ? b : a + (b - a) * k;
      }
      this._syncAllSlidersUI();
      this._applyDeformation();

      if (rawT < 1) {
        this._animFrameId = requestAnimationFrame(step);
      } else {
        this._animFrameId = 0;
        if (onComplete) onComplete();
      }
    };

    this._animFrameId = requestAnimationFrame(step);
  }

  _applyPreset(presetId, { forceApply = false } = {}) {
    if (!this.toolsSpec) return;
    const entry = this._presetBtns.get(presetId);
    if (!entry) return;

    // Clicking an already-active preset smoothly reverts back to natural original nose
    if (!forceApply && this.activePresetId === presetId) {
      const zeros = {};
      for (const [id] of this._sliderRefs.entries()) zeros[id] = 0;
      this.activePresetId = null;
      this._syncPresetActiveUI();
      this._animateValuesTo(zeros, () => {
        this._pushHistorySnapshot();
      });
      this.showToast('Orijinal burun formuna dönüldü');
      return;
    }

    const { preset } = entry;
    const scale = this._getIntensityScale();
    const targetValues = resolvePresetValues(preset, this.toolsSpec, scale);

    if (this.ui.chkAutoCamera.checked && preset.view && this.viewer) {
      const targetView = preset.view;
      const keepContralateral =
        (targetView === 'right90' && this.viewer.activeView === 'left90') ||
        (targetView === 'left90' && this.viewer.activeView === 'right90');
      if (!keepContralateral && CAMERA_PRESETS[targetView]) {
        this._setCameraView(targetView, true);
      }
    }

    this.activePresetId = preset.id;
    this._syncPresetActiveUI();
    this._animateValuesTo(targetValues, () => {
      this._pushHistorySnapshot();
    });
    const intensityObj = PRESET_INTENSITIES.find((x) => x.id === this.presetIntensity);
    const tag = intensityObj && intensityObj.id !== 'standard' ? ` (${intensityObj.label})` : '';
    this.showToast(`${preset.name}${tag} uygulandı`);
  }

  _formatSliderValue(val, unit) {
    const rounded = Math.abs(val) < 1e-6 ? 0 : val;
    const sign = rounded > 0 ? '+' : '';
    if (unit === 'deg') return `${sign}${rounded.toFixed(1)}°`;
    if (unit === '%') return `${Math.round(rounded)}%`;
    return `${sign}${rounded.toFixed(1)} ${unit}`;
  }

  _buildToolSliders() {
    this._sliderRefs.clear();
    this.ui.coreToolsList.innerHTML = '';
    this.ui.extraToolsList.innerHTML = '';

    const tools = [...(this.toolsSpec?.tools || [])].sort(
      (a, b) => (a.order ?? 999) - (b.order ?? 999),
    );
    const core = tools.filter((t) => t.level !== 'ek');
    const extra = tools.filter((t) => t.level === 'ek');

    this.ui.extraToolsCount.textContent = String(extra.length);
    this.ui.extraToolsDetails.classList.toggle('hidden', extra.length === 0);

    const mountTool = (tool, container) => {
      const min = Number(tool.min ?? -4);
      const max = Number(tool.max ?? 4);
      const step = Number(tool.step ?? 0.1);
      const unit = tool.unit || 'mm';

      const card = document.createElement('div');
      card.className = 'tool-card';

      const zeroPct = min < 0 && max > 0 ? ((0 - min) / (max - min)) * 100 : null;

      card.innerHTML = `
        <div class="tool-row-top">
          <span class="tool-label">${tool.label || tool.id}</span>
          <div class="tool-value-group">
            <span class="tool-value">${this._formatSliderValue(0, unit)}</span>
            <button class="tool-reset-dot" type="button" title="Sıfırla" aria-label="${tool.label} sıfırla">×</button>
          </div>
        </div>
        <div class="slider-wrap">
          ${zeroPct !== null ? `<div class="slider-zero-tick" style="left:${zeroPct.toFixed(2)}%"></div>` : ''}
          <input class="tool-slider" type="range" min="${min}" max="${max}" step="${step}" value="0" aria-label="${tool.label}" />
        </div>
        <div class="tool-range-bounds mono">
          <span>${min > 0 ? '+' : ''}${min}${unit === 'deg' ? '°' : unit === '%' ? '%' : ''}</span>
          <span>${max > 0 ? '+' : ''}${max}${unit === 'deg' ? '°' : unit === '%' ? '%' : ''}</span>
        </div>
      `;

      const slider = card.querySelector('.tool-slider');
      const valEl = card.querySelector('.tool-value');
      const resetDot = card.querySelector('.tool-reset-dot');

      const focusCameraForTool = () => {
        if (!this.ui.chkAutoCamera.checked || !tool.view || !this.viewer) return;
        const target = tool.view;
        // If user is already inspecting the contralateral profile, keep it
        if (
          (target === 'right90' && this.viewer.activeView === 'left90') ||
          (target === 'left90' && this.viewer.activeView === 'right90')
        ) {
          return;
        }
        if (CAMERA_PRESETS[target]) {
          this._setCameraView(target, true);
        }
      };

      slider.addEventListener('pointerdown', focusCameraForTool);
      slider.addEventListener('focus', focusCameraForTool);

      slider.addEventListener('input', () => {
        this._cancelPresetAnimation();
        const num = parseFloat(slider.value) || 0;
        this.values[tool.id] = num;
        this._syncSingleSliderUI(tool.id, num);
        this._applyDeformation();
        this.activePresetId = this._detectMatchingPreset();
        this._syncPresetActiveUI();
      });

      slider.addEventListener('change', () => {
        this._pushHistorySnapshot();
      });

      resetDot.addEventListener('click', () => {
        this._cancelPresetAnimation();
        this.values[tool.id] = 0;
        this._syncSingleSliderUI(tool.id, 0);
        this._applyDeformation();
        this.activePresetId = this._detectMatchingPreset();
        this._syncPresetActiveUI();
        this._pushHistorySnapshot();
      });

      container.appendChild(card);
      this._sliderRefs.set(tool.id, { tool, card, slider, valEl });
    };

    for (const t of core) mountTool(t, this.ui.coreToolsList);
    for (const t of extra) mountTool(t, this.ui.extraToolsList);
    this._buildPresetButtons();
    this._resetStateToZero();
  }

  _syncSingleSliderUI(toolId, value) {
    const ref = this._sliderRefs.get(toolId);
    if (!ref) return;
    ref.slider.value = String(value);
    ref.valEl.textContent = this._formatSliderValue(value, ref.tool.unit || 'mm');
    ref.card.classList.toggle('modified', Math.abs(value) > 1e-6);
  }

  _syncAllSlidersUI() {
    for (const [id] of this._sliderRefs.entries()) {
      this._syncSingleSliderUI(id, Number(this.values[id]) || 0);
    }
  }

  _applyDeformation() {
    const res = this.deformer.applyValues(this.values);
    if (this.heatmap) this.heatmap.update();
    if (this.measurements) this.measurements.refreshGeometry();
    this._updateMetricsTable();

    const activeCount = Object.values(this.values).filter((v) => Math.abs(v) > 1e-6).length;
    this.ui.activeEditsCount.textContent = `${activeCount} aktif değişiklik`;
    this.ui.btnResetAll.disabled = activeCount === 0;
    if (res && typeof res.elapsedMs === 'number') {
      this.ui.deformTiming.textContent = `${res.elapsedMs.toFixed(2)} ms`;
    }
  }

  _resetStateToZero() {
    this._cancelPresetAnimation();
    this.activePresetId = null;
    this.values = {};
    for (const [id] of this._sliderRefs.entries()) {
      this.values[id] = 0;
    }
    this._syncAllSlidersUI();
    this._syncPresetActiveUI();
    this._applyDeformation();
    this.history = [{ ...this.values }];
    this.historyIdx = 0;
    this._updateHistoryButtons();
  }

  _pushHistorySnapshot() {
    const snap = { ...this.values };
    const current = this.history[this.historyIdx];
    if (current && JSON.stringify(current) === JSON.stringify(snap)) return;

    this.history = this.history.slice(0, this.historyIdx + 1);
    this.history.push(snap);
    if (this.history.length > MAX_HISTORY) {
      this.history.shift();
    }
    this.historyIdx = this.history.length - 1;
    this._updateHistoryButtons();
  }

  _undo() {
    if (this.historyIdx <= 0) return;
    this._cancelPresetAnimation();
    this.historyIdx -= 1;
    this.values = { ...this.history[this.historyIdx] };
    this._syncAllSlidersUI();
    this._applyDeformation();
    this.activePresetId = this._detectMatchingPreset();
    this._syncPresetActiveUI();
    this._updateHistoryButtons();
  }

  _redo() {
    if (this.historyIdx >= this.history.length - 1) return;
    this._cancelPresetAnimation();
    this.historyIdx += 1;
    this.values = { ...this.history[this.historyIdx] };
    this._syncAllSlidersUI();
    this._applyDeformation();
    this.activePresetId = this._detectMatchingPreset();
    this._syncPresetActiveUI();
    this._updateHistoryButtons();
  }

  _resetAllTools() {
    const anyModified = Object.values(this.values).some((v) => Math.abs(v) > 1e-6);
    if (!anyModified) return;
    this._cancelPresetAnimation();
    this.activePresetId = null;
    for (const id of Object.keys(this.values)) {
      this.values[id] = 0;
    }
    this._syncAllSlidersUI();
    this._syncPresetActiveUI();
    this._applyDeformation();
    this._pushHistorySnapshot();
    this.showToast('Tüm burun araçları sıfırlandı');
  }

  _updateHistoryButtons() {
    this.ui.btnUndo.disabled = this.historyIdx <= 0;
    this.ui.btnRedo.disabled = this.historyIdx >= this.history.length - 1;
    const anyModified = Object.values(this.values).some((v) => Math.abs(v) > 1e-6);
    this.ui.btnResetAll.disabled = !anyModified;
  }

  _updateMetricsTable() {
    const base = this.deformer.baseMetrics;
    const cur = this.deformer.curMetrics;
    if (!base || !cur) {
      this.ui.metricsTableBody.innerHTML =
        '<tr><td colspan="4" style="color:var(--text-dim)">tools.json landmarks bilgisi bekleniyor</td></tr>';
      return;
    }

    const fmtDelta = (d, digits, suffix) => {
      if (Math.abs(d) < 1e-3) return `0${suffix}`;
      const cls = d > 0 ? 'metric-delta-pos' : 'metric-delta-neg';
      return `<span class="${cls}">${d > 0 ? '+' : ''}${d.toFixed(digits)}${suffix}</span>`;
    };

    const rows = [];
    if (base.lengthMm != null && cur.lengthMm != null) {
      rows.push([
        'Uzunluk (N–Prn)',
        `${base.lengthMm.toFixed(1)} mm`,
        `${cur.lengthMm.toFixed(1)} mm`,
        fmtDelta(cur.lengthMm - base.lengthMm, 1, ' mm'),
      ]);
    }
    if (base.goodeRatio != null && cur.goodeRatio != null) {
      rows.push([
        'Goode Oranı',
        base.goodeRatio.toFixed(2),
        cur.goodeRatio.toFixed(2),
        fmtDelta(cur.goodeRatio - base.goodeRatio, 2, ''),
      ]);
    }
    if (base.nasofrontalDeg != null && cur.nasofrontalDeg != null) {
      rows.push([
        'Nazofrontal',
        `${base.nasofrontalDeg.toFixed(1)}°`,
        `${cur.nasofrontalDeg.toFixed(1)}°`,
        fmtDelta(cur.nasofrontalDeg - base.nasofrontalDeg, 1, '°'),
      ]);
    }
    if (base.nasolabialDeg != null && cur.nasolabialDeg != null) {
      rows.push([
        'Nazolabial',
        `${base.nasolabialDeg.toFixed(1)}°`,
        `${cur.nasolabialDeg.toFixed(1)}°`,
        fmtDelta(cur.nasolabialDeg - base.nasolabialDeg, 1, '°'),
      ]);
    }

    this.ui.metricsTableBody.innerHTML = rows
      .map(([name, b, c, d]) => `<tr><td>${name}</td><td>${b}</td><td>${c}</td><td>${d}</td></tr>`)
      .join('');
  }

  _downloadGlb() {
    if (!this.rawGlbBuffer) {
      this.showToast('İndirilecek GLB modeli yok');
      return;
    }
    const blob = new Blob([this.rawGlbBuffer], { type: 'model/gltf-binary' });
    this._triggerDownload(blob, this.modelFilename || 'model.glb');
  }

  _buildChangesJsonPayload() {
    const tools = [...(this.toolsSpec?.tools || [])].sort(
      (a, b) => (a.order ?? 999) - (b.order ?? 999),
    );
    return {
      version: 1,
      model: this.modelFilename || 'model.glb',
      created_at: new Date().toISOString(),
      tools: tools.map((t) => ({
        id: t.id,
        label: t.label,
        unit: t.unit,
        value: Number((Number(this.values[t.id]) || 0).toFixed(3)),
      })),
      order: ['linear', 'rotation', 'deviation'],
      video: {
        used: this.session.videoFrames.length > 0,
        frames: this.session.videoFrames.length,
      },
    };
  }

  _downloadChangesJson() {
    const payload = this._buildChangesJsonPayload();
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    this._triggerDownload(blob, 'degisiklikler.json');
  }

  _triggerDownload(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  _openVerifyModal() {
    const overlays = this.session.overlays || [];
    if (overlays.length === 0) return;

    this.ui.verifyTabs.innerHTML = '';
    const selectOverlay = (url, activeBtn) => {
      this.ui.verifyImage.src = url;
      for (const b of this.ui.verifyTabs.querySelectorAll('button')) {
        b.classList.toggle('active', b === activeBtn);
      }
    };

    overlays.forEach((url, idx) => {
      const name = url.split('/').pop().replace(/^overlay_/, '').replace(/\.[^.]+$/, '');
      const label = CAMERA_PRESETS[name]?.label || name;
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'cam-btn';
      btn.textContent = label;
      btn.addEventListener('click', () => selectOverlay(url, btn));
      this.ui.verifyTabs.appendChild(btn);
      if (idx === 0) selectOverlay(url, btn);
    });

    this.ui.verifyModal.classList.remove('hidden');
  }

  showToast(message) {
    this.ui.toast.textContent = message;
    this.ui.toast.classList.remove('hidden');
    clearTimeout(this._toastTimer);
    this._toastTimer = setTimeout(() => {
      this.ui.toast.classList.add('hidden');
    }, 3000);
  }
}

window.__noseApp = new App();
