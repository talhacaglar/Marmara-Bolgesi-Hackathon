/**
 * F6 (6 temel burun aracı), F7 (araca göre kamera) ve F11 (geri al / sıfırla) paneli.
 * Araç listesini SOZLESME.md Bölüm 4 / web/public/tools.json sözleşmesinden alır.
 */

function formatToolValue(value, unit) {
  const num = Number(value) || 0;
  const fixed = unit === "°" ? num.toFixed(1) : num.toFixed(1);
  const sign = num > 0 ? "+" : "";
  return unit === "°" ? `${sign}${fixed}°` : `${sign}${fixed} ${unit}`;
}

export class ToolsPanel {
  constructor(rootEl, { tools, onValuesChange, onToolFocus }) {
    this.root = rootEl;
    this.tools = tools;
    this.onValuesChange = onValuesChange;
    this.onToolFocus = onToolFocus;

    this.values = {};
    for (const t of tools) this.values[t.id] = 0;

    this.undoStack = [];
    this.pendingBeforeDrag = null;
    this.activeToolId = null;
    this.autoCamera = true;
    this.rowEls = new Map();

    this._render();
  }

  _render() {
    this.root.innerHTML = `
      <div class="tools-head">
        <h2>Burun araçları</h2>
        <label class="toggle-inline">
          <input type="checkbox" id="chk-auto-cam" checked />
          <span>Otomatik açı</span>
        </label>
      </div>
      <div class="tools-notice" id="tools-notice" hidden></div>
      <div class="slider-list" id="slider-list"></div>
      <div class="panel-actions">
        <button type="button" class="btn btn-secondary" id="btn-undo" disabled>Geri al</button>
        <button type="button" class="btn btn-ghost" id="btn-reset-tools" disabled>Sıfırla</button>
      </div>
    `;

    this.noticeEl = this.root.querySelector("#tools-notice");
    this.listEl = this.root.querySelector("#slider-list");
    this.undoBtn = this.root.querySelector("#btn-undo");
    this.resetBtn = this.root.querySelector("#btn-reset-tools");
    this.autoCamChk = this.root.querySelector("#chk-auto-cam");

    this.autoCamChk.addEventListener("change", () => {
      this.autoCamera = this.autoCamChk.checked;
    });
    this.undoBtn.addEventListener("click", () => this.undo());
    this.resetBtn.addEventListener("click", () => this.resetAll());

    this._buildSliders();
    this._syncButtons();
  }

  _buildSliders() {
    this.listEl.innerHTML = "";
    this.rowEls.clear();

    for (const tool of this.tools) {
      const row = document.createElement("div");
      row.className = "slider-row";
      row.dataset.toolId = tool.id;
      const inputId = `tool-range-${tool.id}`;

      row.innerHTML = `
        <div class="slider-top">
          <label for="${inputId}" class="slider-label">${tool.label}</label>
          <button type="button" class="slider-val mono" title="Sıfırlamak için tıkla">0.0 ${tool.unit}</button>
        </div>
        <input
          id="${inputId}"
          type="range"
          min="${tool.min}"
          max="${tool.max}"
          step="${tool.step}"
          value="0"
        />
        <div class="slider-bounds mono">
          <span>${tool.min > 0 ? "+" : ""}${tool.min}</span>
          <span>0</span>
          <span>${tool.max > 0 ? "+" : ""}${tool.max} ${tool.unit}</span>
        </div>
      `;

      const range = row.querySelector('input[type="range"]');
      const valBtn = row.querySelector(".slider-val");
      valBtn.textContent = formatToolValue(0, tool.unit);

      const focusTool = () => {
        const changed = this.activeToolId !== tool.id;
        this._setActiveRow(tool.id);
        if (changed && this.autoCamera && tool.view) {
          this.onToolFocus?.(tool);
        }
      };

      const startDrag = () => {
        if (!this.pendingBeforeDrag) {
          this.pendingBeforeDrag = { ...this.values };
        }
        focusTool();
      };

      const commitDrag = () => {
        if (this.pendingBeforeDrag) {
          const changed = Object.keys(this.values).some(
            (k) => this.values[k] !== this.pendingBeforeDrag[k]
          );
          if (changed) {
            this.undoStack.push(this.pendingBeforeDrag);
            if (this.undoStack.length > 40) this.undoStack.shift();
          }
          this.pendingBeforeDrag = null;
          this._syncButtons();
        }
      };

      range.addEventListener("pointerdown", startDrag);
      range.addEventListener("focus", focusTool);
      range.addEventListener("input", () => {
        focusTool();
        if (!this.pendingBeforeDrag) {
          this.pendingBeforeDrag = { ...this.values };
        }
        const v = Number(range.value);
        this.values[tool.id] = v;
        valBtn.textContent = formatToolValue(v, tool.unit);
        valBtn.classList.toggle("nonzero", Math.abs(v) > 1e-6);
        this._syncButtons();
        this.onValuesChange?.(this.getValues());
      });
      range.addEventListener("change", commitDrag);
      range.addEventListener("pointerup", commitDrag);

      // Değer etiketine tıklayınca yalnız bu aracı sıfırla
      valBtn.addEventListener("click", () => {
        if (Math.abs(this.values[tool.id]) < 1e-6) {
          focusTool();
          return;
        }
        this.undoStack.push({ ...this.values });
        this.values[tool.id] = 0;
        this._syncInputs();
        this.onValuesChange?.(this.getValues());
      });

      this.listEl.appendChild(row);
      this.rowEls.set(tool.id, { row, range, valBtn, tool });
    }
  }

  _setActiveRow(toolId) {
    this.activeToolId = toolId;
    for (const [id, item] of this.rowEls.entries()) {
      item.row.classList.toggle("active", id === toolId);
    }
  }

  setNotice(text = "") {
    if (!text) {
      this.noticeEl.hidden = true;
      this.noticeEl.textContent = "";
    } else {
      this.noticeEl.hidden = false;
      this.noticeEl.textContent = text;
    }
  }

  setTools(tools) {
    this.tools = tools;
    const prev = { ...this.values };
    this.values = {};
    for (const t of tools) {
      this.values[t.id] = prev[t.id] ?? 0;
    }
    this._buildSliders();
    this._syncInputs();
  }

  _syncInputs() {
    for (const [id, item] of this.rowEls.entries()) {
      const v = Number(this.values[id] ?? 0);
      item.range.value = String(v);
      item.valBtn.textContent = formatToolValue(v, item.tool.unit);
      item.valBtn.classList.toggle("nonzero", Math.abs(v) > 1e-6);
    }
    this._syncButtons();
  }

  _syncButtons() {
    const hasChanges = Object.values(this.values).some((v) => Math.abs(Number(v)) > 1e-6);
    this.undoBtn.disabled = this.undoStack.length === 0;
    this.resetBtn.disabled = !hasChanges;
  }

  undo() {
    if (this.undoStack.length === 0) return;
    const prev = this.undoStack.pop();
    this.values = { ...prev };
    this._syncInputs();
    this.onValuesChange?.(this.getValues());
  }

  resetAll() {
    const hasChanges = Object.values(this.values).some((v) => Math.abs(Number(v)) > 1e-6);
    if (!hasChanges) return;
    this.undoStack.push({ ...this.values });
    for (const t of this.tools) this.values[t.id] = 0;
    this._syncInputs();
    this.onValuesChange?.(this.getValues());
  }

  clearHistoryAndZero() {
    this.undoStack = [];
    this.pendingBeforeDrag = null;
    for (const t of this.tools) this.values[t.id] = 0;
    this._syncInputs();
  }

  getValues() {
    return { ...this.values };
  }

  getTools() {
    return this.tools;
  }
}
