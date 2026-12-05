import "./noseTools.css";
import { VIEW_BY_ID } from "../viewer/views.js";
import { deformPositions, prepareDeformations } from "./deformPositions.js";
import { sampleTools } from "./sampleTools.js";

const numberFormat = new Intl.NumberFormat("tr-TR", { maximumFractionDigits: 2 });
const isVector = (value) => Array.isArray(value) && value.length === 3 && value.every(Number.isFinite);
const isFlameId = (value) => Number.isInteger(value) && value >= 0 && value < 5023;

function readDefinitions(payload) {
  if (payload?.version !== 1 || !Array.isArray(payload.tools) || !payload.tools.length) {
    throw new Error("Araç tanımları okunamadı.");
  }

  for (const tool of payload.tools) {
    const common = typeof tool?.label === "string" && Object.hasOwn(VIEW_BY_ID, tool.view)
      && [tool.min, tool.max, tool.step].every(Number.isFinite) && tool.min <= 0
      && tool.max >= 0 && tool.max > tool.min && tool.step > 0
      && Array.isArray(tool.vertices) && tool.vertices.length > 0 && tool.vertices.every(isFlameId)
      && new Set(tool.vertices).size === tool.vertices.length
      && Array.isArray(tool.weights) && tool.weights.length === tool.vertices.length
      && tool.weights.every((weight) => Number.isFinite(weight) && weight >= 0 && weight <= 1);
    const translation = common && tool.kind === "translate" && tool.unit === "mm"
      && Array.isArray(tool.direction) && tool.direction.length === tool.vertices.length
      && tool.direction.every(isVector);
    const rotation = common && tool.kind === "rotate" && ["deg", "derece"].includes(tool.unit)
      && isVector(tool.axis) && (isFlameId(tool.pivot) || isVector(tool.pivot));
    if (!translation && !rotation) throw new Error("Bir burun aracı hatalı tanımlanmış.");
  }
  return payload.tools;
}

function createSlider(tool, index) {
  const container = document.createElement("div");
  const label = document.createElement("label");
  const name = document.createElement("span");
  const output = document.createElement("output");
  const input = document.createElement("input");
  input.id = `nose-tool-${index}`;
  input.type = "range";
  input.min = tool.min;
  input.max = tool.max;
  input.step = tool.step;
  input.disabled = !tool.offsets.some((offsets) => offsets.length);
  label.className = "nose-slider-label";
  label.htmlFor = input.id;
  name.id = `nose-tool-label-${index}`;
  name.textContent = tool.label;
  input.setAttribute("aria-labelledby", name.id);
  output.htmlFor = input.id;
  label.append(name, output);
  container.append(label, input);
  return { container, input, output };
}

export function mountNoseTools(sidePanel, viewer) {
  const section = document.createElement("section");
  section.className = "panel-block nose-tools";
  section.innerHTML = `
    <h2>Burun araçları</h2>
    <p class="hint-text" role="status">Düzenlemek için bir model aç.</p>
    <div class="nose-controls" hidden>
      <div class="nose-sliders"></div>
      <div class="panel-actions">
        <button class="btn btn-secondary" type="button" data-undo disabled>Geri al</button>
        <button class="btn btn-ghost" type="button" data-reset disabled>Burun ayarlarını sıfırla</button>
      </div>
    </div>
  `;
  sidePanel.prepend(section);

  const status = section.querySelector("[role=status]");
  const controls = section.querySelector(".nose-controls");
  const sliders = section.querySelector(".nose-sliders");
  const undo = section.querySelector("[data-undo]");
  const reset = section.querySelector("[data-reset]");
  let revision = 0;
  let current = null;

  function render(model) {
    const position = model.geometry.attributes.position;
    deformPositions(position.array, model.original, model.tools, model.values);
    position.needsUpdate = true;
    if (model.initialNormals && model.values.every((value) => value === 0)) {
      model.geometry.attributes.normal.array.set(model.initialNormals);
      model.geometry.attributes.normal.needsUpdate = true;
    } else {
      model.geometry.computeVertexNormals();
    }
    model.geometry.computeBoundingSphere();
    if (model.geometry.boundingBox) model.geometry.computeBoundingBox();

    for (const [index, { input, output }] of model.sliders.entries()) {
      const value = model.values[index];
      const unit = model.tools[index].unit === "mm" ? " mm" : "°";
      const formatted = numberFormat.format(value) + unit;
      input.value = value;
      input.setAttribute("aria-valuetext", formatted);
      output.value = formatted;
    }
    undo.disabled = !(model.pending || model.history.length);
    reset.disabled = model.values.every((value) => value === 0);
  }

  function finishChange(model) {
    if (!model.pending) return;
    const { before } = model.pending;
    if (before.some((value, index) => value !== model.values[index])) model.history.push(before);
    model.pending = null;
    undo.disabled = !model.history.length;
  }

  undo.addEventListener("click", () => {
    if (!current) return;
    finishChange(current);
    const before = current.history.pop();
    if (!before) return;
    current.values = before;
    render(current);
  });

  reset.addEventListener("click", () => {
    if (!current) return;
    finishChange(current);
    if (current.values.every((value) => value === 0)) return;
    current.history.push(current.values.slice());
    current.values.fill(0);
    render(current);
  });

  return async function loadModel({ sample = false } = {}) {
    const request = ++revision;
    current = null;
    controls.hidden = true;
    sliders.replaceChildren();
    const geometry = viewer.getPrimaryMesh()?.geometry;
    const original = viewer.getOriginalPositions();
    const flameIds = viewer.getFlameIdAttribute();
    const position = geometry?.attributes.position;
    if (!geometry || !original || !flameIds || flameIds.count * 3 !== original.length
      || position?.itemSize !== 3 || position.array?.length !== original.length) {
      status.textContent = "Bu modelde burun araçları için FLAME vertex eşlemesi yok.";
      return;
    }

    try {
      status.textContent = "Burun araçları hazırlanıyor…";
      let definitions;
      if (sample) {
        definitions = sampleTools(original, flameIds);
      } else {
        const response = await fetch(`${import.meta.env.BASE_URL}tools.json`);
        if (!response.ok || !response.headers.get("content-type")?.includes("application/json")) {
          throw new Error("FLAME burun araçları bu model için henüz hazır değil.");
        }
        definitions = readDefinitions(await response.json());
      }
      if (request !== revision) return;

      const model = {
        geometry,
        original,
        initialNormals: geometry.attributes.normal?.array.slice(),
        tools: prepareDeformations(original, flameIds, definitions),
        values: definitions.map(() => 0),
        sliders: [],
        pending: null,
        history: [],
      };
      model.sliders = model.tools.map((tool, index) => {
        const slider = createSlider(tool, index);
        slider.input.addEventListener("input", () => {
          const value = slider.input.valueAsNumber;
          if (model !== current || !Number.isFinite(value) || model.values[index] === value) return;
          if (model.pending?.index !== index) {
            finishChange(model);
            model.pending = { index, before: model.values.slice() };
            viewer.setView(tool.view);
          }
          model.values[index] = value;
          render(model);
        });
        slider.input.addEventListener("change", () => finishChange(model));
        slider.input.addEventListener("blur", () => finishChange(model));
        sliders.appendChild(slider.container);
        return slider;
      });

      current = model;
      render(model);
      controls.hidden = false;
      status.textContent = sample ? "Örnek model · test ağırlıkları" : "";
    } catch (error) {
      if (request === revision) status.textContent = error.message;
    }
  };
}
