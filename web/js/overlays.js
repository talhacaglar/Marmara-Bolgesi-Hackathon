import * as THREE from 'three';
import { Line2 } from 'three/addons/lines/Line2.js';
import { LineGeometry } from 'three/addons/lines/LineGeometry.js';
import { LineMaterial } from 'three/addons/lines/LineMaterial.js';

const HEATMAP_VERT = /* glsl */ `
  attribute float aDeltaMm;
  varying float vDeltaMm;
  void main() {
    vDeltaMm = aDeltaMm;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const HEATMAP_FRAG = /* glsl */ `
  varying float vDeltaMm;
  uniform float uMaxMm;

  void main() {
    float mag = abs(vDeltaMm);
    if (mag < 0.08) discard;

    float t = clamp(mag / uMaxMm, 0.0, 1.0);
    vec3 col;
    if (vDeltaMm < 0.0) {
      // Cool cyan -> deep clinical blue (tissue reduction)
      col = mix(vec3(0.22, 0.74, 0.97), vec3(0.11, 0.31, 0.85), t);
    } else {
      // Warm orange -> red (augmentation / projection)
      col = mix(vec3(0.98, 0.57, 0.24), vec3(0.86, 0.15, 0.15), t);
    }

    float alpha = smoothstep(0.08, 0.65, mag) * 0.78;
    gl_FragColor = vec4(col, alpha);
  }
`;

export class HeatmapOverlay {
  constructor(viewer) {
    this.viewer = viewer;
    this.mesh = null;
    this.attr = null;
    this.visible = false;
    this.material = new THREE.ShaderMaterial({
      vertexShader: HEATMAP_VERT,
      fragmentShader: HEATMAP_FRAG,
      uniforms: {
        uMaxMm: { value: 4.0 },
      },
      transparent: true,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -1,
      polygonOffsetUnits: -1,
      side: THREE.FrontSide,
    });
  }

  attach(afterMesh, deltaArray) {
    this.detach();
    this.attr = new THREE.BufferAttribute(deltaArray, 1);
    afterMesh.geometry.setAttribute('aDeltaMm', this.attr);

    this.mesh = new THREE.Mesh(afterMesh.geometry, this.material);
    this.mesh.renderOrder = 5;
    this.mesh.visible = this.visible;
    this.viewer.sceneAfter.add(this.mesh);
  }

  update() {
    if (this.attr) {
      this.attr.needsUpdate = true;
    }
  }

  setVisible(visible) {
    this.visible = Boolean(visible);
    if (this.mesh) {
      this.mesh.visible = this.visible;
    }
  }

  detach() {
    if (this.mesh) {
      this.viewer.sceneAfter.remove(this.mesh);
      this.mesh = null;
    }
    this.attr = null;
  }

  dispose() {
    this.detach();
    this.material.dispose();
  }
}

export class MeasurementOverlay {
  constructor(viewer, labelsContainer) {
    this.viewer = viewer;
    this.labelsContainer = labelsContainer;
    this.visible = false;
    this.deformer = null;

    this.groupAfter = new THREE.Group();
    this.groupBefore = new THREE.Group();
    this.groupAfter.visible = false;
    this.groupBefore.visible = false;
    viewer.sceneAfter.add(this.groupAfter);
    viewer.sceneBefore.add(this.groupBefore);

    this.linesAfter = this._createLineSet(this.groupAfter, 0.94);
    this.linesBefore = this._createLineSet(this.groupBefore, 0.58);

    this._labelNodes = new Map();
    this._projVec = new THREE.Vector3();
    this.updateResolution(viewer.width, viewer.height);
  }

  _createLineSet(parentGroup, opacity) {
    const makeLine = (hexColor) => {
      const geom = new LineGeometry();
      geom.setPositions([0, 0, 0, 0, 0, 0]);
      const mat = new LineMaterial({
        color: hexColor,
        linewidth: 2.5,
        transparent: true,
        opacity,
        depthTest: false,
      });
      const line = new Line2(geom, mat);
      line.renderOrder = 10;
      parentGroup.add(line);
      return line;
    };

    return {
      nasofrontal: makeLine(0x2dd4bf),
      nasolabial: makeLine(0xfbbf24),
      goode: makeLine(0x38bdf8),
    };
  }

  updateResolution(width, height) {
    const w = Math.max(1, width);
    const h = Math.max(1, height);
    for (const set of [this.linesAfter, this.linesBefore]) {
      for (const line of Object.values(set)) {
        line.material.resolution.set(w, h);
      }
    }
  }

  setVisible(visible) {
    this.visible = Boolean(visible);
    this.groupAfter.visible = this.visible;
    this.groupBefore.visible = this.visible;
    if (this.labelsContainer) {
      this.labelsContainer.classList.toggle('hidden', !this.visible);
    }
    if (this.visible) {
      this.refreshGeometry();
    }
  }

  attachDeformer(deformer) {
    this.deformer = deformer;
    this.refreshGeometry();
  }

  _updateLineSet(lineSet, useBase) {
    if (!this.deformer) return;
    const G = this.deformer.getLandmarkPoint('glabella', useBase);
    const N = this.deformer.getLandmarkPoint('nasion', useBase);
    const Prn = this.deformer.getLandmarkPoint('pronasale', useBase);
    const Sn = this.deformer.getLandmarkPoint('subnasale', useBase);
    const Ls = this.deformer.getLandmarkPoint('labrale_superius', useBase);
    const AlL = this.deformer.getLandmarkPoint('alar_crease_l', useBase);
    const AlR = this.deformer.getLandmarkPoint('alar_crease_r', useBase);

    if (G && N && Prn) {
      lineSet.nasofrontal.visible = true;
      lineSet.nasofrontal.geometry.setPositions([
        G[0], G[1], G[2],
        N[0], N[1], N[2],
        Prn[0], Prn[1], Prn[2],
      ]);
    } else {
      lineSet.nasofrontal.visible = false;
    }

    if (Prn && Sn && Ls) {
      lineSet.nasolabial.visible = true;
      lineSet.nasolabial.geometry.setPositions([
        Prn[0], Prn[1], Prn[2],
        Sn[0], Sn[1], Sn[2],
        Ls[0], Ls[1], Ls[2],
      ]);
    } else {
      lineSet.nasolabial.visible = false;
    }

    if (AlL && AlR && Prn) {
      const mx = 0.5 * (AlL[0] + AlR[0]);
      const my = 0.5 * (AlL[1] + AlR[1]);
      const mz = 0.5 * (AlL[2] + AlR[2]);
      lineSet.goode.visible = true;
      lineSet.goode.geometry.setPositions([
        mx, my, mz,
        Prn[0], Prn[1], Prn[2],
      ]);
    } else {
      lineSet.goode.visible = false;
    }
  }

  refreshGeometry() {
    if (!this.deformer) return;
    this._updateLineSet(this.linesBefore, true);
    this._updateLineSet(this.linesAfter, false);
  }

  _getOrCreateTag(id) {
    let el = this._labelNodes.get(id);
    if (!el) {
      el = document.createElement('div');
      el.className = 'proj-tag';
      this.labelsContainer.appendChild(el);
      this._labelNodes.set(id, el);
    }
    return el;
  }

  updateProjectedLabels(camera, mode, width, height) {
    if (!this.visible || !this.deformer || !this.labelsContainer) return;

    const m = this.deformer.curMetrics;
    if (!m) {
      for (const el of this._labelNodes.values()) el.classList.add('hidden');
      return;
    }

    // In side-by-side mode, project onto the right (After) half
    const vpX = mode === 'side-by-side' ? Math.floor(width / 2) : 0;
    const vpW = mode === 'side-by-side' ? width - vpX : width;

    const N = this.deformer.getLandmarkPoint('nasion', false);
    const Prn = this.deformer.getLandmarkPoint('pronasale', false);
    const Sn = this.deformer.getLandmarkPoint('subnasale', false);

    const anchors = [];
    if (N && m.nasofrontalDeg != null) {
      anchors.push({ id: 'nf', pt: N, text: `NF ${m.nasofrontalDeg.toFixed(1)}°` });
    }
    if (N && Prn && m.lengthMm != null) {
      anchors.push({
        id: 'len',
        pt: [0.5 * (N[0] + Prn[0]), 0.5 * (N[1] + Prn[1]), 0.5 * (N[2] + Prn[2])],
        text: `${m.lengthMm.toFixed(1)} mm`,
      });
    }
    if (Sn && m.nasolabialDeg != null) {
      anchors.push({ id: 'nl', pt: Sn, text: `NL ${m.nasolabialDeg.toFixed(1)}°` });
    }

    const placed = [];
    const used = new Set();
    for (const item of anchors) {
      used.add(item.id);
      const el = this._getOrCreateTag(item.id);
      this._projVec.set(item.pt[0], item.pt[1], item.pt[2]).project(camera);
      if (this._projVec.z > 1 || this._projVec.z < -1) {
        el.classList.add('hidden');
        continue;
      }
      const rawX = vpX + (this._projVec.x * 0.5 + 0.5) * vpW;
      const rawY = (-this._projVec.y * 0.5 + 0.5) * height - 8;
      if (rawX < vpX + 10 || rawX > vpX + vpW - 10 || rawY < 16 || rawY > height - 16) {
        el.classList.add('hidden');
        continue;
      }
      const x = Math.min(vpX + vpW - 44, Math.max(vpX + 44, rawX));
      let y = rawY;
      // Avoid vertical badge stacking/overlap in basal or tight zoom views
      for (const prev of placed) {
        if (Math.abs(prev.x - x) < 72 && Math.abs(prev.y - y) < 22) {
          y = prev.y + 23;
        }
      }
      placed.push({ x, y });
      el.textContent = item.text;
      el.style.left = `${x.toFixed(1)}px`;
      el.style.top = `${y.toFixed(1)}px`;
      el.classList.remove('hidden');
    }

    for (const [id, el] of this._labelNodes.entries()) {
      if (!used.has(id)) el.classList.add('hidden');
    }
  }

  dispose() {
    this.viewer.sceneAfter.remove(this.groupAfter);
    this.viewer.sceneBefore.remove(this.groupBefore);
    for (const set of [this.linesAfter, this.linesBefore]) {
      for (const line of Object.values(set)) {
        line.geometry.dispose();
        line.material.dispose();
      }
    }
  }
}
