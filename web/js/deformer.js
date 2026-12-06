/**
 * S12 CPU Nose Deformer & Seam-Aware Normals (SOZLESME.md §3)
 *
 * Canonical execution order:
 *   1. All `linear` tools: X = V0 + sum(s_i * disp_i)
 *   2. `rotation` tools:   Rodrigues rotation around pivot & axis scaled by per-vertex weight w
 *   3. `deviation` tools:  Symmetric midline reflection weighted by alpha * w
 *
 * Normals are accumulated on the 5023 topological FLAME vertices via `_FLAME_ID`
 * and scattered back to split UV vertices so the nose UV seam has zero shading crease.
 */

export class FlameDeformer {
  constructor() {
    this.spec = null;
    this.mesh = null;
    this.beforeMesh = null;
    this.metersToMesh = 1.0;
    this.meshToMeters = 1.0;

    this.numGlbVerts = 0;
    this.numTopoVerts = 0;
    this.flameIds = null; // Uint32Array(numGlbVerts)
    this.indices = null; // Uint32Array / Uint16Array

    this.baseTopo = null; // Float32Array(numTopoVerts * 3)
    this.curTopo = null; // Float32Array(numTopoVerts * 3)
    this.preDevTopo = null; // Float32Array(numTopoVerts * 3)
    this.baseNormalsTopo = null; // Float32Array(numTopoVerts * 3)
    this.curNormalsTopo = null; // Float32Array(numTopoVerts * 3)

    this.deltaMmPerGlbVert = null; // Float32Array(numGlbVerts)
    this.baseMetrics = null;
    this.curMetrics = null;
  }

  setSpec(toolsSpec) {
    this.spec = toolsSpec;
    if (this.baseTopo) {
      this.baseMetrics = this.computeMetrics(this.baseTopo);
      this.curMetrics = this.computeMetrics(this.curTopo);
    }
  }

  attachMeshes(beforeMesh, afterMesh, { metersToMesh = 1.0, meshToMeters = 1.0 } = {}) {
    this.beforeMesh = beforeMesh;
    this.mesh = afterMesh;
    this.metersToMesh = metersToMesh;
    this.meshToMeters = meshToMeters;

    const geom = afterMesh.geometry;
    const posAttr = geom.attributes.position;
    this.numGlbVerts = posAttr.count;

    const flameAttr = geom.attributes._flame_id || geom.attributes._FLAME_ID || null;
    this.flameIds = new Uint32Array(this.numGlbVerts);

    let maxId = 0;
    if (flameAttr) {
      const arr = flameAttr.array;
      for (let i = 0; i < this.numGlbVerts; i += 1) {
        const fid = Math.max(0, Math.round(arr[i]));
        this.flameIds[i] = fid;
        if (fid > maxId) maxId = fid;
      }
      this.numTopoVerts = maxId + 1;
    } else {
      for (let i = 0; i < this.numGlbVerts; i += 1) {
        this.flameIds[i] = i;
      }
      this.numTopoVerts = this.numGlbVerts;
    }

    if (geom.index) {
      this.indices = geom.index.array;
    } else {
      const seq = new Uint32Array(this.numGlbVerts);
      for (let i = 0; i < this.numGlbVerts; i += 1) seq[i] = i;
      this.indices = seq;
    }

    this.baseTopo = new Float32Array(this.numTopoVerts * 3);
    this.curTopo = new Float32Array(this.numTopoVerts * 3);
    this.preDevTopo = new Float32Array(this.numTopoVerts * 3);
    this.baseNormalsTopo = new Float32Array(this.numTopoVerts * 3);
    this.curNormalsTopo = new Float32Array(this.numTopoVerts * 3);
    this.deltaMmPerGlbVert = new Float32Array(this.numGlbVerts);

    const posArr = posAttr.array;
    const seen = new Uint8Array(this.numTopoVerts);
    for (let i = 0; i < this.numGlbVerts; i += 1) {
      const fid = this.flameIds[i];
      if (!seen[fid]) {
        seen[fid] = 1;
        this.baseTopo[fid * 3] = posArr[i * 3];
        this.baseTopo[fid * 3 + 1] = posArr[i * 3 + 1];
        this.baseTopo[fid * 3 + 2] = posArr[i * 3 + 2];
      }
    }
    this.curTopo.set(this.baseTopo);

    // Ensure both Before and After start with identical seam-aware normals
    this._computeSeamAwareNormals(this.baseTopo, this.baseNormalsTopo);
    this.curNormalsTopo.set(this.baseNormalsTopo);
    this._scatterNormalsToGeometry(beforeMesh.geometry, this.baseNormalsTopo);
    this._scatterNormalsToGeometry(afterMesh.geometry, this.curNormalsTopo);

    this.baseMetrics = this.computeMetrics(this.baseTopo);
    this.curMetrics = this.computeMetrics(this.curTopo);
  }

  _computeSeamAwareNormals(topoPos, outTopoNormals) {
    outTopoNormals.fill(0);
    const idx = this.indices;
    const fids = this.flameIds;
    const triCount = idx.length;

    for (let t = 0; t + 2 < triCount; t += 3) {
      const f0 = fids[idx[t]];
      const f1 = fids[idx[t + 1]];
      const f2 = fids[idx[t + 2]];

      const i0 = f0 * 3;
      const i1 = f1 * 3;
      const i2 = f2 * 3;

      const ax = topoPos[i1] - topoPos[i0];
      const ay = topoPos[i1 + 1] - topoPos[i0 + 1];
      const az = topoPos[i1 + 2] - topoPos[i0 + 2];

      const bx = topoPos[i2] - topoPos[i0];
      const by = topoPos[i2 + 1] - topoPos[i0 + 1];
      const bz = topoPos[i2 + 2] - topoPos[i0 + 2];

      const nx = ay * bz - az * by;
      const ny = az * bx - ax * bz;
      const nz = ax * by - ay * bx;

      outTopoNormals[i0] += nx;
      outTopoNormals[i0 + 1] += ny;
      outTopoNormals[i0 + 2] += nz;

      outTopoNormals[i1] += nx;
      outTopoNormals[i1 + 1] += ny;
      outTopoNormals[i1 + 2] += nz;

      outTopoNormals[i2] += nx;
      outTopoNormals[i2 + 1] += ny;
      outTopoNormals[i2 + 2] += nz;
    }

    for (let v = 0; v < this.numTopoVerts; v += 1) {
      const o = v * 3;
      const nx = outTopoNormals[o];
      const ny = outTopoNormals[o + 1];
      const nz = outTopoNormals[o + 2];
      const len = Math.hypot(nx, ny, nz);
      if (len > 1e-12) {
        const inv = 1 / len;
        outTopoNormals[o] = nx * inv;
        outTopoNormals[o + 1] = ny * inv;
        outTopoNormals[o + 2] = nz * inv;
      } else {
        outTopoNormals[o] = 0;
        outTopoNormals[o + 1] = 0;
        outTopoNormals[o + 2] = 1;
      }
    }
  }

  _scatterNormalsToGeometry(geom, topoNormals) {
    let normAttr = geom.attributes.normal;
    if (!normAttr || normAttr.count !== this.numGlbVerts) {
      const arr = new Float32Array(this.numGlbVerts * 3);
      geom.setAttribute('normal', new geom.attributes.position.constructor(arr, 3));
      normAttr = geom.attributes.normal;
    }
    const dst = normAttr.array;
    const fids = this.flameIds;
    for (let i = 0; i < this.numGlbVerts; i += 1) {
      const o = fids[i] * 3;
      const d = i * 3;
      dst[d] = topoNormals[o];
      dst[d + 1] = topoNormals[o + 1];
      dst[d + 2] = topoNormals[o + 2];
    }
    normAttr.needsUpdate = true;
  }

  _estimateMidlineX(topoPos) {
    const lm = this.spec && this.spec.landmarks;
    if (lm) {
      const midlineKeys = ['glabella', 'nasion', 'labrale_superius'];
      let sum = 0;
      let count = 0;
      for (const k of midlineKeys) {
        const vid = lm[k];
        if (typeof vid === 'number' && vid >= 0 && vid < this.numTopoVerts) {
          sum += topoPos[vid * 3];
          count += 1;
        }
      }
      if (count > 0) return sum / count;
    }
    const mirror = this.spec && this.spec.mirror;
    if (Array.isArray(mirror)) {
      let sum = 0;
      let count = 0;
      const limit = Math.min(mirror.length, this.numTopoVerts);
      for (let i = 0; i < limit; i += 1) {
        if (mirror[i] === i) {
          sum += topoPos[i * 3];
          count += 1;
        }
      }
      if (count > 0) return sum / count;
    }
    return 0;
  }

  _resolveRotationPivot(tool, topoPos) {
    if (typeof tool.pivot === 'number' && tool.pivot >= 0 && tool.pivot < this.numTopoVerts) {
      const o = tool.pivot * 3;
      return [topoPos[o], topoPos[o + 1], topoPos[o + 2]];
    }
    if (typeof tool.pivot_vertex === 'number' && tool.pivot_vertex >= 0 && tool.pivot_vertex < this.numTopoVerts) {
      const o = tool.pivot_vertex * 3;
      return [topoPos[o], topoPos[o + 1], topoPos[o + 2]];
    }
    if (Array.isArray(tool.pivot) && tool.pivot.length === 3) {
      const isZeroPlaceholder =
        Math.abs(tool.pivot[0]) < 1e-9 &&
        Math.abs(tool.pivot[1]) < 1e-9 &&
        Math.abs(tool.pivot[2]) < 1e-9;
      if (!isZeroPlaceholder) {
        const s = this.metersToMesh;
        return [tool.pivot[0] * s, tool.pivot[1] * s, tool.pivot[2] * s];
      }
    }
    const subnasale = this.spec?.landmarks?.subnasale;
    if (typeof subnasale === 'number' && subnasale >= 0 && subnasale < this.numTopoVerts) {
      const o = subnasale * 3;
      return [topoPos[o], topoPos[o + 1], topoPos[o + 2]];
    }
    return [0, 0, 0];
  }

  applyValues(valuesById) {
    if (!this.mesh || !this.baseTopo) return { elapsedMs: 0, metrics: null };
    const t0 = performance.now();

    // T3 Zero-state exactness: start cleanly from baseTopo
    this.curTopo.set(this.baseTopo);

    const tools = (this.spec && Array.isArray(this.spec.tools)) ? this.spec.tools : [];
    const scaleM = this.metersToMesh;
    let anyActive = false;

    // 1. LINEAR tools (commutative sum)
    for (const tool of tools) {
      if (tool.kind !== 'linear') continue;
      const val = Number(valuesById[tool.id]) || 0;
      if (Math.abs(val) < 1e-9) continue;
      const idx = tool.idx;
      const disp = tool.disp;
      if (!idx || !disp || idx.length === 0) continue;

      anyActive = true;
      const factor = val * scaleM;
      const isFlat = typeof disp[0] === 'number';
      if (isFlat) {
        for (let k = 0; k < idx.length; k += 1) {
          const v = idx[k];
          if (v < 0 || v >= this.numTopoVerts) continue;
          const o = v * 3;
          const d = k * 3;
          this.curTopo[o] += factor * disp[d];
          this.curTopo[o + 1] += factor * disp[d + 1];
          this.curTopo[o + 2] += factor * disp[d + 2];
        }
      } else {
        for (let k = 0; k < idx.length; k += 1) {
          const v = idx[k];
          if (v < 0 || v >= this.numTopoVerts) continue;
          const o = v * 3;
          const d = disp[k];
          this.curTopo[o] += factor * d[0];
          this.curTopo[o + 1] += factor * d[1];
          this.curTopo[o + 2] += factor * d[2];
        }
      }
    }

    // 2. ROTATION tools (Rodrigues blended rotation)
    for (const tool of tools) {
      if (tool.kind !== 'rotation') continue;
      const valDeg = Number(valuesById[tool.id]) || 0;
      if (Math.abs(valDeg) < 1e-9) continue;
      const idx = tool.idx;
      const weights = tool.w;
      if (!idx || !weights || idx.length === 0) continue;

      anyActive = true;
      const [px, py, pz] = this._resolveRotationPivot(tool, this.curTopo);
      const rawAxis = Array.isArray(tool.axis) && tool.axis.length === 3 ? tool.axis : [1, 0, 0];
      const aLen = Math.hypot(rawAxis[0], rawAxis[1], rawAxis[2]) || 1;
      const ax = rawAxis[0] / aLen;
      const ay = rawAxis[1] / aLen;
      const az = rawAxis[2] / aLen;
      const radBase = (valDeg * Math.PI) / 180;

      for (let k = 0; k < idx.length; k += 1) {
        const v = idx[k];
        if (v < 0 || v >= this.numTopoVerts) continue;
        const w = weights[k];
        if (Math.abs(w) < 1e-9) continue;

        const theta = radBase * w;
        const cosT = Math.cos(theta);
        const sinT = Math.sin(theta);
        const oneMinusCos = 1 - cosT;

        const o = v * 3;
        const rx = this.curTopo[o] - px;
        const ry = this.curTopo[o + 1] - py;
        const rz = this.curTopo[o + 2] - pz;

        // axis x r
        const cx = ay * rz - az * ry;
        const cy = az * rx - ax * rz;
        const cz = ax * ry - ay * rx;
        // axis . r
        const dot = ax * rx + ay * ry + az * rz;

        this.curTopo[o] = px + rx * cosT + cx * sinT + ax * dot * oneMinusCos;
        this.curTopo[o + 1] = py + ry * cosT + cy * sinT + ay * dot * oneMinusCos;
        this.curTopo[o + 2] = pz + rz * cosT + cz * sinT + az * dot * oneMinusCos;
      }
    }

    // 3. DEVIATION tools (symmetric reflection toward midline plane)
    const mirror = this.spec && Array.isArray(this.spec.mirror) ? this.spec.mirror : null;
    for (const tool of tools) {
      if (tool.kind !== 'deviation') continue;
      const valPct = Number(valuesById[tool.id]) || 0;
      if (Math.abs(valPct) < 1e-9 || !mirror) continue;
      const idx = tool.idx;
      const weights = tool.w;
      if (!idx || !weights || idx.length === 0) continue;

      anyActive = true;
      const alpha = valPct / 100.0;
      const midX = this._estimateMidlineX(this.curTopo);
      this.preDevTopo.set(this.curTopo);

      for (let k = 0; k < idx.length; k += 1) {
        const v = idx[k];
        if (v < 0 || v >= this.numTopoVerts) continue;
        const w = weights[k];
        if (Math.abs(w) < 1e-9) continue;

        const m = mirror[v];
        if (typeof m !== 'number' || m < 0 || m >= this.numTopoVerts) continue;

        const vo = v * 3;
        const mo = m * 3;
        const symX = 2 * midX - this.preDevTopo[mo];
        const symY = this.preDevTopo[mo + 1];
        const symZ = this.preDevTopo[mo + 2];

        // Midline symmetrized target is 0.5 * (pre + sym), so 100% centers onto midline instead of mirroring across
        const f = 0.5 * alpha * w;
        this.curTopo[vo] = this.preDevTopo[vo] + f * (symX - this.preDevTopo[vo]);
        this.curTopo[vo + 1] = this.preDevTopo[vo + 1] + f * (symY - this.preDevTopo[vo + 1]);
        this.curTopo[vo + 2] = this.preDevTopo[vo + 2] + f * (symZ - this.preDevTopo[vo + 2]);
      }
    }

    // Scatter deformed positions to GLB BufferGeometry + compute signed mm heatmap delta
    const posAttr = this.mesh.geometry.attributes.position;
    const dstPos = posAttr.array;
    const fids = this.flameIds;
    const toMm = this.meshToMeters * 1000.0;

    if (!anyActive) {
      // Bit-exact reset
      const beforePos = this.beforeMesh.geometry.attributes.position.array;
      dstPos.set(beforePos);
      this.curNormalsTopo.set(this.baseNormalsTopo);
      this.deltaMmPerGlbVert.fill(0);
    } else {
      for (let i = 0; i < this.numGlbVerts; i += 1) {
        const fid = fids[i];
        const o = fid * 3;
        const d = i * 3;

        const cx = this.curTopo[o];
        const cy = this.curTopo[o + 1];
        const cz = this.curTopo[o + 2];

        dstPos[d] = cx;
        dstPos[d + 1] = cy;
        dstPos[d + 2] = cz;

        const dx = (cx - this.baseTopo[o]) * toMm;
        const dy = (cy - this.baseTopo[o + 1]) * toMm;
        const dz = (cz - this.baseTopo[o + 2]) * toMm;
        const mag = Math.hypot(dx, dy, dz);
        if (mag < 1e-4) {
          this.deltaMmPerGlbVert[i] = 0;
        } else {
          const dot =
            dx * this.baseNormalsTopo[o] +
            dy * this.baseNormalsTopo[o + 1] +
            dz * this.baseNormalsTopo[o + 2];
          const sign = dot >= 0 ? 1 : -1;
          this.deltaMmPerGlbVert[i] = sign * Math.max(Math.abs(dot), 0.55 * mag);
        }
      }
      this._computeSeamAwareNormals(this.curTopo, this.curNormalsTopo);
    }

    posAttr.needsUpdate = true;
    this._scatterNormalsToGeometry(this.mesh.geometry, this.curNormalsTopo);
    this.curMetrics = this.computeMetrics(this.curTopo);

    return {
      elapsedMs: performance.now() - t0,
      metrics: this.curMetrics,
      baseMetrics: this.baseMetrics,
    };
  }

  getLandmarkPoint(name, useBase = false) {
    const lm = this.spec && this.spec.landmarks;
    const topo = useBase ? this.baseTopo : this.curTopo;
    if (!lm || !topo) return null;
    const vid = lm[name];
    if (typeof vid !== 'number' || vid < 0 || vid >= this.numTopoVerts) return null;
    const o = vid * 3;
    return [topo[o], topo[o + 1], topo[o + 2]];
  }

  computeMetrics(topoPos) {
    const lm = this.spec && this.spec.landmarks;
    if (!lm || !topoPos) return null;

    const pt = (key) => {
      const vid = lm[key];
      if (typeof vid !== 'number' || vid < 0 || vid >= this.numTopoVerts) return null;
      const o = vid * 3;
      return [topoPos[o], topoPos[o + 1], topoPos[o + 2]];
    };

    const G = pt('glabella');
    const N = pt('nasion');
    const Prn = pt('pronasale');
    const Sn = pt('subnasale');
    const Ls = pt('labrale_superius');
    const AlL = pt('alar_crease_l');
    const AlR = pt('alar_crease_r');

    if (!N || !Prn) return null;

    const toMm = this.meshToMeters * 1000.0;
    const lengthMm = Math.hypot(Prn[0] - N[0], Prn[1] - N[1], Prn[2] - N[2]) * toMm;

    let projectionMm = null;
    let goodeRatio = null;
    if (AlL && AlR) {
      const alMidZ = 0.5 * (AlL[2] + AlR[2]);
      projectionMm = Math.abs(Prn[2] - alMidZ) * toMm;
      goodeRatio = lengthMm > 1e-4 ? projectionMm / lengthMm : null;
    }

    // Sagittal (y, z) angle helper
    const sagittalAngleDeg = (A, V, B) => {
      if (!A || !V || !B) return null;
      const u1 = A[1] - V[1];
      const u2 = A[2] - V[2];
      const v1 = B[1] - V[1];
      const v2 = B[2] - V[2];
      const denom = Math.hypot(u1, u2) * Math.hypot(v1, v2);
      if (denom < 1e-9) return null;
      const cosA = Math.min(1, Math.max(-1, (u1 * v1 + u2 * v2) / denom));
      return (Math.acos(cosA) * 180) / Math.PI;
    };

    const nasofrontalDeg = sagittalAngleDeg(G, N, Prn);
    const nasolabialDeg = sagittalAngleDeg(Prn, Sn, Ls);

    return {
      lengthMm,
      projectionMm,
      goodeRatio,
      nasofrontalDeg,
      nasolabialDeg,
    };
  }
}
