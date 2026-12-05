/**
 * SOZLESME.md Bölüm 4 — Burun araçları sözleşme köprüsü.
 *
 * Enes'in web/src/tools/ klasörüne dokunmaz:
 * 1) Açılışta /tools.json (web/public/tools.json) dosyasını yüklemeyi dener.
 * 2) Enes kendi deformasyon motorunu window.__registerToolsEngine(fn) ile kaydederse
 *    doğrudan onu çağırır.
 * 3) Aksi hâlde tools.json içindeki SOZLESME.md Bölüm 4 (translate / rotate + _FLAME_ID)
 *    tanımlarını doğrudan orijinal vertex dizisine uygular.
 * 4) Yalnızca geliştirme kuklası ("SampleHeadMM") üzerinde tools.json yokken
 *    önizleme deformasyonu uygular; gerçek kafa GLB'sinde uydurma deformasyon yapmaz.
 */

export const DEFAULT_SOZLESME_TOOLS = [
  {
    id: "dorsal_hump",
    label: "Burun sırtı kemeri",
    unit: "mm",
    exportUnit: "mm",
    min: -4,
    max: 2,
    step: 0.1,
    view: "right_profile",
    kind: "translate",
  },
  {
    id: "tip_projection",
    label: "Burun ucu çıkıklığı",
    unit: "mm",
    exportUnit: "mm",
    min: -4,
    max: 4,
    step: 0.1,
    view: "right_profile",
    kind: "translate",
  },
  {
    id: "tip_rotation",
    label: "Burun ucu kalkıklığı",
    unit: "°",
    exportUnit: "deg",
    min: -15,
    max: 15,
    step: 0.5,
    view: "right_profile",
    kind: "rotate",
  },
  {
    id: "tip_width",
    label: "Burun ucu genişliği",
    unit: "mm",
    exportUnit: "mm",
    min: -3,
    max: 1,
    step: 0.1,
    view: "front",
    kind: "translate",
  },
  {
    id: "alar_base_width",
    label: "Kanat tabanı genişliği",
    unit: "mm",
    exportUnit: "mm",
    min: -4,
    max: 2,
    step: 0.1,
    view: "basal",
    kind: "translate",
  },
  {
    id: "dorsal_width",
    label: "Burun sırtı genişliği",
    unit: "mm",
    exportUnit: "mm",
    min: -2,
    max: 2,
    step: 0.1,
    view: "front",
    kind: "translate",
  },
];

let externalToolsEngine = null;

/** Enes'in web/src/tools/ modülü yüklendiğinde kendi deformasyon fonksiyonunu bağlayabilir */
export function registerToolsEngine(fn) {
  if (typeof fn === "function") {
    externalToolsEngine = fn;
  }
}

window.__registerToolsEngine = registerToolsEngine;

function normalizeTool(raw) {
  const isDeg = raw.unit === "deg" || raw.unit === "derece" || raw.unit === "°";
  return {
    ...raw,
    unit: isDeg ? "°" : raw.unit || "mm",
    exportUnit: isDeg ? "deg" : raw.exportUnit || raw.unit || "mm",
    min: Number(raw.min ?? -4),
    max: Number(raw.max ?? 4),
    step: Number(raw.step ?? (isDeg ? 0.5 : 0.1)),
    view: raw.view || "front",
  };
}

export async function loadToolsConfig(url = "/tools.json") {
  try {
    const res = await fetch(url, { cache: "no-store" });
    if (!res.ok) {
      return {
        tools: DEFAULT_SOZLESME_TOOLS.map(normalizeTool),
        source: "fallback",
        hasGeometryWeights: false,
      };
    }
    const data = await res.json();
    const list = Array.isArray(data?.tools) && data.tools.length > 0
      ? data.tools.map(normalizeTool)
      : DEFAULT_SOZLESME_TOOLS.map(normalizeTool);
    const hasGeometryWeights = list.some(
      (t) => Array.isArray(t.vertices) && t.vertices.length > 0 && Array.isArray(t.weights)
    );
    return {
      tools: list,
      source: "tools.json",
      hasGeometryWeights,
    };
  } catch {
    return {
      tools: DEFAULT_SOZLESME_TOOLS.map(normalizeTool),
      source: "fallback",
      hasGeometryWeights: false,
    };
  }
}

/** Rodrigues eksen etrafında döndürme (pivot etrafında angleRad) */
function rotatePointAroundAxis(px, py, pz, pivot, axis, angleRad) {
  const dx = px - pivot[0];
  const dy = py - pivot[1];
  const dz = pz - pivot[2];

  const len = Math.hypot(axis[0], axis[1], axis[2]) || 1;
  const kx = axis[0] / len;
  const ky = axis[1] / len;
  const kz = axis[2] / len;

  const cosA = Math.cos(angleRad);
  const sinA = Math.sin(angleRad);
  const dot = kx * dx + ky * dy + kz * dz;

  // v_rot = v*cos + (k x v)*sin + k*(k.v)*(1 - cos)
  const cx = ky * dz - kz * dy;
  const cy = kz * dx - kx * dz;
  const cz = kx * dy - ky * dx;

  return [
    pivot[0] + dx * cosA + cx * sinA + kx * dot * (1 - cosA),
    pivot[1] + dy * cosA + cy * sinA + ky * dot * (1 - cosA),
    pivot[2] + dz * cosA + cz * sinA + kz * dot * (1 - cosA),
  ];
}

/**
 * computeVertexNormals + UV dikişi düzeltmesi: aynı FLAME vertex'inin GLB kopyaları
 * (flameIdMap grupları) ortak, normalize normal alır; burunda ışık çizgisi kalmaz.
 */
export function computeSeamlessNormals(geometry, flameIdMap, flameIdAttr) {
  geometry.computeVertexNormals();
  let idToGlbIndices = flameIdMap && flameIdMap.size > 0 ? flameIdMap : null;
  if (!idToGlbIndices) {
    if (!flameIdAttr) return;
    let cache = geometry.userData.seamlessNormalsCache;
    if (!cache || cache.attr !== flameIdAttr || cache.version !== flameIdAttr.version ||
        cache.count !== flameIdAttr.count) {
      idToGlbIndices = new Map();
      for (let gi = 0; gi < flameIdAttr.count; gi++) {
        const fid = Math.round(flameIdAttr.getX(gi));
        let bucket = idToGlbIndices.get(fid);
        if (!bucket) {
          bucket = [];
          idToGlbIndices.set(fid, bucket);
        }
        bucket.push(gi);
      }
      cache = geometry.userData.seamlessNormalsCache = {
        attr: flameIdAttr,
        version: flameIdAttr.version,
        count: flameIdAttr.count,
        map: idToGlbIndices,
      };
    }
    idToGlbIndices = cache.map;
  }

  const normal = geometry.attributes.normal;
  if (!normal) return;
  for (const indices of idToGlbIndices.values()) {
    if (indices.length <= 1) continue;
    let nx = 0;
    let ny = 0;
    let nz = 0;
    for (let i = 0; i < indices.length; i++) {
      const gi = indices[i];
      nx += normal.getX(gi);
      ny += normal.getY(gi);
      nz += normal.getZ(gi);
    }
    const length = Math.hypot(nx, ny, nz) || 1;
    nx /= length;
    ny /= length;
    nz /= length;
    for (let i = 0; i < indices.length; i++) {
      normal.setXYZ(indices[i], nx, ny, nz);
    }
  }
  normal.needsUpdate = true;
}

/**
 * SOZLESME.md Bölüm 4'e göre orijinal vertex dizisine tüm araçları sabit sırayla uygular.
 */
export function applyToolsToGeometry({
  geometry,
  originalPositions,
  flameIdAttr,
  flameIdMap,
  tools,
  values,
  isSampleHead = false,
}) {
  if (!geometry || !originalPositions) return { mode: "none" };
  const posAttr = geometry.attributes.position;
  if (!posAttr) return { mode: "none" };

  // 1) Enes'in harici web/src/tools/ motoru kayıtlıysa doğrudan ona devret
  if (externalToolsEngine) {
    externalToolsEngine({ geometry, originalPositions, flameIdAttr, flameIdMap, tools, values });
    posAttr.needsUpdate = true;
    computeSeamlessNormals(geometry, flameIdMap, flameIdAttr);
    return { mode: "external" };
  }

  const out = posAttr.array;
  out.set(originalPositions);

  const hasWeights = tools.some(
    (t) => Array.isArray(t.vertices) && t.vertices.length > 0 && Array.isArray(t.weights)
  );

  // 2) Resmi tools.json ağırlıkları mevcutsa SOZLESME.md Bölüm 4 formülünü uygula
  if (hasWeights) {
    // FLAME vertex ID -> GLB vertex indeks(ler)i eşlemesi (önceden kurulmuş Map varsa onu kullan)
    let idToGlbIndices = flameIdMap && flameIdMap.size > 0 ? flameIdMap : null;
    if (!idToGlbIndices && flameIdAttr) {
      idToGlbIndices = new Map();
      for (let gi = 0; gi < flameIdAttr.count; gi++) {
        const fid = Math.round(flameIdAttr.getX(gi));
        let bucket = idToGlbIndices.get(fid);
        if (!bucket) {
          bucket = [];
          idToGlbIndices.set(fid, bucket);
        }
        bucket.push(gi);
      }
    }

    for (const tool of tools) {
      const val = Number(values[tool.id] ?? 0);
      if (Math.abs(val) < 1e-6) continue;
      if (!Array.isArray(tool.vertices) || !Array.isArray(tool.weights)) continue;

      const isRotate = tool.kind === "rotate";
      const pivot = tool.pivot || [0, -18, 82];
      const axis = tool.axis || [1, 0, 0];

      for (let i = 0; i < tool.vertices.length; i++) {
        const flameIdx = tool.vertices[i];
        const w = Number(tool.weights[i] ?? 0);
        if (w === 0) continue;

        const targets = idToGlbIndices ? idToGlbIndices.get(flameIdx) : [flameIdx];
        if (!targets) continue;

        if (isRotate) {
          const rad = ((val * w) * Math.PI) / 180;
          for (const gi of targets) {
            const b = gi * 3;
            const [nx, ny, nz] = rotatePointAroundAxis(out[b], out[b + 1], out[b + 2], pivot, axis, rad);
            out[b] = nx;
            out[b + 1] = ny;
            out[b + 2] = nz;
          }
        } else {
          const dir = Array.isArray(tool.direction?.[0]) ? tool.direction[i] : tool.direction;
          if (!dir) continue;
          const dx = val * w * dir[0];
          const dy = val * w * dir[1];
          const dz = val * w * dir[2];
          for (const gi of targets) {
            const b = gi * 3;
            out[b] += dx;
            out[b + 1] += dy;
            out[b + 2] += dz;
          }
        }
      }
    }

    posAttr.needsUpdate = true;
    computeSeamlessNormals(geometry, idToGlbIndices, flameIdAttr);
    return { mode: "tools.json" };
  }

  // 3) Yalnızca örnek test kuklasında (SampleHeadMM) karşılaştırma ve perde testi için yumuşak önizleme
  if (isSampleHead) {
    const hump = Number(values.dorsal_hump ?? 0);
    const proj = Number(values.tip_projection ?? 0);
    const rotDeg = Number(values.tip_rotation ?? 0);
    const tipW = Number(values.tip_width ?? 0);
    const alarW = Number(values.alar_base_width ?? 0);
    const dorsW = Number(values.dorsal_width ?? 0);

    const anyActive = hump || proj || rotDeg || tipW || alarW || dorsW;
    if (anyActive) {
      const count = posAttr.count;
      const pivot = [0, -18, 92];
      const axis = [-1, 0, 0];

      for (let i = 0; i < count; i++) {
        const b = i * 3;
        let x = out[b];
        let y = out[b + 1];
        let z = out[b + 2];
        if (z < 55) continue;

        // Burun sırtı kemeri (mm)
        if (hump) {
          const w = Math.exp(-((x / 12) ** 2 + ((y + 8) / 14) ** 2));
          z += hump * w;
        }
        // Burun ucu çıkıklığı (mm)
        if (proj) {
          const w = Math.exp(-((x / 14) ** 2 + ((y + 32) / 13) ** 2));
          z += proj * w;
        }
        // Burun ucu kalkıklığı (derece)
        if (rotDeg) {
          const w = Math.exp(-((x / 16) ** 2 + ((y + 32) / 15) ** 2));
          const rad = ((rotDeg * w) * Math.PI) / 180;
          [x, y, z] = rotatePointAroundAxis(x, y, z, pivot, axis, rad);
        }
        // Burun ucu genişliği (simetrik, her taraf yarım mm)
        if (tipW) {
          const w = Math.exp(-(((Math.abs(x) - 8) / 10) ** 2 + ((y + 32) / 11) ** 2));
          x += Math.sign(x) * (tipW * 0.5) * w;
        }
        // Kanat tabanı genişliği (simetrik)
        if (alarW) {
          const w = Math.exp(-(((Math.abs(x) - 14) / 11) ** 2 + ((y + 38) / 10) ** 2));
          x += Math.sign(x) * (alarW * 0.5) * w;
        }
        // Burun sırtı genişliği (simetrik)
        if (dorsW) {
          const w = Math.exp(-(((Math.abs(x) - 7) / 9) ** 2 + ((y + 10) / 16) ** 2));
          x += Math.sign(x) * (dorsW * 0.5) * w;
        }

        out[b] = x;
        out[b + 1] = y;
        out[b + 2] = z;
      }
    }

    posAttr.needsUpdate = true;
    computeSeamlessNormals(geometry, flameIdMap, flameIdAttr);
    return { mode: "sample-preview" };
  }

  // Gerçek kafa GLB'si var ama tools.json henüz gelmediyse sahte deformasyon üretme
  posAttr.needsUpdate = true;
  computeSeamlessNormals(geometry, flameIdMap, flameIdAttr);
  return { mode: "waiting-tools-json" };
}
