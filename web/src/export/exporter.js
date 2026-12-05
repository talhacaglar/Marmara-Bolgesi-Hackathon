/**
 * SOZLESME.md Bölüm 5 — Dışa aktarma (F12).
 *
 * Çıktılar:
 * - <prefix>.glb                 (orijinal, düzenlenmemiş dokulu model)
 * - <prefix>_sonrasi.glb         (araçlar uygulanmış dokulu model)
 * - <prefix>_degisiklikler.json  (yalnız sıfırdan farklı değişiklikler)
 */

function toLocalIsoWithOffset(date = new Date()) {
  const pad = (n) => String(Math.floor(Math.abs(n))).padStart(2, "0");
  const tzOffsetMin = -date.getTimezoneOffset();
  const sign = tzOffsetMin >= 0 ? "+" : "-";
  const offH = pad(tzOffsetMin / 60);
  const offM = pad(tzOffsetMin % 60);
  return (
    `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}` +
    `T${pad(date.getHours())}:${pad(date.getMinutes())}:${pad(date.getSeconds())}` +
    `${sign}${offH}:${offM}`
  );
}

export function sanitizePrefix(raw) {
  const cleaned = String(raw || "kisi1")
    .trim()
    .replace(/[^a-zA-Z0-9_-]+/g, "_")
    .replace(/^_+|_+$/g, "");
  return cleaned || "kisi1";
}

export function buildChangesPayload({ prefix = "kisi1", tools, values }) {
  const safe = sanitizePrefix(prefix);
  const changes = [];
  for (const tool of tools) {
    const val = Number(values[tool.id] ?? 0);
    if (Math.abs(val) < 1e-6) continue;
    changes.push({
      id: tool.id,
      value: Number(val.toFixed(2)),
      unit: tool.exportUnit || (tool.unit === "°" ? "deg" : tool.unit || "mm"),
    });
  }
  return {
    version: 1,
    model: `${safe}.glb`,
    created: toLocalIsoWithOffset(new Date()),
    changes,
  };
}

export function triggerDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function downloadChangesJson({ prefix = "kisi1", tools, values }) {
  const safe = sanitizePrefix(prefix);
  const payload = buildChangesPayload({ prefix: safe, tools, values });
  const blob = new Blob([JSON.stringify(payload, null, 2) + "\n"], {
    type: "application/json;charset=utf-8",
  });
  triggerDownload(blob, `${safe}_degisiklikler.json`);
  return payload;
}

export function downloadGlbBuffer(arrayBuffer, filename) {
  const blob = new Blob([arrayBuffer], { type: "model/gltf-binary" });
  triggerDownload(blob, filename);
}

/**
 * GLTFExporter özel attribute'lara bir "_" daha ekler.
 * Yalnız JSON semantiklerini düzeltir; BIN ve sonraki chunk'lar byte-byte korunur.
 */
export function fixFlameIdName(glbArrayBuffer) {
  if (!(glbArrayBuffer instanceof ArrayBuffer) || glbArrayBuffer.byteLength < 20) {
    throw new Error("Geçersiz GLB: başlık eksik.");
  }
  const input = new DataView(glbArrayBuffer);
  const totalLength = glbArrayBuffer.byteLength;
  if (
    input.getUint32(0, true) !== 0x46546c67 ||
    input.getUint32(4, true) !== 2 ||
    input.getUint32(8, true) !== totalLength ||
    input.getUint32(16, true) !== 0x4e4f534a
  ) {
    throw new Error("Geçersiz GLB 2.0 başlığı veya JSON chunk'ı.");
  }

  const jsonLength = input.getUint32(12, true);
  const jsonEnd = 20 + jsonLength;
  if (jsonLength % 4 !== 0 || jsonEnd > totalLength) {
    throw new Error("Geçersiz GLB JSON uzunluğu.");
  }
  for (let offset = jsonEnd; offset < totalLength;) {
    if (offset + 8 > totalLength) throw new Error("Eksik GLB chunk başlığı.");
    const length = input.getUint32(offset, true);
    if (length % 4 !== 0 || offset + 8 + length > totalLength) {
      throw new Error("Geçersiz GLB chunk uzunluğu.");
    }
    offset += 8 + length;
  }

  const json = JSON.parse(
    new TextDecoder("utf-8", { fatal: true }).decode(new Uint8Array(glbArrayBuffer, 20, jsonLength))
  );
  const renameAttributes = (attributes) => {
    if (!attributes) return;
    for (const name of Object.keys(attributes)) {
      if (!name.startsWith("__")) continue;
      const fixed = name.replace(/^_+/, "_");
      if (Object.prototype.hasOwnProperty.call(attributes, fixed) && attributes[fixed] !== attributes[name]) {
        throw new Error(`GLB attribute adı çakışıyor: ${name} → ${fixed}`);
      }
      attributes[fixed] = attributes[name];
      delete attributes[name];
    }
  };
  for (const mesh of json.meshes || []) {
    for (const primitive of mesh.primitives || []) {
      renameAttributes(primitive.attributes);
      for (const target of primitive.targets || []) renameAttributes(target);
    }
  }

  const encoded = new TextEncoder().encode(JSON.stringify(json));
  const paddedLength = Math.ceil(encoded.byteLength / 4) * 4;
  const output = new ArrayBuffer(20 + paddedLength + totalLength - jsonEnd);
  const bytes = new Uint8Array(output);
  bytes.set(new Uint8Array(glbArrayBuffer, 0, 20));
  bytes.fill(0x20, 20, 20 + paddedLength);
  bytes.set(encoded, 20);
  bytes.set(new Uint8Array(glbArrayBuffer, jsonEnd), 20 + paddedLength);
  const header = new DataView(output);
  header.setUint32(8, output.byteLength, true);
  header.setUint32(12, paddedLength, true);
  return output;
}
