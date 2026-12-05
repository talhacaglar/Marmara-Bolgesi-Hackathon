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
