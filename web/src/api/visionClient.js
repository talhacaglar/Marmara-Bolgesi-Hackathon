/**
 * SOZLESME.md Bölüm 3 — vision/ sunucusu istemcisi.
 *
 * - GET /health -> {"ok": true, "device": "cuda" | "cpu"}
 * - POST /reconstruct (multipart: front, right, left, right_profile, left_profile — herhangi en az 3; X-Token)
 *   - 200 -> model/gltf-binary + X-Timings + X-Fallback
 *   - 422 -> {"warnings": [...]}
 */

export async function checkVisionHealth(baseUrl, token = "") {
  const cleanUrl = baseUrl.replace(/\/+$/, "");
  const headers = token ? { "X-Token": token } : {};
  const t0 = performance.now();
  const res = await fetch(`${cleanUrl}/health`, { headers });
  const latencyMs = Math.round(performance.now() - t0);
  if (!res.ok) {
    throw new Error(`Sunucu yanıtı: HTTP ${res.status}`);
  }
  const data = await res.json();
  return { ...data, latencyMs };
}

export async function reconstructHead(baseUrl, token, files) {
  const cleanUrl = baseUrl.replace(/\/+$/, "");
  const form = new FormData();
  for (const key of ["front", "right", "left", "right_profile", "left_profile", "video"]) {
    if (files[key]) {
      form.append(key, files[key]);
    }
  }

  const headers = token ? { "X-Token": token } : {};
  const res = await fetch(`${cleanUrl}/reconstruct`, {
    method: "POST",
    headers,
    body: form,
  });

  if (res.status === 422) {
    const err = await res.json();
    return { ok: false, status: 422, warnings: err.warnings ?? ["Fotoğraflar doğrulanamadı."], timings: err.timings ?? null };
  }
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`Üretim başarısız (HTTP ${res.status}): ${text.slice(0, 160)}`);
  }

  const timingsRaw = res.headers.get("X-Timings");
  let timings = null;
  if (timingsRaw) {
    try {
      timings = JSON.parse(timingsRaw);
    } catch {
      timings = null;
    }
  }
  const fallback = res.headers.get("X-Fallback") || "unknown";
  const glbBuffer = await res.arrayBuffer();
  return { ok: true, status: 200, glbBuffer, timings, fallback };
}
