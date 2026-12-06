/**
 * SOZLESME.md §4 API client (same-origin FastAPI server)
 */

export const BLOCKING_WARNING_CODES = new Set(['front_missing', 'face_not_found_front']);

const FALLBACK_WARNING_MESSAGES = {
  front_missing: 'Ön fotoğraf eksik. Lütfen karşıdan çekilmiş bir yüz fotoğrafı ekleyin.',
  face_not_found_front: 'Ön fotoğrafta yüz bulunamadı. Aydınlık ve düz karşıdan çekilmiş bir fotoğraf yükleyin.',
  blur: 'Fotoğraflardan biri biraz bulanık görünüyor; doku keskinliği düşebilir.',
  pose: 'Beklenen kafa açısından sapma algılandı; yine de model üretilebilir.',
  face_small: 'Yüz kadrajda küçük görünüyor; daha yakın çekim ayrıntıyı artırır.',
  glasses: 'Gözlük algılandı; burun kökü çevresinde yansıma görülebilir.',
  lighting: 'Yüzde güçlü tek yönlü ışık/gölge farkı var.',
  profile_unused: 'Profil fotoğrafı hizalanamadığı için yalnızca ön ve ±45° açılar kullanıldı.',
};

export function normalizeWarnings(warnings) {
  if (!Array.isArray(warnings)) return [];
  return warnings.map((w) => {
    if (typeof w === 'string') {
      return {
        code: w,
        message: FALLBACK_WARNING_MESSAGES[w] || w,
        blocking: BLOCKING_WARNING_CODES.has(w),
      };
    }
    const code = w.code || 'warning';
    return {
      code,
      message: w.message || FALLBACK_WARNING_MESSAGES[code] || code,
      blocking: BLOCKING_WARNING_CODES.has(code),
    };
  });
}

export async function createJob({ slots, multiFiles }) {
  const form = new FormData();
  if (multiFiles && multiFiles.length > 0) {
    for (const file of multiFiles) {
      form.append('files', file, file.name);
    }
  } else {
    for (const key of ['front', 'right45', 'left45', 'right90', 'left90', 'video']) {
      if (slots[key]) {
        form.append(key, slots[key], slots[key].name);
      }
    }
  }

  const res = await fetch('/api/jobs', {
    method: 'POST',
    body: form,
  });

  if (!res.ok) {
    let detail = `Sunucu hatası (${res.status})`;
    try {
      const data = await res.json();
      if (data && data.detail) {
        detail = typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail);
      } else if (data && data.message) {
        detail = data.message;
      }
    } catch {
      // keep status text
    }
    throw new Error(detail);
  }

  return res.json(); // { job_id: "..." }
}

export async function fetchJobStatus(jobId, signal) {
  const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`, { signal });
  if (!res.ok) {
    throw new Error(`İş durumu alınamadı (${res.status})`);
  }
  return res.json();
}

export async function fetchArrayBuffer(url) {
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`Model indirilemedi (${res.status})`);
  }
  return res.arrayBuffer();
}

export async function fetchToolsSpec() {
  // Try standard contract path /tools.json first, fallback to ./tools.json for static subpaths
  for (const url of ['/tools.json', './tools.json']) {
    try {
      const res = await fetch(url, { cache: 'no-store' });
      if (res.ok) {
        const json = await res.json();
        if (json && Array.isArray(json.tools)) {
          return json;
        }
      }
    } catch {
      // try next
    }
  }
  return null;
}
