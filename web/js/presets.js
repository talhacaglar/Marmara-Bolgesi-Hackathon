/**
 * Classic clinical aesthetic rhinoplasty procedure presets.
 *
 * Every preset maps strictly onto the 12 calibrated FLAME tools defined in `web/tools.json`
 * (SOZLESME.md §3), using clinically standard mm / degree ranges (Arden 2017; PMC7209896).
 */

export const PRESET_INTENSITIES = [
  { id: 'mild', label: 'Hafif', scale: 0.65 },
  { id: 'standard', label: 'Standart', scale: 1.0 },
  { id: 'strong', label: 'Belirgin', scale: 1.25 },
];

export const RHINOPLASTY_PRESETS = [
  {
    id: 'hump_reduction',
    group: 'procedure',
    name: 'Kemer Törpüleme',
    subtitle: 'Dorsal sırt düzleştirme',
    view: 'right90',
    description:
      'Burun sırtındaki kemik-kıkırdak kemeri törpüleyip sırt genişliğini hafifçe toparlar.',
    values: {
      dorsal_hump: -2.8,
      dorsal_width: -0.9,
      supratip: -0.4,
    },
  },
  {
    id: 'tip_plasty',
    group: 'procedure',
    name: 'Tipplasti',
    subtitle: 'Burun ucu kaldırma & inceltme',
    view: 'right90',
    description:
      'Kemik yapıya dokunmadan burun ucunu yukarı döndürür, inceltir ve kolumellayı toparlar.',
    values: {
      tip_rotation: 7.5,
      tip_width: -1.8,
      tip_projection: -0.6,
      columella_show: -0.7,
      supratip: -0.5,
    },
  },
  {
    id: 'alarplasty',
    group: 'procedure',
    name: 'Alarplasti',
    subtitle: 'Burun kanadı daraltma',
    view: 'bottom',
    description:
      'Geniş burun kanadı tabanını ve kanat açıklığını (flare) daraltarak delikleri dengeler.',
    values: {
      alar_base_width: -2.6,
      alar_flare: -1.3,
      tip_width: -0.8,
    },
  },
  {
    id: 'septorhinoplasty',
    group: 'procedure',
    name: 'Eğrilik Düzeltme',
    subtitle: 'Septorinoplasti · orta hat',
    view: 'front',
    description:
      'Eğri burun aksını yüz orta düzlemine hizalar ve burun sırtı simetrisini dengeler.',
    values: {
      deviation: 90,
      dorsal_width: -0.5,
    },
  },
  {
    id: 'natural_straight',
    group: 'profile',
    name: 'Doğal Düz Profil',
    subtitle: 'Düz sırt · 90–95° doğal açı',
    view: 'right90',
    description:
      'Kemerin alındığı, aşırı kavis olmadan doğal ve dengeli (erkek/unisex) düz profil.',
    values: {
      dorsal_hump: -2.4,
      tip_projection: -1.0,
      tip_rotation: 3.0,
      dorsal_width: -0.8,
      tip_width: -0.9,
      nose_length: -1.0,
      deviation: 60,
    },
  },
  {
    id: 'curved_barbie',
    group: 'profile',
    name: 'Kavisli / Barbie',
    subtitle: 'Yumuşak kavis · +10° kalkık uç',
    view: 'right90',
    description:
      'Belirgin supratip kavis, 100–105° bandında kalkık ve zarif inceltilmiş burun ucu.',
    values: {
      dorsal_hump: -3.2,
      supratip: -1.4,
      tip_rotation: 10.0,
      tip_projection: -1.2,
      tip_width: -2.0,
      dorsal_width: -1.2,
      alar_base_width: -1.6,
      nose_length: -2.2,
      columella_show: -0.6,
    },
  },
  {
    id: 'reduction_profile',
    group: 'profile',
    name: 'Küçültme & Kısaltma',
    subtitle: 'Boy & çıkıntı dengeleme',
    view: 'right90',
    description:
      'Uzun ve öne çıkık burnu Goode oranına (0.55–0.60) yaklaştıracak şekilde orantılı küçültür.',
    values: {
      nose_length: -3.2,
      tip_projection: -2.5,
      dorsal_hump: -2.0,
      tip_rotation: 5.0,
      alar_base_width: -1.8,
      tip_width: -1.4,
      columella_show: -1.0,
    },
  },
  {
    id: 'frontal_refinement',
    group: 'profile',
    name: 'İnce & Rafine',
    subtitle: 'Ön yüz inceltme (0°)',
    view: 'front',
    description:
      'Geniş burun sırtını, etli burun ucunu ve kanat tabanını önden görünümde incelterek netleştirir.',
    values: {
      dorsal_width: -1.6,
      tip_width: -2.2,
      alar_base_width: -2.2,
      alar_flare: -1.1,
      deviation: 70,
    },
  },
];

/**
 * Resolve a preset's tool values scaled by `scale` and strictly clamped/quantized to `toolsSpec`.
 */
export function resolvePresetValues(preset, toolsSpec, scale = 1.0) {
  const out = {};
  const tools = toolsSpec?.tools || [];
  for (const t of tools) {
    const raw = preset?.values?.[t.id];
    if (raw == null) {
      out[t.id] = 0;
      continue;
    }
    const min = Number(t.min ?? -4);
    const max = Number(t.max ?? 4);
    const step = Number(t.step ?? 0.1) || 0.1;
    // Deviation (%) shouldn't exceed 100% even at 1.25x
    const scaled = Number(raw) * scale;
    const clamped = Math.min(max, Math.max(min, scaled));
    const quantized = Math.round(clamped / step) * step;
    out[t.id] = Math.abs(quantized) < 1e-6 ? 0 : Number(quantized.toFixed(4));
  }
  return out;
}

/**
 * Format a compact human-readable tooltip summarizing a preset's active clinical parameters.
 */
export function formatPresetTooltip(preset, toolsSpec, scale = 1.0) {
  const vals = resolvePresetValues(preset, toolsSpec, scale);
  const byId = new Map((toolsSpec?.tools || []).map((t) => [t.id, t]));
  const lines = [preset.description];
  const parts = [];
  for (const [id, v] of Object.entries(vals)) {
    if (Math.abs(v) < 1e-6) continue;
    const t = byId.get(id);
    if (!t) continue;
    const unit = t.unit === 'deg' ? '°' : t.unit === '%' ? '%' : ` ${t.unit}`;
    const sign = v > 0 && t.unit !== '%' ? '+' : '';
    const numStr = t.unit === '%' ? String(Math.round(v)) : v.toFixed(1);
    parts.push(`${t.label}: ${sign}${numStr}${unit}`);
  }
  if (parts.length > 0) {
    lines.push(parts.join(' · '));
  }
  return lines.join('\n');
}
