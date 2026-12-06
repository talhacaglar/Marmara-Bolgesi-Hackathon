/**
 * Clinical aesthetic rhinoplasty procedure & profile presets.
 *
 * Every preset maps strictly onto the 12 calibrated FLAME tools defined in `web/tools.json`
 * (SOZLESME.md §3), grounded in modern preservation & structural rhinoplasty guidelines:
 *   - Nasolabial angle (NLA): Men 90–95°, Women 95–105°
 *   - Nasofrontal angle (NFA): 115–130° (radix harmony)
 *   - Goode tip-projection ratio: 0.55–0.60
 *   - Supratip break: subtle 0.3–0.6 mm smooth contour transition (no harsh dorsal step)
 *
 * Parameter combinations are explicitly balanced so overlapping tools (e.g., nose_length +
 * tip_projection, or dorsal_hump + supratip) never over-compress the nostril roof or pinch the tip.
 */

export const PRESET_INTENSITIES = [
  { id: 'mild', label: 'Hafif', scale: 0.65 },
  { id: 'standard', label: 'Standart', scale: 1.0 },
  { id: 'strong', label: 'Belirgin', scale: 1.2 },
];

export const RHINOPLASTY_PRESETS = [
  {
    id: 'hump_reduction',
    group: 'procedure',
    name: 'Koruyucu Kemer',
    subtitle: 'Let-Down · Dorsal sırt',
    view: 'right90',
    description:
      'Preservation (Let-Down) yaklaşımıyla kemik-kıkırdak kemeri pürüzsüzce indirir, doğal dorsal sırt çizgisini korur.',
    values: {
      dorsal_hump: -2.5,
      dorsal_width: -0.5,
    },
  },
  {
    id: 'tip_plasty',
    group: 'procedure',
    name: 'Tipplasti',
    subtitle: 'Dome sütür · Burun ucu',
    view: 'right90',
    description:
      'Kemik çatıya dokunmadan transdomal/interdomal sütür etkisiyle burun ucunu yuvarlak ve zarifçe kaldırır.',
    values: {
      tip_rotation: 5.5,
      tip_width: -1.1,
      tip_projection: -0.4,
      columella_show: -0.4,
    },
  },
  {
    id: 'alarplasty',
    group: 'procedure',
    name: 'Alarplasti',
    subtitle: 'Weir kesisi · Kanat',
    view: 'bottom',
    description:
      'Modifiye Weir kesi prensibiyle geniş burun kanadı tabanını ve kanat açıklığını (flare) doğal kavisle daraltır.',
    values: {
      alar_base_width: -2.2,
      alar_flare: -0.9,
    },
  },
  {
    id: 'septorhinoplasty',
    group: 'procedure',
    name: 'Septorinoplasti',
    subtitle: 'Aks & orta hat hizalama',
    view: 'front',
    description:
      'Eğri burun aksını yüz orta düzlemine hizalar ve burun sırtı simetrisini dengeler.',
    values: {
      deviation: 90,
      dorsal_width: -0.4,
    },
  },
  {
    id: 'natural_straight',
    group: 'profile',
    name: 'Doğal Düz Profil',
    subtitle: 'Erkek / Unisex · 90–95°',
    view: 'right90',
    description:
      'Radiks destekli düz burun sırtı ve 90–95° doğal nazolabial açı hedefleyen dengeli erkek/unisex profil.',
    values: {
      dorsal_hump: -2.1,
      radix: 0.5,
      tip_projection: -0.7,
      tip_rotation: 2.0,
      dorsal_width: -0.6,
      tip_width: -0.6,
      nose_length: -0.6,
      deviation: 60,
    },
  },
  {
    id: 'curved_feminine',
    group: 'profile',
    name: 'Zarif Kavisli',
    subtitle: 'Kadın · 100–105° açı',
    view: 'right90',
    description:
      'Yumuşak dorsal kavis, ince supratip geçişi ve 100–105° bandında kalkık, yuvarlak hatlı burun ucu.',
    values: {
      dorsal_hump: -2.6,
      supratip: -0.4,
      tip_rotation: 7.5,
      tip_projection: -0.4,
      nose_length: -0.7,
      tip_width: -1.2,
      dorsal_width: -0.8,
      alar_base_width: -1.2,
      columella_show: -0.4,
    },
  },
  {
    id: 'reduction_profile',
    group: 'profile',
    name: 'Orantılı Küçültme',
    subtitle: 'Redüksiyon · Goode 0.58',
    view: 'right90',
    description:
      'Uzun ve öne çıkık burnu ideal Goode oranına (0.55–0.60) doğru kıvrımsız ve dengeli biçimde küçültür.',
    values: {
      nose_length: -1.6,
      tip_projection: -1.3,
      dorsal_hump: -1.8,
      tip_rotation: 3.5,
      alar_base_width: -1.5,
      tip_width: -0.9,
      columella_show: -0.5,
    },
  },
  {
    id: 'frontal_refinement',
    group: 'profile',
    name: 'Ön Yüz İnceltme',
    subtitle: 'Osteotomi · Dorsal hat',
    view: 'front',
    description:
      'Lateral osteotomi ve yumuşak uç inceltme etkisiyle önden bakışta keskin köşe oluşturmadan net dorsal hatlar verir.',
    values: {
      dorsal_width: -1.3,
      tip_width: -1.4,
      alar_base_width: -1.9,
      alar_flare: -0.8,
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
    // Deviation (%) shouldn't exceed 100% even at high intensity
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
