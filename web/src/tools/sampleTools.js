const REGIONS = [
  { id: "dorsal_hump", label: "Burun sırtı kemeri", min: -4, max: 2, view: "right_profile", y: -8, height: 17, width: 14 },
  { id: "tip_projection", label: "Burun ucu çıkıklığı", min: -4, max: 4, view: "right_profile", y: -33, height: 14, width: 17 },
  { id: "tip_rotation", label: "Burun ucu kalkıklığı", min: -15, max: 15, view: "right_profile", y: -33, height: 17, width: 19, pivot: [0, -25, 100] },
  { id: "tip_width", label: "Burun ucu genişliği", min: -3, max: 1, view: "basal", y: -34, height: 12, width: 10, side: 8 },
  { id: "alar_base_width", label: "Kanat tabanı genişliği", min: -4, max: 2, view: "basal", y: -41, height: 13, width: 10, side: 15 },
  { id: "dorsal_width", label: "Burun sırtı genişliği", min: -2, max: 2, view: "front", y: -8, height: 20, width: 11, side: 7 },
];

export function sampleTools(original, flameIds) {
  return REGIONS.map(({ id, label, min, max, view, y, height, width, side, pivot }) => {
    const vertices = [];
    const weights = [];
    const direction = [];
    for (let vertex = 0; vertex < flameIds.count; vertex++) {
      const x = original[vertex * 3];
      const dy = (original[vertex * 3 + 1] - y) / height;
      const z = original[vertex * 3 + 2];
      const dx = (Math.abs(x) - (side ?? 0)) / width;
      const radius = dx * dx + dy * dy;
      if (z < 75 || radius >= 1) continue;

      vertices.push(flameIds.getX(vertex));
      weights.push((1 - radius) ** 2);
      // Her iki yan toplam genişlik değişiminin yarısı kadar hareket eder.
      direction.push(side ? [Math.max(-1, Math.min(1, x / 4)) / 2, 0, 0] : [0, 0, 1]);
    }
    const peak = Math.max(...weights);
    const normalized = weights.map((weight) => weight / peak);
    return pivot
      ? { id, label, unit: "deg", min, max, step: 0.5, view, kind: "rotate", vertices, weights: normalized, pivot, axis: [-1, 0, 0] }
      : { id, label, unit: "mm", min, max, step: 0.1, view, kind: "translate", vertices, weights: normalized, direction };
  });
}
