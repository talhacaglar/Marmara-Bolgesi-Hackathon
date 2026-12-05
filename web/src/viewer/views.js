/**
 * SOZLESME.md Bölüm 6 — 6 standart görünüm.
 *
 * Eksenler (FLAME 2023 Open ile aynı, birim: mm):
 * - +Y yukarı, +Z yüzün baktığı yön (öne), +X kişinin soluna.
 * - Orijin: iki göz bebeğinin ortası.
 * - Kişinin kendi sağı -X yönündedir; dolayısıyla +45°/+90° (sağ) kamerası -X tarafındadır.
 */

export const STANDARD_VIEWS = [
  { id: "front", label: "Ön", badge: "0°", yawDeg: 0, pitchDeg: 0, key: "1" },
  { id: "right_oblique", label: "Sağ çapraz", badge: "+45°", yawDeg: 45, pitchDeg: 0, key: "2" },
  { id: "right_profile", label: "Sağ profil", badge: "+90°", yawDeg: 90, pitchDeg: 0, key: "3" },
  { id: "left_oblique", label: "Sol çapraz", badge: "−45°", yawDeg: -45, pitchDeg: 0, key: "4" },
  { id: "left_profile", label: "Sol profil", badge: "−90°", yawDeg: -90, pitchDeg: 0, key: "5" },
  { id: "basal", label: "Alt", badge: "60°", yawDeg: 0, pitchDeg: -60, key: "6" },
];

export const VIEW_BY_ID = Object.fromEntries(STANDARD_VIEWS.map((v) => [v.id, v]));

/**
 * Verilen görünüm kimliği, hedef nokta ve sabit kamera mesafesi için
 * kamera konumunu (x, y, z) hesaplar.
 */
export function computeViewPosition(viewId, distance, target = { x: 0, y: 0, z: 0 }) {
  const view = VIEW_BY_ID[viewId] ?? VIEW_BY_ID.front;
  const yaw = (view.yawDeg * Math.PI) / 180;
  const pitch = (view.pitchDeg * Math.PI) / 180;

  // yaw > 0 (kişinin sağı) => -X tarafı; pitch < 0 (alttan bakış) => -Y tarafı
  const cosPitch = Math.cos(pitch);
  const x = target.x - distance * cosPitch * Math.sin(yaw);
  const y = target.y + distance * Math.sin(pitch);
  const z = target.z + distance * cosPitch * Math.cos(yaw);
  return { x, y, z };
}
