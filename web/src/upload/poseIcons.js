/**
 * Klinik sade çizgi stilinde (1.5px stroke) örnek kafa poz çizimleri (PDF Bölüm 7.1).
 * Emoji kullanılmaz; tek renk ve tutarlı çizgi kalınlığı korunur.
 * Yön kuralı (vision ile aynı): sağ çapraz/profilde yüzün sağ yanı görünür, burun ekranda sağa bakar.
 */

export const POSE_SVGS = {
  front: `
    <svg viewBox="0 0 88 104" width="76" height="90" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <ellipse cx="44" cy="48" rx="26" ry="34" />
      <path d="M44 20v56" stroke-dasharray="2.5 3.5" opacity="0.35" />
      <path d="M32 42h6M50 42h6" />
      <path d="M44 43v13l-3 2h6" />
      <path d="M36 66c3 2.2 13 2.2 16 0" />
      <path d="M26 94c4-7 11-10 18-10s14 3 18 10" opacity="0.45" />
    </svg>
  `,
  left: `
    <svg viewBox="0 0 88 104" width="76" height="90" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <path d="M48 15c15 0 24 14 23 33-1 19-10 34-24 34-12 0-21-9-23-22l-5-3 4-7c0-19 10-35 25-35Z" />
      <path d="M24 44l-5 10 6 2" />
      <path d="M31 41h6" />
      <path d="M32 66c4 1.5 8 1.5 11 0" />
      <path d="M62 47c3 0 5 3 5 7s-2 7-5 7" opacity="0.55" />
      <path d="M29 94c5-7 11-10 19-10 8 0 14 3 18 10" opacity="0.45" />
    </svg>
  `,
  right: `
    <svg viewBox="0 0 88 104" width="76" height="90" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <path d="M40 15c-15 0-24 14-23 33 1 19 10 34 24 34 12 0 21-9 23-22l5-3-4-7c0-19-10-35-25-35Z" />
      <path d="M64 44l5 10-6 2" />
      <path d="M51 41h6" />
      <path d="M45 66c3 1.5 7 1.5 11 0" />
      <path d="M26 47c-3 0-5 3-5 7s2 7 5 7" opacity="0.55" />
      <path d="M22 94c4-7 10-10 18-10 8 0 14 3 19 10" opacity="0.45" />
    </svg>
  `,
  // Profiller: tam yandan; burun ekranda sağa (sağ profil) ya da sola (sol profil) bakar, kulak ortada
  right_profile: `
    <svg viewBox="0 0 88 104" width="76" height="90" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <path d="M42 14c-16 0-26 13-26 30 0 12 5 21 12 27l1 13h24l2-8h6c3 0 4-2 4-5v-6l4-2-3-5 3-1-6-14c0-17-8-29-21-29Z" />
      <path d="M38 44c-3 0-5 3-5 7s2 7 5 7" opacity="0.55" />
      <path d="M59 42h5" />
      <path d="M24 94c4-6 11-9 19-9s14 3 18 9" opacity="0.45" />
    </svg>
  `,
  left_profile: `
    <svg viewBox="0 0 88 104" width="76" height="90" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <path d="M46 14c16 0 26 13 26 30 0 12-5 21-12 27l-1 13H35l-2-8h-6c-3 0-4-2-4-5v-6l-4-2 3-5-3-1 6-14c0-17 8-29 21-29Z" />
      <path d="M50 44c3 0 5 3 5 7s-2 7-5 7" opacity="0.55" />
      <path d="M24 42h5" />
      <path d="M27 94c4-6 10-9 18-9s15 3 19 9" opacity="0.45" />
    </svg>
  `,
};
