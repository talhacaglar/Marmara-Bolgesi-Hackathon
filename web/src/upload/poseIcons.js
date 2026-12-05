/**
 * Klinik sade çizgi stilinde (1.5px stroke) örnek kafa poz çizimleri (PDF Bölüm 7.1).
 * Emoji kullanılmaz; tek renk ve tutarlı çizgi kalınlığı korunur.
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
  right: `
    <svg viewBox="0 0 88 104" width="76" height="90" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <path d="M48 15c15 0 24 14 23 33-1 19-10 34-24 34-12 0-21-9-23-22l-5-3 4-7c0-19 10-35 25-35Z" />
      <path d="M24 44l-5 10 6 2" />
      <path d="M31 41h6" />
      <path d="M32 66c4 1.5 8 1.5 11 0" />
      <path d="M62 47c3 0 5 3 5 7s-2 7-5 7" opacity="0.55" />
      <path d="M29 94c5-7 11-10 19-10 8 0 14 3 18 10" opacity="0.45" />
    </svg>
  `,
  left: `
    <svg viewBox="0 0 88 104" width="76" height="90" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <path d="M40 15c-15 0-24 14-23 33 1 19 10 34 24 34 12 0 21-9 23-22l5-3-4-7c0-19-10-35-25-35Z" />
      <path d="M64 44l5 10-6 2" />
      <path d="M51 41h6" />
      <path d="M45 66c3 1.5 7 1.5 11 0" />
      <path d="M26 47c-3 0-5 3-5 7s2 7 5 7" opacity="0.55" />
      <path d="M22 94c4-7 10-10 18-10 8 0 14 3 19 10" opacity="0.45" />
    </svg>
  `,
};
