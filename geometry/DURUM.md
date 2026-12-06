# Geometri İş Akışı (G — Talha) Durum Günlüğü

Dal: `talha/geometri` · Donanım: GTX 1650 4 GB / i5-11400H · Ortam: `/home/clar/Projects/Hackathon/.venv/bin/python`

## Çalışanlar

### S1 — Çok görüşlü FLAME 2023 Open fit + bindirme görüntüleri (Tamamlandı)
- **Koordinat doğrulaması (`SOZLESME.md` §0):** `+x = kişinin solu` (önden bakıldığında sağ; `FLAME_masks.pkl`: `left_ear` x≈+0,076 m, `right_ear` x≈−0,077 m; sağ el kuralı `x × y = z`).
- **Çözücü (`geometry/fit.py`):** Ortak 300 boyutlu `shape` vektörü + görüş başına perspektif kamera `(R, t, f)` (EXIF `FocalLengthIn35mmFilm` ile başlatılır, yoksa `1.2 * W`) + zayıf düzenlenmiş görüş başına 100 boyutlu ifade (`expr`). Değişmeli IRLS Gauss–Newton + blok Schur tümleyeni ile çözülür (Adam'ın yüksek modları büyütme sorunundan kaçınır ve CPU'da ~0,6 s sürer).
- **Kısıtlar ve maskeler:**
  - 105 gömülü MediaPipe noktası (13'ü burunda) + 2 iris merkezi (`MP 468 -> V 4597`, `MP 473 -> V 4051`).
  - ±45° eğik görüşlerde uzak taraftaki öz-oklüzyonlu noktalar (yüzey normali + ışın-üçgen kesişimi + uzak yan maskesi) kapatılır; burun orta hattı açık kalır.
  - Ağız noktaları `shape` ve kamera çözümünden tamamen hariç tutulur (sentetik doğrulama: 40 px ağız kaymasında nötr kafa farkı `0.000000 mm`); son adımda yalnız `view_verts` ifadesi için ağızla ince ayar yapılır.
  - 11,7 mm yatay iris çapı ile metrik ölçek denetimi (`quality.iris_scale_check`) ve yakın-ön görüşlerde ±0,5 mm ölü bölgeli yumuşak ölçek terimi.
- **Sözleşme ve CLI:** `geometry.fit_person(...)` ve `python -m geometry.cli --images ... --out jobs/<id>/fit.npz`, `SOZLESME.md` §1 şemasıyla birebir uyumlu `fit.npz` ve `overlay_<görünüm>.jpg` üretir.

### S6 — ±90° profil silüetinden burun iyileştirme
- Sırada.

### S8 — Video kareleri yaw kutulama ve ek görüşler
- Sırada.

## Ölçülen Süreler ve Hatalar (S1, 3072×4096 fotoğraflar; 1 mm ≈ 13,5 px)

| Kişi | Yükleme + MP (s) | S1 fit (s) | Bindirme (s) | Toplam (s) | İris ölçek (mm / oran) |
|---|---:|---:|---:|---:|---|
| `kisiA` (3 görüş) | 0,56 | 0,62 | 0,17 | **1,40** | 12,40 mm (1,060 · ok) |
| `kisiB` (3 görüş) | 0,57 | 0,65 | 0,16 | **1,43** | 12,53 mm (1,071 · ok) |

### Görünüm başına yeniden izdüşüm hatası (px, 3072×4096 üzerinde)

| Kişi | Görünüm | Yaw (°) | Görünür nokta | Tümü (px) | Ağızsız (px) | Burun (px) | Ağız (px) | Odak (px) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `kisiA` | `front` | +0,9 | 107 | 11,57 | 12,18 | **8,95** | 10,44 | 12531 |
| `kisiA` | `right45` (`obl1`) | −31,7 | 62 | 12,24 | 13,39 | **11,98** | 10,65 | 12543 |
| `kisiA` | `left45` (`obl2`) | +39,9 | 58 | 9,30 | 10,85 | **8,25** | 6,75 | 8282 |
| `kisiB` | `front` | +2,6 | 107 | 9,92 | 11,81 | **7,38** | 6,46 | 8290 |
| `kisiB` | `right45` (`obl1`) | −31,6 | 62 | 9,05 | 9,70 | **5,76** | 8,16 | 8281 |
| `kisiB` | `left45` (`obl2`) | +34,2 | 62 | 9,21 | 10,59 | **7,39** | 7,30 | 8282 |

### Sentetik test sonuçları (`geometry/tests/`)
- `test_flame_and_contract.py`: topoloji, `+x` yönü, 379/379 burun ayna involüsyonu, `fit.npz` şeması — GEÇTİ.
- `test_synthetic_fit.py`:
  - Tohum 7: yüz `2,78 -> 2,20 mm`, burun **`1,02 -> 0,50 mm`**, yeniden izdüşüm `0,65–0,74 px`, iris `11,84 mm` (`0,66 s`).
  - Tohum 13: yüz `7,81 -> 5,12 mm`, burun **`3,08 -> 0,98 mm`**, iris `11,21 mm` (`0,65 s`).
  - Ağız hariç tutma: 40 px ağız kaymasında nötr kafa farkı `0,000000 mm` — GEÇTİ.

## Açık Konular / Gözlemler
- `kisiA` `left45` bindirmesinde burun ucu ve sırtının profilde ~2–3 mm şablona çekik kaldığı açıkça görülüyor (R4); S6 profil silüeti iyileştirmesi doğrudan bunu çözecek.
- `mediapipe_landmark_embedding.npz` çene/yanak dış hattı içermediğinden `kisiB` gibi dar yüzlerde yanak/çene çerçevesi hafif geniş kalabiliyor (burun ve gözleri etkilemiyor; gerekirse S6 profil hizalamasında dikkat edilecek).
- `.venv` içinde `pytest` kurulu değil; testler hem pytest uyumlu (`def test_...`) hem doğrudan `python geometry/tests/test_*.py` ile çalıştırılabilir yazıldı.
