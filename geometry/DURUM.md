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

### S6 — ±90° profil silüetinden burun iyileştirme (Tamamlandı)
- **İki aşamalı profil segmentasyonu (`geometry/profile.py`):** `assets/selfie_multiclass_256x256.tflite` ile önce tam fotoğrafta yüz derisi (`sınıf 3`) kutusu bulunur, ardından %35 paylı sıkı yüz kırpmasında yüksek çözünürlüklü güven haritalarıyla alt-piksel (`0,5` geçişi) ten–arka plan sınırı çıkarılır; alın kakülü (`saç` sınırı) ve yaka/boyun otomatik dışlanır.
- **Profil kamerası hizalaması (`align_profile_camera`):** `FLAME_masks.pkl['nose']` hariç tutularak yalnız alın–dudak–çene dış hattı (sürekli kenar-zarf izdüşümü) simetrik Huber Chamfer mesafesiyle kaba ızgara (`yaw ±12°`, `roll ±8°`, ölçek) + Powell ince ayarıyla `(yaw, pitch, roll, tx, ty, tz)` olarak çözülür. Hizalanan `right90`/`left90` kameraları `source='silhouette'` etiketiyle `fit.npz`'ye eklenir (S9 yan/kulak dokusu için de hazır).
- **Laplacian'lı yalnız-burun ofseti (`refine_nose_from_profiles`):** Yalnız `FLAME_masks.pkl['nose']` içindeki 341 iç köşe çözülür; 38 sınır köşesi ve burun dışı tüm köşeler tam `0` tutulur. Nazyon–subnazale (`V 3560`–`V 3551`) bandındaki profil silüetine kontur-normali (point-to-line) artığıyla kotanjant Laplacian (`w_lap = 2,5e5`), yumuşak ayna simetrisi (`379/379` involüsyon) ve ön genişlik çapası ile seyrek doğrusal sistem çözülür; ofset genliği `4,0 mm` ile sınırlanır.
- **Kalite kapısı ve yumuşak geri adım:** Ham ofset üçgen normal değişimini `35°` üstüne çıkarırsa tüm iyileştirmeyi atmak yerine ikili aramayla `≤32°` olacak en büyük katsayı (`backoff_scale`) bulunur. Yön uyumsuzluğu, kötü hizalama (`sym_err > %6,5 yüz boyu`), hâlâ bozuk üçgenler (`≥35°` veya ters üçgen), ya da kontur hatasının anlamlı azalmaması (`after >= 0,96 * before` veya `after_mm >= 3,0`) durumunda S1 sonucuna geri dönülür (`nose_refined=False`).

### S8 — Video kareleri yaw kutulama ve ek görüşler (Tamamlandı)
- **Yaw kutulama ve keskinlik seçimi (`geometry/video.py`):** Çıkarılmış video kareleri (`video_frames: list[str]`, veya CLI `--video-frames` / `--video`) MediaPipe Face Landmarker ile taranır. `−70°…+70°` aralığı 10°'lik kutulara (`−75°…+75°`, en çok 15 kutu) ayrılır; her dolu kutudan 256×256 yüz kırpması üzerindeki çözünürlükten bağımsız Laplacian varyansı (`blur_score`) en yüksek kare seçilir.
- **Bellek ve birleşik fit:** Tarama sırasında yalnız kazanan ≤15 kare bellekte tutulur; `video_000`, `video_001`… adlarıyla (`source='mp'`) doğrudan S1 çok görüşlü Schur Gauss–Newton çözücüsüne eklenir ve bindirme görüntüleri (`overlay_video_000.jpg`…) üretilir. Seçim istatistikleri `quality['video']` alanına yazılır.

## Ölçülen Süreler ve Hatalar (S1 + S6, 5× 3072×4096 fotoğraf; 1 mm ≈ 13,5 px)

| Kişi | Yükleme + MP (s) | S1 fit (s) | S6 profil (s) | Bindirme (s) | Toplam (s) | Basamak | İris ölçek (mm / oran) |
|---|---:|---:|---:|---:|---:|---|---|
| `kisiA` (5 görüş, 3072×4096) | 0,83 | 0,66 | 4,07 | 0,20 | **5,82** | `L0` | 12,40 mm (1,060 · ok) |
| `kisiB` (5 görüş, 3072×4096) | 0,82 | 0,72 | 4,19 | 0,20 | **6,00** | `L0` | 12,53 mm (1,071 · ok) |
| `kisiC` (yeni `kisiA`, 1536×2048) | — | — | — | — | **5,50** | `L0` | 11,89 mm (1,016 · ok) |
| `kisiD` (yeni `kisiB`, 1536×2048) | — | — | — | — | **5,16** | `L0` | 12,14 mm (1,038 · ok) |
| `kisiE` (5 görüş, 1536×2048) | — | — | — | — | **5,06** | `L0` | 12,60 mm (1,077 · ok) |
| `kisiF` (5 görüş, 1125×2000) | — | — | — | — | **5,18** | `L0` | 12,32 mm (1,053 · ok) |
| `kisiF` + gerçek `video.mp4` (5 + 9 kare) | — | — | — | — | **8,10** | `L0` | 11,99 mm (1,025 · ok) |

### Yeni geliştirme seti (`kisiC`–`kisiF`) S6 ve S8 özeti
- `kisiC`: silüet `5,20 -> 2,72 mm`, `backoff=0,848`, maks ofset `3,39 mm`, maks normal Δ `31,96°` (`L0`).
- `kisiD`: silüet `1,61 -> 0,69 mm`, `backoff=1,0`, maks ofset `2,52 mm`, maks normal Δ `16,97°` (`L0`).
- `kisiE`: silüet `3,34 -> 0,85 mm`, `backoff=1,0`, maks ofset `4,00 mm`, maks normal Δ `26,84°` (`L0`).
- `kisiF`: silüet `1,45 -> 1,16 mm` (videolu `1,64 -> 1,34 mm`), `51/51` video karesinde yüz bulundu, 9 yaw kutusu (`−40°…+40°`) seçildi (`L0`).

### S6 profil silüeti hataları (nazyon–subnazale bandı)

| Kişi | Profil | Yaw / Pitch / Roll (°) | Burunsuz hizalama (px) | Önce (px / mm) | Sonra (px / mm) | Maks ofset (mm) | Maks normal Δ (°) | Kapı |
|---|---|---|---:|---|---|---:|---:|---|
| `kisiA` | `right90` | −85,2 / −0,3 / +1,4 | 32,3 | 44,47 / 3,98 | **16,67 / 1,49** | 4,00 | 20,7 | GEÇTİ |
| `kisiA` | `left90` | +83,0 / +8,2 / +0,3 | 54,8 | 24,52 / 2,00 | **13,08 / 1,06** | 4,00 | 20,7 | GEÇTİ |
| `kisiB` | `right90` | −87,2 / +0,4 / −4,3 | 10,0 | 21,94 / 2,47 | **6,97 / 0,79** | 3,91 | 21,2 | GEÇTİ |
| `kisiB` | `left90` | +94,5 / +6,8 / +5,6 | 14,7 | 17,03 / 1,68 | **6,35 / 0,63** | 3,91 | 21,2 | GEÇTİ |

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

- `test_profile_refine.py`:
  - Sentetik +3 mm kemer ve uç çıkıntısı kurtarma (eğik/kaymış ±90° kameralarla): silüet `1,97 -> 0,68 mm`, **3D orta çizgi hatası `1,94 -> 0,73 mm`**, sınır ofseti `0,000000 mm`, burun dışı `0,000000 mm`, maks ofset `3,35 mm` — GEÇTİ.
  - Kalite kapısı testleri (ters yönlü profil, 90 px gürültülü bozuk kontur, sıfır-kazanç durumu): tümünde `nose_refined=False` ve S1 aynen korundu — GEÇTİ.
  - Normal-açı geri adım testi (`test_normal_backoff_preserves_smooth_refinement`): `backoff=0,662`, maks normal Δ `31,99°`, silüet `3,55 -> 1,78 mm`, `L0` korundu — GEÇTİ.

- `test_video_selection.py`:
  - 10° yaw kutulama (`−70°…+70°`, dışarıdaki `±80°` kareler elenir) ve kutu başına en keskin kare seçimi — GEÇTİ.
  - Sentetik 14 görüşlü fit (3 fotoğraf + 11 kalibrasyonsuz video karesi, `−60°…+60°`): tohum 13 burun hatası `3,08 -> 0,74 mm` (3 fotoğrafla `0,98 mm`'ydi), yüz `7,81 -> 3,85 mm`, süre `2,98 s` — GEÇTİ.
  - Gerçek `kisiA` fotoğraflarından türetilmiş 720p keskin + bulanık video kareleriyle uçtan uca `fit_person`: 3/3 keskin kareyi seçti (`bins=[-30, 0, 40]`), `overlay_video_000..002.jpg` ve `fit.npz` üretti (`2,27 s`) — GEÇTİ.
- Toplu koşucu: `python -m geometry.tests.run_all` (10/10 test; `pytest geometry/tests/` ile de tam uyumlu).

## Açık Konular / Gözlemler
- `kisiA` `right90` fotoğrafında ağız hafif aralık ve alın saçla kısmen örtülü olduğu için burunsuz hizalama hatası `kisiB`'ye göre biraz daha yüksek (`32–55 px` vs `10–15 px`), fakat burun silüet hatası yine de `3,98 -> 1,49 mm` ve `2,00 -> 1,06 mm` indirildi ve bindirmelerde burun konturu temiz oturuyor.
- `kisiA` ve `kisiE` burunlarında ofset `4,0 mm` üst sınırına ulaşıyor; `kisiC`'de geri adım ölçeklemesi (`0,848`) normal sıçramasını `31,96°` altında tutarak `L0` sonucunu korudu.
- `kisiF` gerçek 5 saniyelik kafa çevirme videosu (`data/kisiF/video.mp4`, 478×850, 30 fps) ile S8 uçtan uca doğrulandı (9 yaw kutusu, `−40°…+40°`, toplam `8,10 s`).
- `.venv` içinde `pytest` kurulu değil; tüm testler hem `pytest` uyumlu hem `python -m geometry.tests.run_all` ile çalıştırılabilir.
