# Görevler

Durumlar: `[ ]` yapılacak · `[~]` sürüyor · `[x]` bitti · `[!]` tıkandı (senkronda konuşulur)

Kurallar:
- Her görevin **tek sahibi** var. Sahibi olmayan görev yapılmaz.
- Bir görev ~2 saati geçecekse böl.
- Tıkandıysan 30 dakikadan fazla tek başına uğraşma; `[!]` koy ve söyle.
- Görevi bitirince: commit + push + burada `[x]`.
- Parçalar birbirine yalnız [SOZLESME.md](SOZLESME.md) üzerinden bağlanır.
- Seçenek kodları (S1, S6…) [araştırma raporundaki](<reports/Fotoğraftan 3D kafa yaklaşım seçenekleri.md>) kodlardır.

## Roller

| Kod | Kişi | Rol | Klasör | Teslim ettiği |
|---|---|---|---|---|
| G | Talha | Geometri: fit, burun profili, video | `geometry/` | `fit.npz`, bindirme görüntüleri |
| D | Abdulsamet | Doku ve arka uç | `server/`, `texture/` | API, `model.glb`, basamak merdiveni |
| Ö | Musa | Önyüz, entegrasyon, sunum | `web/` | Görüntüleyici, karşılaştırma, dışa aktarma |
| A | Enes | Burun araçları ve kalite katmanı | `nosetools/` | `web/tools.json`, testler, RealDenseFace kararı |

Talha'nın geometri görevi Antigravity CLI'da (Gemini 4 Neon XHigh) yürütülüyor, Claude çıktıyı kontrol ediyor.
06.30'dan sonra `main`'e yalnız entegrasyon sorumlusu (Musa) merge eder. 07.30 kod dondurmadan sonra herkes sunuma ve cilaya geçer.

## Görev listesi

### Kurulum (02.50–03.10, herkes)
- [ ] SOZLESME.md'yi oku, kendi `isim/konu` branch'ini aç — herkes
- [x] İki 4060'ta `nvidia-smi`, `torch.cuda`, MediaPipe, `nvcc --version` kontrolü; sonuç NOTLAR.md'ye — Abdulsamet
- [ ] Makine B'de RealDenseFace için ayrı conda ortamı, ağırlıkları indirmeye başla (~1,2 GB) — Enes
- [x] three.js r187 ve camera-controls'u `web/vendor/` altına yerel al (CDN yok) — Musa

### Talha — geometri (G)
- [x] S1: MediaPipe noktalarıyla çok görüşlü FLAME fit; ortak şekil, görüş başına perspektif kamera (EXIF odağıyla başlat), görünürlük maskesi, ağız noktaları şekilden hariç, iris ile ölçek kontrolü — 04.30
- [x] Her görünüm için bindirme görüntüsü (`overlay_<görünüm>.jpg`) — 04.30
- [x] SOZLESME.md'de `+x` yönünü doğrula ve yaz — 04.30
- [x] S6: ±90° profil silüetinden burun düzeltmesi; profil kamerasını silüetle hizala, yalnız burun maskesinde Laplacian'lı ofset, kalite kapısı (hata düşmezse S1'e dön) — 05.30
- [x] S8: video karelerini yaw kutularına göre seç, fit'e ek görüş olarak ekle — 06.30

### Abdulsamet — doku ve arka uç (D)
- [x] S16: FastAPI iskeleti (yükleme, iş, durum, statik servis), EXIF düzeltme, HEIC, videodan kare çıkarma — 04.30
- [x] S9 ilk sürüm: `flame_uv.npz`'den UV geometri tamponu, z-buffer görünürlük, tek görüş izdüşümü, JPEG dokulu GLB (`_FLAME_ID` özniteliğiyle) — 04.30
- [x] S9 tam sürüm: renk eşleme, baskın görüş + çok bantlı harman, göz/kaş/dudak yalnız önden, kulak yalnız aynı yandan, push-pull dolgu, padding, speküler bastırma — 05.30
- [x] S11: saç derisini fotoğraftaki saç rengiyle boya — 05.30
- [x] L0–L4 basamak merdiveni ve aşama zaman aşımları — 05.30
- [x] Girdi denetimleri: yüz kırpmasında bulanıklık, yaw'dan otomatik yuva ve sol/sağ takası, engellemeyen Türkçe uyarılar — 06.30

### Musa — önyüz, entegrasyon, sunum (Ö)
- [x] S14: GLB yükleme, altı sabit kamera, Neutral ton eşleme + zayıf ışık, tek renderer'la yan yana görünüm — 04.30
- [x] Yükleme ekranı: tek bırakma alanı + etiketli yuvalar, örnek poz çizimi, ilerleme ve süre sayacı — 04.30
- [x] `tools.json`'dan kaydırıcılar, JS deformasyonu (doğrusal toplam → rotasyon → sapma), dikiş-bilinçli normaller — 05.30
- [x] Perde (kaydırmalı) karşılaştırma, araca göre kamera, sıfırla ve geri al — 05.30
- [x] Dışa aktarma: düzenlenmemiş GLB + değişiklik JSON'u — 05.30
- [x] Ölçüm çizgileri, fark haritası, altı görünümlük pafta (PNG) — 06.30
- [x] Zaman kalırsa: "fotoğrafla doğrula" görünümü (bindirmeyi arayüze taşı)

### Enes — burun araçları ve kalite katmanı (A)
- [ ] S2: RealDenseFace'i makine B'de `kisiA` fotoğraflarıyla dene; süre, VRAM, profilde yüz bulma, bindirme kalitesi — 04.30 kapısı
- [x] S12: 6 temel aracın `tools.json`'u (çapa, yön, biharmonik ağırlık, simetri), `landmarks` ve `mirror` — 04.15
- [x] Testler: T1 kesinlik, T3 sıfır durumu, T4 simetri, T5 artefakt — 04.30
- [x] 6 ek araç (kök, uzunluk, kolumella, kanat açıklığı, sapma, uç üstü) — 05.30
- [ ] S2 kapıdan geçtiyse sözleşmeye bağlayan alt süreç bağdaştırıcısı; geçmediyse G'ye S6'da yardım — 05.30
- [x] S18: kalite modu bayrağı, ısınma betiği, UI'dan bağımsız CLI — 06.30
- [x] README "Modeller ve lisanslar" tablosu + "Ticari olmayan bileşenler" listesi (K8) — 06.30

### Entegrasyon ve test
- [ ] 04.30: S1 + tek görüş doku tarayıcıda dönüyor — Musa
- [ ] 05.30: iki 4060'ta `kisiA` ve `kisiB` uçtan uca; süreler ve bindirmeler NOTLAR.md'ye — Musa
- [ ] 06.30–07.30: saniyeli saatle zamanlı prova, aday etiket — Musa

### Sunum
- [ ] Pitch taslağı ve jüri cevapları — Musa
- [ ] Slaytlar (5–7) — Musa
- [ ] Yedek demo videosu — Abdulsamet
- [~] README cilası (kurulum, donanım, mimari — iskelet hazır, 05.30/07.30 4060 süreleri eklenecek) — Enes
- [ ] Prova (en az 2 kez, süre tutarak) — herkes

### Zaman kalırsa
- [ ] S7: DAViD normalleriyle burun sırtı eğriliği (yalnız 05.30'dan sonra boş el varsa) — Talha
- [ ] Saç kabuğu geometrisi (yalnız 05.00'te her şey yeşilse) — Abdulsamet
- [ ] S13: düzenlenmiş GLB dışa aktarımı (araç başına ± morph hedefi) — Musa
