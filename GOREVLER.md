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
06.30'dan sonra `main`'e yalnız entegrasyon sorumlusu (Musa) merge eder.

## Kalite turu (6 Ara 05.10–09.30): karartı, binme, çene hattı

Görsel kontrolde çene, kulak, saç ve boyunda karartı ve üst üste binme görüldü. Altı kişide (`kisiA`–`kisiF`,
güncel `main`, L0) ölçüldü. Kanıtı kendi makinende üret:

```bash
python -m server.cli --input data/kisiC --out jobs/diag_kisiC --mode quality   # her kişi için bir iş
python tools/kalite_tani.py                                                  # jobs/diag_* hepsini ölçer
# → jobs/kanit/index.html (tablo + görseller), jobs/kanit/<iş>/metrics.json
```

**Gizlilik:** `jobs/kanit/` görselleri gönüllü yüzü içerir. Yalnız kendi ekranında aç; repoya koyma,
buluta ya da AI aracına (Gemini/agy, Claude, Copilot…) verme. AI'ye yalnız kod ve `metrics.json` gider.

Bulgular (sayılar altı kişinin aralığı):
- **B1 Boyun/kulak dibi kararıyor (hata).** S11 saç boyası FLAME `scalp` maskesini kullanıyor; maske ensede
  y=−137 mm'ye iniyor ve yalnız yüz/alın çıkarılıyor. Boyun texellerinin %60'ı saç rengine boyanıyor
  (parlaklık 34–58, boynun kalanı 109–148); kulak texellerinin %7'si de. Koyu boyun %61–68.
  Prototip düzeltmeyle %1–8.
- **B2 Çene altı kararıyor.** Kaynak fotoğraftaki boyun değil (%0–18); karartı çenenin aşağı bakan
  yüzeyinde: koyu texel %36–75 (öne bakan çenede %3–12). Ön kamera burayı çok yatık görüyor, gölge dokuya
  işleniyor; görüntüleyici ışığı ikinci kez karartıyor.
- **B3 Çene hattı/yüz ovali serbest → binme.** Fit yalnız 105 iç nokta kullanıyor. Çene ucu −9,5…+8,5 mm,
  alt yüz genişliği −10…+25 mm sapıyor; 45°'de model çenesinin %5–9'u arka plana düşüyor. Son doku 45°
  kamerasından çizilince fotoğraftan yüzde 6–19, çenede 11–20 parlaklık birimi ayrılıyor (önden 2–5).
  Harmanlamanın kendi hayaleti küçük (güçlü binme ≤%1,5): binme esas olarak geometriden.
- **B4 Kulak oturmuyor.** Profilde model kulağının %70–97'si saça düşüyor (kisiA sağ, kisiF iki yan);
  kulak texellerinin %36–58'i fotoğrafsız düz renk; ön görünümde kulak farkı 28–43.
- **B5 Saç paralaksı.** FLAME kel, saç hacmi dışarıda; her fotoğraf saçı başka yere izdüşürüyor
  (önden saç farkı kisiB/D/F'de 26–75). Kafa derisinin yalnız %32–65'i fotoğraf alıyor.

Paketler. Her paket merge'ten önce `tools/kalite_tani.py` ile altı kişide ölçülür ve "Kabul" sayıları
commit/PR mesajına yazılır. Ölçüt adları `metrics.json` → `ana_sayilar`. 06.30'dan sonra branch adını Musa'ya ver.

- [x] **P1 — Abdulsamet — saç boyası bölgesi (B1), ~20 dk, 05.40.** `texture/`: saç boyama ve
  `visibility.py`'deki "kafa derisinde yalnız saç" kuralı aynı maskeyi kullansın:
  `scalp − neck − left_ear − right_ear`, ayrıca kulağın en alt noktasının altındaki ense deri sayılsın
  (prototip: kişinin nötr `verts`'inde `y > min(y_kulak)`). Kabul: `boyun_koyu_%` ≤ 10 (şu an 61–68),
  yüz metrikleri değişmez.
- [x] **P3 — Abdulsamet — çene altı gölgesi (B2), ~40 dk, 06.30.** Yalnız aşağı bakan (`n_y < −0,25`) çene ve
  boyun texellerinde düşük frekanslı parlaklık kazancı (üst sınır ~1,6; ayrıntı/sakal korunur).
  Kabul: `cene_alt_yuzey_koyu_%` ≤ 25 (şu an 36–75), ön çene farkı ≤ 5 kalır.
- [x] **P4 — Abdulsamet — kulaklar (B4), ~45 dk, 07.30.** Aynı taraf görüntüsünde model kulağının %35'ten
  fazlası saç/arka plana düşüyorsa o görüntü kulakta kullanılmaz; kulağın öne bakan kenarı ön fotoğraftan;
  dolgu yakın kulak derisinin tonuyla. Kabul: `kulak_on_izdusum_farki` belirgin düşer (şu an 28–43),
  kulakta saç renkli texel kalmaz.
- [x] **P5 — Abdulsamet — saç (B5), zaman kalırsa, ~1 sa.** Saf kafa derisinde görüş karıştırma yerine bölge
  başına tek kaynak; dikiş düşük kontrastlı yere. Asıl çözüm (saç kabuğu) "Zaman kalırsa"da kalır.
- [x] **P2 — Talha — yüz ovali terimi (B3), ~2 sa, 07.30.** `geometry/fit.py`: MediaPipe'ın 21 yüz ovali noktası
  (önde hepsi, 45°'de uzak taraf), kayan kontur eşleşmesi, Huber, kalite kapısı (kötüleşirse eski fit).
  Kabul: `|cene_ucu_mm|` ≤ 3, `|alt_yuz_genislik_mm|` ≤ 5, `cene_45_arka_plan_%` ≤ 3,
  `cene_45_izdusum_farki` en az %25 düşer; iç nokta hatası %10'dan fazla kötüleşmez. Kodu Claude yazar,
  agy yalnız kod ve metrik inceler.
  Sonuç (dal `talha/cene-ovali`, w=0.2, kişiA–F): alt yüz genişliği 6/6 PASS (önce 1/6, D +25→+4 mm);
  45° çene arka planda 2/6 PASS, toplam %46,5→%28,7; çene ucu 3/6; 45° izdüşüm farkı düşmedi; iç nokta hatası
  değişmedi. Bilinen kayıp: F'nin profilinde çene arka plana daha çok taşıyor (%32,5→%43,6).
- [x] **P6 — Enes — kabul testi, ~30 dk, 05.45.** `tools/kalite_tani.py` çıktısına yukarıdaki eşiklerle
  PASS/FAIL tablosu ekle (ör. `--esik` bayrağı ya da `nosetools/tests` yanında bir test); şu anki `main`
  için temel değerleri NOTLAR.md'ye yaz. Paket sahipleri buna göre ölçer.
  → Eşikler `tools/kabul.py` (`ESIKLER`, `GORELI`); `kalite_tani.py` tabloyu kendisi basar. Ölçmeden yalnız
  tablo: `python tools/kabul.py [jobs/kanit/ozet.json]`. Göreli ölçütlerin temeli `tools/kalite_temel.json`
  (iş adı → `ana_sayilar`, varsayılan `--temel`). Enes'in makinesinde yalnız `kisi_a` vardı; kisiA–F
  temelini fotoğrafları olan, `main`'de koşup `ana_sayilar`'ı bu dosyaya ekler. Tablo: NOTLAR.md.
- [~] **P7 — Musa — görüntüleyicide çifte gölge (B2), ~30 dk, 07.00.** Dokuda çene altı gölgesi zaten var;
  görüntüleyici ışığı bunu ikinci kez koyulaştırmasın (üstten ışığı yumuşat, alttan zayıf yarımküre dolgu).
  `bottom` ve `right90` görünümünde kendi ekranında önce/sonra bak. Ayrıca P1–P6 merge'leri (06.30 sonrası).
  Doğal ışık düzeltmesi ve P1/P3/P4/P6 entegrasyonu `musa/kalite-entegrasyon` dalında. Açık NASA
  örneğiyle önce/sonra geçildi. `kisiA`–`kisiF` kabulü, P2 ve P5 ile ana dala entegrasyon bekliyor.

## Görev listesi

### Kurulum (02.50–03.10, herkes)
- [ ] SOZLESME.md'yi oku, kendi `isim/konu` branch'ini aç — herkes
  Musa tamamladı (`musa/kalite-entegrasyon`).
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
- [x] 04.30: S1 + tek görüş doku tarayıcıda dönüyor — Musa (tek ön fotoğraf, L1, bkz. NOTLAR.md)
- [ ] 05.30: iki 4060'ta `kisiA` ve `kisiB` uçtan uca; süreler ve bindirmeler NOTLAR.md'ye — Musa
- [~] 06.30–07.30: saniyeli saatle zamanlı prova, aday etiket — Musa (iki otomatik tarayıcı turu çalıştı, ekip provası ve etiket bekliyor)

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
