# Görevler

Durumlar: `[ ]` yapılacak · `[~]` sürüyor · `[x]` bitti · `[!]` tıkandı (senkronda konuşulur)

Kurallar:
- Her görevin **tek sahibi** var. Sahibi olmayan görev yapılmaz.
- Bir görev ~2 saati geçecekse böl.
- Tıkandıysan 30 dakikadan fazla tek başına uğraşma; `[!]` koy ve söyle.
- Görevi bitirince: commit + push + burada `[x]`.
- Parçalar arası veri biçimi [SOZLESME.md](SOZLESME.md)'de. Biçimi değiştirmek isteyen önce etkilenenlere söyler.

## Roller

| Kişi | Rol | Puan etkisi | Klasör (dosya sahipliği) | Branch öneki |
|---|---|---|---|---|
| Talha | **Geometri:** FLAME'i 3 fotoğrafa oturtma, kamera pozları, iris ile mm ölçeği | A (40) temeli | `vision/fit/` | `talha/` |
| Enes | **Burun:** silüete göre kişiye özgü burun, 6 aracın deformasyonu ve mm doğrulaması | A3–A4 + B (30) | `vision/nose/`, `web/src/tools/` | `enes/` |
| Abdulsamet | **GPU ve backend:** sunucu, hattın birleştirilmesi, doku çıkarma, GPU hızı, test üretim makinesi (RTX 4060) | A2 + hız bonusu | `vision/app.py`, `vision/pipeline.py`, `vision/texture/` | `abdulsamet/` |
| Musa Emre | **Arayüz ve entegrasyon:** Three.js uygulaması, yükleme, 6 görünüm, öncesi/sonrası, dışa aktarma; merge ritmi, sunum | C (20) + D (10) | `web/` (`web/src/tools/` hariç) | `musa/` |

Kendi klasörünün dışındaki dosyayı büyük ölçüde değiştireceksen önce sahibine haber ver.
Ortak dosyalar (README, KARAR, PLAN, `requirements.txt`) küçük ve hızlı commit'lerle değişir.

## Bağımlılık

```
Talha (fit: mesh + kamera pozları) ──► Enes (burun ince ayarı) ──► Abdulsamet (doku + GLB) ──► Musa (gösterim)
                                        Enes (araç ağırlıkları, tools.json) ─────────────────► Musa (kaydırıcılar)
```

Kimse beklemez: herkes ilk saatlerde mevcut geçici hatla (`vision/reconstruct.py`, MediaPipe yüz ağı + ön doku)
ya da ortalama FLAME kafasıyla çalışır; gerçek parça gelince yalnız girdi değişir.

## Görev listesi

### Hemen (15.30 senkronundan önce ya da hemen sonra)
- [x] FLAME 2023 Open kaydı ve indirme; dosyayı ekibe özel paylaş (repoya girmez) — Talha
- [x] RTX 4060'ta CUDA + PyTorch + `vision/requirements.txt` kurulumu, `/health` → `cuda` — Abdulsamet
- [x] `web/` iskeleti (Vite + Three.js), geçici GLB'yi ekranda döndürme — Musa
- [ ] Geliştirme seti gelince iki makineye de `data/` altına koyma (repoya girmez), aynı klasör yapısı — Musa
- [ ] Ek veri setlerini makinesine indirme ([NOTLAR.md](NOTLAR.md) dağılım tablosu) — Abdulsamet, Musa
- [ ] [SOZLESME.md](SOZLESME.md) üzerinde 15.30'da 10 dk uzlaşma — herkes

### Talha — geometri
- [x] FLAME yükleme (PyTorch), ortalama kafayı GLB olarak dışa verme (herkes bununla başlar)
- [x] MediaPipe noktaları ↔ FLAME vertex eşlemesi (yüz noktası gömme tablosu)
- [x] Görüntü başına kamera pozu (PnP ile başlangıç)
- [x] Çok görüntülü landmark fit: ortak şekil + görüntü başına poz, ±90°'de landmark ağırlığı düşük (profil kamerası şimdilik ±90° varsayımı; silüetle iyileştirme açık)
- [x] İris çapıyla (11,7 mm) mm ölçeği; IPD ile tutarlılık kontrolü (gerçek fotoğrafla deneme: `python -m vision.fit.iris on.jpg`)
- [ ] Çıktıyı sözleşmedeki `FitResult` biçiminde verme; geliştirme setinde gözle kontrol

### Enes — burun
- [x] FLAME burun bölgesi maskesi (vertex listesi) ve araç bölgeleri (sırt, uç, kanatlar, kolumella)
- [x] Fotoğraflarda burun silüeti/kenarı çıkarma (±45°, ±90°) ve 13 çapa hedefi (`vision/nose/silhouette.py`; gözle kontrol: `python -m vision.nose.debug_silhouette`)
- [x] Burun ofsetleri: yalnız burun noktaları, Laplacian + simetri düzenlemeli, 13 çapaya (ön, ±45°) oturtma (`vision/nose/refine.py`; gözle kontrol: `python -m vision.nose.debug_silhouette --cache … --refine`)
- [x] Burun ofsetlerine silüet terimi (İP 3 aşama 2): yalnız profil (±90°) görüntülerinden; profil kamerası FitResult'a girince kendiliğinden devreye girer
- [x] 6 temel aracın deformasyon tanımı → `web/public/tools.json` (vertex, ağırlık, yön; `python -m vision.nose.make_tools`)
- [x] Araç deformasyonunun JS uygulaması, simetri, yumuşak geçiş: Musa'nın `web/src/viewer/deformBridge.js`'i tools.json'ı `_FLAME_ID` eşlemesiyle uyguluyor; gerçek kafada 6 araç uç değerlerde ölçüldü (İP 4)
- [x] Burun hattının gerçek fotoğrafla uçtan uca testi (İP 4): `X-Fallback: full`, burun 0,4–0,7 sn, burun dışı vertex'ler fit'le birebir (`python -m vision.nose.e2e_check`)
- [x] mm/derece doğrulama testi: her araçta ölçülen değişim = kaydırıcı değeri (`python -m vision.nose.test_nose`)
- [x] Kafa kalitesi ölçümü (K0): `python -m vision.eval.diag <foto> <cikti> --compare <eski report.json>`; baseline `data/eval/baseline/` (Talha seti)
- [ ] _(zaman kalırsa)_ 6 ek araç, ölçüm çizgileri

### Abdulsamet — GPU ve backend
- [x] `vision/pipeline.py`: kontrol → fit → burun → doku → GLB; her adımın süresi `X-Timings`'te
- [x] Doku: UV'ye izdüşüm, görünürlük × açı ağırlığı, renk eşitleme, harmanlama, görünmeyen bölgeyi doldurma
- [x] GLB yazımı (UV dikişlerinde vertex sırası korunarak, bkz. sözleşme)
- [ ] GPU hızlandırma; hedef yüklemeden modele < 1 dk, ölçüm tablosu
- [~] Zaman aşımlı yedek merdiveni (tam hat → burun ayarı kapalı → ortalama FLAME + doku → geçici yüz ağı)
- [ ] Test üretim provası ×2 (saat görünür ekran kaydıyla), Musa'nın makinesiyle paralel

### Musa — arayüz ve entegrasyon
- [x] Yükleme ekranı: 3 etiketli alan, örnek poz, uyarıları gösterme, ilerleme + geçen süre
- [x] Model ekranı: dokulu model, döndür/yakınlaştır, 6 standart görünüm, araca göre kamera
- [x] Araç paneli: kaydırıcılar + anlık değer, geri al, sıfırla (Enes'in `tools.json`'ı ile)
- [x] Karşılaştırma: yan yana + perde, aynı kamera, "Öncesi"/"Sonrası" etiketleri
- [x] Dışa aktarma: orijinal GLB + düzenlenmiş GLB + değişiklik JSON'u
- [ ] Senkronlarda `main`'i uçtan uca çalıştırma; T+18 sonrası tek merge eden kişi
- [ ] İkinci RTX 4060: CUDA + PyTorch + vision kurulumu; yedek test üretim makinesi olarak prova

### Entegrasyon ve test
- [ ] Uçtan uca demo akışı çalışıyor (geliştirme setinden 1 kişi) — Musa
- [ ] Geliştirme setindeki tüm kişilerde 10 dk altında model — Abdulsamet

### Sunum
- [ ] Pitch taslağı ve 5–7 slayt — Musa
- [ ] Jüri sorularına teknik cevaplar ([SUNUM.md](SUNUM.md)) — Talha, Enes, Abdulsamet kendi kısımları
- [ ] Yedek demo videosu — Musa
- [ ] README cilası: kurulum, donanım, modeller ve lisansları — Abdulsamet
- [ ] Prova (en az 2 kez, 5 dk, süre tutarak) — herkes

### Zaman kalırsa
Sıra [KARAR.md](KARAR.md)'de.
