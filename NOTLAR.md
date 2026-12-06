# Etkinlik Notları

Kaynaklar: [Hackathon_3D_Burun_Yarisma_Raporu.pdf](Hackathon_3D_Burun_Yarisma_Raporu.pdf) (asıl belge, 13 sayfa)
ve sponsor sunumu <https://deck.prosicht.com/v/12gii1pd2r> (7 slayt, raporun özeti).
Çelişki olursa **rapor esastır**.

## Etkinlik bilgileri

- **Ad / yer:** Marmara Bölgesi Yapay Zekâ Hackathonu · Sakarya Üniversitesi Bilgisayar ve Bilişim Bilimleri Fakültesi
- **Konu (sponsor: Pro Sicht):** Fotoğraftan 3D burun simülasyonu. 3 telefon fotoğrafından (ön, sağ ve sol ~45°)
  kişinin kendisi gibi görünen dokulu 3D kafa; burnu kaydırıcılarla mm/derece cinsinden düzenleme;
  6 standart görünümde öncesi/sonrası karşılaştırma.
- **Başlangıç – bitiş:** 5–6 Aralık 2026, 24 saat. **Geliştirme 6 Aralık 12.30'da biter** (kod dondurma, sürüm etiketi).
- **Test üretimi:** 6 Aralık 12.30–13.00. Gizli setteki 3 kişinin fotoğraf ve videosu herkese aynı anda verilir.
  Kişi 1 zorunlu, Kişi 2–3 isteğe bağlı. Bir kişinin modeli en fazla 10 dk'da çıkmalı.
  **Kişi 1'in modeli çıkmazsa takım puan alamaz.** Üretim baştan sona saat görünür şekilde ekran kaydına alınır.
- **Teslim:** hackathon.prosicht.com, organizasyonun verdiği 6 karakterlik takım koduyla.
  Ekran kaydı 13.00'te yüklenir. Panel sunumdan önce kapanır; sonra ekleme ve silme yapılamaz.
  Sınır: dosya başına 2 GB, takım başına 6 GB.
- **Teslim edilecekler:** repo linki (açık ya da jüriye erişimli); README (kurulum, donanım, modeller ve lisansları,
  kısa mimari); her test modeli (GLB ya da OBJ + doku) ve değişiklik JSON'u; test üretim ekran kaydı; canlı demo
  (+ önerilen 2–3 dk video); 5–7 slaytlık PDF/PPTX.
- **Sunum:** 13.30–16.00 arası, takım başına **en fazla 5 dk**.
- **Kurallar:** Hazır açık modeller serbest; her birinin lisansı sunumda söylenir, ticari olmayanlar README'de ayrıca işaretlenir.
  **Ücretli/kapalı 3D üretim ve rekonstrüksiyon API'leri yasak.** Kodlama asistanları serbest. Hazır şablon ve kütüphane serbest,
  ama çekirdek akış yarışma süresince yazılmalı. Donanım takımın kendisinin ve sunumda beyan edilir.
- **Kullanım hakkı:** Kodun, modellerin ve arayüzün kullanım hakkı Pro Sicht'e geçer; portföyde göstermeye devam edebiliriz.
  Gönüllü yüzleri ve onlardan üretilen modeller portföyde **gösterilemez**.
- **Wi-Fi:**
- **İletişim kanalı (Discord/Slack):**

## Puanlama (100 temel + en fazla 35 bonus)

Otomatik ölçüm yok. Jüri her modeli kişinin gerçek yüzüyle aynı açılardan yan yana koyup gözle puanlar.

- **A. Benzerlik ve gerçekçilik: 40.** Yalnız Kişi 1 için puanlanır. A1 tanınırlık, A2 ten dokusu (dikiş izi yok),
  A3 burun profili (±90°), A4 burun ön ve alt görünüm, A5 model bütünlüğü (delik, sivri çıkıntı yok).
  Her madde 0–4 seviyeyle puanlanır. **2D çıktı ya da dokusuz mesh: A = 0.**
- **B. Burun araçları: 30.** 6 temel araç (24): çalışıyor mu, birim tutarlı mı, geçiş yumuşak mı, sonuç simetrik ve anatomik mi.
  6 ek araç: 6.
- **C. Öncesi/sonrası: 20.** 6 standart görünüm, yan yana ve perde görünümü, araca göre kamera geçişi,
  ölçüm çizgileri, fark haritası, pafta.
- **D. Sunum ve teknik derinlik: 10.** Netlik, yaklaşımın gerekçesi, lisans beyanı, sınırların açıkça söylenmesi, demo akıcılığı.
- **Bonuslar:** hız (Kişi 1, yüklemeden düzenlenebilir modele) <5 dk +5 · <3 dk +10 · **<1 dk +20**;
  video kullanımı +5; Kişi 2 ve 3 için ayrı ayrı +5 (10 dk içinde ve en az "kabul edilebilir" benzerlik).

## Rapordan ve sunumdan çıkan notlar

- Burun **kişinin kendi burnu** olmalı; şablonun ortalama burnu kabul edilmez. Rapor, tek görüntüden şablon tahmininin
  burnu ortalamaya çektiği konusunda açıkça uyarıyor.
- Sponsor sunumundaki örnek kafa saçsız, düz ten rengi bir şablon. Saç modellemek beklenmiyor gibi görünüyor;
  yüz dokusu esas.
- Sunumdaki araç maketi (slayt 5) beklenen arayüzü gösteriyor: solda öncesi, sağda sonrası; üstte Profil / Ön / Alt / Çapraz;
  altta 6 kaydırıcı ve anlık değer. Önyüzü bu düzene yakın kuralım.
- Birim çelişkisi: maket "uç kalkıklığı"nı mm gösteriyor, rapor **derece (±15°)** diyor. Raporu esas alıyoruz.
- Çekim koşulları sağlanmazsa (bulanık, yüz yok, poz yanlış, gözlük) uygulama teknik olmayan dille uyarmalı.

## Kişisel veri

- Geliştirme seti açılışta verilir (gönüllülerin ön, ±45°, ±90° fotoğrafları ve videoları); gizli set test üretiminde gelir.
- Yüz fotoğrafları **internete yüklenmez, paylaşılmaz, etkinlik sonunda silinir.** Bu yüzden her şey localhost'ta çalışır,
  bulut deploy yok.
- Fotoğraflar ve üretilen modeller `data/` altında durur; bu klasör `.gitignore`'da. **Repoya yüz fotoğrafı ya da yüz modeli girmez.**

## Mentorlar ve jüri

| İsim | Uzmanlık / şirket | Notlar |
|---|---|---|
| | | |

Mentorları erken kullanın, özellikle model seçimi ve lisans sorularında.

## Kullanılabilecek açık modeller (rapor önerisi, lisanslarıyla)

| Katman | Seçenek | Lisans notu |
|---|---|---|
| Yüz noktaları | MediaPipe Face Landmarker (478 3D nokta) | Apache 2.0 |
| Kafa şablonu | FLAME 2023 Open (sabit topoloji) | Model CC-BY-4.0; hazır doku verisi CC BY-NC-SA, kullanmıyoruz. **İndirmek için kayıt gerekiyor.** |
| Az görüntüden geometri | VGGT, Skullptor | VGGT kodu serbest, ticari kullanım için ayrı checkpoint; Skullptor lisansı kontrol edilmeli |
| 3D görüntüleme | Three.js / Babylon.js / model-viewer | |
| Arka uç | Python (FastAPI) + PyTorch | <1 dk için GPU öneriliyor |

## Önceden hazırlık

- [ ] Herkes repoya collaborator olarak eklendi
- [ ] Herkesin bilgisayarında git, Python 3.11+, Node kurulu
- [ ] FLAME 2023 Open için kayıt ve indirme (hemen)
- [ ] Takımın 6 karakterlik yükleme kodu alındı, panele giriş denendi
- [ ] Ekran kaydı aracı saatle birlikte kayıt alıyor (deneme kaydı)
- [ ] İletişim grubu kuruldu
- [ ] Yanına alınacaklar: şarj aleti, uzatma kablosu, kulaklık, mouse, su şişesi, atıştırmalık, rahat kıyafet

## Test veri setleri ve kaynak önerileri (Emre)

Geliştirme ve doğrulama testleri için indirilebilecek harici veri setleri. İndirilen hiçbir veri seti veya yüz modeli repoya girmez; yalnız `.gitignore` altındaki `data/` klasöründe tutulur. Lisans notlarına dikkat edin (ürün/teslim koduna `GPL-3.0` kod veya ticari olmayan `NC` veri gömmeyin).

### Hemen indirilebilenler (onay beklemeden)

- **[Stirling/ESRC 3D Face (Örnek Paket)](https://pics.stir.ac.uk/ESRC/examples.htm)** *(10 MB zip)* — `0°`, `22°`, `45°`, `90°` fotoğraflar, videolar ve 3D `.obj` taramalar içerir. Açı/poz eşikleri (`vision/checks.py`) ve çok açılı burun profili testi için en hızlı başlangıç paketi *(tam set için e-posta ile lisans formu gerekir)*.
- **[Digitized Rhinoplasty — Erkek](https://github.com/research-digitized-rhinoplasty/3D-face-morph-dataset-male) & [Kadın](https://github.com/research-digitized-rhinoplasty/3D-face-morph-dataset-female)** *(Apache-2.0)* — Rinoplasti odaklı 3D yüz `.obj` modelleri, landmark dosyaları ve morflanmış 3D modeller içerir. Burun deformasyon araçlarını ve mm/derece ölçeğini test etmek için uygundur.
- **[3D-Facial-Landmark-Detection](https://github.com/research-digitized-rhinoplasty/3D-Facial-Landmark-Detection)** *(⚠️ GPL-3.0 — kodu repoya kopyalamayın)* — 3D mesh üzerinde burun kanadı (`alare`) ve kanat tabanı (`alar base junction`) gibi anatomik noktaları bulan Python/Jupyter referansları; yalnızca anatomik referans amaçlı inceleyin.
- **[Microsoft FaceSynthetics](https://github.com/microsoft/FaceSynthetics)** *(Ticari olmayan araştırma — yalnız yerel test)* — 100 görsellik (34 MB) ve 1.000 görsellik (320 MB) paketler; `NOSE`, `SKIN`, `GLASSES` maskeleri ve 70 yüz noktası ile gözlük/uygunsuz fotoğraf uyarısı (`F2`) ve burun maskeleme testi için pratiktir.
- **[ETH Zurich BIWI Head Pose](https://huggingface.co/datasets/ETHZurich/biwi_kinect_head_pose)** *(Akademik / Diğer)* — 20 kişinin `±75°` baş döndürdüğü 24 video sekansı (~15.000 RGB + derinlik karesi ve 3D poz). Video bonusu (`F13`) ve poz kontrolü testi için Hugging Face'ten doğrudan iner.
- **[Meta Multiface (Mini-Dataset)](https://github.com/facebookresearch/multiface)** *(CC-BY-NC 4.0 · 16,2 GB)* — 2K çok açılı fotoğraflar, UV dokuları, takip edilen 3D mesh'ler ve kafa pozu. Boyutu büyük olduğu için 24 saatlik akışta yalnız gerçekten gerekirse değerlendirin.

### Kayıt veya form onayı gerektirenler *(24 saatlik sürede bekleme riski)*

- **[NoW Dataset (Max Planck Institute)](https://now.is.tue.mpg.de/dataset.html)** — 100 kişinin iPhone X ile önden profile 2.054 fotoğrafı ve 3D kafa taramaları (doğrulama setindeki 20 kişi açık, site kaydı gerekir).
- **[FaceScape](https://nju-3dv.github.io/projects/FaceScape/)** *(Ticari olmayan araştırma)* — 847 kişi, 400 binden fazla çok açılı fotoğraf, kamera parametreleri, 4K doku ve 3D mesh'ler (başvuru gerekir).
- **[RenderMe-360](https://github.com/RenderMe-360/RenderMe-360)** — 60 kameralı çok açılı kafa videoları, 3D tarama mesh'leri, UV haritaları ve hazır FLAME parametreleri (erişim başvurusu gerekir).
- **[NeRSemble v2](https://github.com/tobias-kirschstein/nersemble-data)** — Yüksek çözünürlüklü çok açılı kafa videoları (Google Form onayı gerekir).

### İki RTX 4060'a dağılım

İki makine var: **A = Abdulsamet** (ana makine, test üretimi) ve **M = Musa** (ikinci makine, yedek test üretimi).
Ayrım ölçütü: A hattın kendisini (benzerlik, doku, hız) ölçer; M arayüzü, uyarıları, araçları ve video bonusunu besler.
İndiren kişi `data/<veri-seti>/` altına koyar; diğer makineye lazım olursa USB ya da yerel ağla kopyalar, internete yüklemez.

| Veri | Makine | Ne için | Kullanan |
|---|---|---|---|
| **Resmî geliştirme seti** (açılışta verilen) | **A ve M (ikisinde de tam kopya)** | Asıl test. Ayar ve süre ölçümünde kişiler bölünür: tek sıralılar A'da, çift sıralılar M'de koşulur, sonuçlar senkronda karşılaştırılır | Herkes |
| Stirling/ESRC örnek paket (10 MB) | A | 0°/45°/90° foto + 3D tarama: fit ve burun profilinin gerçek taramayla karşılaştırması | Talha, Enes |
| NoW doğrulama seti (kayıt gerekir) | A | Kayıt hızlı onaylanırsa 3D taramaya karşı fit hatası ölçümü | Talha |
| Multiface mini (16,2 GB) | A, **yalnız gerekirse** | Çok açılı foto + UV doku: doku harmanlamasını karşılaştırma | Abdulsamet |
| Digitized Rhinoplasty 3D modelleri (Apache-2.0) | M | Burun araçlarını hazır 3D yüzlerde ve morph örneklerinde deneme, mm ölçümü | Enes, Musa |
| 3D-Facial-Landmark-Detection (GPL-3.0) | M | Yalnız anatomik nokta tanımlarına bakmak için; kodu repoya girmez | Enes |
| Microsoft FaceSynthetics 100'lük paket (34 MB) | M | Gözlük, kadraj ve burun maskesi örnekleriyle F2 uyarılarını test etme | Musa |
| BIWI Head Pose | M | Baş döndürme videoları: poz eşikleri ve video bonusu (F13) denemesi | Musa |
| FaceScape, RenderMe-360, NeRSemble | — | Başvuru gerektiriyor; 24 saatte beklemeye değmez | — |

**İkinci makinenin test üretimindeki işi:** 12.30'da gizli set iki makineye birden kopyalanır. A Kişi 1'i üretirken
M aynı anda Kişi 2'yi üretir, sonra Kişi 3'e geçilir. İkisi de saat görünür ekran kaydı alır. A'da sorun çıkarsa
Kişi 1 hemen M'de üretilir. Bunun için M'de de aynı sürüm (etiketli commit) kurulu ve provası yapılmış olmalı.

### RTX 4060 ortam kontrolü (6 Ara 03.42)

- **Makine M (Windows, Musa):** `NVIDIA GeForce RTX 4060` (8188 MiB VRAM, sürücü `572.83`), Python `3.12.16`, `torch 2.11.0+cu128` (`torch.cuda.is_available() == True`), `mediapipe 1.3.0` (`FaceLandmarker` + `ImageSegmenter` OK), `opencv 5.1.0`, `trimesh 5.2.2`, `fastapi 0.165.1`, `uvicorn 0.55.0`. Notlar: `nvcc` PATH'te yok (CUDA toolkit kurulu değil); `pillow-heif` eksik (HEIC için opsiyonel kurulabilir).
- **Makine A (Abdulsamet):** _(Abdulsamet kendi makinesindeki sonucu buraya ekler)_

## Kalite turu temel değerleri (main c4c4418)

P6 kabul tablosu. Eşikler `tools/kabul.py` → `ESIKLER`/`GORELI`; göreli ölçütlerin temeli
`tools/kalite_temel.json`. Ölçüm (6 Ara 05.45, Enes'in makinesi, `--mode quality`, 5 görüş):

```bash
python -m server.cli --input <kişi klasörü> --out jobs/diag_<kişi> --mode quality
python tools/kalite_tani.py            # ölçer + PASS/FAIL tablosu, jobs/kanit/index.html
python tools/kabul.py                  # ölçmeden, jobs/kanit/ozet.json'dan yalnız tablo
```

| kişi | `boyun_koyu_%` | `cene_alt_yuzey_koyu_%` | `cene_ucu_mm` | `alt_yuz_genislik_mm` | `cene_45_arka_plan_%` | `cene_45_izdusum_farki` | `kulak_on_izdusum_farki` | `kulak_fotosuz_%` | GENEL |
|---|---|---|---|---|---|---|---|---|---|
| eşik | P1 ≤ 10 | P3 ≤ 25 | P2 \|x\| ≤ 3 | P2 \|x\| ≤ 5 | P2 ≤ 3 | P2 temelden −%25 | P4 temelden −%15 | (bilgi) | |
| `kisi_a` | 62,0 FAIL | 54,8 FAIL | 3,5 FAIL | 13,8 FAIL | 8,8 FAIL | 14,6 (temel; hedef ≤ 10,95) | 30,1 (temel; hedef ≤ 25,59) | 36,1 | **FAIL** |
| kisiB | Talha'nın makinesinde ölçülecek | | | | | | | | |
| kisiC | Talha'nın makinesinde ölçülecek | | | | | | | | |
| kisiD | Talha'nın makinesinde ölçülecek | | | | | | | | |
| kisiE | Talha'nın makinesinde ölçülecek | | | | | | | | |
| kisiF | Talha'nın makinesinde ölçülecek | | | | | | | | |

Altı kişinin aralığı, temel olarak (kaynak: GOREVLER.md → Kalite turu B1–B4; Talha, kisiA–F, `main`, 05.10):

| ölçüt | kisiA–F aralığı | eşik | bu temelle hedef |
|---|---|---|---|
| `boyun_koyu_%` | 61–68 | P1 ≤ 10 | hepsi FAIL |
| `cene_alt_yuzey_koyu_%` | 36–75 | P3 ≤ 25 | hepsi FAIL |
| `cene_ucu_mm` | −9,5…+8,5 | P2 \|x\| ≤ 3 | uçlar FAIL |
| `alt_yuz_genislik_mm` | −10…+25 | P2 \|x\| ≤ 5 | uçlar FAIL |
| `cene_45_arka_plan_%` | 5–9 | P2 ≤ 3 | hepsi FAIL |
| `cene_45_izdusum_farki` | 11–20 | P2 temelden −%25 | ≤ 8,3…15,0 (kişi başına) |
| `kulak_on_izdusum_farki` | 28–43 | P4 temelden −%15 | ≤ 23,8…36,6 (kişi başına) |
| `kulak_fotosuz_%` | 36–58 | (bilgi) | |

Notlar: kisiA–F fotoğrafları Enes'in makinesinde yok (buradaki eski işlerin hepsi tek kişi). Talha'nın
`metrics.json`/`ozet.json`'u gelince satırlar dolar ve `ana_sayilar` `tools/kalite_temel.json`'a eklenir.
`kisi_a`, `kisiA` ile aynı kişi olmayabilir. "Belirgin düşer" için P4 eşiği %15 varsayıldı; P4 sahibi
`GORELI`'de değiştirebilir.

## Musa entegrasyon kontrolü (6 Ara)

- `musa/kalite-entegrasyon`: Abdulsamet'in P1, P3 ve P4 commit'leri ile Enes'in P6 dalı birleşti.
  P2 için teslim dalı, P5 için düşük kontrastlı dikiş düzeltmesi bekleniyor.
- Tek ön NASA portresi ile Makine M'de hem `quality` hem `safe` CLI, L1 dokulu GLB, fit ve ön bindirme üretti.
  CLI süreleri sırasıyla 42,68 s ve 14,59 s. Bunlar farklı sistem yüklerinde alınan hata taraması süreleridir.
  Tek fotoğrafın kaynağı: [scikit-image NASA portresi](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut).
- FastAPI fotoğraf yükleme, durum, GLB ve bindirme indirme uçları doğrulandı. Edge'de aynı GLB için iki
  otomatik tur 5,97 s ve 5,51 s sürdü. Kemer düzenlemesi, profil ve alt kamera, perde, ışık modu,
  ölçüm, geri alma, PNG pafta ve değişiklik JSON'u çalıştı.
- P7: Aday GLB sabit tutulup `c4c4418` ışığı ile yeni doğal ışık karşılaştırıldı. Ekranın alt bölümünde
  model piksellerinin ortalama parlaklığı (0–255) `bottom` 57,84 → 61,78, `right90` 73,28 → 78,36,
  `front` 83,15 → 85,84. Stüdyo profili aynı değerlerle çalışır. Bu ekran ölçümü UV doku kabul testi değildir.
- Aday tek görüş tanısı: boyun koyu %1,7, aşağı bakan çene koyu %0,0, çene ucu −4,3 mm. Çene ucu P2
  eşiğini geçmedi. Çapraz açılar ve kişi bazlı P4 temeli bu örnekte yok.
- `nosetools.tests.run_all`: 14/14. `geometry.tests.run_all`: 9 kontrol geçti, `data/kisiA` isteyen
  kontrol atlandı. Windows'ta sayısal kütüphanelerin iş parçacıkları bire sınırlandığında sentetik S8
  14 görüş koşusu 1,62 s sürdü (eşik 8 s, önceki paralel koşu 11,29 s).
- Aday etiketi için iki RTX 4060 üzerinde `kisiA` ve `kisiB` uçtan uca süreleri ile ekip provası bekliyor.
  Altı kişilik kalite kabulü için `kisiA`–`kisiF` verisi ve temel değerleri gerekiyor.

## Faydalı linkler

- Sponsor sunumu: <https://deck.prosicht.com/v/12gii1pd2r>
- Teslim paneli: <https://hackathon.prosicht.com>

## Öğrendiklerimiz (etkinlik sonunda)

Bir sonraki hackathon için: ne iyi gitti, ne kötü gitti, neyi farklı yapardık.

- 
