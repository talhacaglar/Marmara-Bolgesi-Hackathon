# Marmara Bölgesi Hackathon · 3D Burun Simülasyonu

[English](README.en.md)

> Telefonla çekilmiş birkaç fotoğraftan kişinin kendi burnunu taşıyan dokulu bir 3D kafa çıkarıp
> burnu milimetre ve derece cinsinden düzenleten, öncesini sonrasıyla aynı kameradan karşılaştıran yerel bir uygulama.

**Marmara Bölgesi Yapay Zekâ Hackathonu** (Sakarya Üniversitesi, 5–6 Aralık 2026, 24 saat; konu sponsoru **Pro Sicht**) için 4 kişilik ekip tarafından geliştirildi.

![Öncesi ve sonrası karşılaştırması, ölçüm çizgileri ve antropometrik ölçümler](docs/ekran/olcumler.png)

| Fark haritası | Fotoğraf yükleme |
|---|---|
| ![Yüzey değişimini milimetre cinsinden gösteren fark haritası](docs/ekran/fark-haritasi.png) | ![Beş açı ve video için yükleme ekranı](docs/ekran/yukleme.png) |

### Girdiden modele

Girdi olarak verilen beş görünüm:

![Ön, sağ ve sol çapraz, sağ ve sol profil görünümleri](docs/ekran/girdi-gorunumleri.jpg)

Hattın bu görünümlerden ürettiği dokulu model:

![Üretilen 3D kafanın öncesi ve sonrası görünümü](docs/ekran/model.png)

*Demo verisi telefon fotoğrafı değil, bir 3B taramadan alınmış görüntülerdir: [Infinite, 3D Head Scan by Lee Perry-Smith](https://github.com/mrdoob/three.js/tree/dev/examples/models/gltf/LeePerrySmith) (kaynak: triplegangers.com), [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). Görüntüler taramadan üretilmiş, model bunlardan yeniden oluşturulmuştur. Yarışmadaki gönüllülerin görüntüleri kullanılmamıştır.*

## Öne çıkanlar

- Ön ve ±45° fotoğraflardan (isteğe bağlı ±90° profil ve video) kişiye özgü 3D kafa
- Milimetre ve derece cinsinden 12 burun aracı ve hazır müdahale profilleri
- Yan yana ve perde karşılaştırması, ölçüm çizgileri, fark haritası, 6 görünümlük pafta
- Tamamı yerelde çalışır; fotoğraflar dışarı gönderilmez

## Ekip

| Kişi | Rol | GitHub |
|---|---|---|
| Talha Çağlar | Geometri: fit, burun profili, video | [@talhacaglar](https://github.com/talhacaglar) |
| Musa Emre Toprak | Önyüz, entegrasyon, sunum | [@MEmretoprak](https://github.com/MEmretoprak) |
| Abdulsamet Develi | Doku ve arka uç | [@AbdulsametDeveli](https://github.com/AbdulsametDeveli) |
| Enes Çatalca | Burun araçları ve kalite katmanı | [@EnesCatalca](https://github.com/EnesCatalca) |

---

## Kısa Mimari

Uygulama tamamen yerelde (`127.0.0.1`, sıfır bulut API, sıfır CDN) çalışan, sabit **FLAME 2023 Open** (5023 köşe, 9976 üçgen, metre birimi) topolojisi üzerinde birleşen dört modüler kattan oluşur ([SOZLESME.md](SOZLESME.md)):

```text
Fotoğraflar (0°, ±45°, isteğe bağlı ±90°) + İsteğe bağlı Video (5–10 s)
  │
  ├─► 1. Arka Uç & Girdi Denetimi (`server/`) — S16, S18
  │     • EXIF yön düzeltme, isteğe bağlı HEIC, videodan kare çıkarma
  │     • Yüz kırpmasında bulanıklık, yaw ile otomatik yuva & sol/sağ takası, Türkçe engellemeyen uyarılar
  │     • L0–L4 basamak düşüş merdiveni + aşama zaman aşımları + `quality`/`safe` mod + UI'sız kurtarma CLI
  │
  ├─► 2. Geometri (`geometry/`) — S1, S6, S8
  │     • S1: MediaPipe 105 gömülü nokta + 2 iris ile çok görüşlü perspektif FLAME 2023 Open fit
  │       (ağız şekilden hariç, 11,7 mm iris çapı ölçek kontrolü, görünüm başına bindirme görüntüsü)
  │     • S6: ±90° profil silüetinden kamera hizalama + yalnız burun maskesinde Laplacian'lı ince ayar + kalite kapısı
  │     • S8: Video karelerini 10° yaw kutularında en keskin kareyle seçip fit'e ek görüş olarak ekleme
  │     • Çıktı: `jobs/<id>/fit.npz` + `overlay_<görünüm>.jpg`
  │
  ├─► 3. Doku & GLB (`texture/`) — S9, S11
  │     • 2048×2048 UV geometri tamponu (`flame_uv.npz`), z-buffer görünürlük, renk eşleme
  │     • Baskın görüş + çok bantlı harman (göz/kaş/dudak yalnız önden, kulak aynı yandan), push-pull dolgu
  │     • S11 saç derisi boyama, `_FLAME_ID` öznitelikli JPEG dokulu `model.glb`
  │
  └─► 4. Burun Araçları & Karşılaştırma Arayüzü (`nosetools/`, `web/`) — S12, S14
        • S12: FLAME şablonunda bilaplacian (`Q = L M⁻¹ L`) ile önceden hesaplanmış simetrik ağırlıklar (`web/tools.json`)
          6 temel + 6 ek araç; sabit uygulama sırası: `linear → rotation → deviation`, dikiş-bilinçli normaller
        • S14: Yerel `three.js` r187 (WebGL2), tek renderer ile 6 standart görünümde yan yana / perde karşılaştırma,
          araca göre otomatik kamera, canlı klinik ölçümler (uzunluk, Goode, nazofrontal, nazolabial),
          fark ısı haritası, 6'lı PNG pafta, düzenlenmemiş GLB + değişiklik JSON'u dışa aktarma
```

---

## Kurulum ve Çalıştırma

### 1. Ortam ve Bağımlılıklar

Model dosyası Git LFS ile geldiği için klonlamadan önce [Git LFS](https://git-lfs.com) kurulu olmalı:

```bash
git lfs install
git clone https://github.com/talhacaglar/Marmara-Bolgesi-Hackathon.git
cd Marmara-Bolgesi-Hackathon
```

Python **3.11+** (önerilen 3.11 veya 3.12) ile sanal ortam oluşturun:

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install numpy scipy opencv-python pillow trimesh fastapi uvicorn python-multipart mediapipe torch pytest
# İsteğe bağlı iPhone HEIC desteği (lisans notu aşağıda):
# pip install pillow-heif
```

Ortam değişkenleri için şablonu kopyalayın (`.env` repoya girmez):

```bash
cp .env.example .env
```

### 2. Yerel Model Dosyaları (`assets/`)

MoGe-2 dışındaki model dosyaları ve geliştirme/test fotoğrafları lisans ve kişisel veri kuralları gereği **repoda yoktur** (`.gitignore` altındadır). Aşağıdaki 6 dosya `assets/` klasörüne yerleştirilir:

- `assets/flame2023_Open.pkl` — FLAME 2023 Open kafa şablonu (MPI-IS kaydıyla indirilir)
- `assets/FLAME_masks.pkl` — FLAME bölge maskeleri (`nose` 379 köşe vb.)
- `assets/mediapipe_landmark_embedding.npz` — 105 noktalı MediaPipe → FLAME barycentric gömmesi
- `assets/face_landmarker.task` — MediaPipe Face Landmarker modeli
- `assets/selfie_multiclass_256x256.tflite` — MediaPipe Selfie Multiclass segmentasyon modeli
- `assets/flame_uv.npz` — 6438 UV köşeli FLAME UV düzeni (`_FLAME_ID` eşlemesiyle)

### 2B. MoGe-2 Yoğun 3B Yüz/Kulak/Saç Desteği (MIT — Git LFS ile Repoda Dahil)

`assets/moge-2-vitb-normal.pt` (~400 MB, Microsoft MoGe-2, MIT lisansı) bu repoda **Git LFS** ile doğrudan gelir:

```bash
git lfs pull
pip install huggingface-hub safetensors einops moderngl
pip install --no-deps git+https://github.com/EasternJournalist/utils3d.git git+https://github.com/microsoft/MoGe.git
```

### 3. Burun Araçlarını Üretme ve Testleri Çalıştırma

`web/tools.json` repoda hazır gelir; gerekirse yeniden üretip tüm T1–T7 (Node.js canlı `deformer.js` eşlik testi dahil) ve S18 testlerini koşabilirsiniz:

```bash
python -m nosetools.build_tools --out web/tools.json
python -m nosetools.tests.run_all
python -m geometry.tests.run_all
```

### 4. Sunucuyu Çalıştırma ve Test Öncesi Isınma (S18)

Test üretiminde iki makine aynı etiketli sürümle paralel çalışır:

```bash
# Makine A — Kalite modu (S1 + S6 + S8 video + 2048² tam harman)
python -m server --mode quality --host 127.0.0.1 --port 8000

# Makine B — Güvenli mod (S1 + S6 hızlı fotoğraf hattı, sıkı zaman aşımları)
python -m server --mode safe --host 127.0.0.1 --port 8000
```

Ardından tarayıcıda `http://127.0.0.1:8000` adresini açın.

**Isınma betiği (12.30 test penceresinden önce soğuk başlangıcı sıfırlamak için):**

```bash
# Çalışan sunucuyu sağlık kontrolünden geçirip bir dev kişisiyle sıcak tur at:
python -m server.warmup --url http://127.0.0.1:8000 --person data/kisiA

# Veya yalnızca yerel süreç içi model/CUDA/UV önbellek hazırlığı:
python -m server.warmup --local --mode safe
```

**UI'dan bağımsız kurtarma CLI'ı (tarayıcı veya web arayüzü sorun çıkarırsa):**

```bash
python -m server.cli --input data/test/p1 --out jobs/cli_p1 --mode safe
```

Çıktılar `jobs/cli_p1/` altına doğrudan teslim biçiminde yazılır: `model.glb`, `fit.npz`, `overlay_*.jpg`, `changes.json` ve `run_summary.json`.

---

## Donanım Beyanı ve Ölçülen Süreler

| Makine | Rol | GPU / VRAM | Ortam |
|---|---|---|---|
| Abdulsamet | Kalite modu (`quality`) | NVIDIA RTX 4060 (8 GB) | |
| Musa | Güvenli mod (`safe`) | NVIDIA GeForce RTX 4060 (8 GB) | Windows, sürücü `572.83`, Python `3.12.16`, `torch 2.11.0+cu128`, `mediapipe 1.3.0` |
| Talha | Geometri doğrulama ([geometry/DURUM.md](geometry/DURUM.md)) | NVIDIA GTX 1650 (4 GB), i5-11400H | 5 fotoğraf: **5,1–6,0 s** · 5 fotoğraf + 5 s video: **8,1 s** |

- Burun araçları kurulumu (`web/tools.json`, 12 araç, `57,9 KB`): `~0,26 s`; tarayıcıda CPU deformasyonu: `< 1 ms`.

---

## Modeller ve Lisanslar (K8)

| Bileşen | Kullanım Adımı | Lisans | Ticari Kullanım | Not / Yükümlülük |
|---|---|---|---|---|
| **FLAME 2023 Open** (`flame2023_Open.pkl`, `FLAME_masks.pkl`) | 5023 köşeli kafa şablonu ve burun maskesi | **CC BY 4.0** | Evet | Atıf ve makale referansı zorunlu (aşağıda). *NC olan eski FLAME sürümleri ve FLAME hazır doku uzayı kullanılmamıştır.* |
| **MediaPipe Face Landmarker** (`face_landmarker.task`) | 478 yüz/iris noktası, poz ve kalite denetimleri | **Apache 2.0** | Evet | Lisans ve bildirim korunur. |
| **MediaPipe Selfie Multiclass** (`selfie_multiclass_256x256.tflite`) | ±90° profil silüeti, saç/yüz/gözlük segmentasyonu | **Apache 2.0** | Evet | Lisans ve bildirim korunur. |
| **MoGe-2** (`moge-2-vitb-normal.pt`, Microsoft) | Yoğun 3B yüz, kulak ve saç geometrisi desteği | **MIT** | Evet | Git LFS ile depoda dahildir; telif bildirimi korunur. |
| **three.js r187** & **camera-controls 3.1.2** | Yerel WebGL2 3D görüntüleyici (`web/vendor/`) | **MIT** | Evet | Telif bildirimi `web/vendor/*/LICENSE` dosyalarında korunur. |
| **trimesh**, **FastAPI**, **uvicorn** | GLB dışa aktarma, yerel HTTP/statik arka uç | **MIT** / **BSD-3** | Evet | Yerel çalışma, dış servis yok. |
| **PyTorch**, **SciPy**, **NumPy**, **OpenCV**, **Pillow** | Sayısal optimizasyon, biharmonik çözücü, görüntü/video | **BSD-3** / **Apache 2.0** / **HPND** | Evet | Açık kaynak çekirdek kütüphaneler. |

**FLAME 2023 Open Zorunlu Atıf Metni:**
> FLAME 2023 Open © Max Planck Institute for Intelligent Systems, licensed under CC BY 4.0 (<https://flame.is.tue.mpg.de/modellicense.html>).  
> Li, T., Bolkart, T., Black, M. J., Li, H., & Romero, J. (2017). *Learning a model of facial shape and expression from 4D scans.* ACM Transactions on Graphics (SIGGRAPH Asia 2017).

### ⚠ Ticari Olmayan (NC) ve Dikkat Edilmesi Gereken Bileşenler

- **Çekirdek hatta (S1 + S6 + S8 + S9 + S11 + S12 + S14 + S16 + S18) hiçbir ticari olmayan (NC) yapay zekâ modeli veya NC rasterizer (`nvdiffrast`) kullanılmamaktadır.** (DECA, MICA, EMOCA, Pixel3DMM, VGGT-1B, OpenDelight, FreeUV, GFPGAN, CodeFormer ve CelebAMask-HQ tabanlı yüz ayrıştırıcılar lisans ve/veya ortalama burun riski nedeniyle bilinçli olarak dışarıda bırakılmıştır.)
- **`assets/mediapipe_landmark_embedding.npz` — Lisansı belirsiz (işaretli):** Paket içindeki `readme` (Mart 2023) açık lisans belirtmediğinden ve bu gömme toplulukta NC lisanslı `metrical-tracker` deposunda da dağıtıldığından, şeffaflık gereği ticari kullanım öncesi doğrulama gerektiren bileşen olarak ayrıca işaretlenmiştir.
- **`pillow-heif` — İsteğe bağlı copyleft bağımlılık (işaretli):** Yalnızca iPhone `.heic`/`.heif` fotoğraflarını doğrudan açmak için opsiyonel kurulur. Python kaynağı BSD-3 olmakla birlikte ikili tekerlekleri LGPLv3 (`libheif`, `libde265`) ve GPLv2 (`x265`) kütüphaneleri içerir; kurulmadığında uygulama JPEG/PNG/WebP ile sorunsuz çalışır.
- **RealDenseFace (S2 — kullanılmadı / kapılı opsiyon):** Kullanılmadığı sürece eğitim verisi (Ava-256/NPHM/FaceScape) ve `nvdiffrast` kaynaklı NC bağımlılığı sisteme girmez.

---

## Kişisel Veri Koruması

- Tüm işlem yerel makinede (`127.0.0.1`) gerçekleşir; fotoğraflar, videolar ve 3D modeller **internete veya harici API'lere gönderilmez**.
- Önyüz bağımlılıkları `web/vendor/` altında yerelde tutulur; uygulama Wi-Fi kapalıyken de tam çalışır.
- `data/` ve `jobs/` klasörleri `.gitignore` içindedir. Yarışma kuralı gereği gönüllü yüzleri ve onlardan üretilen modeller repoya girmez, paylaşılmaz ve etkinlik sonunda silinir.

---

## Yarışma Sırasındaki Ekip Dokümanları

| Dosya | Ne için |
|---|---|
| [KARAR.md](KARAR.md) | Seçilen fikir, iki katmanlı mimari ve kapsam sözleşmesi |
| [SOZLESME.md](SOZLESME.md) | Dört iş akışını bağlayan arayüz sözleşmesi (`fit.npz`, `model.glb`, `tools.json`, API) |
| [GOREVLER.md](GOREVLER.md) | Roller, saatli görev dağılımı, durum takibi |
| [PLAN.md](PLAN.md) | 07.30 iç kod dondurma ve 12.30 test üretimine kadar zaman çizelgesi |
| [SUNUM.md](SUNUM.md) | Pitch metni, demo senaryosu, jüri soruları, teslim kontrol listesi |
| [KURALLAR.md](KURALLAR.md) | Git düzeni, commit/merge kuralları, gizli anahtarlar |
| [NOTLAR.md](NOTLAR.md) | Etkinlik bilgileri, puanlama, iki RTX 4060 düzeni, veri setleri |
| [Araştırma raporu](<reports/Fotoğraftan 3D kafa yaklaşım seçenekleri.md>) | Teknik seçenek analizi ve karar gerekçeleri (S1–S18, K1–K8) |

---

## Depo Geçmişi

Hackathon boyunca üç ayrı depoda çalışıldı. Hepsi hiçbir commit yeniden yazılmadan burada birleştirildi.

| Dallar | Eski depo | İçerik |
|---|---|---|
| `main` | `burun-3d-moge` | Son sürüm |
| `v1/*` | `Hackathon` | İlk deneme; dosyaları [`v1/main`](https://github.com/talhacaglar/Marmara-Bolgesi-Hackathon/tree/v1/main) dalında |
| `v2/*` | `hackathon_2` | Sıfırdan başlanan ikinci deneme |
| `v3/*` | `burun-3d-moge` | MoGe-2 eklenen son aşamanın dalları |

## Kullanım Hakkı

Yarışma kuralları (rapor, bölüm 10.5) gereği bu konu için geliştirilen kaynak kod, modeller ve arayüzün kullanım hakkı **Pro Sicht**'e aittir; ekip kendi çalışmasını kullanmaya ve portföyünde göstermeye devam edebilir. Bu nedenle depoya açık kaynak lisansı eklenmemiştir. Üçüncü taraf model ve kütüphaneler kendi lisanslarına tabidir.

Uygulama yalnızca görselleştirme ve simülasyon amaçlıdır; tıbbi tanı veya cerrahi sonuç garantisi değildir.
