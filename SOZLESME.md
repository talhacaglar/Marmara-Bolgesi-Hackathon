# Arayüz Sözleşmesi

Dört iş akışı paralel yazılıyor; birbirine yalnız burada tanımlı dosya ve uçlarla bağlanır.
Bir alanı değiştirmek gerekiyorsa önce sahibine haber ver, sonra bu dosyayı güncelle.
Seçenek kodları (S1, S2…) ve kararlar (K1…) [araştırma raporundan](<reports/Fotoğraftan 3D kafa yaklaşım seçenekleri.md>).

## 0. Ortak kurallar

- **Topoloji:** FLAME 2023 Open, 5023 köşe, 9976 üçgen. Köşe sırası hiçbir yerde değişmez; bütün akışlar
  bu sırayı ortak dil olarak kullanır.
- **Çerçeve ve birim:** FLAME kanonik çerçevesi, **metre**. `y` yukarı, yüz `+z`'ye bakar.
  `x` ekseninin kişinin sağına mı soluna mı baktığını G ilk çıktıda doğrular ve buraya yazar:
  `+x = kişinin solu` _(önden bakıldığında sağ; `FLAME_masks.pkl`: `left_ear` x≈+0,076 m, `right_ear` x≈−0,077 m; sağ el kuralı: `x × y = z`)_.
- **Kamera:** OpenCV kuralı. Görüntü pikseli `p = K · (R · X + t)`; kamera `x` sağa, `y` aşağı, `z` ileri.
  `K` piksel cinsinden, `t` metre.
- **Görünüm adları** (yarışma raporundaki gibi, kişinin kendi yönüne göre): `front`, `right45`, `left45`,
  `right90`, `left90`, `bottom` (yalnız görüntüleyici), video kareleri `video_000`, `video_001`…
- **Model dosyaları** `assets/` altında (repoya girmez): `flame2023_Open.pkl`, `FLAME_masks.pkl`,
  `mediapipe_landmark_embedding.npz`, `face_landmarker.task`, `selfie_multiclass_256x256.tflite`, `flame_uv.npz`.
- **Kişisel veri:** fotoğraflar yalnız `data/` (geliştirme seti) ve `jobs/` (çalışma çıktısı) altında durur,
  ikisi de repoya girmez, internete gönderilmez.

## 1. Geometri → herkes: `fit.npz` (sahibi: Talha, G)

Python API: `geometry.fit_person(images: dict[str, str], video_frames: list[str] | None = None, out_path: str | None = None) -> dict`
(`images` görünüm adı → EXIF düzeltilmiş görüntü yolu). CLI: `python -m geometry.cli --images ... --out fit.npz`.

| Anahtar | Biçim | Anlam |
|---|---|---|
| `verts` | `(5023, 3) float32` | Görüntüleyicide gösterilecek kişi kafası, kanonik çerçeve, metre, ağız kapalı nötr ifade |
| `faces` | `(9976, 3) int32` | FLAME üçgenleri |
| `shape` | `(300,) float32` | Kimlik katsayıları |
| `view_names` | `(V,) str` | Görünüm adları |
| `view_verts` | `(V, 5023, 3) float32` | O görünümün ifadesiyle kafa (doku izdüşümü bunu kullanır) |
| `K`, `R`, `t` | `(V,3,3)`, `(V,3,3)`, `(V,3)` | Görünüm kameraları |
| `image_paths` | `(V,) str` | İzdüşümde kullanılacak görüntüler |
| `image_size` | `(V, 2) int32` | `(genişlik, yükseklik)` |
| `source` | `(V,) str` | Kameranın kaynağı: `mp`, `silhouette` ya da `rdf` |
| `quality` | `str` (JSON) | Görünüm başına yeniden izdüşüm hatası (px), silüet hatası (px), `nose_refined`, kullanılan basamak |

Her çalıştırma `jobs/<id>/overlay_<görünüm>.jpg` bindirme görüntülerini de yazar (model, fotoğrafın üstünde).

## 2. Doku ve dışa aktarma → önyüz: `model.glb` (sahibi: Abdulsamet, D)

- Tek mesh, `flame_uv.npz` dikişlerine göre bölünmüş köşeler. Her GLB köşesinin FLAME köşe numarası
  özel öznitelik **`_FLAME_ID`** içinde (three.js'te `geometry.attributes._flame_id`).
- Doku: 2048×2048 JPEG, `baseColorTexture`, sRGB. Işık dokuda kalır (K4).
- Birim metre (glTF standardı). Düzenlenmemiş model; araçlar tarayıcıda uygulanır.

## 3. Araçlar → önyüz: `web/tools.json` (sahibi: Enes, A)

Şablon üzerinde bir kez hesaplanır, her kişinin `verts`'ine aynı köşe numaralarıyla uygulanır.

```json
{
  "version": 1,
  "mirror": [/* 5023 köşe için ayna köşe numarası */],
  "landmarks": {"nasion": 0, "rhinion": 0, "pronasale": 0, "subnasale": 0,
                "alar_crease_l": 0, "alar_crease_r": 0, "glabella": 0, "labrale_superius": 0},
  "tools": [
    {"id": "dorsal_hump", "label": "Burun sırtı kemeri", "unit": "mm", "min": -4, "max": 2, "step": 0.1,
     "level": "temel", "view": "right90", "order": 10, "kind": "linear",
     "idx": [/* köşe numaraları */], "disp": [[/* birim değer başına dx, dy, dz (metre) */]],
     "anchor": 0, "measure": "hump_mm"},
    {"id": "tip_rotation", "unit": "deg", "kind": "rotation", "pivot": [0, 0, 0], "axis": [1, 0, 0],
     "idx": [], "w": []},
    {"id": "deviation", "unit": "%", "kind": "deviation", "idx": [], "w": []}
  ]
}
```

- Uygulama sırası sabit: önce bütün `linear` araçlar toplanır (`X = V0 + Σ s·disp`), sonra `rotation`, en son `deviation`.
- `anchor` köşesi slider değeri kadar (mm ya da derece) hareket eder; A'nın testleri bunu kanıtlar.
- Ölçümler (`landmarks` üzerinden): uzunluk nazyon–uç, Goode oranı, nazofrontal ve nazolabial açı.
  Aynı tanımı A (Python testleri) ve Ö (ölçüm çizgileri) kullanır.

## 4. Sunucu API'si → önyüz (sahibi: Abdulsamet, D)

- `POST /api/jobs`: multipart. Alanlar `front`, `right45`, `left45` (zorunlu), `right90`, `left90`, `video`
  (isteğe bağlı). Ya da tek alan `files` (çoklu); sunucu yuvaları yaw'a göre kendisi atar. Yanıt `{"job_id": "..."}`.
  Yükleme biter bitmez iş kendiliğinden başlar.
- `GET /api/jobs/{id}`: `{"status": "running|done|error", "stage": "...", "stages": [{"name": "...", "seconds": 0.0}],
  "elapsed_s": 0.0, "level": "L0", "warnings": [{"code": "blur", "message": "Türkçe, teknik olmayan metin"}],
  "glb_url": "...", "fit_url": "...", "overlays": ["..."], "video_frames": ["..."]}`
- `GET /api/jobs/{id}/model.glb`, `/fit.npz`, `/overlay/{görünüm}.jpg`; `GET /tools.json` statik.
- Engelleyen uyarılar yalnız `front_missing` ve `face_not_found_front`. Ötekiler (`blur`, `pose`, `face_small`,
  `glasses`, `lighting`, `profile_unused`) "Yine de devam et" ile geçilir.
- Basamaklar (her aşamanın zaman aşımı var): `L0` her şey, `L1` video ve profiller yok, `L2` burun düzeltmesi yok,
  `L3` yalnız ön fotoğraf, `L4` ortalama FLAME + ön doku.

## 5. Önyüz → teslim: değişiklik JSON'u (sahibi: Musa, Ö)

```json
{"version": 1, "model": "model.glb", "created_at": "ISO-8601",
 "tools": [{"id": "dorsal_hump", "label": "Burun sırtı kemeri", "unit": "mm", "value": -2.5}],
 "order": ["linear", "rotation", "deviation"], "video": {"used": true, "frames": 12}}
```

## 6. Standart görünümler (görüntüleyici)

`front` 0°, `right45` +45°, `right90` +90°, `left45` −45°, `left90` −90°, `bottom` alttan (polar ~165°).
Öncesi ve sonrası aynı kamerayla çizilir. Araç seçilince kamera aracın `view` alanına geçer.
