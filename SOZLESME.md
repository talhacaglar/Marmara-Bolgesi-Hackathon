# Arayüz Sözleşmesi

Dört parçanın birbirine ne verdiği. **15.30 senkronunda onaylanır**; sonra değiştirmek isteyen önce etkilenen kişiye söyler
ve bu dosyayı aynı commit'te günceller. Taslak: Talha.

## Ortak kurallar

- **Birim: milimetre.** Bütün mesh'ler, GLB'ler ve araç değerleri mm. (glTF normalde metre kabul eder; Three.js'e fark etmez,
  biz mm yazıyoruz. Blender'da açarken 0,001 ölçek.)
- **Eksenler (FLAME ile aynı):** +Y yukarı, +Z yüzün baktığı yön (öne), +X kişinin soluna. Baş dik, Frankfurt düzlemi yatay.
- **Orijin:** iki göz bebeğinin ortası. Burun ucu yaklaşık +Z yönünde.
- **Topoloji: FLAME 2023 Open, 5023 vertex.** Vertex sırası hattın hiçbir yerinde değişmez. Bölgeler ve araçlar vertex
  numarasıyla tanımlanır.
- **Fotoğraflar** diske yalnız `data/` altına yazılır; repoya ve internete çıkmaz.

## 1. Talha → Enes, Abdulsamet: `FitResult`

`vision/fit/` içindeki `fit(images, faces) -> FitResult`. `images` ve `faces`, `vision/landmarks.py`'nin verdiği RGB dizileri
ve MediaPipe sonuçlarıdır (anahtarlar: `front`, `right`, `left`, varsa `right_profile`, `left_profile`).

```python
@dataclass
class Camera:
    K: np.ndarray        # (3, 3) piksel cinsinden iç parametreler
    R: np.ndarray        # (3, 3) dünya → kamera dönmesi
    t: np.ndarray        # (3,)   dünya → kamera ötelemesi, mm
    size: tuple[int, int]  # (genişlik, yükseklik) piksel

@dataclass
class FitResult:
    vertices: np.ndarray       # (5023, 3) float32, mm, yukarıdaki eksenlerde
    faces: np.ndarray          # (9976, 3) int32, FLAME üçgenleri
    cameras: dict[str, Camera] # fotoğraf anahtarı → kamera
    shape: np.ndarray          # FLAME şekil katsayıları (hata ayıklama için)
    scale_mm_per_unit: float   # iris ile bulunan ölçek
```

İzdüşüm: `p = K @ (R @ X + t)`, `u = p[0] / p[2]`, `v = p[1] / p[2]` (görüntü pikseli, sol üst köşe 0,0).

## 2. Enes → Abdulsamet: burun ince ayarı

`vision/nose/` içindeki `refine_nose(fit: FitResult, images, faces) -> np.ndarray`. Dönen değer düzeltilmiş
`(5023, 3)` vertex dizisi. Yalnız burun maskesindeki noktalar değişir, diğerleri birebir aynı kalır.
Başarısız olursa `fit.vertices`'i olduğu gibi döner (hat asla burada durmaz).

## 3. Abdulsamet → Musa: sunucu API'si

`POST /reconstruct` (multipart: `front`, `right`, `left`, `right_profile`, `left_profile` alanlarından **herhangi en az 3** (06.12); isteğe bağlı `video`; başlık `X-Token`. Yüz bulunamayan çapraz, profil kutusu boşsa profil sayılır; ters yüklenen sağ/sol çapraz yer değiştirilir)

- **200:** `model/gltf-binary`. Düzenlenmemiş, dokulu kafa. Başlıklar:
  - `X-Timings`: adım adım süre (sn), örn. `{"checks": 0.4, "fit": 3.1, "nose": 2.0, "texture": 4.2, "total": 10.3}`
  - `X-Fallback`: hangi kademeyle üretildi: `full` | `no_nose` | `mean_flame` | `face_mesh`
- **422:** `{"warnings": ["...", ...]}`. Türkçe, kullanıcıya olduğu gibi gösterilir.

GLB içeriği:
- Tek mesh, tek doku (PNG ya da JPEG), `TEXCOORD_0` ekibin UV düzeni: `vision/models/flame_uv.npz`
  (`vt` UV, `ft` üçgen başına UV indeksi, `flame_id` her UV vertex'inin FLAME vertex'i; glTF'e yazarken `1 - v`).
  FLAME'in kendi UV'si NC lisanslı doku paketinde olduğu için kullanılmaz. Dosyayı `vision/fit/make_uv.py` üretir;
  herkes Talha'nın paylaştığı aynı dosyayı kullanır, kendi makinesinde yeniden üretmez.
- **Vertex sırası:** UV dikişleri yüzünden GLB'de vertex sayısı 5023'ten fazla olabilir. Bu yüzden her GLB vertex'inin
  hangi FLAME vertex'ine karşılık geldiği `_FLAME_ID` özel attribute'unda (float32 tek bileşen, tam sayı değer) yazılır. Araçlar bu eşlemeyle uygulanır.
  _(Three.js GLTFLoader'ın bu attribute'u hangi adla verdiği ilk denemede kontrol edilecek.)_

## 4. Enes → Musa: `web/public/tools.json`

FLAME topolojisi sabit olduğu için araç tanımları bir kez, Python'da üretilir.

```json
{
  "version": 1,
  "tools": [
    {
      "id": "dorsal_hump",
      "label": "Burun sırtı kemeri",
      "unit": "mm",
      "min": -4, "max": 2, "step": 0.1,
      "view": "right_profile",
      "kind": "translate",
      "vertices": [3501, 3502],
      "weights": [1.0, 0.82],
      "direction": [[0, 0, 1], [0, 0, 1]]
    }
  ]
}
```

- `kind: "translate"`: `yeni = eski + değer × ağırlık × yön`. `kind: "rotate"` (uç kalkıklığı): `pivot` ve `axis` alanları
  eklenir, açı = değer × ağırlık.
- Araçlar her zaman **orijinal** mesh'e, sabit sırayla toplanarak uygulanır (geri al ve sıfırla bu yüzden kolay).
- Enes'in testi garanti eder: ağırlığı 1 olan çapa noktası tam `değer` kadar hareket eder.
- Genişlik araçlarında (`tip_width`, `alar_base_width`, `dorsal_width`) `değer` **toplam genişlik değişimidir**:
  iki taraf eşit ve zıt yönde `değer / 2` kadar hareket eder (ör. −4 mm → her kanat 2 mm içeri). Çapanın ağırlığı 1, yön vektörü ±0,5 X'tir.

Araç kimlikleri ve aralıkları (rapor bölüm 6):

| id | Ad | Birim | Aralık | Görünüm |
|---|---|---|---|---|
| `dorsal_hump` | Burun sırtı kemeri | mm | −4 / +2 | profil |
| `tip_projection` | Burun ucu çıkıklığı | mm | ±4 | profil, alt |
| `tip_rotation` | Burun ucu kalkıklığı | derece | ±15 | profil |
| `tip_width` | Burun ucu genişliği | mm | −3 / +1 | ön, alt |
| `alar_base_width` | Kanat tabanı genişliği | mm | −4 / +2 | ön, alt |
| `dorsal_width` | Burun sırtı genişliği | mm | ±2 | ön |

## 5. Musa: değişiklik JSON'u (dışa aktarma)

```json
{
  "version": 1,
  "model": "kisi1.glb",
  "created": "2026-12-06T12:41:00+03:00",
  "changes": [
    {"id": "dorsal_hump", "value": -2.0, "unit": "mm"},
    {"id": "tip_rotation", "value": 5.0, "unit": "deg"}
  ]
}
```

Yalnız sıfırdan farklı araçlar yazılır. Dışa aktarma: `kisi1.glb` (orijinal), `kisi1_sonrasi.glb` (araçlar uygulanmış), `kisi1_degisiklikler.json`.

## 6. Standart görünümler

Kamera hedefi orijin, mesafe sabit. Açılar Y ekseni etrafında, kişinin kendi sağı +.

| id | Ad | Açı |
|---|---|---|
| `front` | Ön | 0° |
| `right_oblique` | Sağ çapraz | +45° |
| `right_profile` | Sağ profil | +90° |
| `left_oblique` | Sol çapraz | −45° |
| `left_profile` | Sol profil | −90° |
| `basal` | Alt | alttan, yaklaşık 60° yukarı bakış |
