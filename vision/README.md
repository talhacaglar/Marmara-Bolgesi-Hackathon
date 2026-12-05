# vision

Fotoğraftan 3D kafa hattının sunucusu. Yerelde ya da Google Colab'da aynı kod çalışır.

## Uçlar

- `GET /health` → `{"ok": true, "device": "cuda" | "cpu"}`
- `POST /reconstruct` (multipart: `front`, `right`, `left`, `right_profile`, `left_profile` alanlarından herhangi en az 3; başlık `X-Token`). Yüz bulunamayan çapraz, profil kutusu boşsa profil sayılır; ters yüklenen sağ/sol çapraz yer değiştirilir.
  - 200 → `model/gltf-binary` (GLB, birim mm, FLAME topolojisi, `_FLAME_ID`). Süreler `X-Timings`,
    kullanılan kademe `X-Fallback` başlığında (`full` | `no_nose` | `mean_flame` | `face_mesh`).
  - 422 → `{"warnings": [...]}`. Uyarılar kullanıcıya olduğu gibi gösterilebilir (F2).

Hat [pipeline.py](pipeline.py)'de: kontrol → fit (`vision.fit`) → burun (`vision.nose`) → doku (`vision.texture`) → GLB.
Bir parça yoksa ya da hata verirse hat durmaz, bir alt kademeye düşer; nedeni sunucu logunda `pipeline:` satırlarında.
Doku modülü gelene kadar model düz ten rengiyle döner.

## Yerelde

```bash
uv venv -p 3.12 .venv && uv pip install -r vision/requirements.txt
VISION_ALLOW_NO_AUTH=1 uv run uvicorn vision.app:app --port 8000
```

Sunucu `VISION_TOKEN` olmadan açılmaz; token'sız çalışma yalnız `VISION_ALLOW_NO_AUTH=1` ile ve yalnız yerelde.
Colab'da bu değişkeni asla vermeyin: tünel adresi herkese açıktır.

```bash
curl -s -o out.glb -D - -H "X-Token: $VISION_TOKEN" \
  -F front=@data/kisi/on.jpg -F right=@data/kisi/sag.jpg -F left=@data/kisi/sol.jpg \
  http://localhost:8000/reconstruct
```

## Colab'da

[notebooks/colab_vision.ipynb](../notebooks/colab_vision.ipynb) defterini açın. Colab'ın soldaki
anahtar simgesinden (Secrets) iki gizli değer ekleyin:

- `GITHUB_TOKEN`: repo özel olduğu için, yalnız bu repoyu okuyabilen ince taneli bir token
- `VISION_TOKEN`: sunucuyu koruyan rastgele bir değer; aynısını yerel `.env`'ye yazın

Defter adresi `https://....trycloudflare.com` olarak basar. Bu adresi yerel `.env`'deki
`VISION_API_URL` alanına yazın. Kod değişince "Güncelle ve yeniden başlat" hücresini çalıştırın.

**Dikkat:** Gönüllü fotoğraflarını Colab'a göndermenin rapordaki "internete yüklenmez" kuralına
uyup uymadığı organizasyona sorulmalı. Test üretimini yerel makinede yapmayı planlayın.
