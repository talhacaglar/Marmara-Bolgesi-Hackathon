# vision

Fotoğraftan 3D kafa hattının sunucusu. Yerelde ya da Google Colab'da aynı kod çalışır.

## Uçlar

- `GET /health` → `{"ok": true, "device": "cuda" | "cpu"}`
- `POST /reconstruct` (multipart: `front`, `right`, `left`; başlık `X-Token`)
  - 200 → `model/gltf-binary` (GLB, birim mm). Süreler `X-Timings` başlığında.
  - 422 → `{"warnings": [...]}`. Uyarılar kullanıcıya olduğu gibi gösterilebilir (F2).

Şu an model **geçici**: ön fotoğraftaki MediaPipe yüz ağı, ön fotoğrafın dokusuyla döner.
Önyüz bununla çalışmaya başlayabilir; FLAME hattı gelince yalnız `reconstruct.build_head` değişir.

## Yerelde

```bash
uv venv -p 3.12 .venv && uv pip install -r vision/requirements.txt
VISION_ALLOW_NO_AUTH=1 uv run uvicorn vision.app:app --port 8000
```

Windows (PowerShell):

```powershell
uv venv -p 3.12 .venv; uv pip install -r vision/requirements.txt
$env:VISION_ALLOW_NO_AUTH = "1"; uv run uvicorn vision.app:app --port 8000
```

Windows'ta `uv venv` ilk seferde "Missing expected target directory" hatası verirse komutu bir kez daha çalıştırın;
ikinci denemede ortam oluşur. İlk istekte MediaPipe modeli (`vision/models/`) bir kez indirilir.

Sunucu `VISION_TOKEN` olmadan açılmaz; token'sız çalışma yalnız `VISION_ALLOW_NO_AUTH=1` ile ve yalnız yerelde.
Colab'da bu değişkeni asla vermeyin: tünel adresi herkese açıktır.

```bash
curl -s -o out.glb -D - -H "X-Token: $VISION_TOKEN" \
  -F front=@data/kisi/on.jpg -F right=@data/kisi/sag.jpg -F left=@data/kisi/sol.jpg \
  http://localhost:8000/reconstruct
```

PowerShell'de `curl` bir takma addır; gerçek curl için `curl.exe` yazın ve token'ı `$env:VISION_TOKEN` ile verin:

```powershell
curl.exe -s -o out.glb -D - -H "X-Token: $env:VISION_TOKEN" -F front=@data/kisi/on.jpg -F right=@data/kisi/sag.jpg -F left=@data/kisi/sol.jpg http://localhost:8000/reconstruct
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
