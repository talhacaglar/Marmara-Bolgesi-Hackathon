# Hackathon

> **Tek cümle:** _(fikir seçilince doldurulacak: "X için Y'yi Z ile yapan bir ...")_

24 saatlik hackathon, 4 kişilik ekip. Bu README son saatte jüri için cilalanır.
O zamana kadar ekibin giriş kapısıdır.

## Dosyalar

| Dosya | Ne için |
|---|---|
| [KARAR.md](KARAR.md) | Seçilen fikir ve kapsam sözleşmesi (yapacağız / zaman kalırsa / yapmayacağız) |
| [GOREVLER.md](GOREVLER.md) | Roller, görev dağılımı, durum takibi |
| [PLAN.md](PLAN.md) | 24 saatlik zaman çizelgesi, senkronlar, uyku vardiyaları |
| [SUNUM.md](SUNUM.md) | Pitch metni, demo senaryosu, jüri soruları, yedek video |
| [KURALLAR.md](KURALLAR.md) | Git düzeni, commit/merge kuralları, gizli anahtarlar |
| [NOTLAR.md](NOTLAR.md) | Etkinlik bilgileri, mentorlar, API'ler, öğrendiklerimiz |

## Altın kurallar

1. **Bir wow anı, üç özellik değil.** Jüri tek bir "bu artık mümkün" anını hatırlar.
2. **Çalışan demo > temiz mimari.** Kimse kodun içine bakmayacak, demoya bakacak.
3. **Kapsam kutsaldır.** Yeni fikir mi geldi? `KARAR.md` → "zaman kalırsa" listesine.
4. **Küçük commit, sık push.** Her bitmiş birim iş anında `main`'e yakın olsun.
5. **Kod dondurma saatine uy.** Sonrası sadece hata düzeltme, cila ve sunum.
6. **Uyu.** 24 saat boyunca herkes verimli olamaz; vardiyalı dinlenin.

## Çalıştırma

Görüntü işleme sunucusu (`vision/`), yerelde ya da Colab'da çalışır. Ayrıntı: [vision/README.md](vision/README.md).

macOS / Linux (bash):

```bash
cp .env.example .env
uv venv -p 3.12 .venv && uv pip install -r vision/requirements.txt
VISION_ALLOW_NO_AUTH=1 uv run uvicorn vision.app:app --port 8000
```

Windows (PowerShell):

```powershell
Copy-Item .env.example .env
uv venv -p 3.12 .venv; uv pip install -r vision/requirements.txt
$env:VISION_ALLOW_NO_AUTH = "1"; uv run uvicorn vision.app:app --port 8000
```

Çalıştığını görmek için `http://localhost:8000/health` adresini açın: `{"ok": true, ...}` dönmeli.

## Ekip

| Kişi | Rol | GitHub |
|---|---|---|
| Talha | | [talhacaglar](https://github.com/talhacaglar) |
| | | [MEmretoprak](https://github.com/MEmretoprak) |
| | | [AbdulsametDeveli](https://github.com/AbdulsametDeveli) |
| | | [EnesCatalca](https://github.com/EnesCatalca) |
