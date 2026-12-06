# 3D Burun Simülasyonu (`hackathon_2`)

> **Tek cümle:** Telefonla çekilmiş birkaç fotoğraftan kişinin kendi burnunu taşıyan dokulu bir 3D kafa çıkarıp
> burnu milimetre ve derece cinsinden düzenleten, öncesini sonrasıyla aynı kameradan karşılaştıran yerel bir uygulama.

24 saatlik hackathon, 4 kişilik ekip (Marmara Bölgesi Yapay Zekâ Hackathonu — Pro Sicht). Bu README 10.00–11.30
arasında jüri için kurulum, donanım, lisans tablosu ve mimariyle cilalanır; o zamana kadar ekibin giriş kapısıdır.

## Dosyalar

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

## Altın kurallar

1. **Bir wow anı, üç özellik değil.** Profil fotoğrafına birebir oturan burun ve aynı profilden kemerin kaydırıcıyla inmesi.
2. **Çalışan demo > temiz mimari.** Kimse kodun içine bakmayacak, Kişi 1'in modeline ve demoya bakacak.
3. **Kapsam kutsaldır.** Yeni fikir mi geldi? `KARAR.md` → "Zaman kalırsa" listesine.
4. **Küçük commit, sık push.** Parçalar birbirine yalnız `SOZLESME.md` üzerinden bağlanır.
5. **Kod dondurma saatine uy.** 07.30 sonrası yeni özellik yok; yalnız hata düzeltme, cila ve sunum.
6. **Kişisel veri yerelde kalır.** `assets/`, `data/` ve `jobs/` repoya girmez, fotoğraflar internete çıkmaz.

## Çalıştırma

Mimari: Python (FastAPI + PyTorch/MediaPipe) arka uç, düz `three.js` r187 (WebGL2, yerel bağımlılıklar) önyüz.
Model dosyaları `assets/` altında, geliştirme fotoğrafları `data/` altında yerelde tutulur (repoya girmez).

```bash
cp .env.example .env
# Tam kurulum, donanım, modeller ve lisanslar tablosu 06.30 entegrasyonu sonrası doldurulacak.
```

## Ekip

| Kişi       | Rol | GitHub                                                  |
| ---------- | --- | ------------------------------------------------------- |
| Talha      | Geometri (G): fit, burun profili, video | [talhacaglar](https://github.com/talhacaglar)           |
| Musa       | Önyüz, entegrasyon, sunum (Ö) | [MEmretoprak](https://github.com/MEmretoprak)           |
| Abdulsamet | Doku ve arka uç (D) | [AbdulsametDeveli](https://github.com/AbdulsametDeveli) |
| Enes       | Burun araçları ve kalite katmanı (A) | [EnesCatalca](https://github.com/EnesCatalca)           |
