# 24 Saatlik Plan

Etkinlik **5 Aralık 12.30**'da başladı, **6 Aralık 12.30**'da geliştirme biter. **6 Aralık 02.45**'te `hackathon_2`
reposuyla sıfırdan temiz kurulum yapıldı; aşağıdaki geliştirme blokları bu yeni başlangıca ve
[GOREVLER.md](GOREVLER.md) takvimine göredir. **12.30'dan sonraki satırlar etkinliğin sabit saatleridir, kaymaz.**

| Saat | Gerçek saat | Blok | Çıktı |
|---|---|---|---|
| Kurulum | 6 Ara 02.45–03.10 | Sıfırdan repo (`hackathon_2`), [KARAR.md](KARAR.md), [SOZLESME.md](SOZLESME.md), branch'ler, iki 4060 ortam kontrolü, Makine B'de RealDenseFace ortamı/ağırlıkları, `three.js` yerelleştirme | Sözleşme sabit, herkes kendi branch'inde |
| Blok 1 | 03.10–04.30 | Çekirdek parçalar: G: S1 çok görüşlü FLAME fit + bindirmeler · D: S16 FastAPI + S9 tek görüş doku/GLB · Ö: S14 görüntüleyici + yükleme ekranı · A: S12 6 temel araç (`tools.json`, 04.15) + testler (T1/T3/T4/T5) + S2 RealDenseFace denemesi | Parçalar sözleşmeye göre çalışıyor |
| **Kapı 1** | **04.30** | **Senkron + iki karar:** (1) RealDenseFace (S2) kapısı (çalışıyor, <1 dk, <7 GB VRAM, profil bindirmesinde S1'den belirgin iyi mi? Hayırsa S2 kapanır). (2) İlk entegrasyon: S1 + tek görüş doku tarayıcıda dönüyor | S2 kararı net, ilk model ekranda |
| Blok 2 | 04.30–05.30 | MVP tamamlama: G: S6 ±90° profil silüeti burun düzeltmesi · D: S9 tam harman + S11 saç derisi + L0–L4 merdiveni · Ö: kaydırıcı deformasyonu + perde + araca göre kamera + sıfırla/geri al + GLB/JSON dışa aktarma · A: 6 ek araç + (S2 geçtiyse bağdaştırıcı, geçmediyse S6 desteği) | Uçtan uca MVP hazır |
| **Kapı 2** | **05.30** | **Senkron + uçtan uca ölçüm:** İki 4060'ta `kisiA` ve `kisiB` uçtan uca koşulur; süreler ve bindirmeler [NOTLAR.md](NOTLAR.md)'ye yazılır | MVP doğrulandı, ilk sıcak süreler ölçülü |
| Blok 3 | 05.30–06.30 | Sağlamlaştırma ve ekler: G: S8 video kareleri (+5 bonus) · D: girdi denetimleri ve Türkçe uyarılar · Ö: ölçüm çizgileri, fark haritası, 6'lı pafta · A: S18 kalite/güvenli mod, ısınma betiği, CLI, README lisans tablosu | Bonuslar ve güvence katmanı tamam |
| **T+18** | **06.30** | **Son büyük merge** — bu saatten sonra `main`'e yalnız entegrasyon sorumlusu (Musa) merge eder | Birleşik aday sürüm `main`'de |
| Prova | 06.30–07.30 | Yalnız hata düzeltme, saniyeli saatle zamanlı prova, aday etiket | Demo akışı kırılmıyor |
| **T+19** | **6 Ara 07.30** | **🧊 İç kod dondurma** — yeni özellik yok | |
| T+19 – T+21.5 | 07.30–10.00 | Hata düzeltme, cila. **Test üretim provası ×2:** geliştirme setiyle, saat görünür ekran kaydı, süre tutarak | Prova kaydı + ölçülmüş süre |
| T+21.5 – T+23 | 10.00–11.30 | 5–7 slaytlık PDF/PPTX, README (kurulum, donanım, modeller ve lisanslar, mimari), yedek demo videosu | Sunum + README |
| T+23 – T+24 | 11.30–12.30 | Pitch provası (5 dk, süre tutarak), sürüm etiketi (`git tag`), yükleme paneline giriş denemesi, iki makine ısınmış ve hazır | Etiketli sürüm, hazır makineler |
| **Etkinlik** | **12.30** | **Geliştirme biter, resmî kod dondurma** | |
| Etkinlik | 12.30–13.00 | **Test üretimi:** kayıt açık, Kişi 1 iki makinede aynı anda (A kalite, B güvenli), ardından Kişi 2 (A) ve Kişi 3 (B); kişi başı en fazla 10 dk | Modeller + JSON'lar |
| Etkinlik | 13.00 | Ekran kaydı, modeller ve sunum hackathon.prosicht.com'a | Yüklendi |
| Etkinlik | 13.30–16.00 | Sunumlar, takım başına en fazla 5 dk | |

## Senkronlar

- **Kısa senkron:** en fazla 5 dakika, ayakta. Kritik kapılar: **04.30** (RealDenseFace kapısı + ilk entegrasyon),
  **05.30** (iki 4060'ta `kisiA`/`kisiB` uçtan uca ölçüm), **06.30** (son büyük merge), **07.30** (iç kod dondurma),
  **10.00** (sunum/README geçişi), **11.30** (pitch provası ve etiket).
  Herkes üç şey söyler: ne bitti, şimdi ne yapıyorum, tıkandığım bir şey var mı.
- **Merge:** her kapıdan 10 dakika önce çalışan parçalar `main`'e merge edilir; senkronda güncel `main` bir kez
  çalıştırılır (ayrıntı: [KURALLAR.md](KURALLAR.md#merge-ritmi)).
- **T+18 (6 Ara 06.30):** son büyük merge; sonrasında `main`'e sadece entegrasyon sorumlusu (Musa) merge eder.
- **Kapsam kapısı (04.30 ve 05.30):** MVP dışı hiçbir iş, çekirdek uçtan uca yeşil olmadan başlamaz.
- Sunum ve entegrasyon sorumlusu (Musa) senkronlarda saati ve kapsamı hatırlatır.

## Uyku vardiyaları

Kimse 24 saat boyunca verimli değil. Önerilen: herkes kısa dinlenme aralığı alsın,
aynı anda en fazla 2 kişi dinlensin, 07.30 kod dondurmadan önce herkes uyanık olsun.

| Kişi | Uyku aralığı |
|---|---|
| Talha | |
| Musa Emre | |
| Abdulsamet | |
| Enes | |

## Mola ve yemek

- Yemek saatlerinde ekranı bırakın; kısa yürüyüş iyi gelir.
- Su, atıştırmalık, şarj aleti, uzatma kablosu, kulaklık — [NOTLAR.md](NOTLAR.md) yanına alınacaklar listesi.
