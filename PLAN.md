# 24 Saatlik Plan

Başlangıç **5 Aralık 12.30** varsayıldı (geliştirmenin 6 Aralık 12.30'da bitmesinden geriye 24 saat).
Gerçek açılış saati farklıysa ilk iki satırı kaydırın. **12.30'dan sonraki satırlar etkinliğin sabit saatleridir, kaymaz.**

| Saat | Gerçek saat | Blok | Çıktı |
|---|---|---|---|
| T+0 – T+2 | 5 Ara 12.30–14.30 | Rapor ve sunumu okuma, kapsam ([KARAR.md](KARAR.md)), roller, FLAME kaydı ve indirme | Kapsam + roller net |
| T+2 – T+5 | 14.30–17.30 | Kaba uçtan uca hat: fotoğraf → noktalar → FLAME fit → kaba doku → Three.js'te dönen model | Herkes çalıştırabiliyor, model ekranda |
| T+5 – T+9 | 17.30–21.30 | MVP blok 1: burun ince ayarı, doku harmanlama, 6 araç, standart görünümler | Çekirdek parçalar ayrı ayrı çalışıyor |
| T+9 | 21.30 | **Ara kontrol:** MVP yetişir mi? Hız ölçümü, gerekirse kapsamı kes | Kapsam güncel |
| T+9 – T+15 | 21.30–03.30 | MVP blok 2: karşılaştırma (yan yana, perde), sıfırla/geri al, GLB + JSON dışa aktarma, uyarılar (uyku vardiyaları burada) | Uçtan uca ilk demo |
| T+15 – T+19 | 03.30–07.30 | Sağlamlaştırma, geliştirme setindeki tüm kişilerde deneme, hız, "zaman kalırsa" maddeleri | Demo akışı kırılmıyor |
| **T+19** | **6 Ara 07.30** | **🧊 İç kod dondurma** — yeni özellik yok | |
| T+19 – T+21.5 | 07.30–10.00 | Hata düzeltme, cila. **Test üretim provası ×2:** geliştirme setiyle, saat görünür ekran kaydı, süre tutarak | Prova kaydı + ölçülmüş süre |
| T+21.5 – T+23 | 10.00–11.30 | 5–7 slaytlık PDF/PPTX, README (kurulum, donanım, modeller ve lisanslar, mimari), yedek demo videosu | Sunum + README |
| T+23 – T+24 | 11.30–12.30 | Pitch provası (5 dk, süre tutarak), sürüm etiketi (`git tag`), yükleme paneline giriş denemesi, makine hazır | Etiketli sürüm, hazır makine |
| **Etkinlik** | **12.30** | **Geliştirme biter, resmî kod dondurma** | |
| Etkinlik | 12.30–13.00 | **Test üretimi:** kayıt açık, önce Kişi 1, sonra Kişi 2 ve 3; kişi başı en fazla 10 dk | Modeller + JSON'lar |
| Etkinlik | 13.00 | Ekran kaydı, modeller ve sunum hackathon.prosicht.com'a | Yüklendi |
| Etkinlik | 13.30–16.00 | Sunumlar, takım başına en fazla 5 dk | |

## Senkronlar

- **Kısa senkron:** her 2 saatte bir, en fazla 5 dakika, ayakta. Saatler: **15.30** (sözleşme, 10 dk), 17.30, 19.30,
  **21.30 (ara kontrol)**, 23.30, 01.30, 03.30, 05.30, **06.30 son büyük merge**, 07.30 kod dondurma.
  Herkes üç şey söyler: ne bitti, şimdi ne yapıyorum, tıkandığım bir şey var mı.
- **Merge:** senkrondan 10 dakika önce herkes çalışan parçasını `main`'e merge eder;
  senkronda güncel `main` bir kez çalıştırılır (ayrıntı: [KURALLAR.md](KURALLAR.md#merge-ritmi)).
- **T+18 (6 Ara 06.30):** son büyük merge; sonrasında `main`'e sadece entegrasyon sorumlusu merge eder.
- **Ara kontrol (T+9):** gerçekçi değerlendirme. MVP yetişmeyecekse şimdi kes, sonra değil.
- Sunum+Ürün kişisi senkronlarda saati ve kapsamı hatırlatır.

## Uyku vardiyaları

Kimse 24 saat boyunca verimli değil. Önerilen: herkes 2–3 saat uyusun,
aynı anda en fazla 2 kişi uyusun, kod dondurmadan önce herkes uyanık olsun.

| Kişi | Uyku aralığı |
|---|---|
| Talha | |
| Musa Emre | |
| Abdulsamet | |
| Enes | |

## Mola ve yemek

- Yemek saatlerinde ekranı bırakın; kısa yürüyüş iyi gelir.
- Su, atıştırmalık, şarj aleti, uzatma kablosu, kulaklık — [NOTLAR.md](NOTLAR.md) yanına alınacaklar listesi.
