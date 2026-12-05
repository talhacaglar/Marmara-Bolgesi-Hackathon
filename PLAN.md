# 24 Saatlik Plan

Başlangıç saati belli olunca `T+0` sütununu gerçek saatlerle doldurun.

| Saat | Gerçek saat | Blok | Çıktı |
|---|---|---|---|
| T+0 – T+1 | | Fikir toplama ([FIKIRLER.md](FIKIRLER.md)), kriterleri okuma | Fikir havuzu dolu |
| T+1 – T+1.5 | | Oylama ve karar ([KARAR.md](KARAR.md)), roller | Kapsam + roller net |
| T+1.5 – T+3 | | Kurulum: iskelet, stack, ortam, ilk "hello world" uçtan uca | Herkes çalıştırabiliyor |
| T+3 – T+9 | | MVP blok 1 | Çekirdek parçalar ayrı ayrı çalışıyor |
| T+9 | | **Ara kontrol:** MVP yetişir mi? Gerekirse kapsamı kes | Kapsam güncel |
| T+9 – T+15 | | MVP blok 2 + entegrasyon (uyku vardiyaları burada) | Uçtan uca ilk demo |
| T+15 – T+19 | | Uçtan uca sağlamlaştırma, "zaman kalırsa" maddeleri | Demo akışı kırılmıyor |
| **T+19** | | **🧊 Kod dondurma** — yeni özellik yok | |
| T+19 – T+21 | | Sadece hata düzeltme, cila, demo verisi | Sağlam demo |
| T+21 – T+22 | | Yedek demo videosu kaydı, README cilası | Video + README |
| T+22 – T+23.5 | | Pitch provası (en az 2 kez, süre tutarak) | Hazır sunum |
| T+23.5 – T+24 | | Teslim (form, repo linki, video) — son dakikaya bırakma | Teslim edildi |

## Senkronlar

- **Kısa senkron:** her 2 saatte bir, en fazla 5 dakika, ayakta.
  Herkes üç şey söyler: ne bitti, şimdi ne yapıyorum, tıkandığım bir şey var mı.
- **Merge:** senkrondan 10 dakika önce herkes çalışan parçasını `main`'e merge eder;
  senkronda güncel `main` bir kez çalıştırılır (ayrıntı: [KURALLAR.md](KURALLAR.md#merge-ritmi)).
- **T+18:** son büyük merge; sonrasında `main`'e sadece entegrasyon sorumlusu merge eder.
- **Ara kontrol (T+9):** gerçekçi değerlendirme. MVP yetişmeyecekse şimdi kes, sonra değil.
- Sunum+Ürün kişisi senkronlarda saati ve kapsamı hatırlatır.

## Uyku vardiyaları

Kimse 24 saat boyunca verimli değil. Önerilen: herkes 2–3 saat uyusun,
aynı anda en fazla 2 kişi uyusun, kod dondurmadan önce herkes uyanık olsun.

| Kişi | Uyku aralığı |
|---|---|
| Talha | |
| Emre | |
| Abdulsamet | |
| Enes | |

## Mola ve yemek

- Yemek saatlerinde ekranı bırakın; kısa yürüyüş iyi gelir.
- Su, atıştırmalık, şarj aleti, uzatma kablosu, kulaklık — [NOTLAR.md](NOTLAR.md) yanına alınacaklar listesi.
