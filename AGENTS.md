# AI asistanları için talimatlar

Bu repo 4 kişilik bir ekibin 24 saatlik hackathon reposudur. Bu dosyayı okuyan her AI
asistanı (Claude Code, Codex, Cursor, Copilot vb.) aşağıdaki kurallara uyar.

## Önce oku

Bir işe başlamadan önce şunları oku: [README.md](README.md), [KARAR.md](KARAR.md),
[SOZLESME.md](SOZLESME.md), [GOREVLER.md](GOREVLER.md), [KURALLAR.md](KURALLAR.md). Saat ve kod dondurma için [PLAN.md](PLAN.md).

## Kurallar

- **Kapsam:** Sadece KARAR.md'deki "Kesin yapacağız" kapsamında çalış. Yeni bir özellik
  aklına gelirse kodunu yazma; KARAR.md'deki "Zaman kalırsa" listesine eklenmesini öner.
- **Sahiplik:** Her görevin sahibi GOREVLER.md'de yazar. Kullanıcının görevi dışındaki
  alanlarda dosyaları büyük ölçüde değiştirmen gerekirse önce kullanıcıya sor.
- **Basitlik:** Temiz mimari değil, çalışan demo önceliklidir. En basit çalışan çözümü seç;
  gereksiz soyutlama, erken optimizasyon ve büyük refactor yapma.
- **Git:** Kullanıcının kendi branch'inde (`isim/kisa-konu`) çalış, `main`'e doğrudan yazma.
  Küçük, ne yaptığını söyleyen commit mesajları kullan. `main` her zaman çalışır olmalı.
  KURALLAR.md'deki merge ritmine uy: yarım işi `main`'e merge etme; T+18'den sonra
  `main`'e sadece entegrasyon sorumlusu merge eder.
- **Gizli bilgiler:** API anahtarı, token veya şifreyi asla koda ya da repoya yazma.
  `.env` kullan, yeni bir değişken eklediğinde `.env.example`'a boş değerle ekle.
- **Doğrulama:** Yazdığın kodu çalıştırıp doğrula. Demonun kritik akışını kullanıcıya kısaca
  anlat; jüri "bu nasıl çalışıyor" diye sorabilir.
- **Kayıt:** Bir görev bitince GOREVLER.md'de durumunu `[x]` yap. Önemli bir teknik karar
  alındıysa KARAR.md'deki karar günlüğüne bir satır ekle (saat, karar, kim).
- **Kod dondurma:** PLAN.md'deki kod dondurma saatinden sonra yeni özellik ekleme;
  sadece hata düzeltmesi ve cila yap.
- **Dil:** Ekip Türkçe konuşur; dokümanlar Türkçe, kod içi isimlendirme İngilizce olabilir.
