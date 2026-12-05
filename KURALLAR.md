# Çalışma Kuralları

Amaç: 5 kişi aynı repoda 24 saat çalışırken merge cehennemine düşmemek.

## Git

- `main` her zaman **çalışır** durumda. Demo her an `main`'den alınabilmeli.
- Herkes kendi kısa ömürlü branch'inde çalışır: `isim/kisa-konu` (ör. `talha/login-ekrani`).
- **Küçük commit, sık push.** Bir birim iş bitince commit + push; branch'ler 2–3 saatten uzun yaşamasın.
- `main`'e almadan önce: `git pull --rebase origin main`, çalıştır, sonra merge.
- PR açmak isteğe bağlı; açılırsa entegrasyon sorumlusu hızlıca bakıp merge eder. Review için beklemeyin.
- Herkes kendi klasöründe/alanında çalışırsın; başkasının dosyasını büyük ölçüde değiştireceksen önce haber ver.
- **Kod dondurma ([PLAN.md](PLAN.md)) sonrası** `main`'e sadece hata düzeltmesi girer.

## Commit mesajı

Kısa ve ne yaptığını söylesin: `Arama sonuçlarını sayfala`, `Demo verisini ekle`.
"fix", "asdf", "son hali" yok — gece 4'te hangi commit'e döneceğini bulman gerekecek.

## Gizli anahtarlar

- API anahtarları, şifreler, token'lar **asla repoya girmez**.
- Repoda sadece `.env.example` olur (anahtar adları, boş değerlerle).
- Gerçek `.env` ekip içinde özel mesajla paylaşılır.
- Yanlışlıkla commit'lendiyse: anahtarı **hemen iptal edip yenisini al**, sonra repodan temizle.

## İletişim

- Acil / tıkanma: ekip grubuna yaz + [GOREVLER.md](GOREVLER.md)'de `[!]`.
- Kararlar sözlü alınsa bile [KARAR.md](KARAR.md) karar günlüğüne bir satır yazılır.
- Fikir geldiyse ama kapsam dışıysa: [KARAR.md](KARAR.md) → "Zaman kalırsa".

## AI araçları

Kod asistanı kullanmak serbestse (etkinlik kurallarını kontrol et — [NOTLAR.md](NOTLAR.md)):
üretilen kodu çalıştırıp görmeden `main`'e alma, ve demo kritik yolunu herkesin anladığından emin ol —
jüri "bu nasıl çalışıyor" diye sorabilir.
