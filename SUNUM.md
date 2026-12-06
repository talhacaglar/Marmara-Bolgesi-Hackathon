# Sunum

Kaynak: [rapor](Hackathon_3D_Burun_Yarisma_Raporu.pdf) bölüm 9, 10 ve "Jüri Bunları Sorabilir".

**Süre: en fazla 5 dakika** (6 Aralık 13.30–16.00 arası). **Slayt: 5–7 adet, PDF ya da PPTX.**
Slaytlar, ekran kaydı ve modeller sunumdan önce hackathon.prosicht.com'a yüklenir; panel kapanınca ekleme yapılamaz.

Jüri sunuma, **gizli test setinden kendi ürettiğimiz modellerle** çıkmamızı bekliyor. Demo, Kişi 1'in
12.30–13.00 arasında ürettiğimiz modeliyle yapılır.

## İlkeler

- **Tek wow anı:** 3 fotoğraf girer, kişinin kendi yüzü döner; kemer kaydırıcısı oynayınca kamera profile geçer ve
  burun öncesiyle yan yana değişir.
- **Önce problem, sonra demo, sonra kısa teknik.**
- **Sınırları biz söyleyelim.** Rapor D kriterinde "sınırların açıkça söylenmesi"ni puanlıyor; zayıf noktayı
  saklamak yerine bir cümleyle söyleyip ne yapardık'ı ekleyelim.
- **Lisans ve donanım beyanı zorunlu.** Her modelin lisansı ve kullandığımız donanım slaytta yazsın.
- **Süre tutarak prova et.** 5 dakika sert sınır.
- **Yedek video** hazır olsun; canlı demo patlarsa ona geç.

## Pitch akışı (5 dk)

| Süre | Bölüm | Kim | Metin |
|---|---|---|---|
| 0:00–0:30 | Problem: 2D rötüş profili göstermez, 3D tarama pahalı donanım ister | | |
| 0:30–0:45 | Çözüm tek cümle (README'deki) | | |
| 0:45–3:00 | Canlı demo (aşağıdaki senaryo) | | |
| 3:00–4:00 | Nasıl yaptık: hangi model hangi adımda, burnu kişiye özgü kılan adım, ölçülen süre, donanım | | |
| 4:00–4:40 | Sınırlar ve daha fazla süremiz olsa ne yapardık; lisanslar ve kişisel veri | | |
| 4:40–5:00 | Kapanış cümlesi | | |

## Slaytlar (5–7)

1. Problem ve tek cümle çözüm
2. Akış: 3 fotoğraf → noktalar ve kontrol → kafa şablonu oturtma → burun ince ayarı → doku → araçlar
3. Kişi 1 sonucu: fotoğraf ve model aynı açılardan yan yana (ön, ±45°, ±90°, alt), ölçülen süre
4. Burun araçları ve karşılaştırma (ekran görüntüleri)
5. Kullanılan modeller ve lisansları, donanım, kişisel verinin nasıl korunduğu
6. Sınırlar ve sonraki adımlar
7. _(isteğe bağlı)_ Ek kişiler ve bonuslar

## Demo senaryosu (adım adım)

Demo, test üretiminde çıkan Kişi 1 modeliyle yapılır. Canlıda yeni model üretmek gerekmez; üretim ekran kaydı zaten teslim edildi.

1. Yükleme ekranı: 3 etiketli alan; uygunsuz fotoğrafta çıkan uyarıyı bir kez göster.
2. Kişi 1 modeli: fareyle döndür, yakınlaştır; fotoğrafla yan yana.
3. Kemer aracı: kaydırıcı oynar, kamera kendiliğinden profile döner, değer mm olarak görünür.
4. Uç kalkıklığı (derece) ve kanat tabanı (kamera alta geçer).
5. Karşılaştırma: yan yana, sonra perde çizgisini sürükle; 6 standart görünüm tek tıkla.
6. Geri al ve sıfırla; dışa aktarma (GLB + değişiklik JSON'u).

**Demo patlarsa:** → yedek video linki: 

## Jüri kriterleri kontrol listesi (100 temel + 35 bonus)

- [ ] **A. Benzerlik ve gerçekçilik (40):** Kişi 1 modeli fotoğrafla aynı açılardan yan yana gösteriliyor
      (tanınırlık, doku, burun profili, burun ön/alt, bütünlük)
- [ ] **B. Burun araçları (30):** 6 temel aracın her biri demoda en az bir kez; birim ekranda; ek araçlar varsa
- [ ] **C. Öncesi/sonrası (20):** 6 görünüm, yan yana + perde, araca göre kamera; varsa ölçüm çizgisi, fark haritası, pafta
- [ ] **D. Sunum ve teknik derinlik (10):** yaklaşımın gerekçesi, lisans beyanı, sınırlar, demo akıcılığı
- [ ] **Hız bonusu:** ölçülen süreyi söyle (ekran kaydındaki saatten)
- [ ] **Video bonusu (+5)** ve **ek kişi bonusu (+5/kişi)** varsa göster

## Muhtemel jüri soruları

Sorular raporda verilmiş. Cevaplar taslak; teknik kararlar kesinleşince güncellenir.

| Soru | Cevap (taslak) | Kim cevaplar |
|---|---|---|
| 1. Hangi modeli hangi adımda kullandınız? | MediaPipe Face Landmarker: yüz noktaları ve poz/kalite kontrolü. MediaPipe `selfie_multiclass`: kişi/saç segmentasyonu. FLAME 2023 Open: 5023 köşeli kafa şablonu. Kendi kodumuz: çok görüşlü perspektif fit (S1), ±90° profil silüetiyle burun düzeltmesi (S6), baskın görüş + çok bantlı UV doku (S9), simetrik burun araçları (S12), karşılaştırma arayüzü (S14). _(RealDenseFace 04.30 kapısını geçtiyse buraya ekle.)_ | |
| 2. Bu modeli neden seçtiniz? Başka hangi yolu denediniz? | FLAME'in sabit topolojisi burun bölgelerini ve araçlarını tek seferde tanımlamayı sağlıyor; taban hat temiz lisansla saniyeler sürüyor. Pixel3DMM, VGGT, tek görüntü regresörleri ve nöral doku yöntemleri kurulum riski, NC lisans veya ortalama/uydurma burun nedeniyle elendi. RealDenseFace 04.30 kapısında denendi _(sonucu ekle)_. | |
| 3. Hazır modelin üzerine kendiniz ne eklediniz? | Çok görüşlü perspektif kamera + FLAME oturtma, ±90° profil silüetinden kalite kapılı burun düzeltmesi, dikiş-bilinçli çok görüşlü UV doku harmanlama, 6 temel (+ ek) burun aracı, yan yana/perde karşılaştırma, L0–L4 düşüş merdiveni ve dışa aktarma. | |
| 4. Burnun ortalama değil kişinin kendi burnu olmasını nasıl sağladınız? | Şablon yalnız başlangıç. Ön ve ±45° fotoğraflardaki noktalara çok görüşlü perspektif fit (S1) yapılıyor; ardından ±90° profil fotoğrafındaki kişi silüeti hizalanıp yalnız 379 köşelik burun maskesine Laplacian düzenlemeli ofsetler uygulanıyor (S6). Kontur hatası düşmezse kalite kapısı S1 sonucunu koruyor. _(kisiA/kisiB ölçülen hata ve profil bindirmesi eklenecek)_ | |
| 5. Kaydırıcıdaki mm değerinin doğru uygulandığını nasıl kontrol ettiniz? | Model metre biriminde (ölçek ön fotoğraftaki 11,7 mm iris çapıyla kontrol edilir). Her aracın ağırlığı 1 olan çapa noktası kaydırıcı değeri kadar (mm ya da derece) hareket eder; araç bölgesi dışında 0 mm, UV dikişinde 0 mm ayrışma. `nosetools` testleri (13/13 GEÇTİ): 12 aracın tamamında T1 hata `< 1e-4 mm` / `< 1e-3°`, T3 bit-düzeyinde sıfır, T4 simetri `≤ 1e-6`, T5 sıfır ters üçgen / maks normal Δ `2,5°–29,9°` / alan oranı `[0,61–1,39]`, ve T7 Node.js canlı `web/js/deformer.js` eşliği `< 1e-5 m` ve `0,0 mm` UV dikişi ayrışmasıyla doğrulandı. | |
| 6. Çözümünüz nerede yetersiz kaldı? Daha fazla süreniz olsa? | _(dürüstçe doldur: iris ölçeğinde ±%4–5 belirsizlik, profil fotoğrafı yokluğunda burun derinliği, saç geometrisi ve ışık sınırları)_ | |
| 7. En çok süre hangi adımda harcanıyor? Hangi donanım? | _(05.30 ve 07.30 ölçümlerinden aşama süre dağılımını yaz)_ Donanım: _(iki RTX 4060 makinesi, CPU/RAM)_ | |
| 8. Modellerin lisansları? Yüz fotoğraflarını nasıl korudunuz? | MediaPipe Apache 2.0; FLAME 2023 Open CC-BY-4.0 (NC doku verisi kullanılmadı); gömme dosyasının belirsiz lisansı ve varsa diğer NC bileşenler README'de ayrıca işaretlendi. Her şey yerel makinede (`127.0.0.1`) çalışır; fotoğraflar internete çıkmaz, yalnız yerel `jobs/` klasöründe geçici işlenir, repoya girmez ve etkinlik sonunda silinir. | |

## Teslim kontrol listesi

- [ ] Repo linki: herkese açık ya da jüriye erişim verilmiş
- [ ] README: kurulum adımları, gereken donanım, kullanılan modeller ve lisansları (ticari olmayanlar işaretli), kısa mimari
- [ ] Her test modeli (GLB ya da OBJ + doku) ve değişiklik JSON'u yüklendi
- [ ] Test üretim ekran kaydı (saat görünür) **13.00'te** yüklendi
- [ ] 5–7 slaytlık PDF/PPTX yüklendi
- [ ] 2–3 dakikalık demo videosu (önerilen) yüklendi
- [ ] Sürüm etiketi (`git tag`) 12.30'da atıldı
- [ ] Yükleme paneli kapanmadan her şey yüklendi (dosya başına 2 GB, toplam 6 GB)
