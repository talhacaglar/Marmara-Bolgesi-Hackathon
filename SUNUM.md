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

| Süre | Bölüm | Metin ve demo |
|---|---|---|
| 0:00–0:30 | Problem | “Burun profilinde bir değişiklik yapıldığında, aynı değişiklik önden ve alttan nasıl görünecek? Tek açıdan yapılan fotoğraf düzenlemesi bu karşılaştırmayı kuramıyor.” |
| 0:30–0:45 | Çözüm | “Telefon fotoğraflarından kişinin dokulu 3D yüzünü çıkarıyoruz. Burun şekli milimetre ve dereceyle ayarlanabiliyor, önceki ve sonraki model aynı kamera açısını paylaşıyor.” |
| 0:45–1:35 | Kişi 1 ve doğrulama | Kişi 1’in ön fotoğrafını, kaynak profile ait bindirmeyi ve dönen modeli aç. Alt görünümü göster. Üretim ölçüldüyse ekran kaydındaki süreyi ve çalışma modunu söyle. |
| 1:35–3:00 | Burun araçları ve karşılaştırma | Kemeri yaklaşık 2 mm alçalt, otomatik profil kamerasını ve perdeyi göster. Kalan temel araçları birer kısa hareketle göster, sonra geri al ve GLB ile değişiklik JSON’unu aç. |
| 3:00–4:00 | Teknik | “MediaPipe yüz noktalarını çıkarıyor. FLAME geometrisini farklı kameralara birlikte uyduruyoruz. Profil fotoğrafı varsa, burun çizgisini silüete göre düzeltiyoruz. Doku fotoğraflardan geliyor.” Donanımı ve işin hangi basamağa çıktığını söyle. |
| 4:00–4:40 | Sınırlar ve lisans | “Profil fotoğrafı derinliğin denetimini iyileştiriyor. Güçlü gölge ile saç ve kulak çevresi kaliteyi sınırlayabiliyor.” FLAME ve MediaPipe lisanslarını, gömme dosyasının lisans durumunu ve fotoğrafların yerelde kaldığını belirt. |
| 4:40–5:00 | Kapanış | “Aynı kişinin profilini düzenlemeden önce ve sonra aynı kameradan gördük. Uygulama, bu farkı diğer açılarda da incelemeyi sağlıyor.” |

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

Sorular rapordan alındı. Üretim sürelerini ve kişi bazlı doğrulamayı sunum öncesi kayıtla eşleştir.

| Soru | Cevap (taslak) | Kim cevaplar |
|---|---|---|
| 1. Hangi modeli hangi adımda kullandınız? | Face Landmarker yüz noktalarını ve poz bilgisini verir. MediaPipe Selfie Multiclass kişi ve saçı ayırır. FLAME 2023 Open, 5023 köşeli kafa şablonudur. Repo kodu çok görüşlü uyumu, burun profili düzeltmesini, UV dokuyu ve karşılaştırmayı sağlar. | |
| 2. Bu modeli neden seçtiniz? Başka hangi yolu denediniz? | FLAME’in sabit topolojisinde araçlar bir kez tanımlanıp her kişi için kullanılabilir. Araştırmada Pixel3DMM, VGGT, tek görüntü regresörleri ve nöral doku seçenekleri kurulum, lisans ve kişinin profilini koruma açısından değerlendirildi. Çalışan akış çok görüşlü FLAME ve fotoğraf dokusunu kullanıyor. | |
| 3. Hazır modelin üzerine kendiniz ne eklediniz? | Çok görüşlü perspektif kamera + FLAME oturtma, ±90° profil silüetinden kalite kapılı burun düzeltmesi, dikiş-bilinçli çok görüşlü UV doku harmanlama, 6 temel (+ ek) burun aracı, yan yana/perde karşılaştırma, L0–L4 düşüş merdiveni ve dışa aktarma. | |
| 4. Burnun ortalama değil kişinin kendi burnu olmasını nasıl sağladınız? | Ön ve ±45° fotoğraflardaki noktalar ortak yüz şeklini belirliyor. ±90° profil varsa silüet hizalanıyor ve 379 köşelik burun maskesine Laplacian düzenlemeli ofsetler uygulanıyor. Kontur hatası düşmezse sistem S1 sonucunu koruyor. Kişi 1 için profili gösterirken bindirmeyi de aç. | |
| 5. Kaydırıcıdaki mm değerinin doğru uygulandığını nasıl kontrol ettiniz? | Model metre biriminde (ölçek ön fotoğraftaki 11,7 mm iris çapıyla kontrol edilir). Her aracın ağırlığı 1 olan çapa noktası kaydırıcı değeri kadar (mm ya da derece) hareket eder; araç bölgesi dışında 0 mm, UV dikişinde 0 mm ayrışma. `nosetools` testleri (13/13 GEÇTİ): 12 aracın tamamında T1 hata `< 1e-4 mm` / `< 1e-3°`, T3 bit-düzeyinde sıfır, T4 simetri `≤ 1e-6`, T5 sıfır ters üçgen / maks normal Δ `2,5°–29,9°` / alan oranı `[0,61–1,39]`, ve T7 Node.js canlı `web/js/deformer.js` eşliği `< 1e-5 m` ve `0,0 mm` UV dikişi ayrışmasıyla doğrulandı. | |
| 6. Çözümünüz nerede yetersiz kaldı? Daha fazla süreniz olsa? | Tek görünümde profil derinliğinin denetimi sınırlı. Saç hacmi kafatası yüzeyinin dışına taşar ve sert ışık dokuda kalabilir. Daha fazla açıda çene konturunu ölçmek ve saç hacmini ayrı ele almak bir sonraki adım olur. Araç değerleri model koordinatlarındaki değişikliği ifade eder. | |
| 7. En çok süre hangi adımda harcanıyor? Hangi donanım? | Ekip planında iki RTX 4060 var. Tek fotoğrafla Makine M’de yapılan hata taramasında iki modda da fit en uzun aşamaydı. Yarışma süresi için Kişi 1 ekran kaydındaki toplamı ve aşama kayıtlarını kullan. | |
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
