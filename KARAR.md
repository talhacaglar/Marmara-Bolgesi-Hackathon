# Karar ve Kapsam Sözleşmesi

Bu dosya **ekibin sözleşmesidir**. Kapsamı değiştirmek için ekipçe kısa bir senkronda karar verilir;
tek kişi kapsamı genişletmez. Konu sponsor tarafından verildi; ayrıntı için [NOTLAR.md](NOTLAR.md) ve rapor.

## Seçilen fikir

**Ad:** _(takım ürün adı, sunumdan önce)_
**Tek cümle:** Telefonla çekilmiş 3 fotoğraftan kişinin kendisi gibi görünen dokulu 3D kafa üreten,
burnu milimetre ve derece cinsinden düzenleten ve sonucu öncesiyle karşılaştıran bir web uygulaması.
**Kimin problemi:** Burun estetiği düşünen kişi sonucu ameliyattan önce göremiyor. 2D rötüş profili göstermiyor,
3D tarama ise klinikte pahalı donanım istiyor.
**Wow anı:** 3 fotoğraf yüklenir, bir dakika içinde kişinin kendi yüzü 3D olarak döner. Kemer kaydırıcısı oynatılınca
kamera profile geçer ve burun öncesiyle yan yana değişir.
**Neden bu fikir:** Sponsor konusu; seçim yok.

## Kesin yapacağız (MVP)

Raporun "üç ayağı". Zorunlu gereksinimler (F1–F12) bunların altında.

- [ ] **Gerçekçi kafa:** 3 fotoğraf yükleme ve anlaşılır uyarılar (F1–F2), kişiye özgü burunlu 3D kafa (F3),
      fotoğraftan ten dokusu (F4), dokulu GLB + değişiklik JSON'u dışa aktarma (F12). Kişi 1 için 10 dk'nın altında, hedef 1 dk.
- [ ] **Çalışan 6 araç:** kemer, uç çıkıklığı, uç kalkıklığı (derece), uç genişliği, kanat tabanı, sırt genişliği.
      Kaydırıcıyla, değer ekranda; yumuşak geçiş, simetri; sıfırla ve geri al (F6, F11).
- [ ] **Net karşılaştırma:** döndür ve yakınlaştır (F5), araca göre kamera (F7), yan yana ve perde (F8–F9),
      6 standart görünüm tek tıkla (F10).

## Zaman kalırsa

Sadece MVP uçtan uca çalıştıktan sonra. Sıra, puan/emek oranına göre:

1. Yüklemeden modele geçen sürenin ekranda gösterilmesi (F18). Ucuz, ekran kaydında hız bonusunu da kanıtlar.
2. Kişi 2 ve 3 için sağlamlık (+5/kişi): yeni kod değil, farklı yüzlerde akışın kırılmaması.
3. Ölçüm çizgileri (F15): alın–burun ve burun–dudak açısı, uç çıkıklığı, burun uzunluğu.
4. 6 ek burun aracı (F14): kök, uzunluk, delikler arası köprü, kanat açıklığı, eğrilik, uç üstü çukurluğu.
5. Video kullanımı (F13, +5).
6. Fark haritası (F16) ve 6 görünüm pafta PNG/PDF (F17).
7. Mobil uyumlu arayüz (F19).
8. Saç: fotoğraftaki saçı kafatası dokusuna boyamak (geometri yok, kel görüntüyü kaldırır). Saç geometrisi "Yapmayacağız"da kalır.

## Yapmayacağız

Bilerek dışarıda bıraktıklarımız. Gece 3'te "şunu da ekleyelim mi" diyene bu listeyi gösterin.

- Tıbbi tanı, sonuç garantisi, şişlik ya da iyileşme tahmini
- Kullanıcı hesabı, hasta kaydı, ödeme
- Sıfırdan 3D rekonstrüksiyon modeli eğitmek
- Native mobil uygulama
- Saç modellemek (kafa düz ten rengiyle kapanır)
- Bulut deploy (kişisel veri; her şey localhost)
- Ücretli ya da kapalı 3D/rekonstrüksiyon API'leri (kural gereği yasak)

## Teknik kararlar

Durum: **öneri.** 15.30 senkronunda onaylanır, sonra "öneri" ibaresi kaldırılır.

| Konu | Karar | Neden |
|---|---|---|
| Frontend | Three.js (Vite), tek sayfa: yükleme, model ve düzenleme, karşılaştırma | GLB'yi dokusuyla taşır; perde için iki kamera ve scissor yeterli |
| Backend | Python FastAPI + PyTorch, localhost | Fit ve doku işlemleri Python'da; GPU kullanır |
| Veri / DB | DB yok. Girdiler ve çıktılar `data/` altında, repoya girmez | Kişisel veri kuralı |
| Yüz noktaları | MediaPipe Face Landmarker | Hızlı, Apache 2.0; poz ve kalite kontrolü de buradan |
| Geometri | FLAME 2023 Open'ı 3 görüntüdeki noktalara çok görüntülü optimizasyonla oturtmak; burnu ±45° silüet/kenarlarıyla ince ayarlamak | Sabit topoloji sayesinde burun bölgeleri bir kez tanımlanır; saniyeler sürer. VGGT/Skullptor yalnız yedek |
| Doku | Fotoğrafları FLAME UV'sine izdüşürüp görünürlüğe (normal·bakış) göre harmanlamak; kafatası düz ten rengi | Doku kişinin kendi fotoğrafından gelmeli; FLAME'in NC doku verisini kullanmıyoruz |
| Burun araçları | Önceden tanımlı bölge maskeleri ve yumuşak ağırlıklarla vertex deformasyonu; mm, mesh ölçeğinden | Birim tutarlılığı ve basamaksız geçiş |
| Donanım | İki RTX 4060: Abdulsamet (ana, test üretimi) ve Musa (ikinci; yedek ve paralel test üretimi). Colab yalnız yedek | Hız hedefi < 1 dk (+20); gönüllü fotoğrafı makineden çıkmaz |
| Demo ortamı | Abdulsamet'in makinesinde localhost; test üretimi aynı makinede ekran kaydıyla | Veri dışarı çıkmaz |
| Rasterizer (doku) | NumPy/OpenCV ile kendi rasterizer'ımız | nvdiffrast NC lisanslı, PyTorch3D kurulumu riskli |
| Ölçek | Ön fotoğrafta iris çapı 11,7 mm; IPD ile kontrol | Kaydırıcıların mm değeri gerçek olsun |
| Dışa aktarma | Orijinal GLB + düzenlenmiş GLB + değişiklik JSON'u | Rapor hangisini istediğini netleştirmiyor |
| Parçalar arası biçim | [SOZLESME.md](SOZLESME.md) | Herkes beklemeden paralel çalışsın |

## Karar günlüğü

Sonradan verilen önemli kararlar (saat, karar, kim).

- 05.12 ~14:00 — Konu sponsor tarafından verildi (rapor + sunum). Fikir havuzu ve oylama iptal; kapsam rapordaki zorunlu gereksinimler. — Talha
- 05.12 ~14:00 — Birim çelişkisinde rapor esas: uç kalkıklığı derece. — Talha
- 05.12 15:00 — Araştırma (5 ajan, Talha'nın makinesinde rapor): uçtan uca hazır proje yok; FLAME 2023 Open + kendi çok görüntülü fit + burun silüet ince ayarı yolu doğrulandı. — Talha
- 05.12 15:10 — Hesaplama: Abdulsamet'in RTX 4060'ı ana makine ve test üretim makinesi; Colab yalnız yedek. — Talha
- 05.12 15:25 — İkinci RTX 4060 Musa'da. Veri setleri iki makineye bölündü (NOTLAR.md); test üretiminde Kişi 1 ve Kişi 2 paralel. — Talha
- 05.12 15:10 — Roller: Talha geometri, Enes burun ve araçlar, Abdulsamet GPU/backend/doku, Musa arayüz/entegrasyon/sunum ([GOREVLER.md](GOREVLER.md)). — Talha
- 05.12 15:42 — UV: FLAME'in UV'si NC doku paketinde, kullanmıyoruz. Kendi UV'miz `vision/fit/make_uv.py` ile: yüz (burun dahil) LSCM ile tek parça, kalan xatlas; çıktı `flame_uv.npz`, herkes aynı dosyayı kullanır. — Talha
- 05.12 — Kamera pozu: MediaPipe'ın FLAME'e gömülü 105 noktası + PnP, görünür taraf yaw adaylarıyla seçiliyor (sağ/sol adına güvenmeden). MediaPipe ±80–90° profilde yüz bulamıyor; profil kameraları silüetle bulunacak. — Talha
- 05.12 16:50 — Doku: `vision/texture/`, 2048² UV dokusu, kendi NumPy/OpenCV rasterizer'ımız. Fotoğraftan yalnız yüz, alın ve göz küreleri alınır (cos⁴ ağırlık, derinlik tamponuyla görünürlük, yan fotoğraflara renk kazancı); kafatası, kulak ve boyun yanaktan alınan ten rengiyle kapanır, geçiş yumuşatılır. Stirling M1000'de doku 3,2 sn, toplam hat 7–12 sn. — Abdulsamet
- 05.12 16:55 — Ölçek: ön fotoğrafta MediaPipe iris yatay çapı = 11,7 mm; vertex'ler ve kamera ötelemeleri aynı çarpanla ölçeklenir. İki göz %15'ten fazla tutmazsa ya da çarpan 0,8–1,2 dışındaysa uygulanmaz (FLAME'in kendi boyu kalır). IPD 54–74 mm dışıysa yalnız loglanır. — Talha
- 05.12 17:40 — Çene konturu: fit'e ön fotoğraftaki MediaPipe yüz ovalinin alt yarısı, modelin dış hattına dinamik eşlemeyle eklendi (`vision/fit/contour.py`). Çaprazlarda oval dış hatta değil, katılmıyor. Düz render testinde MediaPipe çeneyi bulamadığı için karar gerçek fotoğrafla verildi: kişi A'da çene hattı hatası 54 → 10 px. Saç boyama "Zaman kalırsa" 8. madde. — Talha
- 05.12 17:45 — Burun genişlik araçlarında kaydırıcı değeri toplam genişlik değişimi (taraf başı yarısı); tarayıcıda 6 araç uç değerlerde ölçüldü, değerler tutuyor. — Enes
- 05.12 18:05 — Burun hedefleri (`extract_targets`): 13 çapa yüz bulunan her görüntüden (ön, ±45°), kameraya bakmayan çapa ağırlığı 0. Silüet: fit burnunun dış hattı izdüşürülür, normal boyunca ±4 mm'de en dıştaki güçlü renk kenarı alınır (gizli dış hat ve fit'in yanak sınırına 2 mm yakın kenarlar elenir). Güven profil 1, ±45° 0,3. Profil kamerası FitResult'ta olmadığı sürece profil atlanır; Talha'nın silüetli profil kamerası gelince kod değişmeden devreye girer. Sentetik render'da medyan hata profil 0,3–1,4 px, ±45° 1,3–3,8 px (fit modeli 8–9 px). — Enes
- 05.12 18:20 — Burun çözücüsü (İP 3, aşama 1): yalnız 379 burun vertex'i, sınır sabit; çapa izdüşümü (görüntü başına burun dışı noktalardan kamera sapması çıkarılarak) + Laplacian + ayna simetrisi + düzenleme, SciPy Gauss–Newton 4 tur. Ağırlıklar tools.json deformasyonlarıyla üretilen sentetik burunlarla seçildi (burun hatası %50–75 azalıyor). Gerçek fotoğrafta çapa hatası 1,67 → 1,09 mm, 0,2 sn. Silüet terimi aşama 2. — Enes
- 05.12 19:10 — Burun çözücüsü aşama 2: silüet terimi her turda dış hattı yeniden eşleyen nokta–doğru (ICP) olarak eklendi, ama **yalnız profil (±90°) görüntülerinden** kullanılıyor. ±45° kenar hedefleri (burun arkası yanak) medyan 0,5–1 mm, uçta 3 mm sapıyor ve sentetikte sonucu kötüleştirdi. Profil silüeti, 0,7 mm çapa gürültüsünde burun profili hatasını 0,68 → 0,47 mm'ye indiriyor (kusursuz kenarla 0,15 mm). Talha'nın profil kamerası FitResult'a girene kadar davranış aşama 1 ile aynı. — Enes
- 05.12 20:15 — Silüet aşaması (`vision/segment.py`, `vision/fit/silhouette.py`): MediaPipe Selfie Multiclass (Apache-2.0) segmentasyonu; 5 fotoğrafın kişi/saç/yüz derisi silüeti fit'e giriyor. Profil kameraları şablon taraması + ince ayarla bulunuyor ve `FitResult.cameras`'a `right_profile`/`left_profile` olarak giriyor (hizalama tutmazsa anahtar yok). Kişiye özgü ofset: yüz alanı + yalnız fotoğrafta saç görünen yerde açılan saç kabuğu (≤25 mm). Gerçek fotoğrafta profil silüeti burun/alın/dudakta 0,3 mm içinde; hat kişi başına ~45 sn. Doku saç, kulak ve üst boynu fotoğraftan alıyor (`talha/gercekcilik` v2–v5); Abdulsamet'in 46aca62 ten rengi kafatası yaklaşımının yerine geçiyor, onayı bekleniyor. — Talha
- 05.12 20:20 — Hız: fit'in silüet aşamasında A^k yayılımı her adımda k seyrek çarpım yerine önceden hesaplanmış yoğun A^k ile (sonuç aynı, fark 1e-7); fit CPU'da çalışıyor (`VISION_FIT_DEVICE`, ölçüm: CPU 22 sn, GPU 29 sn, önce 50–53 sn). Pipeline süre sınırı 50 → 300 sn: 0,1 sn'lik burun adımı yavaş fit yüzünden atlanıyordu. Stirling'de sunucu üzerinden full kademe, toplam 29 sn (önce 56–60 sn, no_nose). — Abdulsamet
- 05.12 20:45 — Doku: kulak fotoğraftan alınmıyor (ortalama FLAME kulağı oturmuyor, saç/boyun boyanıyordu); yüz/kulak/boyunda görülmeyen yerler bölge başına düz renk yerine mesh üzerinde renk yayılımıyla doluyor (fotoğraf rengi komşulukta sürer, uzakta zayıf ten çapasına döner). Kulak altı dikdörtgen, boyunda iki ton ve çene altındaki keskin sakal bitişi kalktı. Doku süresi ~+0,5 sn. — Abdulsamet
- 05.12 21:20 — GLB'ye FLAME topolojisinde dikişsiz NORMAL yazılıyor, web'de araç sonrası normaller de _FLAME_ID ile birleştirilerek hesaplanıyor (boyundaki köşeli bantlar UV dikişlerinden geliyordu). Saç isteğe bağlı: `VISION_HAIR=0` ya da istekte `hair=0` → saç kabuğu ve saç boyama yok, kafatası ten rengi. Saçsız Stirling'de burun çözücüsü '1 üçgen ters döndü' diye reddetti (Enes'e iletildi). — Abdulsamet
- 05.12 21:45 — Doku, ense: saç/ten ayrımı artık fotoğraf segmentasyonunun saç olasılığından (görünür texel'de) mesh üzerinde yayılarak geliyor, FLAME kafatası maskesi yalnız görülmeyen yerde zayıf çapa. Ensedeki yatay saç çizgisi kalktı, saç çizgisi kişinin gerçek çizgisini izliyor. Kulak altı/arkası (yüz dışı) hiçbir fotoğraftan boya almıyor (çapraz fotoğraflar da kulak memesini boyuyordu). Boyun ten çapası üst boyun ile yanak tonunun karışımı. Doku +1–1,5 sn. Not (Talha): Stirling'de saçlı fit kafa arkasında saçsız fit'ten 25–30 mm, boyunda 10–16 mm büyük; kısa saç için kabuk kalın olabilir. — Abdulsamet
- 05.12 22:25 — Doku: semantik kapı (segmentasyonda arka plan/kıyafet pikseli boya vermez; saçsız modda kaş üstü ve şakaklarda saç pikseli boya vermez) ve derinlik sıçraması aşındırma (modelin fotoğraftaki dış kenarına düşen texel ağırlığı düşer). Burun altı renk yayılımında koyulaşıyordu (129,73 → 182,130; delik/dudak rengi sızıyordu): yayılım güveni alpha², burunda güçlü ten çapası. Saçsız modda kafatası alnın saçsız kısmının renginde. Doku ~7–8 sn. — Abdulsamet
- 05.12 23:20 — Doku: burunda güçlü ten çapası ve alpha² güveni geri alındı (burun deliklerini düz açık lekeyle dolduruyordu; eski hâli daha doğaldı). Kenar aşındırma artık yalnız modelin fotoğraftaki dış hattında; burun kanadı/kulak gibi iç örtme sınırları sayılmıyor. Bu makinede saçlı moda dönüldü. — Abdulsamet
- 05.12 23:45 — Görüntüleyici (web/src/viewer/HeadViewer.js, Musa’nın dosyası, küçük değişiklik): doku fotoğraftan pişirildiği için ışık iki kez uygulanıyordu. ACES → NeutralToneMapping, pozlama 1,0; ışıklar nötr renkte ve ön yüze düşen toplam ışınım ≈ π (ekran rengi ≈ doku rengi). Ölçüm (Stirling, ön görünüm, ışıksız dokuya göre): medyan ΔE 11,5 → 3,3, parlaklık farkı −10 → −0,4. — Abdulsamet
- 06.12 00:20 — Burun (vision/nose/refine.py, Enes'in dosyası, küçük değişiklik): ters üçgen çıkınca burun düzeltmesi tümden atılıyordu. Stirling saçsız + profilde sebep burun kanadı kıvrımındaki 0,18 mm²'lik iğne gibi tek üçgen (0,1 mm harekette 90°+ dönüyor). Artık ofset ×0,8 / ×0,6 / ×0,4 kısılarak yeniden deneniyor; hata artışı kontrolü aynen duruyor. Sonuç: no_nose → full (çapa 2,59 → 2,27 mm, silüet 0,34 → 0,29 mm). test_nose 27/27 geçti. — Abdulsamet
- 06.12 00:20 — Düzeltme (Talha için): 05.12 21:45 notundaki "saç kabuğu kalın olabilir" yanlıştı. Fotoğraf üzerinde ölçüldü: saçlı fit'in dış hattı segmentasyondaki kişi sınırını 4 görüntüde medyan 0,7–1,3 mm, p95 en çok 2,8 mm aşıyor; 20–30 mm fark saçsız kafatasına göre gerçek saç hacmi. Saç kabuğunda değişiklik gerekmiyor. — Abdulsamet
- 06.12 01:20 — Sağlamlık testi (2 yeni kişi, telefon fotoğrafı, ön + iki profil, çapraz yok): ikisi de full, 23–24 sn. Kişi B (düz duvar) iyi. Kişi A (kalabalık arka plan, hacimli saç, derin kafa): FLAME kulağı her görüntüde gerçek kulağın ~2–3 cm altında/önünde kalıyor (kulak landmark'ı yok, kafa şekli ortalamaya çekiliyor); doku kulak arkası ve ensedeki saçı ten görüp kafa arkasının alt yarısını ten rengine boyuyor. Kalıcı çözüm profilde kulağın yerini fit'e katmak (Talha'nın alanı, büyük iş). Bulunan iki kullanıcı hatası düzeltildi (vision/app.py, vision/checks.py): sağ/sol çapraz ters yüklenirse reddetmek yerine yer değiştiriliyor; profil fotoğrafı çapraz kutusuna konursa "profil kutusuna yükleyin" uyarısı. Not: ön + iki profil, çaprazsız da full model veriyor (API çaprazı hâlâ zorunlu tutuyor). — Abdulsamet
- 06.12 02:10 — Yükleme esnek (kullanıcı kararı): 5 açıdan (ön, ±45°, ±90°) herhangi en az 3 fotoğraf yeterli, fazlası eklenebilir; video ayrı isteğe bağlı. Ölçüm (Stirling): ön+sağ çapraz+profil, iki çapraz+profil, ön+sol çapraz+profil, ön+iki çapraz hepsi full; kişi B ön+iki profil arayüzden full 34,8 sn. Sunucu: yüz bulunamayan çapraz, profil kutusu boşsa profil sayılır. Arayüz: beş kart tek ızgarada, yön açıklaması "burun ekranda sağa/sola bakar" (çapraz çizimleri sunucunun yön kuralına göre düzeltildi). Dosyalar: vision/app.py, web/src/upload/*, SOZLESME.md. — Abdulsamet
