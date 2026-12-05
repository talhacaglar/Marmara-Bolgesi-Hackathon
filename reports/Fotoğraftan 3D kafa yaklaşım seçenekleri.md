# İki katmanlı hatla kişinin kendi burnunu yakala

Önerim iki katmanlı bir hat. Taban katman iki RTX 4060'ta da aynı şekilde çalışıyor, lisansı temiz ve hesabı saniyeler sürüyor. Katmanın parçaları şunlar: MediaPipe noktalarıyla çok görüşlü FLAME 2023 Open fit'i (S1), ±90° profil fotoğraflarının silüetinden yalnız burun bölgesine uygulanan düzeltme (S6), fotoğrafın kendi piksellerinden çok görüşlü UV dokusu (S9), şablon üzerinde önceden hesaplanmış simetrik araç alanları (S12) ve tek renderer'lı, düz three.js ile yazılmış bir görüntüleyici (S14). Kalite katmanı RealDenseFace (S2). Bu yöntemi Gemini notu bulmuştu; deposunu, MIT lisansını ve Hugging Face ağırlıklarını ben ayrıca doğruladım. Yoğun UV eşleşmesi ve göreli derinlik önseliyle FLAME oturtuyor. İkinci makinede 90 dakikalık bir zaman kutusunda denenecek. 03.30'da dev setindeki profil fotoğrafının üstüne gözle görülür biçimde daha iyi oturursa makine A'da tabanın yerine geçer, oturmazsa tamamen bırakılır.

Bu ayrımın nedeni basit. 10 dakikalık kapı ve kişi başı 5 dakikalık çalışma bütçesi hesap tarafında neredeyse hiçbir şeyi kısıtlamıyor, çünkü işe yarar her mesh seçeneği zaten saniyeler içinde bitiyor. Asıl kısıt, 07.30'a kalan altı saat ve kurulum riski. Jürinin 40 puanlık benzerlik bölümünde baktığı iki şey var: ±90° burun profili ve fotoğrafa benzeyen doku. İkisi de büyük modellerden çok doğru kameralardan ve profil silüetinden geliyor. Literatür de aynı yönü gösteriyor. Landmark fit'i çok görüşe çıkınca NoW hatası 1,02 mm'den 0,81 mm'ye iniyor ([Wood ve ark.](https://ar5iv.labs.arxiv.org/html/2204.02776)). Buna karşılık tek görüntülü yöntemlerin burun hataları birbirine çok yakın (REALY'de 1,59 ile 1,92 mm arası) ([3DDFA-V3, Tablo 2](https://arxiv.org/html/2312.00311)).

Test günü için önerim şu: Kişi 1 aynı etiketli sürümle iki makinede aynı anda koşar; A kalite modunda, B güvenli modda. Ardından Kişi 2 A'da, Kişi 3 B'de paralel ilerler. Lisans tarafında taban yolda NC bileşen yok. RealDenseFace'in eğitim verisi ve nvdiffrast bağımlılığı README'de NC olarak işaretlenmeli. Bence bu bedel, ancak profil örtüşmesinde gözle görülür bir kazanç varsa ödenmeye değer. Hız bonusunu hedeflemiyoruz, ama ısınmış sunucuda taban hattın bir dakikanın altında kalması büyük olasılık; bunu yan ürün olarak görüyorum.

## Beş dakikalık bütçe modeli değil kurulumu kısıtlıyor

Yarışmanın kuralları seçenekleri baştan eliyor. Kişi 1 zorunlu ve modeli çıkmazsa takım hiç puan alamıyor. Her model en fazla 10 dakikada çıkmalı ve bütün üretim saniyesi görünen bir saatle ekrana kaydediliyor. A bölümü yalnız Kişi 1 için puanlanıyor. Kişi 2 ve 3, 10 dakika içinde "kabul edilebilir" benzerlikte çıkarsa ayrı ayrı +5 getiriyor. 2D çıktı ya da dokusuz mesh A'yı sıfırlıyor ([Yarışma raporu §9–10](<../Hackathon_3D_Burun_Yarisma_Raporu.pdf>)). Bunun pratik sonucu şu: kalite katmanının değeri neredeyse tamamen Kişi 1'de. Kişi 2 ve 3 için güvenli hattın sağlam çalışması yetiyor.

Hesap süreleri bütçenin çok altında. Notlardaki yerel ölçümler RTX 4060'ta değil, takımın GTX 1650'li dizüstüsünde (i5-11400H) yapıldı. Bu yüzden aşağıdaki sayıların hepsi 4060 için tahmin. 4060'ın eşit ya da daha hızlı olması bekleniyor ama bu ölçülmedi. Ölçülen değerler şöyle: MediaPipe yüz noktaları CPU'da fotoğraf başına 9–18 ms, selfie_multiclass segmentasyonu 125–150 ms, FLAME boyutunda 105 noktalı bir fit'in 500 Adam adımı CUDA'da 1,13 s, CPU'da 1,52 s ([çalışma ortamı notu, yerel ölçüm](<../research_notes/Fotoğraftan 3D kafa yaklaşım seçenekleri/calisma_ortami_hiz_lisans.md>)). Doku tarafında üç görüş × 2048² Laplacian harmanı CPU'da 0,25 s, push-pull delik dolgusu 0,14 s sürdü ([doku notu, yerel ölçüm](<../research_notes/Fotoğraftan 3D kafa yaklaşım seçenekleri/doku_uv_sac.md>)). RealDenseFace'in makalesindeki RTX 4090 değeri, iç parametre biliniyorsa görüntü başına 64 ms, odak aranıyorsa 182 ms ([Gemini notunun aktardığı makale](https://arxiv.org/abs/2608.09238)).

Bütçeyi gevşetmenin gerçekten açtığı tek kapı, dakikalar süren optimizasyonlar. Örneğin Pixel3DMM görüntü başına yaklaşık 30 s harcıyor ve önce MICA ön işlemesinden geçiyor ([Pixel3DMM](https://arxiv.org/html/2505.00615v1)). Bu yöntemler aynı zamanda en zor kurulan ve NC lisanslı olanlar. O yüzden fazladan süreyi daha ağır bir modele değil güvenceye harcamayı öneriyorum: iki makinede paralel koşu, aşama başına zaman aşımı, düşen bir yedek merdiveni ve sonucu fotoğrafın üstüne bindirerek kontrol.

## Geometride seyrek noktalar güvence, yoğun fit kaldıraç

S1, yani MediaPipe noktalarıyla çok görüşlü FLAME fit'i, tabanın geometrisi. Bütün görüşlerde tek bir şekil vektörü paylaşılıyor. Her görüşün kendi perspektif kamerası (dönme, öteleme, odak) ve zayıf bir önselle tutulan ifadesi var. Diskteki gömme dosyası 478 MediaPipe noktasının 105'ini FLAME yüzeyine bağlıyor; bunların 13'ü burunda, iris noktası ise yok ([geometri notu, yerel inceleme](<../research_notes/Fotoğraftan 3D kafa yaklaşım seçenekleri/geometri_flame_fit.md>)). İris için metrical-tracker'daki köşe kimlikleri eklenebilir ([tracker.py](https://github.com/Zielon/metrical-tracker/blob/master/tracker.py)). Ölçek de 11,7 ± 0,5 mm'lik iris çapıyla denetlenebilir; Google'ın değerlendirmesinde bu yolla ortalama göreli hata %4,3 çıkmış ([MediaPipe Iris](https://research.google/blog/mediapipe-iris-real-time-iris-tracking-depth-estimation/)).

Bu seçeneğin artısı hızı, saf Python oluşu ve lisans temizliği. Ayrıca aynı kayıp fonksiyonu daha sonra silüet ve video terimlerini de kaldırabiliyor. Eksisi, nokta sayısının az olması. Wood ve arkadaşlarının ablasyonunda 68 nokta 1,38 mm, 320 nokta 1,24 mm, 703 nokta 1,17 mm ortalama hata veriyor ([Wood ve ark.](https://ar5iv.labs.arxiv.org/html/2204.02776)). Bizim 105 noktamız bu aralığın kötü ucuna yakın. Daha önemli bir sınır da var: MediaPipe dev setindeki dört ±90° profil fotoğrafının hiçbirinde yüz bulamadı; ±45°'lerde ise yaw +31° ile −42° arasında ölçüldü ([çalışma ortamı notu, yerel ölçüm](<../research_notes/Fotoğraftan 3D kafa yaklaşım seçenekleri/calisma_ortami_hiz_lisans.md>)). Yani S1 tek başına profil fotoğraflarını hiç kullanamıyor ve burun derinliği büyük ölçüde şablondan geliyor.

Bir de fiyat göstergesi: şablonun kendisi NoW'da 1,21 mm medyan alıyor, DECA 1,09, MICA 0,90 ([NoW sıralaması](https://now.is.tue.mpg.de/nonmetricalevaluation.html)). Hatanın büyük kısmı her yöntemde hâlâ "ortalama yüz" hatası. Bu yüzden S1, jürinin uyardığı ortalama burun tuzağına (R4) açık; ancak S6 ile birlikte anlam kazanıyor.

Uygulamada perspektif kamera şart. 30 cm'den çekilen bir fotoğrafta burun tabanı 1,5 m'dekinden yaklaşık %30 geniş görünüyor ([CBC'nin aktardığı Ward ve ark.](https://amp.cbc.ca/news/health/selfies-distort-nose-1.4566113)). Zayıf perspektifle yapılan bir fit bu genişliği kimliğe gömer. Odak uzaklığı EXIF'ten başlatılıp optimize edilmeli. Ağız noktaları şekil çözümünden çıkarılmalı. Uzak yanaktaki, MediaPipe'ın uydurduğu noktalar görünürlük maskesiyle atılmalı.

Gömme dosyasının kaynağı notlar arasında çelişkili. Bir not dosyanın NC lisanslı metrical-tracker deposunda dağıtıldığını yazıyor ([metrical-tracker LICENSE](https://github.com/Zielon/metrical-tracker/blob/master/LICENSE)). Öteki onu FLAME 2023 Open ile birlikte CC-BY sayıyor. Diskteki `readme` (Mart 2023) dosyayı tarif ediyor ama lisans belirtmiyor. Bu yüzden README'de "lisansı belirsiz" diye işaretlemeyi öneriyorum.

S2, RealDenseFace, bu raporun yüksek hırslı geometri seçeneği. Gemini notu iddialı sayılar aktarıyor: NoW'da 0,82 mm medyan ve 1,02 mm ortalama; NeRSemble nötr L1'de 1,637, Pixel3DMM'de 1,654; profillerde ve gözlüklü yüzlerde sağlam sonuç ([agy görsel kalite notu](<../research_notes/Fotoğraftan 3D kafa yaklaşım seçenekleri/agy_gorsel_kalite_denetimi.md>)). Bu sayıları başka hiçbir not doğrulamıyor. Geometri notundaki NoW sıralaması Ekim 2025 tarihli; yöntem Ağustos 2026'da çıktığı için orada yok.

Benim GitHub ve Hugging Face API'leriyle doğrulayabildiklerim şunlar. Depo MIT lisanslı, 11 Ağustos 2026'da açılmış, son güncellemesi 3 Kasım 2026, 69 yıldızı var ([RealDenseFace GitHub](https://github.com/LinzhouLi/RealDenseFace)). Ağırlıklar MIT ve kapısız ([Hugging Face](https://huggingface.co/LinzhouLi/RealDenseFace)). `track_video_offline.py` bir kare klasörünü girdi olarak alıyor ve `--discontinuous` bayrağı var; yani 3–5 fotoğrafı ortak kimlikle oturtmak kodda öngörülmüş. Aynı dosya video kafa çevirmesini de doğrudan işliyor, bu da +5 video bonusu için hazır bir yol. Diskteki `flame2023_Open.pkl` gereken anahtarların hepsini içeriyor. Yöntemin varsaydığı 300 kimlik + 100 ifade bölünmesi de dosyanın kendi meta verisiyle uyumlu: son 100 bileşen SUPR kaynaklı ifade (yerel inceleme).

Riskleri de aynı netlikte. README `flame2023.pkl` bekliyor; Open sürümüyle çalışacağı varsayım. `requirements.txt` nvdiffrast'ı git'ten kuruyor. `visualization/mesh.py` nvdiffrast'ı dosyanın en başında içe aktarıyor ve offline betik bu modülü yüklüyor. Yani "nvdiffrast yalnız isteğe bağlı görselleştirme için" iddiası, kod olduğu gibi kullanılırsa doğru değil. Ya derlenecek ya içe aktarma yamalanacak. Lisansı NC ([nvdiffrast LICENSE](https://github.com/NVlabs/nvdiffrast/blob/main/LICENSE.txt)).

Bunlara Python 3.11 ortamı ve yerel CUDA araç zinciriyle derlenmesi gereken bir Gauss-Newton uzantısı ekleniyor. Bizim telefon fotoğraflarımızda nasıl davrandığını da henüz görmedik. 03.30'a kadar çalışır hale gelme olasılığını kabaca yarı yarıya görüyorum; bu bir sezgi, ölçüm değil. Getirisi ise yalnız daha iyi şekil değil. Profil fotoğrafları için de kamera üretmesi, S6'nın en zor parçasını (profil kamerasının hizalanmasını) ve dokunun kulak ile yan yüz kısmını kendiliğinden çözebilir.

S3 (Pixel3DMM'in çok görüntülü kipi), S4 (VGGT ya da MapAnything nokta haritasına FLAME oturtmak) ve S5 (tek görüntü regresörleri, Gaussian ve üretken kafalar) bu gece için elenmeli. Pixel3DMM kanıtlı (NoW 0,87), ama CC BY-NC lisanslı. CUDA 11.8 ile PyTorch3D ve nvdiffrast'ı kaynaktan derlemeyi istiyor ve görüntü başına yaklaşık 30 s sürüyor ([Pixel3DMM GitHub](https://github.com/SimonGiebenhain/pixel3dmm)). S2 çalışırsa hem daha hızlı hem lisans açısından daha hafif. Çalışmazsa Pixel3DMM'in kurulumu ondan daha zor.

S4'ün tek yüz kanıtı 16 görüşte. VGGTFace'te VGGT noktalarına yapılan saf FLAME fit'i H3DS'te 1,48 mm veriyor; Pixel3DMM 1,69, DECA 1,99 ([VGGTFace](https://arxiv.org/html/2511.20366v2)). 3–5 görüş için hiçbir sayı yok ve Avat3r DUSt3R'ın 2 görüşte güvenilmez olduğunu söylüyor ([Avat3r](https://arxiv.org/abs/2502.20220)). Ticari VGGT ağırlıkları da Hugging Face'te elle onaylanan bir kapının arkasında; bunu API'den doğruladım ([VGGT-1B-Commercial](https://huggingface.co/facebook/VGGT-1B-Commercial)).

S5'in elenme gerekçeleri ayrı ayrı. LAM ve benzerleri mesh değil Gaussian üretiyor ([LAM](https://github.com/aigc3d/LAM)). MeshLAM'in ağırlıkları yayımlanmamış ([MeshLAM](https://meshlam.github.io/)). TRELLIS.2 en az 24 GB istiyor ([TRELLIS.2](https://github.com/microsoft/TRELLIS.2)). Hunyuan3D'nin lisansı AB'yi, Birleşik Krallık'ı ve Güney Kore'yi kapsam dışı bırakıyor ([Hunyuan3D-2 LICENSE](https://huggingface.co/tencent/Hunyuan3D-2/blob/main/LICENSE)). Tek görüntüden üretilen profil de tam olarak jürinin uyardığı uydurma burun.

| Seçenek | Burnun kişiye özgülüğü (beklenti) | 4060'ta kişi başı hesap (tahmin) | Kurulum riski | Lisans | Karar |
|---|---|---|---|---|---|
| S1 MediaPipe çok görüşlü fit | Orta: genişlik ve konum iyi, profil derinliği şablona yakın | birkaç saniye | Düşük | Temiz; gömme dosyasının kaynağı belirsiz | Taban, iki makinede |
| S1 + S6 profil silüeti | İyi: sırt, uç ve kolumella konturu fotoğraftan | + birkaç saniye | Düşük-orta (profil kamerası yeni kod) | Temiz | Taban |
| S2 RealDenseFace (+ S6) | Muhtemelen en iyi; bizim fotoğraflarda görülmedi | saniyeler | Orta-yüksek (CUDA uzantısı, nvdiffrast, Py 3.11) | Kod/ağırlık MIT; eğitim verisi ve nvdiffrast NC | 03.30 kapısıyla kalite katmanı |
| S3 Pixel3DMM çok görüntü | Yüksek (NoW 0,87) | dakikalar | Yüksek | CC BY-NC | Hayır |
| S4 VGGT/MapAnything + FLAME | 16 görüşte kanıtlı, 3–5'te bilinmiyor | saniyeler, 8 GB sınırda | Yüksek | Apache sürümü temiz; VGGT ticari kapılı | Bu gece hayır |
| S5 Tek görüntü, Gaussian, üretken | Düşük: ortalama ya da uydurma burun | ms–dakika | Değişken | Çoğu NC ya da bölgesel | Hayır |

## Burnu kişiye ait kılan sinyal profil silüetinde

Yalnız 2D noktalar ve görünüş, 3D yüz şeklini ancak kısmen kısıtlıyor. Aynı 2D veriyi açıklayan bütün bir şekil alt uzayı var; perspektif belirsizliği de kameraya en yakın özelliği, yani burnu en çok etkiliyor ([Bas ve Smith](https://arxiv.org/pdf/1708.06703)). Neredeyse 90° yaw'da ise sinyalin çoğu dış hattan geliyor ([Kanaya ve Saito](https://arxiv.org/abs/2605.01746)). Jüri A3'ü tam bu görünümden puanlıyor. Bu yüzden S6'yı en yüksek getirili tek iş olarak görüyorum.

S6'nın adımları şöyle. ±90° fotoğrafta diskteki selfie_multiclass modeliyle kişi, saç ve yüz teni maskesi çıkarılır ([MediaPipe Image Segmenter](https://ai.google.dev/mediapipe/solutions/vision/image_segmenter)). Konturun yalnız nazyon ile subnazale arasındaki parçası kullanılır, böylece alındaki saç ve dudaktaki sakal karışmaz. FLAME'in orta çizgi profil zinciri (nazyondan subnazaleye 3560 … 3551) ve burnun silüet köşeleri bu kontura 2D'de eşlenir. Burun maskesindeki 379 köşeye, maske sınırında sıfıra inen ve Laplacian ile düzgünleştirilmiş ofsetler verilir ([burun araçları notu, yerel ölçüm](<../research_notes/Fotoğraftan 3D kafa yaklaşım seçenekleri/burun_araclari_deformasyon.md>)). İki profil de varsa iki taraf ayrı ayrı oturtulur; simetri yalnız yumuşak bir düzenleyici olarak kalır. Ofsetler 3–4 mm ile sınırlanır. Kontur hatası düşmüyorsa düzeltme atılır ve S1 sonucuna dönülür. Bu kalite kapısı Kişi 1 güvencesi için şart.

S6'nın burada yazmadığım asıl zorluğu, profil fotoğrafının kamerası. MediaPipe profilde çalışmadığı için kamerayı başka bir yoldan bulmak gerekiyor. Önerdiğim yol (notlarda doğrulanmamış bir çıkarım): oturtulmuş kafayı ±90°'den, EXIF odağıyla render etmek ve burun dışındaki dış hattı (alın, dudak, çene) segmentasyon silüetine 2D benzerlik dönüşümüyle (ölçek, öteleme, küçük dönme, ±10° yaw araması) chamfer mesafesiyle hizalamak.

Önden genişlik için gömmedeki 13 burun noktasının kanat bölgesine düşenleri (aday olarak 98/327 ve 129/358; hangisinin kanat tabanı olduğu yerelde noktalar çizdirilerek doğrulanmalı) S1'in içinde zaten kısıt olarak yer alıyor. Gerekirse kanat tabanına simetrik yanal ölçekleme eklenebilir. Klinik referans olarak da önden ve iki yandan üç fotoğraf, Crisalix'in kullandığı minimum set. Bu setle yapılan simülasyon ile ameliyat sonrası gerçek sonuç arasında uç projeksiyonunda 0,7 mm, kanat genişliğinde 0,2 mm fark raporlanmış. Ancak bu bir rekonstrüksiyon hatası değil, simülasyon ile sonuç arasındaki fark ([Yamamichi ve ark.](https://academic.oup.com/asjopenforum/advance-article/doi/10.1093/asjof/ojaf110/8249479)).

S7, DAViD normalleri, ikinci kademe bir sinyal. Microsoft'un MIT lisanslı ONNX modelleri normal, göreli derinlik ve ön plan maskesi veriyor ([DAViD](https://github.com/microsoft/DAViD)). Kontur ile noktaların vermediği sırt eğriliği ve uç yuvarlaklığı için kullanışlı. Kanıtı ise karışık. Face Anything tablosunda DAViD'in yüz derinliği NeRSemble'da VGGT'den iyi (AbsRel 0,061'e karşı 0,076), Ava-256'da ondan kötü (0,160'a karşı 0,061) ([Face Anything](https://arxiv.org/html/2604.19702)). onnxruntime ortamda kurulu değil ve normal uzayının kameraya göre hizalanması yeni bir kod demek. Bu yüzden S7'yi ancak 05.30'dan sonra boş el kalırsa öneriyorum.

S8, video karelerini ek görüş olarak kullanmak, ucuz ve +5 bonusu getiriyor. Kareler yaw'a göre 10°'lik kutulara ayrılıp her kutudan en keskin kare alınır (−70°…+70°, 10–15 kare). Bunlar aynı kayıp fonksiyonuna ek satırlar olarak girer; maliyet 1–3 s civarında (tahmin). Jüriye kanıt olarak da arayüzde "Videodan kullanılan kareler" paneli ve JSON'da bir `video` bloğu gösterilir ([çalışma ortamı notu](<../research_notes/Fotoğraftan 3D kafa yaklaşım seçenekleri/calisma_ortami_hiz_lisans.md>)). S2 seçilirse video modu kodda zaten var. Bir uyarı: diskteki dev setinde (`data/kisiA`, `data/kisiB`) yalnız fotoğraf var, video yok. Takımdan birinin kendi kafa çevirme videosunu yerelde çekmesi gerekecek.

## Doku, fotoğrafın kendi pikselleriyle ve doğru kameralarla kazanılır

S9, öğrenme gerektirmeyen klasik çok görüşlü projeksiyon. Bence A puanının en büyük parçası burada. Akış şöyle:

- Diskteki `flame_uv.npz` üzerinde 2048²'lik bir geometri tamponu çıkarılır.
- Her görüş için z-buffer ile görünürlük hesaplanır.
- Her texel'e bir ağırlık verilir: görünürlük × aşındırılmış kişi maskesi × açı terimi × siluet kenarına uzaklık rampası.
- Yan görüşlerin rengi ön fotoğrafa eşlenir.
- Her bölge için tek bir baskın görüş seçilir ve görüşler arası geçiş çok bantlı harmanla yapılır.
- Delikler push-pull ve bölge önselleriyle doldurulur, en sonda 8–16 px dolgu (padding) eklenir.

Bu akışın her adımının literatürde karşılığı var: maskeli fotoğraf harmanı ([Callieri ve ark.](https://vcg.isti.cnr.it/Publications/2008/CCCS08)), seçim artı dikiş düzleme ([Lempitsky ve Ivanov](https://mlanthology.org/cvpr/2007/lempitsky2007cvpr-seamless), [Waechter ve ark.](https://mlanthology.org/eccv/2014/waechter2014eccv-let)), çok bantlı ortalama ([AliceVision Texturing](https://meshroom-manual.readthedocs.io/en/latest/feature-documentation/nodes/Texturing.html)) ve kenar payı ([Blender bake belgesi](https://docs.blender.org/manual/en/4.0/render/cycles/baking.html)).

"Baskın görüş + çok bantlı geçiş" yaklaşımının düz ortalamaya üstünlüğü önemli. Fit birkaç piksel kaydığında ortalama alınırsa kaş, göz ve kulak iki yerde birden çıkar. Ayrıca göz, kaş ve dudak yalnız ön fotoğraftan, kulaklar yalnız aynı taraftaki en dik görüşten alınmalı ([doku notu](<../research_notes/Fotoğraftan 3D kafa yaklaşım seçenekleri/doku_uv_sac.md>)).

Çözünürlük için iki sayı yeterli. Mevcut UV'de yüz, alanın %27,8'ini kaplıyor; bu 2048'de yaklaşık 1080 px kare. Burun %1,1 ile yaklaşık 218 px kare. Telefon fotoğrafındaki yüz dev setinde 1600 px'lik uzun kenarda 533–781 px genişlikteydi. Yani 2K, fotoğrafın taşıdığı ayrıntının çoğunu taşıyor ve GLB içinde JPEG q90 ile 1,4 MB civarında kalıyor.

Burada bir dikkat noktası var: UV dikişi burnun içinden geçiyor; 79 burun köşesinin birden fazla UV'si var. Ağırlıklar texel'in 3D noktası üzerinden hesaplanmalı, normaller de 5023 topolojik köşe üzerinde biriktirilmeli. Böylece dikişin iki yanı aynı pikseli görür ve dikişte ışık kırılması oluşmaz. Rasterizasyon için nvdiffrast değil, kendi numpy z-buffer'ımız ya da BSD lisanslı PyTorch3D kullanılmalı ([PyTorch3D LICENSE](https://github.com/facebookresearch/pytorch3d/blob/main/LICENSE)).

Işık konusunda notlar arasında gerçek bir çelişki var; aşağıda B2 olarak ele alıyorum. Benim kararım, fotoğraftaki ışığı dokuda bırakmak ve yalnız örtüşen bölgelerdeki speküler parlamayı bastırmak. glTF'nin kendi unlit eklentisi, ışığı zaten taşıyan fotogrametri dokularını motivasyon olarak açıkça sayıyor ([KHR_materials_unlit](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_materials_unlit/README.md)). Jüri de modeli fotoğrafla aynı açıdan yan yana koyuyor.

S10 nöral doku yardımcıları için şimdilik hayır diyorum. OpenDelight'ın kodu GPL-3.0 ve NC lisanslı MAE ağırlıklarından başlatılıyor ([OpenDelight](https://arxiv.org/abs/2605.05636)). FreeUV CC BY-NC-SA ve yalnız iç yüz maskesi üretiyor ([FreeUV LICENSE](https://github.com/YangXingchao/FreeUV/blob/main/LICENSE.txt)). FFHQ-UV TensorFlow 1.15 ve CUDA 10 istiyor ([FFHQ-UV](https://github.com/csbhr/FFHQ-UV)). Bunların hiçbiri FLAME UV'mizde bu gece saniyeler içinde koşturulamaz. LaMa (Apache-2.0 kod) yalnız ±90° fotoğraf yokken kulak çevresinde büyük ve yapılı bir boşluk kalırsa düşünülebilir ([LaMa](https://github.com/advimman/lama)). Yüz restorasyon ağlarından (GFPGAN, CodeFormer) da uzak durulmalı: NC bileşen taşıyorlar ve yüzü "güzelleştirip" kimlikten uzaklaştırabiliyorlar ([GFPGAN LICENSE](https://github.com/TencentARC/GFPGAN/blob/master/LICENSE), [CodeFormer LICENSE](https://github.com/sczhou/CodeFormer/blob/master/LICENSE)).

S11 saç. Algı araştırmaları, tanımadığımız yüzleri tanırken baş dış hattının ve saç gibi dış özelliklerin iç özelliklerden daha belirleyici olduğunu söylüyor ([Jarudi ve Sinha](https://apps.dtic.mil/sti/pdfs/ADA459650.pdf), [Andrews ve Thompson](https://www-users.york.ac.uk/~ta505/Andrews_Thompson_2010.pdf)). Jüri gönüllüleri tanımadığı için bu A1'e dokunuyor. Öte yandan sponsorun örnek kafası saçsız. Tel (strand) yöntemlerinin hepsi NC ve saatler sürüyor ([NeuralHaircut LICENSE](https://github.com/Vanessik/NeuralHaircut/blob/main/LICENSE.txt)).

Bu yüzden önerim iki basamaklı. Saç derisini fotoğraftaki saç maskesinin medyan rengiyle boyamak her durumda yapılmalı (15–30 dk). Saç maskesi silüetlerinden kalınlığı kestirilen ayrı bir "saç kabuğu" (2–4 saat) ise ancak çekirdek akış 05.00'te yeşilse denenmeli.

Göz, dudak ve kulak için kural basit: göz küresi ve dudak yalnız ön fotoğraftan alınır, ifade fit'te nötr ve ağız kapalı tutulur. Kulak yalnız aynı taraftaki profilden alınır. Temiz kapsama yoksa kulak ten rengine yakın, bulanık bir dolguyla bırakılır; yanlış piksel eksik pikselden daha kötü görünür.

Segmentasyonda ticari açıdan en temiz yol, diskteki MediaPipe multiclass modeli ile yüz noktalarından çizilen poligonlar. CelebAMask-HQ ile eğitilmiş BiSeNet ağırlıkları NC ([CelebAMask-HQ](https://github.com/switchablenorms/CelebAMask-HQ)). Sapiens2'nin lisansı da "biyometrik işleme"yi yasaklıyor ([Sapiens2 LICENSE](https://github.com/facebookresearch/sapiens2/blob/main/LICENSE)).

## Araçlar ve karşılaştırma ekranı: önceden hesaplanmış alanlar, tek renderer

S12, araçlar için önerdiğim mimari. Çalışma anında Laplacian ya da ARAP çözmüyoruz. Her araç için FLAME şablonunda bir kez hesaplanan, simetrize edilmiş bir ağırlık alanı (çekirdekte 1, dış halkada 0, arada biharmonik ya da jeodezik smoothstep), sabit bir yön vektörü ve bir ölçüm fonksiyonu tanımlanıyor. Tarayıcıda her kaydırıcı değişiminde `X = V0 + Σ sᵢ·wᵢ·dᵢ` hesaplanıyor. Uç rotasyonu bundan sonra tek doğrusal olmayan adım olarak, sapma düzeltmesi de en son uygulanıyor.

Notlardaki prototip bu yaklaşımın kesinliğini FLAME dosyaları üzerinde ölçmüş ([burun araçları notu, yerel ölçüm](<../research_notes/Fotoğraftan 3D kafa yaklaşım seçenekleri/burun_araclari_deformasyon.md>)):

- Kemer çapası −4 ve +2 mm'de tam −4,0000 ve +2,0000 mm hareket etti.
- Uç projeksiyonu ±4 mm'de tam ±4,0000 mm çıktı.
- Rotasyon ±15,000° oldu.
- Aralık uçlarında hiçbir yüz ters dönmedi.
- Biharmonik geçişte en büyük yüz normali değişimi 18,7°, harmonik geçişte 30,1° oldu.
- Bütün kurulum 30 ms sürdü.

Burun maskesinde ayna eşlemesi kusursuz bir involüsyon (379/379 köşe, 19'u orta çizgide). Simetri bu yüzden ucuz ve kesin. Burun deliklerinin açık delik değil kapalı çukur olduğu da ölçülmüş. Bu yüzden kanat ve kolumella araçlarında ofset yönü yerel normal değil, sabit bir anatomik eksen olmalı.

Notlar 12 aracın çapa köşelerini, yönlerini ve ölçümlerini öneriyor; T1–T7 otomatik testleri de tanımlı. Ben bunları yalnız spesifikasyon olarak kullanmayı öneriyorum. O notların atıf yaptığı eski commit'leri ve dosyaları kullanmıyoruz; kod sıfırdan yazılıyor. Alt bölümleme (Loop) bu gece değmez: profildeki çokgen kırıklığını azaltıyor ama burun ucunu 0,43 mm geri çekiyor.

S13, glTF morph target'larını GPU'da kullanmak, Gemini'nin önerdiği alternatif. three.js WebGL2'de hedefleri bir `DataArrayTexture` içinde tutuyor, dolayısıyla 8 hedef sınırı yok ([WebGLMorphtargets.js](https://github.com/mrdoob/three.js/blob/dev/src/renderers/webgl/WebGLMorphtargets.js)). Ama morph normalleri yalnız ayrıca verilirse uygulanıyor ([WebGLPrograms.js](https://github.com/mrdoob/three.js/blob/dev/src/renderers/webgl/WebGLPrograms.js)). Morph verisi ilk render'dan sonra da değiştirilemiyor ([BufferGeometry](https://threejs.org/docs/pages/BufferGeometry.html)). glTF istemcileri ise yalnız en yüksek ağırlıklı sekiz hedefi kullanmayı seçebiliyor ([glTF 2.0 spec](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html)). 5023 köşede CPU deformasyonu her iki nota göre de 1 ms'nin altında. Bu yüzden S13'ü yalnız isteğe bağlı "düzenlenmiş GLB" dışa aktarımı için, araç başına ± hedef çiftiyle kullanmayı öneriyorum. Zorunlu teslim zaten düzenlenmemiş dokulu model artı değişiklik JSON'u.

S14 görüntüleyici: three.js r187'yi düz JavaScript ile WebGL2 üzerinde kullanıyoruz. WebGPU Linux'ta NVIDIA için hâlâ kademeli açılıyor ([Chrome WebGPU 147–148](https://developer.chrome.com/blog/new-in-webgpu-147-148)). Önce/sonra karşılaştırması için tek bir `WebGLRenderer` ile scissor kullanılır: yan yana görünüm iki viewport, perde görünümü three.js'in kendi örneğindeki gibi bir scissor bölmesi ([three.js örneği](https://threejs.org/examples/webgl_multiple_scenes_comparison.html)). Altı sabit kamera var; alt (bazal) görünüm polar açıda yaklaşık 165°'e konarak gimbal tekilliğinden kaçılır. Aracın türüne göre kamera kendiliğinden geçer: sagital araçlar profile, kanat araçları alta, sırt genişliği ile sapma öne.

Ton eşleme NeutralToneMapping, doku sRGB olmalı ([three.js renk yönetimi](https://threejs.org/manual/en/color-management), [Khronos PBR Neutral](https://gamedev.net/news/khronos-pbr-neutral-tone-mapper-released-for-true-to-life-color-rendering-of-3d-objects-r2733)). Ölçüm çizgileri `Line2` ile çizilmeli, çünkü tarayıcılar `gl.lineWidth` değerini 1 px'e kırpıyor ([LineMaterial](https://github.com/mrdoob/three.js/blob/r187/examples/jsm/lines/LineMaterial.js)). Fark haritası ayrı bir şeffaf katmanda verilir. Altı görünümlük pafta, 12 render'ın bir 2D canvas'a çizilmesiyle üretilir. Bütün JS bağımlılıkları yerelde tutulmalı: CDN'den yüklenen bir three.js, Wi-Fi kapatıldığında test sırasında kırılır.

Görüntüleyicide hırslı ama ucuz bir ek de öneriyorum: "Fotoğrafla doğrula" görünümü. Fit her fotoğraf için kamerayı zaten çözüyor. Model o kameradan render edilir ve yüklenen fotoğrafla aynı perdeyle karşılaştırılır. Bu fikir Gemini notunun "Truth Wipe" önerisi. Bence iki işe birden yarıyor. Birincisi, gece boyunca geometri ekibinin en iyi hata ayıklama aracı: S1, S2 ve S6 bu bindirmeyle kıyaslanacak. İkincisi, jüriye "bu burun ortalama burun değil" demenin en kısa yolu. Python tarafında kaba bir bindirme görüntüsü hemen ilk saatte yazılmalı, arayüze taşınması ise ek iş olarak sona kalmalı.

S15, React/R3F, model-viewer ya da WebGPURenderer. Gemini notu model-viewer'ı ve R3F'yi kendisi de eliyor: model-viewer'ın sahne API'si morph ağırlıklarına ve scissor'a erişim vermiyor ([model-viewer kaynağı](https://github.com/google/model-viewer/blob/master/packages/model-viewer/src/features/scene-graph/model.ts)). Not, motoru düz three.js'te tutup dışına React, Zustand ve Tailwind'den bir kabuk koymayı öneriyor. Sıfırdan başlayan bir ekip için bunu fazladan hareketli parça olarak görüyorum. Önyüzü yazacak kişi React'te çok rahat değilse düz HTML, CSS ve ES modülleri yeterli.

## Çalışma düzeni: yerel sunucu, düşen merdiven ve iki makine

S16, yerel FastAPI sunucusu (127.0.0.1) ve aynı kökenden servis edilen statik görüntüleyici. Ağır işler (HEIC çözme, EXIF düzeltme, video çözme, fit, doku, GLB) Python'da; tarayıcı yalnız gösteriyor ve burnu düzenliyor. Colab gibi bulut seçenekleri raporun "fotoğraflar internete yüklenmez" kuralını doğrudan çiğner ([Yarışma raporu §10.4](<../Hackathon_3D_Burun_Yarisma_Raporu.pdf>)). Colab kaynaklarının garanti olmadığı da kendi SSS sayfasında yazıyor ([Colab SSS](https://research.google.com/colaboratory/faq.html)). Yalnız tarayıcıda çalışan bir uygulama da riskli: Chrome ve Firefox HEIC açamıyor ([caniuse HEIC](https://caniuse.com/heic)) ve fit ile dokunun JS'te yeniden yazılması gerekir. S17 dediğim tarayıcı-yalnız, masaüstü sarmalayıcı ve bulut seçeneklerinin hepsini bu yüzden eliyorum.

Ölçülen pencere içinde model yüklemesi ve CUDA ısınması kalmamalı. CUDA 12.3'ten beri modüller ilk çekirdek çağrısında yükleniyor ve NVIDIA ölçümden önce en az bir ısınma turu öneriyor ([CUDA lazy loading](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/lazy-loading.html)). Sunucu 12.30'dan önce başlatılmalı ve bir dev kişisiyle tam bir tur atılmalı.

Uyarılar engellememeli. Yalnız "ön fotoğraf yok" ve "ön fotoğrafta yüz yok" akışı durdurmalı; geri kalanı "Yine de devam et" seçeneğiyle gelmeli. Bulanıklık eşiği yüz kırpması üzerinde ölçülmeli: aynı dev fotoğrafları 12 MP'de Laplacian varyansı 21–138, 1600 px'te 90–366 verdi ([çalışma ortamı notu, yerel ölçüm](<../research_notes/Fotoğraftan 3D kafa yaklaşım seçenekleri/calisma_ortami_hiz_lisans.md>)). Sabit bir eşik keskin fotoğrafları bulanık sayar.

Her aşamanın bir zaman aşımı ve alt basamağa düşüşü olmalı:

- L0: her şey dahil.
- L1: video ve profiller olmadan.
- L2: burun düzeltmesi olmadan.
- L3: yalnız ön fotoğraftan fit ve aynalanmış doku.
- L4: ortalama FLAME + ön doku.

Böylece Kişi 1 için her durumda dokulu bir model çıkar. UI'dan bağımsız bir CLI giriş noktası da hazır tutulmalı.

S18, iki makinenin kullanımı. Notlardaki varsayılan "birincil + sıcak yedek", yani iki makinede aynı hat. Ben bunu bir adım ileri götürmeyi öneriyorum. A ile B aynı etiketli sürümü çalıştırır, tek fark bir mod bayrağı: A kalite modunda (S2 kapıdan geçtiyse S2+S6, geçmediyse S1+S6 ve varsa S7), B güvenli modda (S1+S6). Kişi 1 iki makinede aynı anda başlatılır ve iki ekran da kaydedilir. A'nın sonucu "fotoğrafla doğrula" bindirmesinde B'ninkinden kötü değilse teslim edilir; değilse B'ninki. Kişi 1 güvenceye alınınca Kişi 2 A'da, Kişi 3 B'de paralel koşar.

Kişi başı 5 dakikalık bütçeyle bu düzen 12.50 civarında biter ve dosya kontrolüne 10 dakika kalır. Kayıt tarafında Waybar saatinde saniye yok (`%H:%M`), bu değiştirilmeli. 30 dakikalık kayıt 8 Mbit/s'de dosya başı 2 GB sınırına çok yaklaşıyor; 3–4 Mbit/s yeterli. İki makinenin iki kaydının kabul edilip edilmediği de organizatöre sorulmalı.

## Gemini notları değerli ama iki taşıyıcı iddiada fazla iyimser

`agy_` ile başlayan iki not, başka notların hiç görmediği iki aday buldu (RealDenseFace, OpenDelight) ve görsel denetimle ciddi bir eleme yaptı. Ancak birkaç noktada ya fazla iyimser ya da düpedüz yanlış. Çelişkileri ve nasıl çözdüğümü bulgu kodlarıyla veriyorum.

- B1, RealDenseFace'in kurulum kolaylığı. Not, yöntemi "kısa requirements, PyTorch3D yok, nvdiffrast yalnız görselleştirmede" diye çok hafif gösteriyor. Kodu açtığımda `requirements.txt`'nin nvdiffrast'ı git'ten kurduğunu ve offline betiğin, nvdiffrast'ı en üstte içe aktaran görselleştirme modülünü yüklediğini gördüm ([RealDenseFace GitHub](https://github.com/LinzhouLi/RealDenseFace)). README de Open değil `flame2023.pkl` bekliyor. Varlığı, MIT lisansı, `--discontinuous` bayrağı ve kare klasörü girdisi ise doğru. Notun "4060'ta 1–3 s" tahmini 4090 ölçümünden yapılmış bir uzatma. Kalite sayılarını başka hiçbir not teyit etmiyor.
- B2, ışığı dokudan arındırma. Gemini 2. derece küresel harmoniklerle ışığı çıkarmayı ve buruna düşen parlamayı bastırmayı öneriyor; gerekçesi, kemer alçaltılınca eski gölgenin yerinde kalması. Doku notu tam tersini söylüyor: yanlış albedo kestirimi yüzü düz ve plastik gösterir, jüri ise fotoğrafla aynı açıdan kıyaslıyor. Ben doku notunun tarafındayım. Gölge dokuyla birlikte köşelere bağlı olduğu için kemerle birlikte hareket ediyor ve ±2–5 mm'lik düzenlemelerde kalan tutarsızlık küçük. İki notun ortak noktası olan speküler bastırmayı ise alıyorum: örtüşen texel'lerde düşük frekans bandında minimum ya da medyan.
- B3, UV. Gemini, FLAME'in NC doku dosyasından kaçmak için yeni bir silindirik UV üretmeyi öneriyor. Diskte zaten kendi `flame_uv.npz` dosyamız var (6438 UV köşesi, %65,6 doluluk). Yeni UV gereksiz bir iş. Tek bedeli, dikişin burundan geçmesi; yukarıda anlattığım gibi 3D nokta tabanlı ağırlık ve dikiş-bilinçli normallerle çözülüyor.
- B4, görüntüleyici ışığı. Gemini daha güçlü bir stüdyo kurgusu öneriyor (ortam 0,45 + hemisfer 0,75 + ana ışık 0,75 + arka ışık 0,35). Doku notu baskın unlit artı zayıf (0,3–0,5) yönlü ışık diyor. İkisi de Neutral ton eşlemede ve "tam unlit düzenlemeyi görünmez yapar" konusunda hemfikir. Ben doku notunun ayarıyla başlayıp dev setinde gözle ayarlamayı ve iki modlu bir ışık düğmesi koymayı öneriyorum.
- B5, uç rotasyonunun yarım aralık hatası. Gemini, iki yarım hedefle 7,5°'deki hatanın 0,08 mm'nin altında kaldığını söylüyor. Prototip 19,4 mm yarıçapta 0,185 mm ölçmüş. Geometri de bunu destekliyor: 20 mm'de sagitta r(1 − cos 7,5°) ≈ 0,17 mm. Gemini'nin sayısı yaklaşık iki kat iyimser. Pratikte ikisi de görünmez, ve CPU'da kesin rotasyon yaptığımız için konu bizi etkilemiyor.
- B6, negatif morph ağırlıkları. Gemini, şema ağırlığı kırpmadığı için tek hedef × negatif ağırlığın güvenli olduğunu söylüyor. Araçlar notu, başka görüntüleyicilerde bunun garanti olmadığını yazıyor. İsteğe bağlı dışa aktarımda ± hedef çifti kullanmak bu tartışmayı ortadan kaldırıyor.
- B7, Goode oranı ve normlar. Gemini projeksiyonu "kanat oluğundan nazyon–uç doğrusuna dik mesafe" diye tanımlıyor; bu yanlış. Goode oranı, kanat oluğundan uca yatay projeksiyonun nazyon–uç uzunluğuna oranı; 0,55–0,60 aralığı ideal sayılıyor ([Arden ve ark., PMC6239157](https://pmc.ncbi.nlm.nih.gov/articles/PMC6239157)). Nazofrontal açı için verdiği 115–135° de kaynaksız. Kaynaklı değerler erkekte 130°, kadında 134° ([PMC7209896](https://pmc.ncbi.nlm.nih.gov/articles/PMC7209896)). Arayüzde "ideal" etiketi gösterilecekse kaynağıyla gösterilmeli.
- B8, DAViD'in değeri. Gemini onu burun düzeltmesi için "en iyi seçim" ilan ediyor. Bağımsız tabloda sonuç veri setine göre değişiyor (yukarıda S7). Lisansı ve kurulum kolaylığı gerçek, ama ikinci kademe bir sinyal olarak kalmalı.
- B9, önyüz yığını ve süresi. Gemini'nin tek kişilik 5 saat 45 dakikalık önyüz planı (React, Zustand, Tailwind dahil) bu gece için iyimser. Düz three.js ve tek sayfalık bir HTML, aynı C puanlarını daha az hareketli parçayla verir.
- B10, Skullptor. Bir not kodunu bulamadığını yazıyor, Gemini ise deponun varlığını ama eğitilmiş ağırlıkların yayımlanmadığını ve lisansın araştırma amaçlı copyleft olduğunu söylüyor. GitHub API'de depoyu gördüm (lisans alanı belirsiz). Her iki durumda da sonuç aynı: kalibre kamera istiyor ([Skullptor](https://arxiv.org/html/2602.21100)) ve bu gece için dışarıda.

Gemini dışı notlar arasında da iki düzeltme var. Kişiselleştirme notu FLAME dosyalarını bulamadığını yazıyor; dosyalar `vision/models/` altında duruyor ve öteki notlar onları ölçmüş. Gömme dosyasının lisansı ise yukarıda anlattığım gibi notlar arasında çelişkili.

## Önerilen kombinasyon, kararlar ve riskler

Önerdiğim kombinasyon şu: taban S1 + S6 + S8 + S9 + S11'in boya basamağı + S12 + S14 + S16. Kalite katmanında S2 kapılı, S7 ise boş el kalırsa. Makineler S18'e göre dağıtılır. Hırslı paketin tamamının (S2 + S6 + S7 + S8 + saç kabuğu + fotoğrafla doğrula) 07.30'a yetişmesini düşük olasılıklı görüyorum; tahminim üçte bir civarı. Bu yüzden onu tek bir paket olarak değil, bir öncelik sırası olarak kuruyorum.

- K1, ilk 20 dakikada ortak veri sözleşmesi. Fit çıktısı her yöntemden aynı biçimde çıkar. İçinde 5023×3 kanonik köşeler (metre), 300 şekil katsayısı ve her görüş için K, R, t, ifade, görüntü yolu ve kaynak (`mp`, `silhouette` ya da `rdf`) bulunur. GLB tek mesh'tir; `flame_uv.npz` bölünmeleri ve `extras.flame_ids` eşlemesiyle gelir, dokusu 2048 JPEG'dir. `tools.json` her araç için kimlik, birim, aralık, çapalar, seyrek ağırlıklar, yön, sıra, referans görünüm ve ölçüm içerir. API iki uçtan oluşur: iş başlatma ve aşama/süre/uyarı/basamak durumu. S1 ile S2'yi birbirinin yerine takılabilir yapan şey bu sözleşme.
- K2, geometri. S1 iki makinede taban. S2 02.05–03.30 arası zaman kutusunda ve 03.30 kapısında karar verilir. S3, S4 ve S5 dışarıda.
- K3, burun. S6 ana kaldıraç ve kalite kapısıyla gelir. S8 video bonusu için yapılır. S7 yalnız 05.30'dan sonra boş el varsa.
- K4, doku. S9 mevcut UV ile yapılır, ışık dokuda kalır, yalnız speküler bastırılır. nvdiffrast kullanılmaz. S10 dışarıda. S11'de saç derisi boyanır; saç kabuğu yalnız 05.00'te her şey yeşilse.
- K5, araçlar. S12 ile çalışılır; S13 yalnız isteğe bağlı dışa aktarım için. Testlerden T1 (kesinlik), T3 (sıfır durumu), T4 (simetri) ve T5 (artefakt) zorunlu.
- K6, arayüz. S14 kullanılır, bağımlılıklar yerelde tutulur. Ek işlerin sırası: altı görünüm, yan yana ve perde, araca göre kamera, ölçüm çizgileri, fark haritası, pafta, fotoğrafla doğrula.
- K7, çalışma. S16 + S18: A kalite, B güvenli; Kişi 1 iki makinede, Kişi 2 ve 3 ayrı makinelerde.
- K8, lisans. README'de "Modeller ve lisanslar" tablosu ve ayrı bir "Ticari olmayan bileşenler" listesi olur. Bu listede gömme dosyası (belirsiz), S2 kullanılırsa RealDenseFace'in eğitim verisi ve nvdiffrast, HEIC desteği eklenirse pillow-heif'in GPLv2 tekerlekleri yer alır ([pillow-heif lisansları](https://github.com/bigcat88/pillow_heif/blob/master/LICENSES_bundled.txt)). FLAME 2023 Open için atıf metni de eklenir ([FLAME lisansı](https://flame.is.tue.mpg.de/modellicense.html)). NC'ye yalnız S2 için ve yalnız görsel kazanç varsa razı oluyoruz. Pixel3DMM, VGGTFace, OpenDelight ve Sapiens'in kazancı bu gece belirsiz, maliyetleri ise kesin.

Riskleri de aynı şekilde kodluyorum:

- R1, Kişi 1 çıkmazsa sıfır puan. Önlemi iki makine, L0–L4 merdiveni, aşama zaman aşımları ve CLI.
- R2, MediaPipe ±90°'de yüz bulamıyor (0/4). Önlemi silüetle profil kamerası hizalaması; o da başarısız olursa L1'e düşmek.
- R3, S2'nin kurulumu ve uyumu: nvcc ile torch'un CUDA sürümünün uyumu, nvdiffrast derlemesi, Python 3.11, Open modelin SUPR ifade tabanı, profilde yüz kutusu tespiti. Önlemi ayrı conda ortamı, `--no_compile` bayrağı, alt süreç olarak çağırma ve 03.30 kapısı.
- R4, ortalama burun. Önlemi S6 ve fotoğrafla doğrula bindirmesi.
- R5, dokuda çift görüntü, arka plan sızması ve burundan geçen UV dikişi. Önlemi baskın görüş seçimi, aşındırılmış maskeler, 3D nokta tabanlı ağırlıklar ve dikiş-bilinçli normaller.
- R6, kaydırıcıdaki "mm"nin gerçek mm olması FLAME önseline ve iris ölçeğine bağlı (yaklaşık ±%4–5). Sunumda bir sınır olarak açıkça söylenmeli.
- R7, lisans. Önlemi K8'deki beyan.
- R8, test günü. Ölçülen pencereye ısınma ve tıklama girmesi, saniyesiz saat, 2 GB kayıt sınırı, Wi-Fi kapalıyken CDN, HEIC.
- R9, bütün süreler GTX 1650 ya da 4090/H100 ölçümlerinden tahmin. Önlemi aşağıdaki ilk ölçümler.
- R10, sıfırdan başlayan dört paralel iş akışının birleşmesi. Önlemi K1, 03.30'da ilk entegrasyon ve 06.30'da son büyük merge.

## Sonuç: fazladan süreyi modele değil güvenceye harcayın

Bu araştırmanın değiştirdiği en önemli şey, "kalite için daha ağır model" sezgisi. Kişi başı 5 dakikalık bütçe kâğıt üstünde Pixel3DMM gibi yavaş yöntemlerin önünü açıyor. Ama elimizdeki kanıta göre en iyi kişiye özgü geometri adayları zaten saniyeler sürüyor. Yavaş olanlar ise aynı zamanda en zor kurulan ve NC lisanslı olanlar. O yüzden bütçenin doğru kullanımı modeli büyütmek değil; iki makinede paralel koşmak, kalite kapısıyla geri düşebilmek ve sonucu fotoğrafın üstüne bindirerek görmek.

İkinci ders şu: jürinin baktığı iki şeyi, ±90° profili ve fotoğrafa benzeyen dokuyu, bir ağın kendisi değil, ürettiği kameralar ve profil silüeti belirliyor. RealDenseFace'in bizim için en büyük vaadi bile daha iyi NoW sayısı değil, MediaPipe'ın göremediği profillere kamera vermesi. "Fotoğrafla doğrula" görünümü de aynı mantıkla hem gece boyunca en iyi ölçüm aracımız, hem de sunumda "kişinin kendi burnu" iddiasının en kısa kanıtı olur.

## 07.30'a kadar saat saat yapım sırası

Roller: G geometri, D doku ve arka uç, Ö önyüz, A araçlar ile RealDenseFace denemesi ve 05.00'ten sonra entegrasyon. İsimleri siz dağıtın. Senkron saatleri PLAN.md ile aynı.

1. 01.45–02.05, herkes. K1 sözleşmesi yazılır ve `main`'e konur. Herkes kendi `isim/konu` branch'ini açar. İki 4060'ta `nvidia-smi`, `torch.cuda`, MediaPipe ve `nvcc --version` kontrol edilir. Makine B'de RealDenseFace için conda ortamı açılır ve ağırlıklar indirilmeye başlanır (yaklaşık 1,2 GB; internet varken). three.js ve camera-controls yerel klasöre alınır.
2. 02.05–03.30, birinci blok.
   - G, S1'i tek bir PyTorch kayıp fonksiyonu olarak yazar: 105 gömme noktası + iris, görüş başına perspektif kamera (EXIF odağıyla başlatılır), görünürlük maskesi, ağızsız şekil çözümü. Sözleşmeye uygun npz çıkarır. Her fotoğraf için Python'da bir bindirme görüntüsü üretir.
   - D, FastAPI iskeletini kurar (yükleme, iş, durum, statik servis). EXIF düzeltmesini, `flame_uv.npz`'den UV geometri tamponunu ve z-buffer görünürlüğünü yazar. Önce tek görüşlü projeksiyonla doku basar ve trimesh ile JPEG dokulu GLB çıkarır.
   - Ö, GLB yükleme, altı kamera, Neutral ton eşleme ve ışık, tek renderer'la yan yana görünüm ve tek bırakma alanlı yükleme ekranıyla süre sayacını yapar.
   - A, makine B'de RealDenseFace'i kurar ve `kisiA`'nın beş fotoğrafında `--discontinuous --no_compile` ile çalıştırır. Süreyi, VRAM'i ve profillerde yüz tespitini not eder. Derleme beklerken araç ağırlık alanlarını (biharmonik + simetrizasyon) yazar.
3. 03.30, senkron ve iki karar. Birincisi RealDenseFace kapısı: çalışıyor mu, kişi başı bir dakikanın altında mı, 7 GB VRAM'in altında mı, ve profil bindirmesinde S1'den gözle görülür biçimde iyi mi? Biri bile hayırsa S2 kapanır. İkincisi ilk entegrasyon: S1 + tek görüş doku tarayıcıda dönüyor olmalı.
4. 03.30–05.00, ikinci blok.
   - G, S6'yı yazar: profil segmentasyonu, profil kamerası hizalaması, burun ofsetleri, kalite kapısı.
   - D, çok görüşlü harmanı tamamlar: renk eşleme, baskın görüş + Laplacian harmanı, bölge kuralları, push-pull, saç derisine saç rengi, padding, speküler bastırma. Aşama zaman aşımlarını ve L0–L4 merdivenini kurar.
   - Ö, `tools.json`'dan 12 kaydırıcıyı, JS deformasyonunu (doğrusal toplam, rotasyon, sapma), dikiş-bilinçli normalleri, perdeyi, sıfırla/geri al'ı ve düzenlenmemiş GLB + JSON dışa aktarımını yapar.
   - A, 04.15'e kadar `tools.json`'u ve T1/T3/T4/T5 testlerini bitirir. S2 kapıdan geçtiyse kalan sürede onu sözleşmeye bağlayan alt süreç bağdaştırıcısını yazar; geçmediyse G'ye S6'da yardım eder.
5. 05.00–05.30, entegrasyon ve ölçüm. İki 4060'ta `kisiA` ve `kisiB` uçtan uca koşulur. Kişi başı sıcak süreler ve profil bindirmeleri kaydedilir.
6. 05.30–06.30, senkrondan sonra üçüncü blok.
   - G, S8'i yazar: video karelerinin yaw kutuları ve fit'e eklenmesi; dev videosu takımdan biriyle çekilir.
   - D, girdi denetimlerini yazar: yüz kırpmasında bulanıklık, yaw'dan otomatik yuva ataması ve sol/sağ takası, engellemeyen uyarılar. Kulak/göz kurallarını cilalar.
   - Ö, ölçüm çizgilerini (Goode, nazofrontal, nazolabial, uzunluk), fark haritasını, araca göre kamerayı ve paftayı yapar; zaman kalırsa fotoğrafla doğrula görünümünü ekler.
   - A, kalite modu bayrağını, ısınma betiğini, CLI giriş noktasını ve README lisans taslağını hazırlar. S7 ya da saç kabuğu ancak bu blokta her şey yeşilse başlar.
7. 06.30, son büyük merge. Bundan sonra `main`'e yalnız entegrasyon sorumlusu merge eder.
8. 06.30–07.30, yalnız hata düzeltme. İki makinede saniyeli saatle ilk zamanlı prova yapılır, aday etiket konur.
9. 07.30, iç kod dondurma. Yeni özellik eklenmez.

## RTX 4060'ta ilk ölçülecek açık sorular

1. Ortam. 4060 makinelerinde sürücü sürümü, `torch` CUDA tekerleğinin çalışıp çalışmadığı ve derleme için `nvcc`'nin bulunup bulunmadığı. GTX 1650'deki cu132 kurulumunun burada da geçerli olduğunu varsaymayın.
2. RealDenseFace. Derleniyor mu, `flame2023_Open.pkl` ile hatasız oturuyor mu, beş fotoğraf ve 30 video karesi için süresi ve tepe VRAM'i ne, ±90° profilde yüz kutusu buluyor mu, ve profil bindirmesi S1 + S6'dan iyi mi?
3. Kişi başı sıcak uçtan uca süre. Güvenli ve kalite modu için ayrı ayrı, 2048 doku dahil. Soğuk ilk çalıştırma ayrıca ölçülmeli. Buradaki bütün sayılar şu an tahmin.
4. VRAM payı. Tarayıcı, ekran kaydedici ve kalite hattı aynı 8 GB'ı paylaştığında ne kadar boşluk kalıyor?
5. Profil kamerası hizalaması. Dev profillerinde burun silüetinde piksel cinsinden kalan hata ne? Bu A3 için elimizdeki en iyi yerel vekil.
6. MediaPipe'ın sol/sağ yaw işaret kuralı ve aynalanmış selfie durumunda otomatik takasın doğru çalışıp çalışmadığı.
7. Organizatöre sorulacaklar. İki makinenin iki kaydı kabul ediliyor mu ve Kişi 1 için hangi zaman sayılıyor? Gizli setteki dosya biçimi ne (HEIC/MOV mu, JPEG/MP4 mü), ±90° profil ve video gerçekten gelecek mi?
