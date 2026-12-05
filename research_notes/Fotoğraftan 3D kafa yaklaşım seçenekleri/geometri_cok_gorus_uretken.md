# Çok görüşlü 3D temel modeller ve üretken görüntüden-3D modeller: birkaç telefon fotoğrafından kişiye özgü kafa geometrisi ve FLAME topolojisine dönüştürme (Aralık 2026 itibarıyla)

Kapsam notu: Bu not 6 Aralık 2026 ~01:00 itibarıyla birincil kaynaklardan (arXiv, GitHub README/LICENSE, Hugging Face model kartları) derlendi. Kaynak gösterilemeyen her şey "Gaps" altına taşındı. Okunmayan veya yalnızca arama özetinden gelen bilgiler ayrıca işaretlendi.

## S1. 3–5 geniş açılı görüş (ve video kareleri) ile VGGT / MASt3R / π³ / MapAnything / DA3 / MoGe / Sapiens / Skullptor yüzde ne kadar doğru ve yoğun? Burun profili, metrik ölçek?

### Takeaway
Yüz özelinde yayımlanmış en somut kanıt şu: genel amaçlı modeller arasında yüzde en iyi derinliği VGGT veriyor, ama tek görüntüde yüze özel monoküler modellerin (Sapiens-2B, kısmen DAViD) gerisinde kalıyor. VGGT noktalarına FLAME oturtmak 16 görüşte DECA ve Pixel3DMM'den yalnızca 0,2–0,5 mm daha iyi ortalama chamfer veriyor. 3–5 görüş için ve burun özelinde yayımlanmış hiçbir ölçüm yok. Skullptor ise kalibre kamera istiyor ve kodu doğrulanabilir biçimde yayımlanmış değil.

### Cited Findings
**Yüz özelinde genel modellerin değerlendirmesi**
- Face Anything (arXiv 2604.19702, Nisan 2026), Tablo 1'de yüz derinliğini ölçüyor (monoküler, görüntü/video, değerler ×10). NeRSemble'da AbsRel: VGGT 0,076/0,080, DA3 0,100/0,085, Pi3 0,134/0,108. Ava-256'da: VGGT 0,061/0,084, Pi3 0,066/0,071, DA3 0,129/0,100. Genel modeller arasında en güçlüsü VGGT. — [Face Anything](https://arxiv.org/html/2604.19702)
- Aynı tabloda yüze özel monoküler modeller şöyle: Sapiens-2B NeRSemble AbsRel 0,048, Ava-256'da 0,056. Sapiens-1B 0,065/0,059. DAViD 0,061/0,160. Yöntemin kendisi 0,040/0,048 alıyor. Yani tek görüntüde Sapiens-2B, VGGT'den daha iyi yüz derinliği veriyor. — [Face Anything](https://arxiv.org/html/2604.19702)
- Face Anything, genel modellerin "sık sık geometrik artefakt veya azalmış detay" gösterdiğini söylüyor. Burun ya da aşırı yumuşatma özelinde bir analiz yok. Çok görüşlü girdinin doğruluğu özellikle "monoküler tahminin daha belirsiz olduğu yan görüş bölgelerinde" artırdığını belirtiyor. Kendi modeli 1,2B parametreli ve 40 görüntü için yaklaşık 5 s ve 19 GB tepe bellek kullanıyor (80 GB GPU). — [Face Anything](https://arxiv.org/html/2604.19702)
- MASt3R, DUSt3R, MapAnything ve MoGe için yüz özelinde yayımlanmış bir değerlendirme bulamadım. Face Anything bunları test etmiyor. — [Face Anything](https://arxiv.org/html/2604.19702)

**VGGT'den FLAME topolojisine: VGGTFace ve UVFaceFusion**
- VGGTFace (arXiv 2511.20366, AAAI 2026) dondurulmuş VGGT'den nokta haritaları ve kameraları alıyor. Pixel3DMM'den piksel başına UV tahmini ekliyor, şablon köşelerini UV'de en yakın komşuyla piksellere eşliyor ve görünürlük ağırlıklı ortalamayla birleştiriyor. Ardından reprojeksiyon ile Laplacian kayıplarını birlikte kullanan Topology-Aware Bundle Adjustment (Ceres) çalıştırıyor. FLAME burada "yalnızca topoloji için" kullanılıyor, yüz bölgesi yaklaşık 5.000 köşeye alt bölünüyor. — [VGGTFace](https://arxiv.org/html/2511.20366v2)
- VGGTFace'te ortalama chamfer sonuçları (mm, H3DS / NeRSemble ortalaması): tam yöntem 1,18 / 0,98; BA olmadan 1,52 / 1,44; "naive FLAME" 1,48 / 1,45; HRN 1,46 / 1,49; Pixel3DMM 1,69 / 1,42; 3DDFA-V3 1,81 / 1,52; DECA 1,99 / 1,58; NeuS2 2,11 / 2,58. — [VGGTFace](https://arxiv.org/html/2511.20366v2)
- "Naive FLAME" taban çizgisi, FLAME şekil, ifade ve poz parametrelerini Adam ile "her görüşte tahmin edilen nokta bulutuna göre hatayı en aza indirecek şekilde" oturtuyor ve yaklaşık 15 s sürüyor. Paper bu yolun "FLAME uzayıyla sınırlı" kaldığını söylüyor. — [VGGTFace](https://arxiv.org/html/2511.20366v2)
- VGGTFace varsayılan olarak 16 görüş kullanıyor ("16 kapsama ile süre arasında iyi bir denge"). Görüş sayısını değiştiren (ör. 3, 4 veya 8 görüş) bir deney yok. Sahada çekilen verilerde videodan 16 kare düzgün aralıkla örnekleniyor, kafa etrafında yaklaşık 0,8–1,5 m mesafeden dolaşılıyor. — [VGGTFace](https://arxiv.org/html/2511.20366v2)
- Ham VGGT noktaları ile ilgili gözlem: BA olmadan naif birleştirme "belirgin yüzey artefaktlarına" yol açıyor, çünkü aynı şablon köşesi farklı görüşlerde farklı 3D konumlar alıyor. Burun özelinde bölgesel bir analiz yok. — [VGGTFace](https://arxiv.org/html/2511.20366v2)
- VGGTFace'in sınırları: saç teli temsil edilemiyor, kapalı gözlerde hata var (Pixel3DMM izleme hatası), çıktı doku içermiyor ve gözlüklerde artefakt oluşuyor. — [VGGTFace](https://arxiv.org/html/2511.20366v2)
- UVFaceFusion (arXiv 2607.18798, 21 Temmuz 2026) VGGTFace'in halefi. VGGT ile Pixel3DMM'i bir maske-farkında nöral füzyon ağıyla birleştirip UV uzayında tam bir nokta haritası, oradan da sabit topolojili mesh üretiyor. 16 görüşü tek RTX 4090'da 3 saniyenin altında işliyor ve yalnızca Ava-256 ile eğitilmiş. Abstract seyrek görüş (2–4) sonucu vermiyor. — [UVFaceFusion](https://arxiv.org/abs/2607.18798)

**Skullptor (öneride geçen, CVPR 2026, Ubisoft La Forge ve Toronto Üniversitesi)**
- Kalibre kamera parametreleri (R, t, intrinsics) gerekiyor ve pozlar tahmin edilmiyor, verilmiş kabul ediliyor. Ek olarak Facer landmarkları ve DAViD maskeleri kullanılıyor. Kabul ettiği görüş sayısı 3–26. — [Skullptor arXiv](https://arxiv.org/html/2602.21100)
- Yöntemin iki aşaması var. Önce DAViD tabanlı normal tahmincisine görüşler arası attention ekleniyor. Sonra nvdiffrast ve Continuous Remeshing ile, birim küreden başlayan ters render yapılıyor. Çıktı topolojisi sabit değil (en fazla 500k köşe) ve FLAME yok. — [Skullptor arXiv](https://arxiv.org/html/2602.21100)
- Doğruluk: 10 görüşle NPHM'de derinlik hatası 2,36 mm, Multiface'te 2,99 mm. Toplam süre 10 görüşte yaklaşık 0,48–0,50 dk. 3 görüş için sayısal tablo yok, yalnızca "3 kamerayla ön yüz rekonstrüksiyonu" nitel olarak gösteriliyor. — [Skullptor arXiv](https://arxiv.org/html/2602.21100)
- Paper'ın kendi sınırları: "kontrollü aydınlatma ve senkron kameralar" için tasarlanmış, doku ya da albedo üretmiyor. Telefonla çekilmiş 12 görüntüyle yalnızca tek bir nitel örnek var. — [Skullptor arXiv](https://arxiv.org/html/2602.21100)
- Paper ve Ubisoft yazısı (10 Temmuz 2026) kod ile modelin yayımlandığını söylüyor, ama ikisi de repo bağlantısı vermiyor. skullptor.github.io bu araştırma sırasında HTTP 404 döndü. — [Ubisoft La Forge](https://www.ubisoft.com/en-us/studio/laforge/news/6OjEwYYCVdydDvDYStOXP6/skullptor-highfidelity-3d-head-reconstruction-in-seconds); [Skullptor arXiv](https://arxiv.org/abs/2602.21100)

**Seyrek görüş kırılganlığı**
- Avat3r (ICCV 2025) 4 girdi görüntüsünde DUSt3R pozisyon haritalarını öncül olarak kullanıyor. Görüş sayısı analizinde DUSt3R'ı kapatıyorlar, çünkü 2 görüşte "daha az güvenilir pozisyon haritaları" üretiyor, 1 görüşte ise hiç çalışmıyor. DUSt3R'ı çıkarmak PSNR'ı yalnızca 21,6'dan 21,1'e düşürüyor. — [Avat3r](https://arxiv.org/abs/2502.20220); [Avat3r poster](https://tobias-kirschstein.github.io/publications/2025-avat3r/Poster_Avat3r.pdf)

**Metrik ölçek**
- VGGT README'si metrik ölçekten bahsetmiyor. Tahminler ilk kameranın koordinat çerçevesinde. — [VGGT GitHub](https://github.com/facebookresearch/vggt); [VGGTFace](https://arxiv.org/html/2511.20366v2)
- MapAnything "ayrıştırılmış metrik 3D geometriyi doğrudan regresyonla" tahmin ediyor ve `metric_scaling_factor` döndürüyor. Ayrıca isteğe bağlı intrinsics, poz ve derinlik koşullaması kabul ediyor. — [MapAnything GitHub](https://github.com/facebookresearch/map-anything)
- Orijinal π³ afin-invaryant poz ve ölçek-invaryant nokta haritası veriyor. Pi3X (28 Aralık 2025) "yaklaşık metrik ölçek" ekliyor. — [Pi3 GitHub](https://github.com/yyfz/Pi3)
- MoGe-2'nin tüm checkpoint'leri metrik ölçek veriyor, `-normal` varyantları ayrıca normal haritası da üretiyor. — [MoGe GitHub](https://github.com/microsoft/MoGe)
- DA3'te metrik derinlik yalnızca DA3METRIC-LARGE ile Nested modellerde var. Çok görüşlü Small ve Base modelleri göreli derinlik, poz ve pozla koşullu derinlik veriyor. — [DA3 README](https://raw.githubusercontent.com/ByteDance-Seed/Depth-Anything-3/main/README.md)
- MASt3R checkpoint'inin adında "metric" geçiyor ve "metric regression" kaybıyla eğitilmiş. README açıkça metrik doğruluk iddiasında bulunmuyor. — [MASt3R GitHub](https://github.com/naver/mast3r)

### Inferences
- 3 görüşte (ön ve ±45°) VGGT veya MASt3R çıktısının burun profilini güvenilir verip vermediğini gösteren yayımlanmış bir kanıt yok. Elimizdeki en yakın kanıtlar 16 görüşlü (VGGTFace, UVFaceFusion) ve 4 görüşlü (Avat3r) çalışmalar. Avat3r'ın 2 görüşte DUSt3R'ın güvenilmez olduğunu söylemesi, 3 geniş açılı görüşün de sınırda kalacağına işaret ediyor. Kısa bir kafa çevirme videosundan 8–16 kare almak, literatürün test ettiği rejime çok daha yakın.
- VGGTFace tablosuna göre 16 görüşte "VGGT noktalarına naif FLAME fit" (1,48 mm) ile Pixel3DMM (1,69) ve DECA (1,99) arasında 0,2–0,5 mm fark var. Yalnızca landmark kullanan bir FLAME fit'in Pixel3DMM'den daha iyi olması beklenmez, dolayısıyla yoğun geometri sinyali ölçülebilir bir kazanç getiriyor. Ancak bu kazanç yüz geneli ortalaması; burun gibi yerel bir çıkıntıda farkın daha büyük ya da daha küçük olabileceği ölçülmemiş.
- Face Anything tablosu, tek bir ön fotoğraftan derinlik için yüze özel monoküler modellerin (Sapiens-2B, ama NC lisanslı) genel çok görüşlü modellerden daha iyi olduğunu gösteriyor. Ticari dostu bir alternatif DAViD (MIT): NeRSemble'da VGGT'den iyi, Ava-256'da ondan kötü.
- VGGT ölçeksiz olduğu için FLAME'e hizalamada 7-DoF Sim(3) (ölçek dahil) gerekir. Bunun en kolay yolu MediaPipe landmarklarını VGGT derinliğinden 3D'ye kaldırıp FLAME'in MediaPipe landmark embedding'iyle Umeyama hizalaması yapmak (S3'te ayrıntılı).
- Skullptor bu hackathon için pratik değil: kalibre kamera istiyor, kodu bulunamadı, doku üretmiyor ve topolojisi sabit değil.

### Gaps
- 3–5 görüşlü yüz rekonstrüksiyonunda VGGT, MASt3R, π³, MapAnything veya DA3 için sayısal bir değerlendirme bulamadım.
- Burun bölgesine (dorsum profili, uç projeksiyonu, kolumella) özel bir hata analizi bulamadım.
- MapAnything, MoGe ve MASt3R için yüz özelinde bir değerlendirme yok.
- Skullptor'un kod reposu ve lisansı doğrulanamadı (proje sayfası 404, Ubisoft GitHub aramasında sonuç çıkmadı).
- UVFaceFusion'ın lisansı, seyrek görüş performansı ve tam karşılaştırma tablosu okunmadı (yalnızca abstract okundu). Eğitim verisi Ava-256'nın lisansı doğrulanmadı.
- VGGTFace'in değerlendirmede ölçeği nasıl hizaladığı belirsiz (paper yalnızca 6 landmarkla katı hizalamadan bahsediyor).

## S2. RTX 4060 (8 GB) üzerinde süre ve VRAM, kurulum zorluğu ve lisanslar

### Takeaway
Ticari dostu ve 8 GB'a sığması muhtemel seçenekler şunlar: VGGT-1B-Commercial (özel lisans, form onayı gerekiyor), MapAnything-apache (Apache 2.0), DA3-Small, DA3-Base ve DA3-Metric-Large (Apache 2.0), MoGe-2 (MIT) ve DAViD (MIT, ONNX). MASt3R/DUSt3R, π³/Pi3X, Fast3R, Sapiens, Pixel3DMM ve DA3-Large/Giant ise NC lisanslı. 8 GB üzerindeki çalışma süreleri hiçbir model için birincil kaynakta ölçülmemiş.

### Cited Findings
**VGGT (Meta, CVPR 2025 Best Paper)**
- Kod lisansı 29 Temmuz 2025'te ticari kullanıma izin verecek şekilde değiştirildi, askeri kullanım hariç. Ticari kullanım için yalnızca VGGT-1B-Commercial checkpoint'i lisanslı, orijinal VGGT-1B ticari olmayan kullanımla sınırlı kalıyor. Ticari checkpoint bir başvuru formu gerektiriyor, form "LLaMA'nınkine benzer" otomatik bir sistemle işleniyor. — [VGGT GitHub](https://github.com/facebookresearch/vggt)
- HF kartı ticari checkpoint'in lisansını "vggt-aup-license" olarak veriyor (askeri uygulamalar hariç ticari kullanım serbest). Voxel51, VGGT-1B için CC BY-NC 4.0 listeliyor. — [HF VGGT-1B-Commercial](https://huggingface.co/facebook/VGGT-1B-Commercial); [Voxel51](https://docs.voxel51.com/model_zoo/models/facebook_VGGT_1B.html)
- Bakımcıların Co3D'de verdiği AUC@30 değerleri: ticari model 90,37, orijinal 89,98. Bu bilgi bir mirror üzerinden geliyor, birincil kaynakta doğrulanmadı. — [docsearch mirror](https://docsearch.algolia.com/mcp/docs/repo/facebookresearch/vggt)
- Eski README'deki aggregator kıyaslaması (tek H100, Flash Attention 3, yalnızca aggregator, başlıklar hariç). Kare sayısına göre süre ve bellek: 1 kare 0,04 s / 1,88 GB; 2 kare 0,05 s / 2,07 GB; 4 kare 0,07 s / 2,45 GB; 8 kare 0,11 s / 3,23 GB; 10 kare 0,14 s / 3,63 GB; 20 kare 0,31 s / 5,58 GB. — [VGGT README mirror](https://github.com/N9nGe/VGGT)
- 15 Mayıs 2026'daki bir düzeltme gereksiz ara tensörlerin bellekte tutulmasını engelledi; aynı bellekle yaklaşık 2–3 kat daha fazla kare işlenebiliyor. Ampere ve üstünde (CC 8.0+) bf16, diğerlerinde fp16 kullanılıyor. Bağımlılıklar yalnızca torch, torchvision, numpy, Pillow ve huggingface_hub. Çıktılar: kamera (OpenCV), derinlik ve güven, nokta haritası ve güven, izler, COLMAP export. README, derinliği kamerayla unproject etmenin nokta başlığından "çoğu zaman daha doğru" olduğunu söylüyor. — [VGGT GitHub](https://github.com/facebookresearch/vggt)
- VGGT-Ω 18 Mayıs 2026'da yayımlandı. Checkpoint adı `vggt_omega_1b_416`, eğitimde öncülünün belleğinin yaklaşık %30'unu kullanıyor. Lisansı sayfada yazmıyor. — [VGGT-Ω](https://vggt-omega.github.io/); [VGGT GitHub](https://github.com/facebookresearch/vggt)
- Arama özetlerinde (ikincil, birincil sayfası açılmadı) 16 GB T4'te 1B model artı 7 karenin belleği "neredeyse doldurduğu", başka bir T4 testinde ise 40 kareye kadar çalıştığı bildiriliyor. Bu iki rapor birbiriyle çelişiyor. — [tztechno Kaggle notu (muhtemel kaynak)](https://tztechno.github.io/proj01/)

**MapAnything (Meta, 3DV 2026)**
- Kod Apache 2.0. `facebook/map-anything` CC-BY-NC 4.0, `facebook/map-anything-apache` ise Apache 2.0 ve ticari kullanım için önerilen sürüm. API ikisinde de aynı, farkları eğitim verisi ve lisans. `minibatch_size=1` en düşük GPU belleğini veriyor. Varsayılan hassasiyet bf16, desteklenmiyorsa fp16. README'de minimum GPU gereksinimi yok. Python 3.12 ile `pip install -e .` şeklinde kuruluyor. VGGT, MASt3R, Pi3-X ve DA3 harici model olarak sarmalanabiliyor. — [MapAnything GitHub](https://github.com/facebookresearch/map-anything)

**Depth Anything 3 (ByteDance Seed, 14 Kasım 2025)**
- DA3-SMALL (0,08B) ve DA3-BASE (0,12B) göreli derinlik, poz ve pozla koşullu derinlik veriyor, lisansları Apache 2.0. DA3METRIC-LARGE ve DA3MONO-LARGE (0,35B, monoküler) da Apache 2.0. DA3-LARGE-1.1 (0,35B), DA3-GIANT-1.1 (1,15B) ve DA3NESTED-GIANT-LARGE-1.1 (1,40B) ise CC BY-NC 4.0. -1.1 modelleri bir eğitim hatası düzeltildikten sonra yeniden eğitildi ve tercih edilmeleri öneriliyor. DA3-Streaming 12 GB'tan az bellekle çalışıyor. Çıktı glb, ply, npz ve 3DGS olarak alınabiliyor. — [DA3 README](https://raw.githubusercontent.com/ByteDance-Seed/Depth-Anything-3/main/README.md); [HF da3-giant](https://huggingface.co/depth-anything/da3-giant)

**π³ / Pi3X**
- Kod BSD 3-Clause, ağırlıklar (Pi3 ve Pi3X) CC BY-NC 4.0, yani "kesinlikle ticari olmayan" kullanım. Pi3X 28 Aralık 2025'te çıktı. README bir de Pi4'e bağlantı veriyor. — [Pi3 GitHub](https://github.com/yyfz/Pi3)

**MASt3R / DUSt3R / Fast3R**
- MASt3R kodu ve checkpoint'leri CC BY-NC-SA 4.0. Bunlara ek olarak tüm eğitim veri setlerinin lisanslarına uymak gerekiyor; README Mapfree lisansını "çok kısıtlayıcı" diye niteliyor. Model 512 piksel girdiyle çalışıyor. — [MASt3R GitHub](https://github.com/naver/mast3r)
- Fast3R'ın kodu ve modelleri FAIR NC Research License altında. FlashAttention desteklemeyen GPU'larda `attn_implementation=pytorch_auto` gerekiyor. README cuROPE kurulmamasını öneriyor, çünkü "çok yanlış nokta bulutları" üretebiliyor. — [Fast3R GitHub](https://github.com/facebookresearch/fast3r)

**MoGe**
- Kod MIT (içindeki DINOv2 kodu Apache 2.0). HF'deki `Ruicheng/moge-2-vitl-normal` kartında lisans MIT. MoGe-2 checkpoint boyutları: ViT-L 326M, ViT-L-normal 331M, ViT-B-normal 104M, ViT-S-normal 35M. A100 veya RTX 3090'da FP16 ViT-L ile görüntü başına 60 ms. MoGe-3 2026-08-18'de çıktı (ViT-G 1,25B ve ViT-L 370M) ve FlexGEMM/Triton bağımlılığı var. — [MoGe GitHub](https://github.com/microsoft/MoGe); [HF moge-2-vitl-normal](https://huggingface.co/Ruicheng/moge-2-vitl-normal)

**Sapiens / DAViD / Pixel3DMM (yüze özel yardımcılar)**
- Sapiens'in LICENSE dosyası Creative Commons Attribution-NonCommercial 4.0, yani yalnızca ticari olmayan kullanım. Modeller 0,3B, 0,6B, 1B ve 2B boyutlarında, 1024×1024'te eğitilmiş. Lite sürümü "4 kat daha hızlı". Sapiens2 de yayımlandı, tarihi belirtilmemiş. — [Sapiens LICENSE](https://raw.githubusercontent.com/facebookresearch/sapiens/main/LICENSE); [Sapiens GitHub](https://github.com/facebookresearch/sapiens)
- DAViD'in (Microsoft, ICCV 2025) modelleri ve kodu MIT, veri seti CDLA-2.0. Modeller ONNX formatında: foreground segmentasyonu, göreli derinlik ve normal (Base ve Large), bir de multi-task Large. Veri setindeki yaklaşık 298k örneğin yaklaşık 98k'sı yüz senaryosu. — [DAViD GitHub](https://github.com/microsoft/DAViD)
- Pixel3DMM'in kodu CC BY-NC 4.0, ağırlık lisansı ayrıca belirtilmemiş. Kurulumu Python 3.9 ve CUDA 11.8 istiyor, PyTorch3D ile nvdiffrast kaynaktan derleniyor, `environment.yml` yolu "oldukça uzun sürebiliyor" ve FLAME hesabı gerekiyor. FLAME koordinatında normal ve UV tahmin ediyor, ayrık çoklu görüntü fit'i (`is_discontinuous=True`) destekliyor. — [Pixel3DMM GitHub](https://github.com/SimonGiebenhain/pixel3dmm)
- VGGTFace reposu MIT lisanslı, ama Pixel3DMM ve VGGT'nin "kendi lisansları altında" dağıtıldığını belirtiyor. Kurulum için Pixel3DMM (yalnızca UV tahmincisi), VGGT ağırlıkları (`vggt_weights.pt`) ve pyfacer gerekiyor. `preprocess.py` maske ve UV'yi Pixel3DMM ile facer üzerinden kendisi üretiyor. Demo her çalıştırmada bileşenleri yeniden yüklediği için yavaş olabiliyor. Çevrimiçi demo kapatılmış ve yazarlar UVFaceFusion'ı öneriyor. Paper'a göre 16 görüş RTX 4090'da 10 saniyenin altında işleniyor. — [VGGTFace GitHub](https://github.com/grignarder/vggtface); [VGGTFace](https://arxiv.org/html/2511.20366v2)

### Inferences
- RTX 4060 Ada mimarisinde (CC 8.9), dolayısıyla bf16 destekliyor. VGGT aggregator'ı H100 ölçümüne göre 4–10 karede 2,5–3,6 GB kullanıyor (FA3 ile, başlıklar hariç). Ağırlıklar fp16/bf16'ya çevrilirse yaklaşık 1B parametre 2 GB civarı tutar. Bu yüzden 3–10 karenin 8 GB'a sığması muhtemel, ama doğrulanmadı. Ağırlıklar fp32 yüklenirse tek başına yaklaşık 4–5 GB yer kaplar, bu yüzden ilk iş ağırlıkları half precision'a çevirmek olmalı. Süre için 4060'ta birkaç saniye beklenir (tahmin).
- MoGe-2 (35M–331M), DA3-Small/Base (0,08–0,12B) ve DAViD Base/Large ONNX rahatlıkla 8 GB'a sığar.
- Ticari açıdan en temiz zincir şu: VGGT-1B-Commercial ya da map-anything-apache ya da DA3-Base ile geometri, MoGe-2 veya DAViD ile monoküler normal ve derinlik, MediaPipe ile maske ve landmark. VGGTFace ve UVFaceFusion yolları Pixel3DMM'e (CC BY-NC) bağlı olduğu için NC olarak beyan edilmeli. Kurallar NC'ye izin veriyor, ama NC'nin işaretlenmesini istiyor.
- Kurulum riski en düşükten en yükseğe şöyle sıralanıyor: VGGT ve MoGe (saf PyTorch, pip), DA3 (pip paketi var), MapAnything (pip -e, Python 3.12), MASt3R (RoPE CUDA kernel'i isteğe bağlı), VGGTFace (Pixel3DMM, PyTorch3D ve nvdiffrast derlemesi gerektiriyor, 7 saatlik bir build'de yüksek risk).
- VGGT-1B-Commercial'ın HF form onayı otomatik deniyor. Yine de gece 01:00'de ilk iş olarak denenmeli. Onay gelmezse map-anything-apache, Apache lisanslı bir yedek olarak hazır.

### Gaps
- Bu modellerin hiçbiri için RTX 4060 veya 8 GB'ta ölçülmüş süre ya da tepe bellek bulamadım. VGGT için bile birincil kaynakta tam model (başlıklar dahil) bellek ölçümü yok.
- VGGT-1B-Commercial lisans metninin tam içeriği okunmadı (yalnızca HF kartının özeti var).
- DUSt3R'ın lisansı bu oturumda ayrıca doğrulanmadı. MASt3R ile aynı ailede olduğu için büyük olasılıkla CC BY-NC-SA 4.0, ama teyit edilmedi.
- Fast3R'ın FAIR NC lisansının tam şartları, MapAnything'in parametre sayısı ve VRAM'i, MoGe-3 ve VGGT-Ω ile Sapiens2 lisansları doğrulanmadı.
- VGGT-1B-Commercial'ın erişim formunun gerçekte ne kadar sürede onaylandığına dair birincil bir veri yok.

## S3. FLAME'i bu tür bir nokta bulutuna hızlı ve sağlam kaydetmek için en pratik hat nedir? Hata modları neler (saç, arka plan, gürültü, ölçek belirsizliği)?

### Takeaway
Yayımlanmış en yakın tarif VGGTFace'in "naive FLAME" taban çizgisi: FLAME parametreleri, Adam ile görüş başına nokta bulutuna oturtuluyor, 16 görüşte ~15 s sürüyor ve 1,48 mm veriyor. Bunun üzerine burun bölgesinde, sınırı sabitlenmiş ve Laplacian ile düzenlileştirilmiş bir non-rigid adım eklenebilir; trimesh bunun için hazır `nricp_amberg` ve `nricp_sumner` fonksiyonları sunuyor. Ana riskler ölçek ve hizalama, saç ile arka plan noktaları ve ham VGGT gürültüsü.

### Cited Findings
- VGGTFace'in "naive FLAME" taban çizgisi FLAME'in şekil, ifade ve poz parametrelerini Adam ile her görüşteki nokta bulutuna göre en aza indiriyor. Sonuç H3DS'te 1,48 mm, NeRSemble'da 1,45 mm, süre yaklaşık 15 s. Başlatma ve düzenlileştirme ayrıntıları verilmemiş. — [VGGTFace](https://arxiv.org/html/2511.20366v2)
- Paper'ın asıl yöntemi FLAME uzayının dışına çıkıyor: köşeler serbest bırakılıyor ve Laplacian düzenlileştirmeli reprojeksiyon BA ile 1,18 mm'ye iniyor. Laplacian terimi kaldırılınca sonuç 1,20 mm'ye çıkıyor, yani bu terimin katkısı küçük. BA tamamen kaldırılınca (naif füzyon) 1,52 mm oluyor. — [VGGTFace](https://arxiv.org/html/2511.20366v2)
- Görüntüler 518×518'e merkezden kırpılıp yeniden boyutlandırılıyor. Görünürlük, UV en yakın komşu mesafesine eşik uygulanarak belirleniyor. Değerlendirmede meshler GT taramaya 6 landmarkla katı olarak hizalanıyor. — [VGGTFace](https://arxiv.org/html/2511.20366v2)
- trimesh.registration'da iki fonksiyon var:
  - `nricp_amberg(source_mesh, target_geometry, source_landmarks, target_positions, steps=[(ws, wl, wn, max_iter)], ...)` köşe başına dönüşüm çözüyor (Amberg 2007).
  - `nricp_sumner(..., steps=[(wc, wi, ws, wl, wn)], ...)` üçgen pozisyonları çözüyor (Sumner 2004).
  - Hedef bir Trimesh, PointCloud ya da (n, 3) dizi olabiliyor. Landmark olarak köşe indeksi veya barisentrik koordinat veriliyor, `distance_threshold` ile eşleşme eşiği ayarlanıyor.
  - Dokümana göre Amberg daha az adımda oturuyor ama keskin kenarlar üretebiliyor. Sumner orijinal şekli daha iyi koruyor ve parametreleri daha kolay ayarlanıyor.

  — [trimesh.registration](https://trimesh.org/trimesh.registration.html)
- VGGT çıktıları ilk kameranın çerçevesinde. README, derinliği kamerayla unproject etmenin nokta başlığından "çoğu zaman daha doğru" olduğunu söylüyor ve her piksel için bir güven haritası veriyor. — [VGGT GitHub](https://github.com/facebookresearch/vggt)
- Ham VGGT çok-görüş birleştirmesi "belirgin yüzey artefaktları" üretiyor, çünkü aynı nokta görüşler arasında farklı konumlara düşüyor. — [VGGTFace](https://arxiv.org/html/2511.20366v2)
- Hata kaynakları kaynaklarda şöyle geçiyor:
  - VGGTFace: saç telleri temsil edilemiyor, kapalı gözlerde hata, gözlüklerde speküler ve yarı saydam artefaktlar. — [VGGTFace](https://arxiv.org/html/2511.20366v2)
  - Skullptor: güçlü görüşe bağlı yansımalar, gürültülü görüntüler ve yüzdeki aksesuarlar normal tahminini bozuyor. — [Skullptor](https://arxiv.org/html/2602.21100)
  - Avat3r: DUSt3R 2 görüşte güvenilmez. — [Avat3r](https://arxiv.org/abs/2502.20220)
- Maskeleme için kullanılabilecek seçenekler: DAViD MIT lisanslı bir ONNX foreground segmentasyon modeli sunuyor. — [DAViD GitHub](https://github.com/microsoft/DAViD). Skullptor maskeleri DAViD ile, landmarkları Facer ile alıyor. — [Skullptor](https://arxiv.org/html/2602.21100). VGGTFace maskeleri pyfacer ile üretiyor. — [VGGTFace GitHub](https://github.com/grignarder/vggtface)

### Inferences
Önerilen hızlı hat (kaynaklardaki parçalardan derlendi; uçtan uca hiçbir kaynakta doğrulanmadı):
1. **Girdi:** Mümkünse kafa çevirme videosundan 8–16 kare kullanılmalı, çünkü literatürün test ettiği rejim bu (VGGTFace 16 kare). Yalnızca 3 fotoğraf varsa ±90° profilleri de eklemek kapsamayı artırır, ama genel modellerin ön ve profil görüşü arasında eşleşme kurabildiği doğrulanmalı. Kareler kafa etrafında sıkı kırpılmalı ki 518 piksellik girdide buruna düşen piksel sayısı artsın.
2. **Maske:** Her karede MediaPipe yüz konturu, ya da DAViD foreground ile bir face-parsing birleşimi kullanılmalı. Saç, boyun ve arka plan noktaları atılmalı. Ayrıca VGGT güven haritasına eşik konmalı (ör. üst %50–70).
3. **Ölçek ve hizalama:** Her karedeki MediaPipe 2D landmarkları VGGT derinlik haritasıyla 3D'ye kaldırılmalı ve görüşler arasında medyanları alınmalı. Ardından FLAME'in hazır MediaPipe landmark embedding'iyle Umeyama Sim(3) çözülmeli (ölçek, R, t). Bu adım VGGT'nin ölçek belirsizliğini ortadan kaldırır. MapAnything ya da Pi3X'in yaklaşık metrik ölçeği yalnızca bir sağlama olarak kullanılmalı.
4. **FLAME fit:** PyTorch ve Adam ile şu kayıplar birlikte optimize edilmeli: 3D landmark kaybı, maskeli noktalara robust (Huber veya kırpılmış) point-to-plane/chamfer kaybı ve shape/expression için L2 prior. 200–500 iterasyon GPU'da saniyeler mertebesinde sürmeli (VGGTFace naive FLAME 16 görüşte ~15 s).
5. **Burun-yalnız refine:** FLAME masks'teki burun köşeleri serbest bırakılmalı, çevresindeki 1–2 halka sabitlenmeli. `nricp_sumner` (şekli daha iyi koruduğu için) ya da Laplacian/ARAP düzenlileştirmeli bir offset optimizasyonu kullanılmalı. Offset büyüklüğü sınırlanmalı (ör. ≤3–4 mm). Ardından otomatik bir kalite kapısı konmalı: burun bölgesindeki residual düşmüyorsa ya da offset dağılımı anormalse refine atılmalı ve saf FLAME fit'e dönülmeli. Bu kapı, kişi 1'in 10 dakika içinde modelinin görünmesi zorunluluğu yüzünden kritik.
6. **Doku:** FLAME UV'ye ön ve yan fotoğraflardan projeksiyon yapılır (bu notun kapsamı dışında). Topoloji değişmediği için burun düzenleme araçları ve morph target'lar bozulmaz.

Diğer gözlemler:
- **Başka bir burun profili sinyali:** ±90° profil fotoğrafındaki burun silüeti, profil görünümünü doğrudan 2D'de veriyor. Jüri burun profilini ±90°'den gözle değerlendirdiği için, FLAME burun köşelerinin projeksiyonunu bu silüete (ör. MediaPipe ya da segmentasyon konturuna) oturtmak gürültülü bir nokta bulutundan daha sağlam ve daha ucuz olabilir. Bu bir çıkarım, kaynakla doğrulanmadı.
- **Beklenen hata modları:**
  - Saç alın sınırını yukarı itebilir (önlem: maske).
  - Sakal çene hacmini şişirebilir.
  - Gözlük göz çevresinde artefakt yapabilir.
  - Videoda ifade değişimi ve göz kırpma non-rigid tutarsızlık yaratabilir (önlem: nötr kareler seçilmeli).
  - Hareket bulanıklığı olabilir.
  - Ön ve profil arasındaki geniş açıda poz tahmini başarısız olabilir.
  - Ölçek yanlış tahmin edilebilir; landmark Sim(3) bunu çözer.
  - Burun ucunun speküler parlaması derinlik çukuru üretebilir.

### Gaps
- FLAME'in seyrek görüşlü VGGT veya MASt3R nokta bulutuna oturtulduğu ve burun hatasının ayrıca raporlandığı bir çalışma bulamadım.
- trimesh nricp fonksiyonlarının FLAME boyutundaki (5.023 köşe) bir mesh'te ne kadar sürdüğü ve varsayılan ağırlık programı dokümanda yok.
- Profil silüetine dayalı burun fit'inin sayısal etkisi hakkında bir kaynak yok.

## S4. Üretken kafa ve görüntüden-3D modeller kişiye benzeyen, kullanılabilir dokulu bir mesh üretiyor mu? Süre, lisans, benzerlik ve halüsinasyon

### Takeaway
Kafaya özel feed-forward modellerin büyük çoğunluğu (LAM, GAGAvatar, FaceLift, Avat3r, FastGHA, FlexAvatar, FFAvatar) Gaussian splat üretiyor, mesh değil. Yarışma dokulu mesh istediği için bunlar doğrudan kullanılamıyor. Dokulu FLAME tabanlı mesh üreten tek aday MeshLAM (CVPR 2026, 8K köşe, 1 saniyenin altında), ama kodunun ve ağırlıklarının yayımlandığı doğrulanamadı ve kimlik benzerliği metriği raporlanmamış. Genel görüntüden-3D modellerin ise burada ciddi engelleri var: TRELLIS.2 24 GB VRAM istiyor, Hunyuan3D'nin lisansı AB, BK ve Güney Kore'yi hariç tutuyor.

### Cited Findings
- **LAM (Alibaba Tongyi, SIGGRAPH 2025):** Kod Apache-2.0, ağırlıklar ayrı bir `LICENSE_WEIGHT` dosyasına bağlı (içeriği okunamadı). Tek görüntüden "animasyonlanabilir Gaussian kafa" üretiyor, LAM-20K ile rekonstrüksiyon 1,4 s sürüyor. Blender export ve OpenAvatarChat ZIP export'u var. Kurulum CUDA 12.1 veya 11.8 betikleriyle yapılıyor. — [LAM GitHub](https://github.com/aigc3d/LAM)
- **MeshLAM (arXiv 2604.22865, CVPR 2026, 30 Nisan 2026):**
  - Feed-forward olarak tek görüntüden animasyonlanabilir, dokulu bir head mesh üretiyor.
  - FLAME şablonuna göre köşe başına deformasyon kullanıyor, yaklaşık 8K köşe (Gaussian yöntemlerinde ~80K nokta).
  - UV doku haritası reprojeksiyonla girdi fotoğrafına bağlanıyor. Rekonstrüksiyon "bir saniye içinde" tamamlanıyor.
  - Saç ve başlık da kapsanıyor.
  - Proje sayfası yalnızca LAM reposuna bağlantı veriyor; MeshLAM ağırlıklarının yayımlanıp yayımlanmadığı ve lisansı belirtilmemiş.
  - Karşılaştırmalar yalnızca nitel, kimlik metriği yok.

  — [MeshLAM proje sayfası](https://meshlam.github.io/); [MeshLAM arXiv](https://arxiv.org/html/2604.22865)
- **FaceLift (Adobe, ICCV 2025):** Kod Apache-2.0, ağırlıklar "Adobe Research License" v1.2 altında (ticari kullanım belirtilmemiş). Tek görüntüden 3D Gaussian kafa üretiyor, mesh çıkarımından söz edilmiyor. Varsayılan 50 difüzyon adımı var. Yazarlar kodun yeniden yazıldığını ve ağırlıkların yeniden eğitildiğini, sonuçların paper'dan farklı olabileceğini belirtiyor. — [FaceLift GitHub](https://github.com/weijielyu/FaceLift)
- **GAGAvatar (NeurIPS 2024):** MIT lisanslı, ağırlık lisansı belirtilmemiş. Tek görüntüden 3DGS kafa üretiyor ve FLAME'e bağımlı; FLAME ile tracker kaynaklarının ayrı lisans ve kurulum gereksinimleri var. Mesh çıktısı yok. — [GAGAvatar GitHub](https://github.com/xg-chu/GAGAvatar)
- **Avat3r (ICCV 2025):** 4 görüntüden tek ileri geçişte animasyonlanabilir Gaussian kafa üretiyor. DUSt3R ve Sapiens kullandığı için "tam geçiş pahalı". — [Avat3r](https://arxiv.org/abs/2502.20220); [proje sayfası](https://tobias-kirschstein.github.io/avat3r)
- **2025–2026 feed-forward Gaussian kafa modelleri:**
  - FastGHA (2601.13837): az görüntüden, 1 saniyenin altında rekonstrüksiyon. — [FastGHA](https://arxiv.org/html/2601.13837)
  - FlexAvatar (2512.17717): bir veya daha fazla görüntüden, poz etiketi olmadan UV uzayında Gaussian üretiyor, isteğe bağlı ~10 s refine. — [FlexAvatar](https://arxiv.org/html/2512.17717v1)
  - FFAvatar (2606.30347, 29 Haziran 2026): FLAME köşelerine bağlı primitifler, artımlı refine. — [FFAvatar](https://arxiv.org/abs/2606.30347)
  - SpatialAvatar-0 (2606.15659): FLAME mesh'e bağlı Gaussian'lar. — [SpatialAvatar-0](https://arxiv.org/pdf/2606.15659)
  - PanoLAM (2509.07552): tek görüntüden tam kafa Gaussian. — [PanoLAM](https://arxiv.org/html/2509.07552v2)
  - UIKA (2601.07603): pozsuz görüntülerden kafa avatarı. — [UIKA](https://arxiv.org/html/2601.07603v2)
- **TRELLIS.2 (Microsoft, arXiv 2512.14692):** Model ve kod MIT. "En az 24 GB belleğe sahip bir NVIDIA GPU gerekli." H100'de 512³ yaklaşık 3 s, 1024³ yaklaşık 17 s, 1536³ yaklaşık 60 s sürüyor. Çıktı PBR GLB. — [TRELLIS.2 GitHub](https://github.com/microsoft/TRELLIS.2)
- **Hunyuan3D 2.x (Tencent):** Lisansın "Territory" tanımı dünya genelini kapsıyor ama Avrupa Birliği, Birleşik Krallık ve Güney Kore'yi hariç tutuyor. Bu ifade 2.0 lisans metninde yer alıyor; 2.1'in benzer şartlar taşıdığı ikincil kaynaklardan geliyor. 2.1 HF kartında `extra_gated_eu_disallowed: true` bayrağı var. — [Hunyuan3D-2 LICENSE](https://huggingface.co/tencent/Hunyuan3D-2/blob/main/LICENSE); [Hunyuan3D-2.1 README](https://www.huggingface.co/tencent/Hunyuan3D-2.1/blob/main/README.md)

### Inferences
- Gaussian çıktılı kafa modelleri yarışmanın "dokulu mesh (GLB/OBJ) ve düzenlenebilir burun bölgesi" şartını karşılamıyor. Gaussian'dan mesh çıkarmak ek ve riskli bir adım olur, ayrıca gri ya da bozuk mesh riski taşır. FLAME'e bağlı olanlar (GAGAvatar, FFAvatar, SpatialAvatar-0) teoride bir FLAME mesh verir, ama bu mesh landmark FLAME fit'inden farklı bir geometri sinyali taşımaz; asıl katkıları Gaussian görünüm.
- MeshLAM şartlara en uygun mimari (FLAME tabanlı, dokulu, 8K köşe, <1 s). Ancak ağırlıklar doğrulanamadığı için 7 saatlik bir build'e plan olarak konmamalı. Ekipten biri 15 dakikada LAM reposunda MeshLAM checkpoint'ini bulursa ayrı bir değerlendirme gerekir.
- Tek görüntülü üretken modeller yan ve arka geometriyi, dolayısıyla ±90° burun profilini de tahmin ederek üretir. Yarışma uyarısıyla da örtüşecek şekilde, burun profili tam da halüsinasyonun en riskli olduğu bölge.
- TRELLIS.2 RTX 4060'ta çalışmaz (24 GB şartı). Hunyuan3D için Pro Sicht AB veya BK merkezliyse lisans "Territory" dışı kalır; şirketin konumu ayrıca kontrol edilmeli. Her iki model de genel amaçlı olduğu için kimlik sadakati zayıf olur ve FLAME topolojisine sahip olmazlar.

### Gaps
- LAM ağırlıklarının lisansı (`LICENSE_WEIGHT` 404 döndü), MeshLAM'in kodu, ağırlıkları ve lisansı doğrulanamadı.
- FaceLift'in Adobe Research License'ının ticari şartları okunmadı. Bu lisanslar tipik olarak araştırma ile sınırlıdır, ama doğrulanmadı.
- Arc2Avatar için birincil kaynak okunmadı. SDS tabanlı ve dakikalar süren optimizasyon gerektirdiği, Gaussian çıktı verdiği bilinen ama bu oturumda doğrulanmamış bir bilgi.
- Hunyuan3D 2.x'in VRAM gereksinimi ve 2.1 lisansının birincil metni okunmadı.
- Hiçbir kafa modeli için kimlik benzerliği metriği (ör. ArcFace cosine) ve burun profili doğruluğu karşılaştırması bulunamadı.

## S5. Genel değerlendirme: 7 saatlik build'de bu yol riske değer mi, yoksa yalnızca isteğe bağlı bir burun-refine sinyali olarak mı kullanılmalı?

### Takeaway
Genel çok görüşlü rekonstrüksiyonu ana yol yapmak riskli. 3–5 görüşte yüz ve burun doğruluğu kanıtlanmamış, 16 görüşteki kazanç bile ortalama 0,2–0,5 mm, ve çıktının FLAME'e dönüştürülmesi ek bir hat gerektiriyor. En savunulabilir kullanım şekli şu: VGGT-1B-Commercial veya MapAnything-apache, ana landmark/FLAME hattının arkasında çalışan, süre sınırlı ve kalite kapılı, isteğe bağlı bir burun-refine sinyali olmalı. Üretken modeller ve Gaussian avatarlar ise dışarıda bırakılmalı.

### Cited Findings
- 16 görüşte VGGT noktalarına naif FLAME fit'i 1,48 mm veriyor. Pixel3DMM 1,69, DECA 1,99, tam VGGTFace 1,18 mm (H3DS ortalama chamfer). — [VGGTFace](https://arxiv.org/html/2511.20366v2)
- Tek görüntüde yüz derinliğinde Sapiens-2B (NC), VGGT'den iyi. DAViD (MIT) ise veri setine göre VGGT'den daha iyi ya da daha kötü sonuç veriyor. — [Face Anything](https://arxiv.org/html/2604.19702)
- DUSt3R 2 görüşte güvenilmez pozisyon haritaları üretiyor. — [Avat3r](https://arxiv.org/abs/2502.20220)
- VGGTFace 16 görüşü RTX 4090'da 10 saniyenin altında, UVFaceFusion ise 3 saniyenin altında işliyor. — [VGGTFace](https://arxiv.org/html/2511.20366v2); [UVFaceFusion](https://arxiv.org/abs/2607.18798)
- VGGTFace'in Pixel3DMM bağımlılığı NC lisanslı ve kurulumu ağır (CUDA 11.8, PyTorch3D, nvdiffrast). — [Pixel3DMM GitHub](https://github.com/SimonGiebenhain/pixel3dmm)
- Skullptor kalibre kamera istiyor ve kodu bulunamadı. — [Skullptor](https://arxiv.org/html/2602.21100)
- TRELLIS.2 24 GB VRAM istiyor. — [TRELLIS.2](https://github.com/microsoft/TRELLIS.2)

### Inferences
- **K1, ana yol:** Ana yol landmark tabanlı FLAME fit, artı fotoğraftan doku. Bu yol 10 dakikalık zorunlu sınırı ve hız bonuslarını (<1–3 dk) güvenceye alıyor.
- **K2, isteğe bağlı burun-refine:** Tek kişi, ayrı bir branch üzerinde ve en fazla yaklaşık 2–2,5 saatlik bir zaman kutusuyla çalışmalı. Hat şöyle: VGGT-1B-Commercial (form gecikirse map-anything-apache), maskeli 3–8 kare, landmark Sim(3) hizalaması, burun bölgesinde sınırlı ve sınırı sabit bir non-rigid offset, residual ya da offset kalite kapısı, kapı geçilmezse ana yola dönüş. Hesaplama maliyeti 4060'ta muhtemelen birkaç ile birkaç on saniye arasında (doğrulanmadı), yani hız bonusunu büyük ölçüde korur. T+saat 07:30 kod dondurmasına kadar çalışan bir kapı yoksa bu adım hiç açılmamalı.
- **K3, daha ucuz alternatif:** Burun profili jüride ±90°'den değerlendiriliyor. Profil fotoğrafının silüetine FLAME burun köşelerini 2D'de oturtmak, VGGT'ye hiç ihtiyaç duymadan ve 8 GB riskini almadan aynı puan kalemine hitap eder. Ekip yalnızca bir burun-refine'a zaman ayırabilecekse önce bu denenmeli; VGGT ikinci sırada kalmalı.
- **K4, dışarıda bırakılacaklar:**
  - Skullptor: kalibrasyon şartı var ve kodu yok.
  - VGGTFace ve UVFaceFusion: lisans zinciri NC, kurulum riski yüksek, yalnızca 16 görüşte doğrulanmış.
  - TRELLIS.2 ve Hunyuan3D: VRAM ve lisans engelleri var, halüsinasyon riski yüksek.
  - Gaussian kafa avatarları: mesh değiller.
  - MeshLAM: ağırlıkları doğrulanamadı.

  VGGTFace'in MIT lisanslı kodu yine de "VGGT nokta haritasını FLAME topolojisine nasıl indiririz" sorusu için okunacak en iyi referans kod.
- **Lisans beyanı:** Bu yol kullanılırsa beyan şöyle olmalı: VGGT-1B-Commercial (Meta VGGT lisansı, askeri kullanım hariç ticari kullanım serbest) ya da map-anything-apache (Apache 2.0). MoGe-2 ve DAViD MIT. NC olan bir şey (Pixel3DMM, Sapiens, MASt3R, Pi3, DA3-Large/Giant) kullanılırsa açıkça "NC" olarak işaretlenmeli.

### Gaps
- Bu karar için en kritik bilinmeyen deneysel bir soru ve literatürde cevabı yok: 3–5 görüşte (ya da 8–16 video karesinde) VGGT burun profilini landmark FLAME fit'inden gözle fark edilir ölçüde daha iyi veriyor mu? Bunu cevaplamanın tek yolu ekibin kendi fotoğraflarıyla 30–45 dakikalık bir spike yapması.
- RTX 4060'ta uçtan uca süre (VGGT çıkarımı, FLAME fit ve refine birlikte) ölçülmedi.
