# Birkaç telefon fotoğrafından FLAME kafası için gerçekçi, dikişsiz UV dokusu: projeksiyon, harman, renk eşleme, görünmeyen bölgeler, saç, göz/ağız/kulak, segmentasyon, çözünürlük (Aralık 2026)

Oturum notu (6 Ara 2026, ~01:00): ~30 araç çağrısı. Lisanslar mümkün olduğunca GitHub API ile LICENSE dosyasının kendisinden okundu. Süre ölçümleri bu makinede yapıldı (i5-11400H, 12 iş parçacığı, OpenCV 5.1.0, sentetik 2048² görüntülerle). FLAME bölge/UV sayıları repodaki `vision/models/FLAME_masks.pkl`, `flame_uv.npz` ve `flame2023_Open.pkl` dosyalarından hesaplandı. Kaynaksız her şey "Inferences" altında ve doğrulanmamış olarak işaretli. Önceki oturumun notu (`research_notes/3D burun simülasyonu kaynak araştırması/doku_stack_ekip.md`) temel tarifi veriyor; bu not onu derinleştiriyor ve yer yer düzeltiyor.

---

## S1. 10–20 sn içinde (RTX 4060 8 GB ya da CPU) en yüksek gerçekçiliği ve tanınırlığı veren, birkaç saatte numpy/OpenCV/PyTorch ile yazılabilecek somut doku hattı nedir?

### Takeaway
Öğrenme gerektirmeyen klasik hat hem en hızlı hem de lisans açısından en temiz yol: (1) her görünümde z-buffer görünürlüğü, (2) texel başına ağırlık = görünürlük × segmentasyon maskesi × cos(açı)^p × siluet/derinlik kenarına uzaklık rampası × çözünürlük terimi, (3) yan görünümlerin renk/pozlamasını ön fotoğrafa eşlemek, (4) bölge başına tek baskın görünüm seçip görünümler arasını çok bantlı (Laplacian) harmanla birleştirmek (göz/kaş/dudak yalnız ön fotoğraftan), (5) boşlukları push-pull ve ten/saç rengi önselleriyle doldurmak, (6) UV adası dolgusu (padding). Ölçülen CPU süreleri bu adımların toplamda birkaç saniye tuttuğunu gösteriyor. Soft ortalama yerine "baskın görünüm + çok bantlı geçiş" seçilmeli, çünkü fit hatası birkaç piksel olduğunda soft ortalama kaşı, gözü ve kulağı ikiler.

### Cited Findings
**Çok görünümlü doku eşleme literatürü (temel)**
- Waechter, Moehrle ve Goesele, "Let There Be Color!" (ECCV 2014, s. 836–850) büyük rekonstrüksiyonları dokular. Ele aldıkları sorunlar: çok sayıda görüntü, değişen ölçek, odak dışı bulanıklık, pozlama farkı ve önü kapatan nesneler. Görünüm seçiminden sonra kalan pozlama/aydınlatma farkları renk süreksizliği yaratıyor. Bunu, Lempitsky ve Ivanov'a dayanan küresel renk düzeltmesiyle gideriyorlar. — [mlanthology ECCV 2014](https://mlanthology.org/eccv/2014/waechter2014eccv-let)
- Yazarların kodu `mvs-texturing` BSD 3-Clause lisanslı. Daha iyi optimum bulan çok etiketli graph-cut kütüphanesi (Veksler ve diğ.) ise patentli. Bu yüzden yalnızca `-DRESEARCH=ON` ile, araştırma amaçlı bağlanıyor. Varsayılan derleme bunun yerine Loopy Belief Propagation kullanıyor. — [mvs-texturing README](https://github.com/dthul/mvs-texturing), [LICENSE.txt](https://github.com/nmoehrle/mvs-texturing/blob/master/LICENSE.txt)
- Lempitsky ve Ivanov (CVPR 2007): geri projekte edilmiş fotoğraflardan MRF enerjisini (α-expansion graph cut) en aza indirerek bir mozaik kuruyorlar. Kalan dikişleri gradyan bölgesi tarzında bir "seam levelling" adımıyla gideriyorlar. Yoğunluk harmanı ve yeniden örneklemeden kaçınıldığı için orijinal görünümlerin çözünürlüğü korunuyor. Optimizasyon açgözlü olmadığından kayıt (registration) ve geometri hatalarına karşı da dayanıklı. — [mlanthology CVPR 2007](https://mlanthology.org/cvpr/2007/lempitsky2007cvpr-seamless)
- Callieri, Cignoni, Corsini ve Scopigno, "Masked Photo Blending" (Computers & Graphics 32(4), 2008): her piksel için ağırlık, birkaç maskenin çarpımı olarak hesaplanıyor. Maskeler bakış açısını, sensöre uzaklığı ve derinlik süreksizliklerine yakınlığı ölçüyor. Her görüntü bağımsız işlendiği için yöntem verimli. — [ISTI-CNR yayın sayfası](https://vcg.isti.cnr.it/Publications/2008/CCCS08), maske tanımının özeti için [CRS4 streaming photo blending](https://www.crs4.it/vic/data/papers/egareasch2011-streaming-photo-blending.pdf) (tam formülleri okumadım)
- AliceVision/Meshroom Texturing düğümü her üçgen için onu en yüksek çözünürlükte gören kameraları seçiyor. Ardından piksel değerlerini frekans bölgesinde çok bant üzerinden ortalıyor; bu, Burt 1983 çok bantlı harmanının 3D dokuya genellenmiş hali. Ağırlıklar görünürlüğe ve değişen çözünürlüğe göre veriliyor. Parametreler: `bestScoreThreshold` (0–1, harmana giren kaynak görüntü sayısını sınırlar; 0 kapatır), `angleHardThreshold` (0–180°, 0 kapatır), `fillHoles` (deliklere makul değer). `multiBandDownscale` ve `correctEV` parametreleri var ama açıklamaları bulunamadı. — [Meshroom Texturing kılavuzu](https://meshroom-manual.readthedocs.io/en/latest/feature-documentation/nodes/Texturing.html), [API sayfası](https://meshroom.readthedocs.io/en/latest/generated/meshroom.nodes.aliceVision.Texturing.Texturing.html). AliceVision MPL-2.0 lisanslı. — [COPYING.md](https://github.com/alicevision/AliceVision/blob/develop/COPYING.md)
- Çok fotoğraflı yüz dokusunda yüksek frekansları ayırmadan ortalamak, farklı ışıkta artefakt üretiyor. Çözüm, her fotoğraf için Laplacian piramidi kurup her seviyeyi ayrı ayrı ortalamak. — [Kemelmacher-Shlizerman, arXiv 1506.00752](https://arxiv.org/pdf/1506.00752) (önceki oturumda okundu)
- Yalnızca en ön-bakan görünümü seçmek komşu texel'ler arasında dikiş üretiyor; birden çok görünümü harmanlamak bunu azaltıyor. — [Meta 3D TextureGen](https://arxiv.org/pdf/2407.02430), [Im2SurfTex](https://arxiv.org/pdf/2502.14006) (önceki oturum)
- FFHQ-UV, Laplacian piramit harmanının göz ve burun deliği bölgelerinde zayıf kaldığını, Poisson düzenlemenin ise yavaş olduğunu söylüyor. — [FFHQ-UV arXiv 2211.13874](https://arxiv.org/pdf/2211.13874) (önceki oturumda okundu; bu oturumda PDF 10 MB sınırını aştı, CVPR kopyası 403 verdi, yeniden doğrulanamadı)

**Rasterizasyon araçlarının lisansı (Pro Sicht kalıcı kullanım hakkı alacağı için önemli)**
- nvdiffrast "Nvidia Source Code License (1-Way Commercial)" ile lisanslı: NVIDIA dışındakiler için yalnızca "non-commercially", yani araştırma ve değerlendirme amaçlı. — [nvdiffrast LICENSE.txt](https://github.com/NVlabs/nvdiffrast/blob/main/LICENSE.txt)
- PyTorch3D BSD lisanslı. — [pytorch3d LICENSE](https://github.com/facebookresearch/pytorch3d/blob/main/LICENSE)

**Bu makinede ölçülen süreler (yerel ölçüm, 6 Ara 2026; i5-11400H, OpenCV 5.1.0, sentetik veri, GPU yok)**
- numpy + `cv2.pyrDown/pyrUp` ile yumuşak ağırlıklı Laplacian harman, 3 görünüm × 2048², 6 seviye: **0,25 sn**.
- `cv2.detail_MultiBandBlender` (OpenCV stitching modülü, yalnız sert maske kabul ediyor, int16 girdi), 3 × 2048², 6 bant: **1,46 sn**.
- `cv2.seamlessClone` (Poisson), 2048², %16'lık maske: **0,14 sn**.
- `cv2.inpaint` (Telea), 1024², %30 delik, r=5: **0,54 sn**.
- Push-pull piramit dolgusu, 2048², %40 delik: **0,14 sn**.

**FLAME 2023 Open ve repodaki özel UV hakkında yerel gerçekler** (`vision/models/` dosyalarından)
- `flame2023_Open.pkl`: 5023 vertex, 9976 üçgen, 5 eklem (J: 5×3), shapedirs 400.
- `FLAME_masks.pkl` bölgeleri: face 1787, scalp 489, neck 253, left/right_ear 588'er, left/right_eyeball 546'şar, lips 254, nose 379, eye_region 751, forehead 133, boundary 114 vertex.
- `flame_uv.npz` (özel UV): 6438 vt; 1415 vertex UV dikişlerinde çoğaltılmış. UV'nin %65,6'sı dolu.
- UV alanı payları (dolu kare kenarının 2048 dokudaki karşılığı):

| Bölge | UV payı | 2048 dokuda karşılığı |
|---|---|---|
| face | %27,8 | ≈1080 px kare |
| scalp | %22,5 | ≈970 px |
| neck | %9,8 | ≈640 px |
| her bir kulak | %1,3 | ≈230 px |
| nose | %1,1 | ≈218 px |
| lips | %0,9 | ≈194 px |
| her bir göz küresi | %0,6 | ≈160 px |

- Yüzde texel yoğunluğu 3D alana oranla ~1,9×, alında ~2,2×. Saç derisi, boyun, kulak ve göz kürelerinde ~0,75–0,8×.

### Inferences
Aşağıdakiler doğrulanmamış tasarım önerileridir; uygulamada ölçülmeli.

**Önerilen hat (sırasıyla).** Tahmini toplam süre CPU'da 1–4 sn, GPU'da daha az. Ölçülen adımlar yukarıda; rasterizasyon ve remap süresi tahmin.
1. **UV'de geometri tamponu.** UV üçgenlerini 2048² dokuya rasterize et (`cv2.fillPoly` + barisentrik ya da PyTorch3D). Her texel için 3D nokta, normal ve "üçgen kimliği" çıkar. Bu tampon kişiden bağımsız değil (geometri fit'e bağlı) ama üçgen kimliği ve barisentrikler sabit olduğundan önceden hesaplanıp önbelleğe alınabilir. Kişi başına yalnızca 3D konum ve normal yeniden hesaplanır.
2. **Görünürlük.** Her görünüm için fit edilmiş kamerayla bir derinlik haritası render et. Texel'in projeksiyon derinliği bu haritadan tolerans (≈1–2 mm, ölçeğe göre) içinde değilse texel görünmüyor demektir. Göz küresi ile göz kapağı, kulak ile kafa gibi kendi kendini kapatan bölgeler için bu test zorunlu.
3. **Örnekleme.** `cv2.remap` (bilinear) ile her görünümden renk al. Fotoğrafı önce lens bozulmasından arındırmaya gerek yok; telefon JPEG'leri zaten düzeltilmiş geliyor.
4. **Ağırlık.** w = vis · M_seg · max(0, n·d − c₀)^p · s_kenar · r.
   - c₀ ≈ 0,15–0,25, p ≈ 2–4.
   - M_seg: kişi/yüz maskesi, 2–4 px aşındırılmış.
   - s_kenar = clamp(dt/τ): dt, kişi siluetine ve derinlik süreksizliğine (render edilen derinlik haritasının kenarı) olan görüntü-uzayı mesafe dönüşümü; τ ≈ 10–20 px. Bu, Callieri'nin "derinlik süreksizliğine yakınlık" maskesinin karşılığı.
   - r: texel'in görüntüdeki ayak izi (görünüm ne kadar yakın ve ne kadar dik bakıyorsa o kadar büyük; AliceVision'daki çözünürlük ölçütünün karşılığı).
5. **Renk eşleme** (ayrıntı S4'te). Yan görünümleri, örtüşme texel'lerinde ön fotoğrafa eşle.
6. **Görünüm seçimi ve harman.**
   - Etiket haritası: her texel'e argmax(w) ile bir görünüm ata, ön görünüme 1,5–3× öncelik ver. Etiket haritasını UV'de birkaç piksel median/mod filtreyle düzelt (graph-cut'un ucuz yerine geçeni).
   - Etiket maskelerini birkaç piksel Gauss ile yumuşat ve soft-weight Laplacian harmana (6 seviye) ver. Böylece düşük frekanslar geniş, yüksek frekanslar dar bir bantta geçer: renk sıçraması olmaz, ama ikilenmiş kaş ya da göz de olmaz.
   - Burt–Adelson ve AliceVision'ın yaptığı da özünde bu.
7. **Sabit bölge kuralları.**
   - eye_region, kaşlar, lips ve burun ön yüzü: etiket zorla "ön" yapılır.
   - Kulaklar: yalnızca aynı taraftaki yan görünüm (±90° varsa o, yoksa ±45°).
   - Burun yan duvarları: ±45°.
8. **Delik doldurma ve önseller** (S3). Önce push-pull ile renk sürekliliği, sonra bölge önselleri: saç derisine saç rengi, boyun ve çene altına ten rengi.
9. **Padding.** UV adalarının dışını 8–16 px genişlet (push-pull zaten bunu sağlar). Mipmap'te dikiş çizgisi görünmez.
10. **Çıktı.** sRGB JPEG q≈90, 2048².

**Neden "baskın görünüm + çok bantlı geçiş", neden düz ortalama değil.** 3–5 görünüm ve FLAME fit'inin birkaç piksellik kayıt hatasıyla, düz ağırlıklı ortalama yüksek frekanslı öğeleri (kaş, kirpik, iris, kulak kıvrımı) iki konumda birden üretir; bu "ghosting" yalnız ortalama alındığında oluşur. Lempitsky–Ivanov ve Waechter seçim + düzeltme yapıyor, AliceVision bant bazlı ortalıyor. Bizim ölçeğimizde en ucuz denk çözüm, yukarıdaki 6. adım.

**Video kareleri.** Laplacian varyansıyla en keskin kareleri seç. Bunları yalnızca fotoğrafların kapsamadığı bölgeler (çene altı, kafa üstü, kulak arkası) için ve düşük öncelikle kullan. Video kareleri genelde 1080p, sıkıştırmalı ve hareket bulanıklığı taşır. Ancak her karenin pozunu da fit etmek gerekir, süre bütçesine eklenir.

**Lisans tercihi.** Rasterizasyon için nvdiffrast yerine PyTorch3D ya da kendi numpy/OpenCV rasterizasyonun. Pro Sicht ticari hak alacağı için nvdiffrast README'de NC olarak işaretlenmeli ya da hiç kullanılmamalı.

### Gaps
- Waechter makalesinin tam metni (veri terimi = projekte yüz alanı üzerinde gradyan büyüklüğü integrali, Potts düzgünlük terimi, foto-tutarlılık testi, Poisson şerit genişliği) bu oturumda açılamadı: TU Darmstadt alan adı çözülmedi, Springer ödeme duvarı. Bu ayrıntılar genel bilgimden geliyor ve doğrulanmadı.
- Rasterizasyon + remap'in RTX 4060'ta ve bu CPU'da gerçek FLAME ile süresi ölçülmedi; yalnızca harman ve dolgu adımları ölçüldü.
- OpenCV belgeleri (docs.opencv.org) 403 döndü. MultiBandBlender'ın davranışı yerelde çalıştırılarak doğrulandı, belgeyle değil.

---

## S2. En sık görsel artefaktlar ve kanıtlanmış düzeltmeleri

### Takeaway
Artefaktların neredeyse hepsinin iki kökü var. Birincisi, geometri ile fotoğraf arasındaki birkaç piksellik kayıt hatasının siluet ve kenar bölgelerinde büyümesi. İkincisi, görünümler arası pozlama farkı. Literatürün kanıtlı düzeltmeleri şunlar: derinlik süreksizliği ve siluet yakınında ağırlığı sıfıra çekmek (Callieri), foto-tutarlılık ve aykırı görünüm eleme (Waechter), küresel renk düzeltmesi ve gradyan bölgesinde dikiş düzleme (Lempitsky–Ivanov, Waechter), çok bantlı harman (Burt; AliceVision), UV dolgusu ve margin (Blender belgeleri). Göz, kulak ve burun deliğine özel kurallar, bu genel düzeltmelerin bölgesel uygulaması.

### Cited Findings
- Ağırlık, bakış açısı, uzaklık ve derinlik süreksizliğine yakınlık maskelerinin çarpımı olarak hesaplanınca kenarlardaki kötü pikseller harmana girmiyor. — [Callieri ve diğ. 2008](https://vcg.isti.cnr.it/Publications/2008/CCCS08), [CRS4 özeti](https://www.crs4.it/vic/data/papers/egareasch2011-streaming-photo-blending.pdf)
- Waechter ve diğ. pozlama farkı, bulanıklık ve önü kapatan nesneleri ayrıca ele alıyor; renk süreksizliklerini küresel düzeltmeyle gideriyor. — [mlanthology](https://mlanthology.org/eccv/2014/waechter2014eccv-let)
- Lempitsky–Ivanov dikiş düzleme adımı, kayıt ve geometri hatası "önemli ölçüde" olsa bile iyi sonuç veriyor. — [mlanthology](https://mlanthology.org/cvpr/2007/lempitsky2007cvpr-seamless)
- Blender bake belgesi: UV adalarının çevresine margin konmazsa doku filtrelemesi ve mipmap yüzünden UV dikişlerinde süreksizlik oluşuyor. "Extend" kenar piksellerini dışa uzatıyor, "Adjacent Faces" dikişin karşısındaki yüzlerden piksel alıyor. Boyut piksel cinsinden. — [Blender Manual: Render Baking](https://docs.blender.org/manual/en/4.0/render/cycles/baking.html)
- Blender'da margin, gürültülü bake üzerinden uzatılınca koyu dikişler oluştu; önerilen düzeltme, margin'i temizlenmiş görüntüden üretmek. Bizim için anlamı: dolgu ve padding en son adım olmalı. — [Blender issue #94573](https://projects.blender.org/blender/blender/issues/94573)
- FFHQ-UV, Laplacian harmanının göz ve burun deliği bölgelerinde zayıf olduğunu raporluyor. — [FFHQ-UV](https://arxiv.org/pdf/2211.13874) (önceki oturum)
- Repo geçmişinde aynı artefaktlarla zaten uğraşılmış: "burun deliği lekesini kaldır, kenar aşındırmayı dış hatla sınırla" (commit b4c6ffa). Yani burun deliği lekesi ve kenar aşındırma bu ekibin gerçek sorunu. — yerel `git log`

### Inferences
R kodlarıyla; hepsi doğrulanmamış uygulama tarifi.

- **R1 Çift kulak / kulakta hayalet.**
  - Neden: FLAME kulak geometrisi fotoğraftaki kulakla örtüşmüyor. Ön ve ±45° görünümler kulağa çok eğik bakıyor ve arka plan ya da saç pikselini kulağa, kulak pikselini yanağa ya da saça boyuyor.
  - Düzeltme: kulak texel'lerini yalnız aynı taraftaki en dik görünümden al (±90° varsa onu). Ön görünümün kulaktaki ağırlığını sıfırla. Kulak bölgesinde M_seg = "arka plan değil ve saç değil" olsun. Bunları sağlamayan texel'leri yakındaki ten rengiyle doldur. Kulak zaten dokunun %1,3'ü; bulanık ama doğru renkte bir kulak, net ama yanlış bir kulaktan iyidir.
- **R2 Siluette arka plan sızması (yanak kenarı, çene altı, kulak çevresinde açık veya koyu hale).**
  - Neden: fit edilmiş siluet gerçeğinden birkaç piksel geniş, ayrıca antialias kenar pikselleri.
  - Düzeltme: kişi maskesini 2–4 px aşındır, siluet ve derinlik kenarına uzaklık rampası kullan (τ ≈ 10–20 px), açı eşiği c₀ koy. Kalan texel'ler harmanda diğer görünümden ya da dolgudan gelir.
- **R3 Burun deliği lekesi.**
  - Neden: burun delikleri en iyi alttan ve önden görünüyor. Fit hatasıyla koyu delik pikselleri burun kanadına, uca ya da üst dudağa düşüyor. Ayrıca aşağı bakan normallerde n·d küçük.
  - Düzeltme: burun alt yüzeyinde ağırlığı yalnız yüksek cos texel'lere ver. "Medyandan çok sapan görünümü at" türünde foto-tutarlılık testi uygula (Waechter tarzı aykırı eleme, burada 2–3 görünümle). Delik içini dolgu tarafında hafif koyulaştırılmış tenle doldur.
- **R4 45° geçişinde dikiş.**
  - Neden: pozlama ve beyaz denge farkı, yanakta speküler parlama farkı, kayıt hatası.
  - Düzeltme: renk eşleme (S4) + çok bantlı geçiş. Etiket sınırını yanağın düz bölgesine koy; burun kanadı ya da göz kenarı gibi yüksek frekanslı yerlerden geçirme. İsteğe bağlı: örtüşme bandında yan görünümü UV'de ön görünüme optik akışla hizala (`cv2.DISOpticalFlow`). Bu ekstra bir adım, doğrulanmadı.
- **R5 Bulanık ya da ikilenmiş göz.**
  - Neden: göz bölgesinde birden çok görünümün ortalaması; görünümler arasında bakış yönü ve göz kapağı farkı.
  - Düzeltme: eye_region ve göz küreleri yalnız ön fotoğraftan alınır, harman yok. İris, MediaPipe iris noktalarıyla hizalanır (S6).
- **R6 Alına yayılmış saç.**
  - Neden: alın ya da şakak texel'leri saç pikseline düşüyor (kakül, yandan düşen saç), ya da saç derisi texel'leri alın tenini alıyor.
  - Düzeltme: MediaPipe multiclass saç maskesiyle texel'leri sınıflandır. Kakül gerçekten alnı örtüyorsa önden doğru görünür, ama döndürüldüğünde düz boya gibi durur. Saç kabuğu (S5) yoksa en azından kakülün kenarını yumuşat ve saç derisine saç rengini sür.
- **R7 UV dikiş çizgisi (doku uzayı).**
  - Neden: komşu UV adaları farklı görünüm ve ağırlıktan besleniyor; Laplacian piramidi adalar arasındaki boş alanı karıştırıyor; mipmap boş pikselleri örnekliyor.
  - Düzeltme: ağırlık ve rengi texel'in 3D noktası üzerinden hesapla (dikişin iki yanı aynı fotoğraf pikselini görür). Piramitten önce boş alanı push-pull ile doldur. En sonda 8–16 px padding uygula.
- **R8 Göz küresinde göz kapağı derisi ya da kirpik.** Göz küresi texel'leri kapak tarafından örtülüyorsa z-testi bunu yakalamalı. Göz küresinin görünmeyen kısmını sklera rengiyle doldur.
- **R9 Dudakta diş ya da ağız içi boyası.** Fotoğrafta ağız hafif açıksa FLAME dudakları kapalı fit edildiğinde diş pikselleri dudağa düşer. Fit'te ifadeyi nötr ve kapalı tut. Dudak ayrım çizgisini koyu dudak rengiyle doldur.
- **R10 Speküler parlama lekeleri** (alın, burun ucu). Örtüşen texel'lerde, eşlenmiş görünümlerin yalnız düşük frekans bandında median ya da min değerini kullanmak parlamayı azaltır; tek görünümün kapsadığı bölgede bir şey yapılamaz.
- **R11 Gözlük.** Dokuda çerçeve kalır. Proje zaten çekim uyarısı (F2) planlıyor; doku tarafında yapılacak bir şey yok.

### Gaps
- "Hair smeared on forehead", "double ears", "nostril stains" için yüz avatarı bağlamında düzeltmeyi raporlayan birincil uygulama yazısı bulunamadı. Yukarıdaki R1–R11 düzeltmeleri genel çok görünümlü dokulama ilkelerinden çıkarım.
- Callieri'nin tam formülleri (rampa genişliği vb.) okunmadı.

---

## S3. Görünmeyen bölgeleri (kafa arkası, tepe, çene altı, kulak arkası, boyun) doldurmak için zaman, süre ve lisans açısından en iyi yaklaşım hangisi?

### Takeaway
Bu hackathon için en iyi seçenek klasik dolgu: push-pull ya da Telea ile renk sürekliliği, üstüne bölge önselleri (saç derisi ve kafa arkasına fotoğraflardaki saç maskesinin medyan rengi + düşük frekanslı doku; boyun ve çene altına ten rengi + hafif gölge geçişi) ve isteğe bağlı simetri aynalama. Bu yaklaşım CPU'da <1 sn sürüyor ve lisans riski yok. İstatistiksel albedo modellerinin (FLAME texture, AlbedoMM, BFM) hepsi ticari olmayan lisanslı. Difüzyon tabanlı UV tamamlama yöntemlerinin ya kodu ya lisansı yok, ya NC lisanslılar, ya da farklı topoloji ve ağır bağımlılık istiyorlar; hiçbiri 6 saatte FLAME'e taşınıp 4060'ta saniyeler içinde koşturulamaz. LaMa (Apache-2.0 kod) teknik olarak mümkün ama ten ve saçta klasik dolgudan anlamlı bir kazanç beklenmiyor ve ağırlıklarının veri seti koşulları doğrulanmadı.

### Cited Findings
**Klasik dolgu (ölçülen, yerel)**
- Push-pull, 2048², %40 delik: 0,14 sn. Telea, 1024², %30 delik: 0,54 sn. Poisson `seamlessClone`, 2048²: 0,14 sn. — yerel ölçüm (S1)

**İstatistiksel albedo modelleri (hepsi NC)**
- FLAME doku modeli (FFHQ tabanlı) CC BY-NC-SA 4.0. — [FLAME Texture License](https://flame.is.tue.mpg.de/texturelicense.html) (önceki oturum)
- AlbedoMM: "model ve kod yalnızca akademik araştırma amaçlı"; ticari kullanım için yazara başvurulmalı. Python repo'sunda LICENSE dosyası yok. — [AlbedoMM README](https://github.com/waps101/AlbedoMM)
- BFM 2017: yalnızca dahili, ticari olmayan araştırma, değerlendirme ve test. Ürün üretimi ya da satışı yasak, yeniden dağıtım ve alt lisans yasak. Ticari lisans Unitectra üzerinden. — [BFM 2017 sayfası](https://faces.dmi.unibas.ch/bfm/bfm2017.html)
- BFM_to_FLAME, BFM vertex renk uzayından FLAME doku modeli üretiyor (`FLAME_albedo_from_BFM.npz`). Dönüştürülen doku uzayı BFM lisansına tabi. Repoda LICENSE dosyası yok. — [BFM_to_FLAME README](https://github.com/TimoBolkart/BFM_to_FLAME)
- `photometric_optimization` (FLAME doku uzayı oluşturma kodu) MIT, ama kullandığı doku modeli yukarıdaki NC lisansa tabi. — [HavenFeng/photometric_optimization](https://github.com/HavenFeng/photometric_optimization)

**Görüntü inpainting**
- LaMa: kod Apache-2.0. Eğitimde görmediği ~2k çözünürlüklere iyi genelleniyor (256 ile eğitildi). CPU ve GPU tahmin betikleri var. En iyi model "big-lama", Places2 ile eğitilmiş; CelebA-HQ modeli de var. — [advimman/lama](https://github.com/advimman/lama)

**Difüzyon / GAN tabanlı UV tamamlama**
- FFHQ-UV (CVPR 2023): kod MIT. Topoloji HiFi3D++, FLAME'e uygulama için ayrı bir talimat (`FLAME_Apply_HIFI3D_UV`) var. Bağımlılıklar: CUDA 10.0, Python 3.7, PyTorch 1.7.1, TensorFlow 1.15, nvdiffrast. Öznitelik tespiti için kullanılan Microsoft Face API "yeni kullanıcılara açık değil". README'de süre verilmiyor. — [csbhr/FFHQ-UV](https://github.com/csbhr/FFHQ-UV)
- UV-IDM (CVPR 2024): kimlik koşullu latent difüzyon, BFM tabanlı. BFM-UV veri seti yayımlandı. Çıkarım kodu ve checkpoint'ler yayımlandı, eğitim kodu henüz değil. Repo'da lisans dosyası yok (GitHub API lisans döndürmüyor); varsayılan olarak tüm haklar saklı, ayrıca BFM lisansı geçerli. — [CVPR 2024 makalesi](https://openaccess.thecvf.com/content/CVPR2024/html/Li_UV-IDM_Identity-Conditioned_Latent_Diffusion_Model_for_Face_UV-Texture_Generation_CVPR_2024_paper.html), [Luh1124/UV-IDM](https://github.com/Luh1124/UV-IDM)
- Relightify (ICCV 2023): UV yansıma verisiyle eğitilmiş koşulsuz difüzyon. Test anında 3DMM fit edip eksik UV dokusunu ve yansıma haritalarını inpaint ediyor. GitHub'da kod deposu bulunamadı. — [arXiv 2305.06077](https://arxiv.org/abs/2305.06077v1)
- FitDiff: kimlik gömmesiyle koşullu latent difüzyon; UV yansıma ve şekli birlikte üretiyor, LSFM 3DMM ile çözüyor. Yalnızca proje sayfası deposu (`fitdiff/fitdiff.github.io`) bulundu, kod bulunamadı. — [arXiv 2312.04465v3](https://arxiv.org/html/2312.04465v3)
- FreeUV (CVPR 2025): tek görüntüden, gerçek UV etiketi olmadan tam UV. Kod lisansı CC BY-NC-SA 4.0. — [arXiv 2503.17197](https://arxiv.org/html/2503.17197v1), [LICENSE.txt](https://github.com/YangXingchao/FreeUV/blob/main/LICENSE.txt)
- AvatarTex (3DV 2026): stilize avatarlar için difüzyon inpainting + GAN latent optimizasyonu + difüzyon yeniden boyama. Kod MIT, Mayıs 2026'da yayımlandı. Hedefi gerçekçi değil stilize yüzler. — [arXiv 2511.06721](https://arxiv.org/abs/2511.06721), [XZT24/AvatarTex](https://github.com/XZT24/AvatarTex)
- Daha yeni çalışmalar: OMGTex (arXiv 2605.25778, Mayıs 2026; çok stilli görüntülerden düzenlenebilir yüz UV'si, difüzyon tabanlı) ve DirectUV (arXiv 2609.34651, Eylül 2026). Kod ve lisans durumu doğrulanmadı. — [OMGTex](https://arxiv.org/html/2605.25778), [DirectUV](https://arxiv.org/pdf/2609.34651)
- DECA (FLAME albedo ile tam doku çıkarır) yalnızca ticari olmayan araştırma, eğitim ve sanat için. — [DECA LICENSE](https://github.com/yfeng95/DECA/blob/master/LICENSE) (önceki oturum)

### Inferences
- **Sıralı tarif** (doğrulanmadı):
  1. Push-pull ile tüm UV'yi sürekli hale getir.
  2. Bölge önsellerini maskelerle uygula.
     - Saç derisi ve kafa arkası: fotoğraflardaki saç maskesinin medyan rengi. Gerçekçi görünmesi için bunun üstüne ön ya da yan fotoğraftaki saç bölgesinden kesilmiş bir yamayı UV'de tekrarlayan düşük kontrastlı doku olarak bindir. Kel kişi için ten rengi.
     - Boyun: boyun-ten rengi; çeneye yakın kısımda gözlenen değerden sürekli geçiş.
     - Çene altı: boyun ve çene renginin %10–20 koyulaştırılmış hali. Fotoğraflarda çene altı hep gölgede olduğundan bu, görünür bölgelerle tutarlı kalır.
     - Kulak arkası: komşu ten.
  3. Simetri aynalama: FLAME şablonu yaklaşık simetrik. Sol/sağ vertex eşlemesini en yakın komşu ile bir kez hesapla ve bir taraf görünmüyorsa (ör. yalnız 3 foto, kulak arkası) diğer taraftan düşük ağırlıkla kopyala.
  4. Yeniden push-pull ve padding.
  - Toplam süre <0,5 sn CPU (ölçülen adımlardan tahmin).
- **LaMa ne zaman değer?** Yalnızca büyük ve yapılı bir boşluk (ör. ±90° yokken kulak ve kulak çevresi) kalırsa. Ten ve saç gibi dokusal bölgelerde push-pull + bindirilmiş saç yaması büyük olasılıkla jüri gözünde yeterli. LaMa'nın UV haritası gibi alışılmadık bir görüntüde nasıl davrandığı denenmeli.
- **Difüzyon yöntemleri hackathon için uygun değil.** Gerekçe: (i) hiçbirinin FLAME UV'sinde hazır ağı yok, (ii) lisanslar NC ya da belirsiz, (iii) çıkarım süresi raporlanmamış, (iv) kurulum riskleri var (TF1.15, CUDA 10). README'de "gelecek iş" olarak anılabilir.
- **Jüri açısından.** Puanlama aynı açılardan (ön, ±45°, ±90°) karşılaştırma yapıyor. Kafa arkası ve tepe büyük olasılıkla jüriye gösterilen standart görünümlerde az yer kaplıyor. Ama ±90° profilde kulak arkası, boyun ve ense görünür; buradaki dolgu kalitesi A5'i (delik ve artefakt) doğrudan etkiler.

### Gaps
- LaMa'nın RTX 4060'ta 2048² süre ölçümü ve big-lama ağırlıklarının Places2 veri seti koşullarından etkilenip etkilenmediği doğrulanmadı.
- UV-IDM, FreeUV, AvatarTex ve OMGTex için çıkarım süreleri ve VRAM ihtiyacı bulunamadı.
- FFHQ-UV'nin `FLAME_Apply_HIFI3D_UV` talimatı açılmadı. Bu yalnız FFHQ-UV dokusunu FLAME'e taşıma yolu; tamamlama ağını FLAME'de çalıştırmıyor (doğrulanmadı).

---

## S4. Görünümler arası renk/pozlama/beyaz denge eşleme; de-light (albedo) mı, pişmiş ışık mı; görüntüleyicide ışık ve ton eşleme seçimleri

### Takeaway
Pişmiş ışığı koru, yalnızca görünümler arası farkı ön fotoğrafa göre gider. glTF'in kendi spesifikasyonu, ışığı zaten içeren fotogrametri dokuları için unlit malzemeyi öngörüyor. Görüntüleyicide doku sRGB olarak işaretlenmeli. Ton eşleme ya kapalı olmalı ya da sRGB renkleri gri ışık altında sadık tutmak için tasarlanmış Khronos PBR Neutral seçilmeli; ACES yüz tonunu kaydırıyor. Burun düzenlemesinin görünmesi için tamamen unlit yerine "baskın unlit + zayıf yönlü ışık" karışımı düşünülmeli.

### Cited Findings
- KHR_materials_unlit, motivasyonları arasında açıkça "ışık bilgisinin zaten bulunduğu ve ek ışık uygulanmaması gereken fotogrametri"yi sayıyor. Desteklemeyen istemciler için `pbrMetallicRoughness` yedek tanımı öneriliyor. — [KHR_materials_unlit README](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_materials_unlit/README.md)
- three.js'in çalışma uzayı lineer. Renk içeren PNG/JPEG dokular `texture.colorSpace = SRGBColorSpace` ile işaretlenmeli; normal ve roughness gibi renk dışı haritalar `NoColorSpace` kalmalı. — [three.js Color Management](https://threejs.org/manual/en/color-management)
- Khronos PBR Neutral ton eşleyicisi (Mayıs 2024) iyi pozlanmış sahnelerde gri ışık altında sRGB taban rengini hassas yeniden üretmek için tasarlandı. ACES'in yerine değil, onu tamamlamak için. three.js, Filament, Babylon.js ve model-viewer tarafından benimsendi. — [gamedev.net Khronos duyurusu](https://gamedev.net/news/khronos-pbr-neutral-tone-mapper-released-for-true-to-life-color-rendering-of-3d-objects-r2733)
- three.js, render target'a çizerken `renderer.toneMapping`'i yok sayıyor; post-processing kullanılıyorsa ton eşleme için açık bir pass (ör. OutputPass) gerekiyor. — [three.js forum, r166](https://discourse.threejs.org/t/ambient-occlusion-wrong-with-khronos-neutral-tone-mapper/68192)
- Repo geçmişinde bu yönde bir karar zaten alınmış: "Görüntüleyici: çift ışığı kaldır, ACES yerine Neutral ton eşleme" (commit 94c319f). — yerel `git log`
- Waechter ve Lempitsky–Ivanov görünümler arası pozlama farkını küresel düzeltme ve dikiş düzleme ile gideriyor (S1). — [Waechter](https://mlanthology.org/eccv/2014/waechter2014eccv-let), [Lempitsky–Ivanov](https://mlanthology.org/cvpr/2007/lempitsky2007cvpr-seamless)
- FFHQ-UV hattı ışık normalizasyonu için DPR kullanıyor (README teşekkür listesinde). DPR deposunda GitHub API bir lisans döndürmüyor. — [FFHQ-UV](https://github.com/csbhr/FFHQ-UV), [zhhoper/DPR](https://github.com/zhhoper/DPR)

### Inferences
- **Renk eşleme tarifi** (doğrulanmadı):
  - Örtüşme texel'lerinde (iki görünümde de w > eşik, ten maskesi içinde, saç, göz ve dudak hariç) kanal başına kazanç hesapla: lineer RGB'de medyan oranı. Bunu yan görünüme uygula.
  - Gerekirse kazancın yerine Lab'de ortalama ve std eşleme (Reinhard) kullan.
  - Mekânsal olarak değişen ışık farkı (bir yanak daha aydınlık) için oran haritasını UV'de büyük bir Gauss ile (σ ≈ 50–100 px) yumuşat ve yalnız düşük frekansı düzelt. Bu, Waechter'in vertex bazlı küresel düzeltmesinin ucuz karşılığı.
  - Hepsi ön görünüme göre yapılmalı. Jüri ön fotoğrafla karşılaştırıyor ve ten tonunun ön fotoğrafa benzemesi A2 için en kritik nokta.
- **De-light etmeyin.** Tam albedo kestirimi için ya NC ağlar (DECA/FLAME albedo) ya da SH ışık fit'i gerekir. Yanlış kestirim yüzü düz ve "plastik" gösterir. Jüri yüzü aynı açıdan fotoğrafla kıyaslıyor; fotoğraftaki yumuşak gölgeler (göz çukuru, burun altı, çene altı) dokuda kalınca model fotoğrafa daha çok benzer.
  - Risk: model döndürüldüğünde gölgeler sabit kalır. Jüri bunu ±90° profilde fark edebilir ama tanınırlık kazancı daha büyük.
- **Görüntüleyici ayarı önerisi:**
  - Yüz malzemesi `MeshStandardMaterial`, `map` = doku (sRGB).
  - Işıklar: düşük yoğunluklu `HemisphereLight`/ambient (≈0,6–0,8) + tek zayıf yönlü ışık (≈0,3–0,5), kamerayla birlikte dönsün. Ya da `emissiveMap` = aynı doku ve `emissiveIntensity` ≈ 0,6–0,7, artı zayıf ışık.
  - `toneMapping` = NeutralToneMapping (ya da NoToneMapping), exposure 1.
  - Böylece doku rengi fotoğrafa yakın kalır, ama burun düzenlendiğinde geometri değişikliği hafif gölgeyle görünür. Tam unlit'te burun kaydırıcıları neredeyse görünmez olur; bu da B ve C puanlarına zarar verir.
  - Öncesi/sonrası görünümlerinde iki tarafta aynı malzeme ve ışık kullanılmalı.
- **Göz küresi** için ayrı bir malzeme düşünülebilir (düşük roughness, küçük bir speküler parlama). "Canlı göz" etkisi verir (doğrulanmadı).

### Gaps
- Telefon fotoğraflarında beyaz denge farkının tipik büyüklüğü ve kanal kazancının yeterli olup olmadığı, geliştirme setinde ölçülmeli.
- "Unlit karışımı vs PBR" seçiminin jüri algısına etkisine dair kaynak bulunamadı.

---

## S5. Saç: saç derisine boya mı, saç kabuğu (shell) ya da kart mı, strand yöntemleri mi? Döner görünümde jüriye kişiyi en çok hangisi hatırlatır, maliyeti nedir?

### Takeaway
Algı araştırmaları, tanımadığımız yüzleri tanırken baş dış hatlarının ve saç gibi dış özelliklerin iç özelliklerden daha belirleyici olduğunu gösteriyor. Jüri gönüllüleri tanımıyor, bu yüzden saç hacmi ve siluet A1'i büyük olasılıkla belirgin etkiliyor. Strand yöntemlerinin hepsi NC lisanslı ve saatler mertebesinde (A100'de test edilmiş); hackathon için dışarıda kalıyorlar. Gerçekçi seçenek, saç maskesi siluetlerinden kalınlığı kestirilen bir "saç kabuğu" (saç derisi vertex'lerini normal boyunca dışarı itmek, gerekirse ayrı mesh) ve ona projekte edilen saç dokusu. Zaman yoksa en azından saç derisine saç rengi boyanmalı. Sponsorun örnek kafası saçsız olduğundan saç beklenmiyor olabilir; ama tanınırlık puanı için kabuk en yüksek getirili ek iş.

### Cited Findings
**Algı araştırmaları**
- Jarudi ve Sinha (2003, MIT memo): özellik hiyerarşisinde baş dış hattı en önemli öğe; onu gözler, ağız ve burun izliyor. Dış özellikler tanınmayan yüzlerde daha önemli. Tanıdık yüzlerin iç özelliklere dayanması kısmen saç gibi dış özelliklerin daha değişken olmasından. — [DTIC kopyası](https://apps.dtic.mil/sti/pdfs/ADA459650.pdf) / [CORE kopyası](https://core.ac.uk/download/9590709.pdf) (arama özetinden; belgeyi tam okumadım, hangi URL'nin bu memo olduğunu kesin doğrulamadım)
- Sinha ve Poggio'nun "Başkanlık illüzyonu" (Nature 1996): iç özellikleri farklı bir kişiye ait olsa da dış özellikler ve bağlam kişiyi algılatıyor. Andrews ve Thompson (2010), illüzyonun dış özelliklerin ayırt ediciliğine bağlı olduğunu gösteriyor. — [Andrews & Thompson 2010](https://www-users.york.ac.uk/~ta505/Andrews_Thompson_2010.pdf)
- Sinha'nın derlemesine göre görsel sistem kimliği belirlemek için genel baş şeklini güçlü biçimde kullanıyor. — [Sinha, Face Perception (SAGE)](https://web.mit.edu/sinhalab/Papers/Face_Perception_SAGE.pdf)

**Strand ve parametrik saç yöntemleri (lisans ve maliyet)**
- NeuralHaircut (ICCV 2023): CC BY-NC 4.0. — [LICENSE.txt](https://github.com/Vanessik/NeuralHaircut/blob/main/LICENSE.txt)
- MonoHair: CC BY-NC 4.0. — [LICENSE.txt](https://github.com/KeyuWu-CS/MonoHair/blob/master/LICENSE.txt)
- GaussianHaircut: CC BY-NC-SA 4.0. — [LICENSE.md](https://github.com/eth-ait/GaussianHaircut/blob/main/LICENSE.md)
- DiffLocks (Meshcapade): "Non-Commercial Scientific Research Use Only". Tek RGB'den strand üretiyor; veri seti 40K saç modeli. — [Meshcapade/difflocks](https://github.com/Meshcapade/difflocks)
- Im2Haircut (Eylül 2025): tek görüntüden strand. İleri beslemeli değil; önsel model çıkarım anında görüntüye ince ayarlanıyor. Kod CC BY-NC-SA 4.0 + 3DGS lisansı; NVIDIA A100'de test edilmiş. — [arXiv 2509.01469](https://arxiv.org/abs/2509.01469), [Vanessik/Im2Haircut](https://github.com/Vanessik/Im2Haircut)
- SRM-Hair (Mart 2025): tek görüntüden ayrı bir saç mesh'i, 3D morphable saç modeli katsayılarıyla; 250+ gerçek saç taraması önsel. Repo'da lisans dosyası yok. — [arXiv 2503.06154](https://arxiv.org/html/2503.06154v1), [wang-zidu/SRM-Hair](https://github.com/wang-zidu/SRM-Hair)

**Yerel ve proje bilgileri**
- FLAME scalp bölgesi 489 vertex ve UV'nin %22,5'i; 3D alan olarak kafa yüzeyinin büyük kısmı. — yerel ölçüm
- Sponsor sunumundaki örnek kafa saçsız, düz ten rengi bir şablon; saç modellemesi beklenmiyor gibi. — proje `NOTLAR.md`

### Inferences
- **Seçenek karşılaştırması** (maliyetler tahmin, doğrulanmadı):
  - (a) Saç derisine saç rengi boyamak: 15–30 dk iş, <0,1 sn çalışma. Önden saç çizgisi doğru görünür. Profilde kafa "bone takmış" ya da kazınmış gibi küçük görünür; uzun ya da hacimli saçta tanınırlık ciddi düşer.
  - (b) Saç kabuğu:
    1. Her görünümde saç maskesinin siluetini al.
    2. Scalp, alın üstü ve ense vertex'lerini normal yönünde, projeksiyonu saç maskesinin dış sınırına değene kadar it (görünüm başına 1D arama, sonra görünümler arası minimum). Ortaya kaba bir görsel kabuk (visual hull) çıkar.
    3. Bu yüzeyi ayrı bir mesh olarak (FLAME'den kopyalanmış scalp üçgenleri + offset) dokula: saç maskesi içindeki fotoğraf pikselleri.
    4. Kenarlarda alfa ya da koyulaştırma.
    - Tahmini iş: 2–4 saat; çalışma: <1 sn.
    - Risk: uzun saçta omuza düşen kısımlar FLAME boynunun dışında kalır (kabuk ensede bitmeli). Kıvırcık ya da dağınık saçta siluet gürültülü olur, maskeyi yumuşatmak gerekir.
    - Burun düzenlemesini etkilemez; ayrı mesh olduğu için kaydırıcılar dokunmaz.
  - (c) Saç kartları: elle tasarım ister, saatler sürer, sonuç kişiye özgü değil. Hackathon için uygun değil.
  - (d) Strand yöntemleri: NC lisans, saatler süren optimizasyon ya da A100 sınıfı GPU, 10 dk sınırına sığmaz.
- **Öncelik:** önce (a) her durumda. Kod dondurmaya (07.30) kadar vakit kalırsa (b) yalnızca "üst kafa ve ense hacmi" için, uzun saçı kesmeden. KARAR.md'ye göre bu "Zaman kalırsa" listesine öneri olarak yazılmalı.
- **Kel ya da çok kısa saçlı kişi:** saç maskesi küçükse kabuğu atla, scalp'a ten rengi + fotoğraf.

### Gaps
- Döner görünümde saç kabuğu ile boyalı saç derisini karşılaştıran bir kullanıcı ya da jüri çalışması bulunamadı.
- Saç kabuğu yaklaşımı için birincil bir uygulama yazısı bulunamadı; tarif çıkarım.
- NeuralHaircut, GaussianHaircut ve DiffLocks için RTX 4060'ta süre ölçümü yok; README'lerde süre bilgisi bulunamadı.
- Jarudi ve Sinha memo'sunun tam metni okunmadı.

---

## S6. Gözler (FLAME göz küreleri, fotoğraftan iris), ağız içi / dudak kapanması, kulaklar (hangi fotoğraf)

### Takeaway
FLAME 2023 Open'da her biri 546 vertex'lik ayrı sol ve sağ göz küresi ile 5 eklemli (göz eklemleri dahil) iskelet var. Doğru yol: göz kürelerini yalnız ön fotoğraftan dokulamak ve iris konumunu MediaPipe iris noktalarıyla eşlemek (bakış pozu ya da UV kaydırma). Ağız içi geometrisi FLAME'de yok; dudaklar kapalı ve nötr ifadeyle fit edilip yalnız ön fotoğraftan dokulanmalı. Kulaklar yalnız aynı taraftaki yan görünümden (±90° varsa o) alınmalı. Yeterli ve temiz kapsama yoksa kulak ten rengiyle doldurulmalı; yanlış piksel, eksik pikselden daha kötü görünür.

### Cited Findings
- FLAME_masks: left_eyeball 546, right_eyeball 546, left_ear 588, right_ear 588, lips 254, eye_region 751 vertex. — yerel `vision/models/FLAME_masks.pkl`
- FLAME 2023 Open eklem regresörü 5 eklem içeriyor (J_regressor 5×5023). FLAME'in bilinen eklem düzeninde bunlar global, boyun, çene, sol göz ve sağ göz; eklem adlarını dosyadan doğrulamadım. — yerel `vision/models/flame2023_Open.pkl`
- Özel UV'de her göz küresi UV'nin %0,6'sı (2048 dokuda ≈160 px kare), lips %0,9 (≈194 px), her kulak %1,3 (≈230 px). — yerel ölçüm
- MediaPipe Face Landmarker 478 3D nokta veriyor, Apache-2.0. — proje `NOTLAR.md` (bu oturumda resmî sayfa doğrulanmadı; önceki oturumda sayfa yönlendirme nedeniyle açılmadı)
- Sapiens2 segmentasyon sınıfları arasında Upper_Lip, Lower_Lip, Upper_Teeth, Lower_Teeth ve Tongue var; kulak sınıfı yok. — [Sapiens2 SEG.md](https://github.com/facebookresearch/sapiens2/blob/main/docs/SEG.md)
- CelebAMask-HQ tabanlı BiSeNet yüz ayrıştırması sol/sağ kaş, göz ve kulak ile küpe, boyun, gözlük sınıflarını içeriyor. v2 ağırlıkları (Aralık 2026) sol ve sağı doğru etiketliyor. — [yakhyo/face-parsing](https://github.com/yakhyo/face-parsing)

### Inferences
- **Göz** (doğrulanmadı):
  1. Ön fotoğrafta MediaPipe iris merkezini (refine edilmiş noktalar 468–477) al.
  2. FLAME göz eklemi rotasyonunu, göz küresinin iris kutbunun projeksiyonu bu noktaya düşecek şekilde 2 parametreyle (yaw, pitch) çöz. Kapalı form ya da birkaç Gauss-Newton adımı.
  3. Ardından göz küresini ön fotoğraftan projekte et. Göz kapağının örttüğü texel'leri z-testi atar; onları sklera rengiyle (göz akının medyanı) doldur.
  4. Göz kapağı ile göz küresi arasındaki ince şeritte koyu bir kirpik çizgisi bırak; bu, gerçekçilik algısını artırır.
  5. İris yalnız ≈30–50 texel olacağından ön fotoğraftaki gözün keskin olması önemli. Göz bölgesine hafif unsharp mask uygula.
- **Ağız:** fit'te çene açıklığını sıfıra yakın tut. Fotoğrafta ağız aralıksa dudak arası koyu bir çizgi olarak kalsın. Dudak texel'lerini yalnız ön görünümden al. Dudak sınırında (vermilion) harman bandını dar tut ki dudak rengi tene taşmasın.
- **Kulak:** S2/R1 kuralı. ±90° fotoğraf yoksa ±45°'de kulak çoğunlukla saçla kısmen örtülü ve çok eğik görünür; o zaman kulağın ön yüzünü ±45°'ten, arka yüzünü ve kulak arkasını ten rengiyle doldur. Kulak geometrisi fotoğrafla örtüşmüyorsa kulak dokusunu düşük frekanslı tutmak (bulanık ten + hafif gölge) ikilenmiş kulaktan iyidir.
- **Video:** ±90° fotoğraf yoksa videonun profil karesinden kulak ve profil dokusu alınabilir. Kare pozunun fit edilmesi gerekir.

### Gaps
- FLAME 2023 Open eklem adları ve göz küresi UV yerleşimi (iris UV'de nerede?) bu oturumda dosyadan doğrulanmadı.
- Göz bakışını fit eden açık kaynak bir FLAME aracının lisansı (ör. metrical-tracker: GitHub "NOASSERTION") okunmadı.

---

## S7. Yüz, saç, ten, kulak ve gözlük segmentasyon modelleri ve lisansları

### Takeaway
Ticari açıdan en temiz kombinasyon şu: MediaPipe selfie_multiclass (Apache-2.0; arka plan, saç, vücut teni, yüz teni, giysi ve aksesuar sınıfları) ile MediaPipe Face Landmarker noktalarından çizilen göz, kaş ve dudak poligonları. Kulak, kaş ve göz sınıfı gereken yerlerde BiSeNet/SegFace/FaRL kodu MIT, ama ağırlıkları NC veri setleriyle (CelebAMask-HQ, LaPa) eğitilmiş; README'de NC olarak işaretlenmeli. Sapiens v1 CC BY-NC 4.0. Sapiens2 (Nisan 2026) ticari kullanıma izin veren özel bir lisansla geliyor, ama "biyometrik işleme" ve deepfake yasakları içeriyor ve kulak sınıfı yok.

### Cited Findings
**MediaPipe selfie_multiclass**
- Sınıflar: 0 arka plan, 1 saç, 2 vücut teni, 3 yüz teni, 4 giysi, 5 diğer (aksesuar). Model kartı ekinde numaralandırma 1'den başlıyor. — [MediaPipe Image Segmenter rehberi](https://ai.google.dev/mediapipe/solutions/vision/image_segmenter)
- Model kartı: girdi 256×256 normalize RGB, çıktı 256×256×6 olasılık (512'lik bir varyant da anılıyor). Lisans Apache 2.0. Ten tonları arasında en kötü ortalama IoU 71,86 (fark 9,24, std 10,2 içinde). Tek ya da çok kişi destekleniyor. — [Model Card Multiclass Segmentation (PDF)](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20Multiclass%20Segmentation.pdf)
- iOS Safari'de GPU delegate ile sınıflar karışıyor; masaüstü tarayıcılarda ve CPU delegate'te doğru. — [mediapipe issue #6142](https://github.com/google-ai-edge/mediapipe/issues/6142)

**BiSeNet tabanlı yüz ayrıştırma**
- zllrunning/face-parsing.PyTorch: MIT. — [repo](https://github.com/zllrunning/face-parsing.PyTorch)
- yakhyo/face-parsing (MIT kod, Aralık 2026 v2 ağırlıklar): CelebAMask-HQ ile eğitilmiş, 19 sınıf (sol/sağ kaş, göz, kulak, gözlük, küpe, boyun, kolye, giysi, saç vb.). README açıkça "CelebAMask-HQ yalnızca ticari olmayan araştırma içindir" diyor. ResNet18: 13,8M parametre, ONNX 53 MB; ResNet34: 23,9M, 94 MB. — [yakhyo/face-parsing](https://github.com/yakhyo/face-parsing)

**Diğer yüz ayrıştırma modelleri**
- SegFace (AAAI 2025): kod MIT; HF model sayfası da MIT etiketli. Uzun kuyruklu sınıflara (küpe, kolye, gözlük vb.) odaklı. — [Kartik-3004/SegFace](https://github.com/Kartik-3004/SegFace), [HF kartiknarayan/SegFace](https://huggingface.co/kartiknarayan/SegFace), [arXiv 2412.08647](https://arxiv.org/html/2412.08647v1)
- facer (FaRL sarmalayıcısı): MIT. `farl/lapa/448` ve `farl/celebm/448` yüz ayrıştırıcıları var. — [FacePerceiver/facer](https://github.com/FacePerceiver/facer)

**Sapiens ailesi**
- Sapiens (v1): CC BY-NC 4.0. — [LICENSE](https://github.com/facebookresearch/sapiens/blob/main/LICENSE)
- Sapiens2 (24 Nisan 2026): özel "Sapiens2 License". Telifsiz, münhasır olmayan, kullanma, çoğaltma, dağıtma ve türev üretme hakkı veriyor; ticari kullanımı açıkça yasaklamıyor.
  - Yasaklar: gözetim, "biyometrik işleme", kişiyi tanımlama, deepfake ve "kişiyi taklit etme", sağlık ve hassas veri çıkarımı.
  - Seg modeli 29 sınıf: Face_Neck, Hair, Eyeglass, dudaklar, dişler, dil; kulak sınıfı yok.
  - Boyutlar 0.4B / 0.8B / 1B / 5B.
  - — [Sapiens2 LICENSE](https://github.com/facebookresearch/sapiens2/blob/main/LICENSE), [SEG.md](https://github.com/facebookresearch/sapiens2/blob/main/docs/SEG.md)

### Inferences
- **Doku için gereken maskeler:**
  1. Kişi ya da arka plan: siluet sızmasını önler.
  2. Saç ve yüz teni: alın/saç ayrımı, saç rengi önseli.
  3. Göz, kaş ve dudak: bölge kuralları.
  4. Kulak.
  - 1 ve 2 MediaPipe multiclass ile, 3 Face Landmarker poligonlarıyla karşılanıyor. Hepsi Apache-2.0 ve diskte hazır.
  - Kulak için MediaPipe'ta sınıf yok. "Yüz teni veya vücut teni, saç değil, arka plan değil" + FLAME kulak bölgesinin projeksiyonu kesişimi yeterli bir vekil (doğrulanmadı).
- **BiSeNet ResNet18 ONNX** küçük ve hızlı; kulak ve kaş sınıfı istenirse "isteğe bağlı, NC" olarak eklenebilir. Pro Sicht'in kalıcı hakkı düşünülürse varsayılan hatta olmaması daha temiz.
- **Sapiens2'den kaçının.** Yüz fotoğrafından kişiye benzeyen 3D model üretmek, lisanstaki "biometric processing" ve "impersonating" yasaklarına yorum yoluyla takılabilir. Ayrıca 0.4B model 8 GB'ta çalışsa da süre bütçesini yer.
- **MediaPipe 256×256 girdi** saç kenarı için kaba (12 MP fotoğrafta ≈15 px'lik blok). Maskeyi yüksek çözünürlüğe bilinear büyütüp guided filter (`cv2.ximgproc.guidedFilter`, contrib) ya da basit Gauss ile yumuşatmak kenar kalitesini artırır (doğrulanmadı). Yüz kırpması üzerinde ikinci kez çalıştırmak da çözünürlüğü artırır.

### Gaps
- MediaPipe model kartındaki sınıf bazlı (saç, yüz teni) IoU tablosu PDF'ten çıkarılamadı; yalnız ortalama ve fairness sayıları okundu.
- SegFace ve FaRL ağırlıklarının eğitim veri setlerinin (LaPa, CelebAMask-HQ, CelebM) lisans koşulları birincil kaynaktan okunmadı; CelebAMask-HQ'nun NC olduğu yakhyo README'sinden geliyor.

---

## S8. Doku çözünürlüğü (2K / 4K), keskinleştirme ve süper-çözünürlük (lisanslar), GLB boyutu

### Takeaway
Özel UV'de yüz, UV alanının %27,8'ini kaplıyor; 2048 dokuda yüze ≈1080 px kare, buruna ≈218 px kare düşüyor. Telefon fotoğrafındaki yüz büyük olasılıkla birkaç yüz ile ~1500 px genişlikte, yani 2K çoğunlukla fotoğrafın kendi detayını taşıyor. 4K yalnız fotoğraf çok yakından çekildiyse kazandırır, GLB'yi ise ~4× büyütür. Süper-çözünürlükte Real-ESRGAN BSD-3. GFPGAN'ın kodu Apache-2.0, ama StyleGAN2 (NVIDIA, NC) ve DFDNet (CC BY-NC-SA) bileşenlerini içeriyor. CodeFormer S-Lab NC. Yüz restorasyon ağları kimliği değiştirebilir; dokuya değil en fazla girdi fotoğrafına ve dikkatle uygulanmalı. En güvenlisi harmandan sonra hafif unsharp mask.

### Cited Findings
- Özel UV alan payları (2048'de karşılığı): face %27,8 (≈1080 px), nose %1,1 (≈218 px), lips %0,9 (≈194 px), her göz küresi %0,6 (≈160 px). Yüzün texel yoğunluğu 3D alana göre ~1,9×. — yerel ölçüm (S1)
- Real-ESRGAN: BSD 3-Clause. — [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)
- GFPGAN: "Apache 2.0 dışında listelenen üçüncü taraf bileşenler". StyleGAN2 kodu NVIDIA lisansıyla ("non-commercially, yani yalnız araştırma ve değerlendirme"); DFDNet'ten büyük ölçüde değiştirilmiş kod CC BY-NC-SA 4.0. — [GFPGAN LICENSE](https://github.com/TencentARC/GFPGAN/blob/master/LICENSE)
- CodeFormer: S-Lab License 1.0, yalnızca ticari olmayan amaçla yeniden dağıtım ve kullanım. — [CodeFormer LICENSE](https://github.com/sczhou/CodeFormer/blob/master/LICENSE)
- Mipmap ve filtreleme UV dikişlerinde süreksizlik yarattığı için ada çevresine piksel cinsinden margin gerekiyor. — [Blender Manual: Render Baking](https://docs.blender.org/manual/en/4.0/render/cycles/baking.html)

### Inferences
- **2K ile başla.** Geliştirme setinde ön fotoğraftaki yüz genişliğini piksel olarak ölç. Yüz >1500 px ise ve GLB süresi sorun değilse 4K'yı dene. Ya da yalnızca yüz bölgesini ayrı yüksek çözünürlüklü bir dokuya taşı; bu UV değişikliği ister, bu yüzden muhtemelen değmez.
- **Boyut tahmini** (doğrulanmadı): 2048² JPEG q90 bir yüz dokusu tipik olarak ~0,5–1,5 MB, 4096² ~2–5 MB. FLAME mesh'i (5023 vertex) GLB'de ~0,2–0,4 MB. Toplam GLB 2K'da ~1–2 MB, yükleme limiti (dosya başına 2 GB) açısından sorun yok. PNG yerine JPEG kullan; PNG 2048² RGB ~6–10 MB olabilir.
- **Keskinleştirme:** harman sonrası yalnız yüz ve göz bölgesine küçük yarıçaplı unsharp mask (σ ≈ 1–1,5 px, miktar 0,3–0,6). Ya da Laplacian piramidinin en ince bandını 1,2–1,5× güçlendir. Bu, harmanın yumuşattığı yüksek frekansı geri getirir.
- **SR ağları:** Real-ESRGAN dokuyu değil, gerekirse düşük çözünürlüklü video karesini büyütmek için. Ancak ten dokusunda "boyalı" bir görünüm üretme riski var ve süre bütçesine 1–3 sn ekler (doğrulanmadı). GFPGAN ve CodeFormer'ı kullanmayın: NC bileşenler içeriyorlar ve yüzü "güzelleştirip" kimlikten uzaklaştırabilirler. Jüri fotoğrafa benzerliği puanlıyor.
- **three.js:** `texture.anisotropy = renderer.capabilities.getMaxAnisotropy()` ve mipmap açık. Dokunun padding'i yoksa uzak görünümlerde dikiş çizgisi çıkar (R7).

### Gaps
- Gizli test setindeki fotoğrafların çözünürlüğü ve yüzün kadrajdaki büyüklüğü bilinmiyor; geliştirme setinden ölçülmeli.
- GLB ve JPEG boyutları bu oturumda gerçek bir yüz dokusuyla ölçülmedi (gönüllü fotoğrafları gereksiz yere işlenmedi). Yukarıdaki sayılar tahmin.
- OpenCV'nin 4.5'ten beri Apache-2.0 olduğu genel bilgi; bu oturumda LICENSE dosyasından doğrulanmadı.
