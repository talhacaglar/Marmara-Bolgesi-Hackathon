# Burun araçları: FLAME (5023 vertex) üzerinde mm/derece-kesin deformasyon, simetri, artefakt, çözünürlük, ölçüm ve glTF

Araştırma tarihi: 6 Aralık 2026, ~01:00–02:00. Kapsam yalnız uygulama matematiği ve mühendislik seçimleri; anatomi tanımları ve ticari simülatörlerin araç tanımları başka araştırmacıda.

Etiketler: **[doğrulandı]** birincil sayfa, README, LICENSE ya da kaynak kod okundu. **[arama özeti]** yalnız arama motoru özetinden geldi, tam metin açılmadı. **[yerel ölçüm]** bu oturumda repodaki FLAME dosyaları üzerinde benim çalıştırdığım Python ölçümü (numpy 2.5.5, scipy 1.18.1, trimesh 5.2.2, `.venv` Python 3.12.13). Kullanılan dosyalar: `/home/clar/Projects/Hackathon/vision/models/flame2023_Open.pkl`, `/home/clar/Projects/Hackathon/vision/models/FLAME_masks.pkl`, `/home/clar/Projects/Hackathon/vision/models/flame_uv.npz`. (Komşu not `burun_kisisellestirme_anatomi.md` bu dosyaları bulamadığını yazıyor; dosyalar bu yolda duruyor.) Lisanslar ve sürümler 6 Aralık 2026'da GitHub API ve PyPI JSON'dan canlı okundu.

Ekibin önceki burun aracı uygulaması git geçmişinde duruyor: `git show 01b968f:vision/nose/make_tools.py`, `vision/nose/masks.py`, `web/public/tools.json`, `web/src/controls/ToolsPanel.js` (sıfırlama commit'i `9e5d67c` bunları sildi). Aşağıda yeri geldikçe ona da atıf var.

## S1. Hangi deformasyon yaklaşımı aralık uçlarında pürüzsüz, simetrik, anatomik ve mm/derece-kesin sonucu en kısa sürede verir?

### Takeaway
En hızlı ve en sağlam yol, çalışma anında Laplacian/ARAP çözmek değil; FLAME şablonunda **bir kez hesaplanan, simetrize edilmiş, araç başına birim yer değiştirme alanları** kullanmak. Ağırlık çapada tam 1, dış halkada tam 0 olur ve aradaki geçiş biharmonik ya da jeodezik mesafe üzerinde smoothstep ile kurulur. Bu alanlar tarayıcıda CPU'da toplanarak uygulanır (`V = V0 + Σ sᵢ·wᵢ·dᵢ`). Burun ucu rotasyonu ise en sona tek doğrusal olmayan adım olarak eklenir: harmanlanmış rotasyon, `p' = c + R(θ·w(p))(p−c)`. Her değişiklikten sonra normaller dikiş-bilinçli biçimde yeniden hesaplanır. Bu oturumdaki prototipte (yalnız scipy, kurulum 30 ms) çapa yer değiştirmesi 1e-4 mm hassasiyetle slider değerine eşitti. Rotasyon tam ±15,000° çıktı ve aralık uçlarında hiçbir yüz ters dönmedi.

### Cited Findings

**(a) Yöntem aileleri: önceden hesaplanmış alan mı, çalışma anında varyasyonel düzenleme mi?**
- Botsch & Sorkine (IEEE TVCG 14(1), 2008, s. 213–230) yüzey deformasyonunu "doğası gereği doğrusal olmayan" bir problem olarak niteliyor, çünkü yer değiştirmelerden yerel rotasyonların çıkarılması gerekiyor. Bu araştırmayı atıflayan makaleler, doğrusal yöntemlerin rotasyonları "tatmin edici olmayan" biçimde çıkardığını ve bunun ters dönen üçgenlere ve hacim kaybına yol açtığını yazıyor. Saf ötelemeler bile teğet düzlemlerde yerel rotasyon doğurduğu için gradyan tabanlı yöntemler büyük ötelemelerde sezgiye aykırı kalıyor — [Survey PDF](https://cg.cs.tu-dortmund.de/publications/2008-survey.pdf), [Uni Bielefeld kaydı](https://pub.uni-bielefeld.de/record/1961750) [arama özeti].
- ARAP (Sorkine-Hornung & Alexa, SGP 2007; SGP 2022 Test of Time ödülü) "doğrusal olmayan ama kavramsal olarak basit" bir enerjiye dayanıyor. Kullanıcı tutamaç vertex'lerini öteliyor ve "açık rotasyon kısıtı verilmiyor". Ayrıntı koruyan deformasyonlar üretiyor ve bir CGAL paketi olarak uygulanmış durumda — [ARAP proje sayfası](https://igl.ethz.ch/projects/ARAP/) [doğrulandı].
- Bounded Biharmonic Weights (Jacobson, Baran, Popović, Sorkine-Hornung, SIGGRAPH 2011) kontrollerin etkisini "şekle duyarlı ve yerelleşmiş" biçimde yayıyor. Ağırlıklar "bind time"da hesaplandığından deformasyon gerçek zamanlı çalışıyor. Nokta, kemik ve kafes tutamaçlarını destekliyor; ağırlık enerjisi sınır kısıtları altında Laplacian enerjisini minimize ediyor — [BBW proje sayfası](https://igl.ethz.ch/projects/bbw/) [doğrulandı].
- libigl Python eğitiminin şekil deformasyonu bölümü biharmonik deformasyonu `harmonic(k=2)` ile çözüyor. Pozisyonların kendisi biharmonik çözülürse orijinal yüzey ayrıntısı düzleşiyor; bu yüzden yazarlar bunu sezgisel bir deformasyon tekniği saymıyor ve yer değiştirme (Δ²d = 0) formülasyonunu öneriyor. Polyharmonik genelleme Δᵏd = 0 — [libigl python tut-chapter3](https://libigl.github.io/libigl-python-bindings/tut-chapter3) [arama özeti; sayfa fetch sırasında 404 döndü].
- Heat method (Crane, Weischedel, Wardetzky, CACM 60(11), 2017) önce ısıyı kısa süre yayıyor, sonra gradyanı normalleyip ters çeviriyor, ardından Poisson ile mesafeyi geri kazanıyor. İki seyrek doğrusal sistem "bir kez faktörize edilip" sonra neredeyse doğrusal sürede çözülüyor. Düşük kaliteli mesh'lerde intrinsic Laplacian "çok (çok) daha sağlam" sonuç veriyor ve "mesh kalitesi çözüm kalitesini etkiler" — [Heat Method sayfası](https://www.cs.cmu.edu/~kmcrane/Projects/HeatMethod/) [doğrulandı].
- potpourri3d `MeshHeatMethodDistanceSolver(V, F, t_coef=1., use_robust=True)`, `compute_distance(v)` ve `compute_distance_multisource([...])` sağlıyor; tekrar çözümler kurulumdan sonra hızlı. README açıkça "çok kaba mesh'lerde yanlış sonuç verebilir, daha ince mesh kullanmayı düşünün" diyor. `MeshVectorHeatSolver.extend_scalar` en yakın jeodezik komşu interpolasyonu yapıyor; `cotan_laplacian(V, F, denom_eps)` da mevcut — [potpourri3d README](https://github.com/nmwsharp/potpourri3d) [doğrulandı]. Son sürüm 1.4.0 (25 Mart 2026), MIT — [PyPI](https://pypi.org/project/potpourri3d/) [doğrulandı].
- robust-laplacian intrinsic Delaunay üçgenlemesi üzerinden her zaman simetrik ve pozitif kenar ağırlıklı bir Laplacian kuruyor. Dejenere üçgenler için "intrinsic mollification" uyguluyor ve `L, M = robust_laplacian.mesh_laplacian(verts, faces)` döndürüyor (zayıf L ve lumped kütle M). 1.1.0 (25 Mart 2026), MIT — [robust-laplacians-py](https://github.com/nmwsharp/robust-laplacians-py) [doğrulandı].
- `scipy.interpolate.RBFInterpolator` varsayılan çekirdeği `thin_plate_spline` (r²·log r). `smoothing=0.0` veriyi tam interpole ediyor; thin_plate_spline için polinom derecesi en az 1 — [SciPy docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.RBFInterpolator.html) [doğrulandı].
- Rinoplastiye özgü literatür:
  - Liao ve ark. (Computer Animation and Virtual Worlds, 2010) BT'den gelen homojen olmayan malzemeyle hacimsel bir Laplacian deformasyonu kullanıyor ve arayüzü 2D eskiz konturlarıyla sürüyor — [zendy kaydı](https://zendy.io/title/10.1002/cav.347) [arama özeti; tam metin açılamadı].
  - Zhu (Atlantis Press, 2024) kozmetik cerrahi simülasyonunda Laplacian tabanlı ve gri tonlu doku tabanlı mesh deformasyonunu karşılaştıran bir derleme — [PDF](https://atlantis-press.com/article/126003414.pdf) [arama özeti].
- Ekibin önceki uygulaması (`01b968f:vision/nose/make_tools.py`) şu kurguyu kullanıyordu: ağırlıklar ortalama FLAME'de bir kez hesaplanıyor; "bölge ortasında 1, burun maskesinin sınırına doğru smoothstep ile 0"; genişlik araçlarında "vertex başına ±0,5 X, değer toplam genişlik değişimi". Sırt çapaları MediaPipe 168, 6, 197, 195, 5, 4; uç 4, subnazale 2, sol kanat tabanı 327. Sonuçlar `web/public/tools.json`'a yazılıyordu. Önceki `ToolsPanel.js` 40 adımlık bir geri alma yığını tutuyordu [yerel okuma, git geçmişi].

**(b) Bu oturumdaki prototip: kesinlik ve aralık uçları [yerel ölçüm]**

Kurulum şöyleydi: cotan Laplacian L, lumped kütle M ve bilaplacian `Q = L M⁻¹ L` numpy/scipy ile yazıldı; tüm kurulum 30 ms sürdü. Bölge yarıçapı kenar grafı üzerinde Dijkstra ile ölçüldü (jeodeziğin üst tahmini). Kısıtlar: çekirdekte w = 1, `d ≥ R_out` olan vertex'lerde w = 0, arada `Q w = 0` çözüldü. Ardından ağırlık simetrize edildi: `w ← (w + w[mirror]) / 2`.

- **Kemer (çapa 3521, sırt orta çizgisi, y = 5,6 mm; yön: o vertex normalinin sagital düzleme izdüşümü; R_out = 16 mm):** 37 serbest vertex vardı. s = −4 mm'de çapa −4,0000 mm, s = +2'de +2,0000 mm ilerledi ve hiçbir yüz ters dönmedi. En büyük yüz normali değişimi harmonik ağırlıkta 30,1°/12,8° iken biharmonik ağırlıkta 18,7°/8,6° kaldı. Biharmonik geçiş, sınırdaki C¹ sürekliliği sayesinde normal sıçramasını yaklaşık %40 azaltıyor.
- **Uç projeksiyonu (çapa 3564, +z; çekirdek ≤ 4 mm, R_out = 22 mm; w > 0,01 olan 145 vertex):** ±4 mm'de çapa tam ±4,0000 mm hareket etti, ters dönen yüz olmadı, normal değişimi en çok 17,7° oldu.
- **Uç rotasyonu (x ekseni etrafında, pivot subnazale vertex'i 3551, aynı ağırlık):** ölçülen uç açısı −15,000° ve +15,000° çıktı, ters dönen yüz olmadı. Uç ile pivot arası mesafe 19,4 mm.
- **Kanat tabanı genişliği (ayna çifti 2057/3092; her taraf ±s/2 boyunca x):** ölçülen genişlik değişimi −3,9999 ve +2,0000 mm oldu. Ters dönen yüz ve orta çizgiyi geçen vertex yok.
- **Doku gerilmesi vekili olarak yüz alanı oranı (aralık uçlarında):** kemer −4 mm'de 0,81–1,03, uç +4 mm'de 1,00–1,29, kanat tabanı −4 mm'de 0,87–1,16.
- **Simetrizasyon gerekiyor:** şablonun üçgenlemesi tam simetrik olmadığından simetrize edilmemiş ağırlıkta `|w − w[mirror]|` en çok 0,058 (harmonik) ile 0,077 (biharmonik) arasında çıktı.
- **Rotasyonu tek doğrusal morph ile yaklaşıklamak:** slider yarıdayken (7,5°) kesin rotasyona göre en büyük hata 0,185 mm (r = 19,4 mm). Pivot uzaklaştıkça hata r·(1 − cos 7,5°) ≈ 0,0086·r büyüyor.

Çekirdek kod (ekibin hızla yeniden yazabilmesi için; Dijkstra yerine potpourri3d heat method da kullanılabilir):
```python
# L: cotan (negatif yarı-belirli), M: lumped alan; Q = L M^-1 L
d = dijkstra(G, indices=anchors, min_only=True)          # mm, kenar grafı
one = d <= R_core; zero = d >= R_out; free = ~(one | zero)
w = np.zeros(n); w[one] = 1
w[free] = spsolve(Q[free][:, free], -Q[free][:, one] @ w[one])
w = np.clip(0.5 * (w + w[mirror]), 0, 1)                 # simetri + [0,1]
# sagital araç: X = V + s * w[:,None] * dir   (dir_x = 0)
# genişlik aracı: X[:,0] += (s/2) * w * sign(V[:,0] - c)
```

**(g) glTF morph target ve three.js gerçekleri**
- glTF 2.0.1'de morph sonucu `attributes.POSITION + Σ weights[k]·targets[k].POSITION` olarak hesaplanıyor; hedefler delta (yer değiştirme) taşıyor. `mesh.weights` tanımsızsa varsayılan ağırlıklar sıfır. POSITION accessor'ında `min/max` zorunlu. Spec "morph target sayısı sınırlı değildir" diyor, ama istemcilerin en az sekiz morph'lu attribute desteklemesi yeterli: daha fazlası varsa istemci "en yüksek ağırlıklı sekizini kullanmayı SEÇEBİLİR". İsimler için spec'te alan yok; araçlar fiilen `mesh.extras.targetNames` dizisini kullanıyor. Taban primitive'de normal yoksa istemci her morph için düz (flat) normal hesaplamak ZORUNDA — [glTF 2.0 spec §3.7.2.2](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html) [doğrulandı].
- three.js (son sürüm r187, 30 Ekim 2026) morph'ları her hedef için bir katmanı olan bir `DataArrayTexture` içine kodluyor. Bu yüzden WebGL2 renderer'da 8 hedef sınırı yok; sınır `maxTextureSize` ve dizi katmanı sayısı — [WebGLMorphtargets.js](https://github.com/mrdoob/three.js/blob/dev/src/renderers/webgl/WebGLMorphtargets.js), [releases](https://github.com/mrdoob/three.js/releases) [doğrulandı].
- three.js morph normallerini yalnız `geometry.morphAttributes.normal` tanımlıysa uyguluyor (`morphNormals: geometry.morphAttributes.normal !== undefined`). Tanımlı değilse ışıklandırma deformasyonu izlemiyor — [WebGLPrograms.js](https://github.com/mrdoob/three.js/blob/dev/src/renderers/webgl/WebGLPrograms.js) [doğrulandı].
- `BufferGeometry.morphAttributes` için docs şöyle diyor: "Geometri bir kez render edildikten sonra morph attribute verisi değiştirilemez; `dispose()` edip yeni geometri yaratmalısınız." `morphTargetsRelative = true` ise veri mutlak pozisyon değil göreli ofset sayılıyor; varsayılan `false` — [BufferGeometry docs](https://threejs.org/docs/pages/BufferGeometry.html) [doğrulandı].
- three.js `GLTFExporter` morph'ları dışa aktarıyor. `morphTargetsRelative` false ise hedeften tabanı çıkarıp glTF'in istediği göreli veriye çeviriyor, `mesh.extras.targetNames` yazıyor ve yalnız POSITION ile NORMAL morph'unu destekliyor ("Only POSITION and NORMAL morph are supported") — [GLTFExporter.js](https://github.com/mrdoob/three.js/blob/dev/examples/jsm/exporters/GLTFExporter.js) [doğrulandı].
- `BufferGeometryUtils` içinde `mergeVertices`, `computeMorphedAttributes` ve `toCreasedNormals` fonksiyonları var — [BufferGeometryUtils.js](https://github.com/mrdoob/three.js/blob/dev/examples/jsm/utils/BufferGeometryUtils.js) [doğrulandı, yalnız imzalar].

**(h) Açık kaynak kütüphaneler ve lisanslar (6 Ara 2026, GitHub API / PyPI)**
- **potpourri3d 1.4.0, MIT:** heat method, vector heat, cotan Laplacian — [repo](https://github.com/nmwsharp/potpourri3d) [doğrulandı].
- **robust-laplacian 1.1.0, MIT** — [repo](https://github.com/nmwsharp/robust-laplacians-py) [doğrulandı].
- **geometry-central, MIT** (potpourri3d'nin C++ çekirdeği) — [repo](https://github.com/nmwsharp/geometry-central) [doğrulandı].
- **trimesh 5.2.2 (22 Kasım 2026), MIT** — [repo](https://github.com/mikedh/trimesh) [doğrulandı].
- **Open3D 0.20.0 (16 Eylül 2026):** LICENSE dosyası MIT; GitHub API "NOASSERTION" gösteriyor — [LICENSE](https://github.com/isl-org/Open3D/blob/main/LICENSE) [doğrulandı].
- **three.js, MIT** — [repo](https://github.com/mrdoob/three.js) [doğrulandı].
- **glTF-Transform, MIT** — [repo](https://github.com/donmccurdy/glTF-Transform) [doğrulandı].
- **pygeodesic, MIT:** kesin jeodezik, Kirsanov — [repo](https://github.com/mhogg/pygeodesic) [doğrulandı].
- **libigl 2.6.3 (PyPI, 1 Eylül 2026):** site "öncelikle MPL2" diyor. `include/igl` kökündeki dosyalar yalnız MPL2. `include/igl/copyleft` (cgal, comiso, cork, tetgen) ise copyleft; tetgen örneğinde AGPLv3 kabul edilmesi gerekiyor. Repoda hem `LICENSE.MPL2` hem `LICENSE.GPL` bulunduğundan GitHub API hem libigl hem libigl-python-bindings için "GPL-3.0" raporluyor. Python API referansı `igl.copyleft`, `igl.copyleft.cgal` ve `igl.copyleft.tetgen` modüllerini listeliyor — [libigl lisans sayfası](https://libigl.github.io/license/), [repo](https://github.com/libigl/libigl) [doğrulandı].
- **PyMeshLab, GPL-3.0** — [repo](https://github.com/cnr-isti-vclab/PyMeshLab) [doğrulandı].
- **OpenSubdiv:** "Tomorrow Open Source Technology License 1.0". Apache 2.0'dan yalnız 6. bölümde (Trademarks) ayrılıyor — [LICENSE.txt](https://github.com/PixarAnimationStudios/OpenSubdiv) [doğrulandı].
- **SciPy, BSD-3** (çekirdek bağımlılık) — [SciPy docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.RBFInterpolator.html) [lisans adı genel bilgi; doğrulanmadı].

### Inferences
- **Önerilen mimari (en az sürede kesin sonuç):**
  1. Python tarafında (ya da build zamanında) şablon üzerinde her araç için şunlar hesaplanır: `wᵢ` (5023 uzunlukta, simetrik, [0,1] aralığında, çekirdekte 1), birim yön alanı `dᵢ` (sagital araçlarda sabit vektör ve `d_x = 0`; genişlik araçlarında `±½·e_x`), çapa ID'leri, ölçüm fonksiyonu ve kamera görünümü. Hepsi `tools.json`'a yazılır.
  2. Tarayıcıda her slider değişiminde `X = V0 + Σ sᵢ·wᵢ·dᵢ` hesaplanır. 5023×3×12 ≈ 180 bin çarpma-toplama yapar, ölçülmedi ama 1 ms'nin altında olmalı. Ardından rotasyon adımı ve dikiş-bilinçli normal hesabı gelir.
  3. Durum yalnız slider vektöründen ibarettir. Geri al, sıfırla ve JSON dışa aktarımı bu vektörün kopyalarıdır; çıktı `f(V0, s)` saf fonksiyonu olduğu için sürüklenme (drift) olmaz.
- **Doğrusal araçlarda slider kesinliği birleşimden bağımsızdır.** `∂X(aᵢ)/∂sᵢ = wᵢ(aᵢ)·dᵢ = dᵢ` olduğundan, diğer slider'lar ne olursa olsun i. slider'ı Δ kadar oynatmak çapayı tam Δ kadar dᵢ yönünde taşır. Toplamsal alanlar birbirleriyle değişmelidir (komütatif), sıra bağımlılığı yoktur. Kesinliği bozan tek şey, başka bir aracın aynı çapayı da hareket ettirmesidir; bu durumda "slider değeri = o aracın katkısı" olur, mutlak ölçüm başka araçlardan da etkilenir. Arayüzde slider değerini ve canlı ölçülen anatomik değeri ayrı göstermek dürüst olur.
- **Rotasyon doğrusal değildir; sabit bir sırada en son uygulanmalıdır.** Pivot deforme edilmiş mesh'teki pivot vertex'inden (ör. subnazale) alınır, böylece "θ derece döndü" kesin kalır. Öteleme ve rotasyonun destekleri örtüştüğünde sıra sonucu değiştirir: önce rotasyon sonra öteleme, tersinden farklı sonuç verir. Bu yüzden tek bir kanonik sıra seçilip JSON'a yazılmalı (önerilen: doğrusal toplam, sonra rotasyon, sonra sapma düzeltme).
- **Çalışma anında Laplacian/ARAP gereksiz.** Her aracın tek bir çapası ya da çapa çifti ve küçük genliği var (en fazla 5 mm; bölge yarıçapı 15–25 mm). Prototipte doğrusal alanlar aralık uçlarında hiç ters dönen yüz üretmedi. ARAP yalnız büyük rotasyonlu ve ayrıntı korumalı düzenlemede kazandırır; tarayıcıya taşınması (yerel SVD + her karede global çözüm) saatlerce iş demek. BBW'nin QP çözücüsü de tek tutamaçlı araçlarda değer katmaz: tek tutamaç için `[0,1]`'e kırpılmış biharmonik ya da smoothstep yeterli.
- **Geçiş seçimi:** Biharmonik ağırlık (Dirichlet: çekirdekte 1, dış iki halkada 0) sınırda C¹ geçiş verir ve kenar basamağını azaltır (ölçülen 18,7° ve 30,1°). Jeodezik mesafe üzerinde `smoothstep(R_out, R_core, d)` neredeyse aynı kalitededir ve tek satırlık koddur; ekibin önceki uygulaması bunu maske sınırına göre yapıyordu. Jeodezik için potpourri3d heat method MIT lisanslı ve hazır. Ancak FLAME burnunda kenarlar yaklaşık 3 mm olduğundan Dijkstra'nın fazla tahmini kabul edilebilir; yarıçap zaten tasarım parametresi.
- **RBF (thin-plate) tercih edilmemeli.** Yüzey jeodeziğini değil 3D Öklid mesafesini kullandığı için burun kanadı ile yanak gibi yüzey üzerinde uzak ama uzayda yakın bölgeleri birlikte sürükler. Çok çapalı serbest biçimli düzenlemede ise işe yarar.
- **Morph target'lar düzenleme için değil, dışa aktarım ve bonus için kullanılmalı.**
  - three.js'de morph normalleri olmazsa ışık değişmez. Morph normal deltaları da doğrusal yaklaşımdır.
  - Rotasyon doğrusal değildir.
  - Kişiye özgü alanlar ilk render'dan önce hazır olmak zorundadır (render sonrası morph verisi değişmez).
  - Bu yüzden düzenleme CPU'da doğrudan pozisyon güncellemesiyle yapılmalı. GLB içine istenirse her araç için iki hedef (`<tool>_neg` ve `<tool>_pos`, aralık ucundaki tam yer değiştirme; ağırlık `|s|/aralık_ucu` ∈ [0,1]) ve `extras.targetNames` konabilir. Rotasyon hedefi uç açısındaki kesin pozdan alınır; yarı yolda hata ≤ 0,19 mm olur (prototip). Negatif ağırlıklar spec'te yasak görünmese de görüntüleyicilerde garanti değil; ± çift hedef bu riski kaldırır.
  - Yarışma teslimi "düzenlenmemiş dokulu model + değişiklik JSON'u" olduğundan morph'lu GLB opsiyoneldir. JSON'a yazılacaklar: araç kimliği, birim, değer, çapa ID'leri, sıra ve araç sürümü.
- **Normal yeniden hesabı ve dikiş:** UV dikişinde ikiye bölünmüş vertex'lerde `computeVertexNormals` indeks başına biriktirdiği için dikişte ışık kırığı oluşur (çıkarım: yalnız imza okundu). `mergeVertices` de UV farklı olduğu için birleştirmez. Doğru yol, yüz normallerini 5023 topolojik vertex üzerinde biriktirip `flame_id` eşlemesiyle bölünmüş vertex'lere dağıtmaktır. Ekip bunu daha önce `82542cf` "dikişsiz normaller" commit'inde yapmıştı.

### Gaps
- JS tarafında güncelleme süresi ölçülmedi (yalnız tahmin). three.js'in WebGL2 dizi-doku katman sınırı (`MAX_ARRAY_TEXTURE_LAYERS`) kaynakta okunmadı; 12–24 hedef için sorun beklenmez ama doğrulanmadı.
- Botsch & Sorkine 2008 ve libigl Python eğitimi yalnız arama özeti düzeyinde. Liao 2010 ve Zhu 2024'ün tam metni açılamadı.
- glTF'te negatif morph ağırlığının şema düzeyinde serbest olup olmadığını ve yaygın görüntüleyicilerin bunu nasıl ele aldığını doğrulamadım.
- Heat method'un FLAME burnu (yaklaşık 3 mm kenar) üzerindeki doğruluğu ölçülmedi; prototipte Dijkstra kullanıldı.
- libigl pip tekerleğinin copyleft modülleri ikili olarak içerip içermediği belirsiz. Hackathon için libigl'e ihtiyaç yok (scipy yeterli), bu yüzden lisans riski kolayca önlenebilir.

## S2. 12 araç FLAME üzerinde nasıl parametreleştirilmeli (çapa, yön, geçiş bölgesi, simetri), nasıl otomatik doğrulanmalı ve ölçüm çizgileri nasıl hesaplanmalı?

### Takeaway
Her araç beş şeyle tanımlanmalı: (1) şablon vertex ID'si olarak sabit çapa ya da ayna çapa çifti, (2) FLAME kanonik uzayında (pozdan arındırılmış; x yan, y yukarı, z ileri) birim yön, (3) jeodezik çekirdek ve dış yarıçap, (4) referans kamera görünümü, (5) slider değerine birebir karşılık gelen bir ölçüm fonksiyonu (iki çapa arası mesafe, sagital izdüşüm ya da pivot etrafındaki açı). FLAME burun bölgesinde, yansıtma ve en yakın komşu ile kurulan ayna eşlemesi kusursuz bir involüsyon (379/379 vertex) ve 19 orta çizgi vertex'i var. Simetri bu sayede ucuz ve kesin. mm anlamının gerçek mm olması ise fit'in metrik ölçekte olmasına bağlı (iris 11,7 ± 0,5 mm).

### Cited Findings

**FLAME topolojisi ve burun bölgesi [yerel ölçüm]**
- `flame2023_Open.pkl`: 5023 vertex, 9976 yüz, birim metre; şablonda x yan, y yukarı, z ileri (burun ucu z = +75 mm). Anahtarlar: `f`, `v_template`, `shapedirs`, `posedirs`, `J_regressor`, `weights`, `kintree_table` vb.
- `FLAME_masks.pkl` bölgeleri ve vertex sayıları: nose 379, face 1787, lips 254, forehead 133, eye_region 751, left/right_eye_region 287'şer, left/right_eyeball 546'şar, left/right_ear 588'er, scalp 489, neck 253, boundary 114.
- Burun maskesi 718 yüz ve 1096 kenardan oluşuyor. Medyan kenar 3,12 mm (p10 1,45, p90 5,43, en büyük 7,10); bütün kafada medyan 3,24 mm. Maske kutusu 48,6 × 44,5 × 35,5 mm, yani maske yanaktan da biraz pay alıyor. Maskenin sınırında 38 vertex var.
- **Burunda hiç sınır kenarı yok:** burun delikleri açık delik değil, kapalı çukur (bütün mesh'te 62 sınır kenarı var, hiçbiri burunda değil). "Burun deliği çökmesi" bu yüzden delik kapanması olarak değil, kanat kenarının kolumellaya ya da yanağa katlanması olarak ortaya çıkar.
- Pronazale adayı (burun maskesinde en büyük z): vertex 3564 (x 0,6, y −10,2, z 75,1 mm). 5 mm içinde 7, 10 mm içinde 36 vertex var.
- Orta çizgi profil zinciri (|x − c| < 1,2 mm, nazyon tarafından subnazaleye): 3560, 3516, 3518, 3561, 3548, 3521, 3501, 3508, 3526, 3564, 3563, 3668, 3534, 3571, 3573, 3527, 3575, 3552, 3551. Yüz orta çizgisi yukarıda 3553, 3542, 3555, 3572, 3704… ile alında, aşağıda 3556, 3507, 3515, 3538, 3801… ile üst dudakta devam ediyor. Segment uzunlukları sırtta 3,8–5,2 mm, uçta 2,1–3,0 mm, kolumellada 0,9–2,4 mm.
- Şablonda alın–nazyon bölgesi neredeyse düz (y 34–54 mm arasında z 48–50 mm). Nazyonu "en küçük z" kuralıyla bulmak alına kayıyor (vertex 3704, y = 38). "Glabella–pronazale kirişine göre en derin nokta" kuralı ise 3560'ı veriyor (derinlik yaklaşık 7,8 mm; elle hesap). Subnazale adayı: kolumella ile dudak arasında en arkadaki nokta, 3515 (y −27,7, z 58,4).
- **Maske kenarı anatomik nokta değil:** maskede alar seviyede en büyük |x| kuralı 2061'i veriyor (x = 20 mm, z = 46). Bu muhtemelen alar oluk değil, maske kenarı. Kanat çapaları şablon üzerinde görsel olarak seçilmeli ya da önceki uygulamadaki MediaPipe gömmesinden alınmalı (`mediapipe_landmark_embedding.npz`; 327 sol kanat tabanı, 4 uç, 2 subnazale, 168 kök).
- **Ayna eşlemesi:** en iyi simetri düzlemi x = c ≈ +0,11 mm. Burun bölgesinde eşleme bire bir ve kusursuz bir involüsyon. Eşleme kalıntısı medyan 0,37 mm, en çok 1,18 mm; 19 vertex kendine eşleniyor (orta çizgi). Bütün kafada en yakın komşu eşlemesinin involüsyon oranı yalnız %80,6; kafanın tamamı için karşılıklı en yakın komşu ya da atama gerekir.
- **Şablonun kendisi hafif asimetrik:** sırt orta çizgisi x ≈ +0,4…+0,6 mm'de, kolumella x ≈ 0'da. Simetrize edilmemiş ağırlıklarda 0,06–0,08'lik asimetri bundan geliyor (S1/b).
- **Ekibin özel UV'si** (`flame_uv.npz`): 6438 UV vertex'i, `flame_id` eşlemesi; burunda 79 vertex birden fazla UV'ye sahip, yani burun bölgesinden UV dikişi geçiyor.

**Ölçek ve ölçüm tanımları (uygulama için)**
- MediaPipe Iris yazısı (Google Research, 6 Ağustos 2020): "yatay iris çapı geniş bir popülasyonda kabaca 11,7 ± 0,5 mm'de sabit". Bununla yapılan derinlik kestiriminde ortalama göreli hata %4,3 (std %2,4), gözlükle %4,8 — [Google Research blog](https://research.google/blog/mediapipe-iris-real-time-iris-tracking-depth-estimation/) [doğrulandı].
- Goode oranı: projeksiyon (alar oluk–burun ucu) / burun uzunluğu (nazyon–uç), ideal yaklaşık 0,55–0,60. Crumley–Lanser yöntemi: nazyon–uç uzunluğu, nazyon–alar oluk çizgisi ve alar oluktan uca dik çizginin 3:4:5 dik üçgeni oluşturması (projeksiyon 3, yükseklik 4, uzunluk 5) — [StatPearls](https://www.statpearls.com/point-of-care/28551) [arama özeti].
- Wong derlemesi iki farklı "Crumley" tanımı veriyor (hedefler 3,53 ve 4,23), yani tanım çelişkili. 2014 tarihli JAMA Facial Plastic Surgery çalışması "Crumley 1"i en çekici NTP yöntemi bulmuş — [PubMed 25074666](https://pubmed.ncbi.nlm.nih.gov/25074666/) [arama özeti].
- Arden ve ark. (OTO Open 2017) aşırı projeksiyonu Goode ≥ 0,61, düşük projeksiyonu ≤ 0,54 olarak tanımlıyor. Kolumella-labial açı "kolumellanın tabanında, üst dudak çizgisine komşu çizilen çizgiyle birleştiği yerde" ölçülüyor; aktarılan hedefler kadında 95–105°, erkekte 90–95° — [PMC6239157](https://pmc.ncbi.nlm.nih.gov/articles/PMC6239157) [doğrulandı].

### Inferences
- **Önerilen 12 araç tanımı.** Ortak kurallar: ID'ler şablon içindir ve kişiye özgü fit'te topoloji sabit olduğu için aynı kalır. Sagital araçlarda `d_x = 0`. Genişlik araçlarında yön `sign(x − c)·½·e_x`; değer toplam genişlik değişimidir. Yarıçaplar başlangıç önerisidir ve görsel ayar ister.
  1. **Kemer (−4/+2 mm, profil):** çapa 3521 (gerekirse 3548–3501 arası 2–3 vertex'lik sırt segmenti, çekirdek w = 1). Yön: nazyon–pronazale doğrusuna sagital düzlemde dik, dışa doğru (her vertex'in kendi normali değil, tek sabit vektör; böylece profil çizgisi düz kalır). Çekirdek ≈ 2–3 mm, dış ≈ 15 mm. Kök (3560) ve uç (3564) w ≈ 0 kalmalı. Ölçüm: çapanın bu doğruya göre işaretli mesafe değişimi.
  2. **Uç projeksiyonu (±4 mm, profil + alt):** çapa 3564, çekirdek 4 mm, dış yaklaşık 20–22 mm. Yön: Frankfort/kanonik yatay (+z) ya da Goode projeksiyon ekseni (alar oluktan uca). Ölçüm olarak Goode projeksiyonu seçilirse ikisi aynı eksen olur ve slider Goode'un payını tam s kadar değiştirir.
  3. **Uç rotasyonu (±15°, profil):** sagital eksen (x) etrafında harmanlanmış rotasyon. Pivot subnazale (≈ 3515/3551), w = 1 bölgesi uç lobülü artı kolumella, geçiş supratip/sırt ve kanatlarda. Bu seçimle kolumella çizgisi tam θ döner, dolayısıyla ölçülen nazolabiyal açı (kolumella teğeti ile üst dudak teğeti) tam θ kadar değişir. Bu, dereceyi klinik bir ölçüme bağlayan doğrulama kancasıdır. Pivot başka bir yerde (ör. alar oluk) seçilirse açı yine pivot etrafında kesindir ama nazolabiyal açıyla birebir örtüşmez. Pivot seçimi tasarım kararıdır.
  4. **Uç genişliği (−3/+1 mm, ön + alt):** uç tanımlayıcı nokta çifti (aday 1819 ve aynası; x ≈ ±4,7 mm, z 74). Her taraf s/2 hareket eder. Çekirdek yaklaşık 2 mm, dış yaklaşık 10 mm; orta çizgideki vertex'ler yanal hareket etmez. Ölçüm: iki çapa arası mesafe.
  5. **Kanat tabanı genişliği (−4/+2 mm, ön + alt):** alar oluk (subalare) çifti; prototipte 2057/3092, taban genişliği 35,2 mm. Her taraf s/2. Ölçüm: çift arası mesafe. Ek test: orta çizgiyi geçen vertex olmamalı.
  6. **Sırt genişliği (±2 mm, ön):** rinyon seviyesinde (y ≈ 5 ± 3 mm) sırtın yan eğimlerinde bir ayna çifti. Her taraf s/2; orta çizgi sabit, kök ve uçta w → 0.
  7. **Radiks (±3 mm):** çapa nazyon (3560 civarı), yön nazofrontal kavisin sagital normali; geçiş alına ve sırtın üst üçte birine.
  8. **Uzunluk (±5 mm):** uç lobülü ve kolumella w = 1 ile nazyon → pronazale doğrultusunda ötelenir; kök sabit, sırt boyunca doğrusal rampa. Ölçüm: nazyon–pronazale mesafesi. Bu araç tipin projeksiyon bileşenini de değiştirir; arayüzde açıkça belirtilmeli.
  9. **Kolumella görünümü (±3 mm):** kolumella orta çizgi vertex'leri (3534 → 3552) −y yönünde (aşağı); kanat kenarları w ≈ 0. Ölçüm: profilde kanat kenarı ile kolumella arasındaki dikey mesafe.
  10. **Alar flare (±2 mm):** alare çifti (kanadın en yanal noktası), her taraf s/2 boyunca x. Alar oluk w = 0 tutulur, böylece flare taban genişliğinden ayrışır.
  11. **Sapma düzeltme (%0–100):** her kişide yüz orta çizgisine (burun dışındaki orta çizgi vertex'leri) bir P düzlemi oturtulur. Simetrik hedef `Sym(V)ᵢ = Reflect_P(V_{mirror(i)})`, uygulama `V' = V + α·w_dev·(Sym(V) − V)`. α = 1'de çekirdek bölge tam simetrik olur; ölçülen sapma (orta çizgi vertex'lerinin P'ye uzaklığı) (1 − α) ile tam ölçeklenir. Bu araç diğerlerinden sonra uygulanmalı ve sırası JSON'a yazılmalı.
  12. **Supratip (±2 mm):** çapa 3526 (y −6,3), yön sagital normal, küçük çekirdek. Uç (3564) w'si 0'a yakın kalmalı, yoksa uç projeksiyonuyla karışır. _Güncelleme 2026-12-06: 3526 sabit uca 4 mm uzak olduğu için −2 mm'de profili 2 mm başına ~40° kırıyordu; çapa 3508'e (uca ~8 mm), r_out 22 mm'ye taşındı (T9: ≤20°/2 mm)._
- **Yön çerçevesi:** Tüm yönler pozdan arındırılmış FLAME kanonik uzayında tanımlanmalı ve deformasyon kanonik vertex'lere uygulanmalı, global poz en sona eklenmeli. Kişinin başı fotoğraftaki pozla eğikse "profil yönü" kaymaz.
- **Simetri:** Ayna eşlemesi şablonda bir kez hesaplanır ve burun bölgesinde kusursuz olduğu ölçüldü. Ağırlıklar `(w + w[mir]) / 2` ile simetrize edilir. Sagital araçlarda `d_x = 0` olduğu için orta çizgi düzlemde kalır. Genişlik araçlarında orta çizgi vertex'lerinin yanal yer değiştirmesi sıfırdır. Kişinin kendi asimetrisi korunur; sapma düzeltme ayrı bir araçtır.
- **Otomatik testler (pytest; Python ile JS aynı tools.json'u kullanır):**
  - **T1 kesinlik:** her araç min, max ve rastgele 5 değerde çalıştırılır; araca özgü ölçüm değişimi slider değerine eşit çıkmalı (|hata| < 1e-4 mm ya da 1e-3°).
  - **T2 birleşim:** rastgele slider vektörlerinde tek bir slider'ı Δ oynatınca o aracın çapası tam Δ kaymalı.
  - **T3 sıfır durumu:** tüm slider'lar 0 iken çıktı tabanla bit düzeyinde aynı olmalı. Geri al ve sıfırla da aynı sonucu vermeli.
  - **T4 simetri:** `max ‖Reflect(X[mir]) − X‖ ≤ taban asimetrisi + 1e-6`.
  - **T5 artefakt:** ters dönen yüz olmamalı (`n·n₀ > 0`), en büyük yüz normali değişimi < 35°, yüz alanı oranı [0,6; 1,6] aralığında, orta çizgiyi geçen vertex olmamalı, kanat kenarı ile kolumella arasındaki en küçük mesafe > 1 mm.
  - **T6 sınır:** dış halkada yer değiştirme tam 0, bir iç halkada < 0,05·|s|.
  - **T7 eşlik:** JS ile Python çıktısı rastgele vektörlerde 1e-5 içinde aynı olmalı (JSON fixture ile).
  - Test eşikleri benim önerim; kaynaklı değil.
- **Ölçüm çizgileri (arayüz):** Sabit ID'li landmark vertex'lerinden canlı hesaplanır.
  - Nazofrontal açı: nazyonda glabella→nazyon ile nazyon→pronazale (ya da sırt teğeti) arasındaki açı.
  - Nazolabiyal açı: subnazalede kolumella noktası ve labrale superius'a giden iki vektörün açısı.
  - Goode: (alar oluk→uç vektörünün yatay izdüşümü) / |nazyon − uç|.
  - Crumley: projeksiyon : yükseklik : uzunluk oranı (3:4:5 kontrolü).
  - Burun uzunluğu: |nazyon − pronazale|.
  - Değerler sagital düzleme (P) izdüşürülmüş 2D profilde hesaplanırsa jüri profil görünümünde çizgiyle örtüşür.
- **mm'nin gerçek mm olması:** Araç alanları kanonik metrik uzayda tanımlı. Fit'in ölçeği fotoğraftan belirsizse slider "3 mm" dediğinde gerçek yüzde %5–10 sapma olabilir. İris çapıyla ölçek kalibrasyonu (11,7 mm) ya da FLAME'in metrik şekil uzayına güvenmek gerekir; hangisinin seçildiği sunumda sınır olarak söylenmeli.

### Gaps
- Anatomik nokta seçimleri (alar oluk, alare, uç tanımlayıcı noktalar, rinyon) yalnız şablon üzerinde kaba geometrik kurallarla ve kısmen önceki uygulamanın MediaPipe ID'leriyle önerildi; görsel olarak doğrulanmadı. Kanat çapası adayı 2061 maske kenarında çıktı. Anatomi araştırmacısının tanımlarıyla karşılaştırılmalı.
- Nazofrontal açının birincil tanımını bu oturumda açamadım. Goode ve Crumley tanımları arama özeti düzeyinde ve Crumley için kaynaklar çelişkili.
- Ticari simülatörlerin uç rotasyonunda pivot olarak neyi kullandığına dair birincil kaynak bulamadım; pivot seçimi tasarım kararı olarak kalıyor.
- Kişiye özgü fit edilmiş mesh'lerde nazyon ve subnazale tespit kurallarının kararlılığı test edilmedi.

## S3. Burun bölgesini (ya da kafayı) alt bölümlemek değer mi; doku ve araçlar bozulmadan nasıl yapılır?

### Takeaway
Saatlerle sınırlı bir hackathonda geometri ve araçlar için değmez. FLAME burnunda kenarlar yaklaşık 3 mm ve prototipteki araçlar bu çözünürlükte pürüzsüz ve kesin çalıştı. Görünen tek kusur, profil silüetinde uç çevresindeki çokgen kırıklığı (segmentler arası dönüş açısı 20°'ye kadar). Yapılacaksa yalnız görüntü için ve bütün kafada tek seviye yapılmalı: fit, araçlar ve ölçümler 5023 vertex'te kalır; konumlar sabit seyrek bir S matrisiyle (Loop), UV'ler doğrusal olarak alt bölümlenir. Loop'un uç noktasını yaklaşık 0,43 mm geri çektiği unutulmamalı. Ölçümler taban mesh'te yapılmalı.

### Cited Findings
- **[yerel ölçüm] Profil kırıklığı:** orta çizgide ardışık segmentler arası dönüş açıları nazyondan subnazaleye 0,1, 1,0, 1,1, 2,7, 0,6, 1,0, 9,5, 20,3, 20,5, 18,6, 11,2, 10,9, 13,3, 6,9, 3,0, 10,2, 20,4°. Kırıklık, supratip, uç ve kolumella bölgesinde toplanıyor.
- **[yerel ölçüm] trimesh Loop alt bölümleme (bütün kafa):**
  - 1 seviye: 20 018 vertex, 39 904 yüz, 46 ms. Orijinal burun vertex'lerinin yer değiştirmesi medyan 0,26 mm, en çok 0,90 mm. Uç (3564) 0,50 mm kayıyor (dz = −0,43 mm).
  - 2 seviye: 79 936 vertex, 159 616 yüz; uç dz = −0,53 mm.
  - Loop yaklaşık (approximating) bir şema olduğu için fit edilmiş profili ve projeksiyon ölçümünü yarım milimetre kadar değiştiriyor.
- **[yerel ölçüm] Yalnız burun yüzlerini orta nokta yöntemiyle bölmek:** trimesh `subdivide(face_index=…)` ile 6119 vertex ve 12 130 yüz çıkıyor. Sınır kenarı sayısı 62'den 176'ya çıkıyor, yani 114 yeni çatlak ya da T-kavşağı kenarı oluşuyor.
- **trimesh kaynağı:** `remesh.subdivide` dokümantasyonu "`face_index` verilirse yalnız o yüzler bölünür, komşular değişmez ve mesh artık su geçirmez olmaz" diyor. `vertex_attributes` (ör. UV) orta noktada doğrusal interpole ediliyor. `Trimesh.subdivide_loop` ise `Trimesh(vertices=new_vertices, faces=new_faces)` döndürüyor; UV ve görsel bilgi taşınmıyor. `remesh.subdivide_loop` iç kenarlarda 3:1 ağırlık kullanıyor, sınırda orta nokta alıyor — [trimesh/remesh.py](https://github.com/mikedh/trimesh/blob/main/trimesh/remesh.py), [trimesh/base.py](https://github.com/mikedh/trimesh/blob/main/trimesh/base.py) [doğrulandı].
- **OpenSubdiv face-varying (UV) kuralları:** `FVAR_LINEAR_NONE` "mesh'in pürüzsüz olduğu her yerde pürüzsüz", `FVAR_LINEAR_BOUNDARIES` "tüm sınır kenarları ve köşelerde doğrusal", `FVAR_LINEAR_ALL` "her yerde doğrusal". Bu kurallar "face-varying veriyi vertex'lerinkinden daha pürüzsüz yapamaz". Loop yalnız tamamen üçgen mesh'lerde kullanılabiliyor — [OpenSubdiv subdivision_surfaces.rst](https://github.com/PixarAnimationStudios/OpenSubdiv) [doğrulandı].
- **√3 alt bölümleme** (Kobbelt, SIGGRAPH 2000) her adımda üçgen sayısını 3 katına çıkarıyor. Bölme işlemi komşu yüzlere dokunmadığından, farklı seviyeler arasında geçici çatlak onarımı gerektirmeden yerel uyarlamalı inceltmeye uygun — [RWTH yayını](https://www.graphics.rwth-aachen.de/publication/03138), [vr.rwth-aachen.de](https://vr.rwth-aachen.de/publication/03138/) [arama özeti].
- **FLAME uyumlu daha yüksek çözünürlüklü topolojiler (hepsi topluluk eseri ve alt bölümlemeye dayalı):**
  - Neural Head Avatars: dörtlü alt bölümleme, alt boyun yüzleri silinip ağız boşluğu kapatılarak 5023 → 16 227 vertex — [arXiv 2112.01554](https://arxiv.org/pdf/2112.01554) [arama özeti].
  - HeadCraft: "yüksek derecede alt bölümlenmiş FLAME şablonu"nu serbest yer değiştirmelerle NPHM taramalarına oturtup ofsetleri UV'ye pişiriyor; ofsetler "alt bölümlenerek herhangi bir FLAME şablonuna uygulanabilir" — [arXiv 2312.14140](https://arxiv.org/html/2312.14140v2) [arama özeti].
  - LAM: Gaussian başlatmak için FLAME'e iki tur alt bölümleme, varsayılan 81 424 nokta — [arXiv 2502.17796](https://arxiv.org/pdf/2502.17796) [arama özeti]. Benim iki tur Loop ölçümüm 79 936 vertex verdi; fark muhtemelen ek geometriden (dişler vb.) geliyor, doğrulanmadı.
  - ProgressiveAvatars: tekdüze yerine uyarlamalı örtük alt bölümleme — [arXiv 2603.16447](https://arxiv.org/html/2603.16447v1) [arama özeti].
  - Resmî FLAME'in daha yüksek çözünürlüklü bir topolojisini bulmadım.

### Inferences
- **Neden değmez:** Araçların geçiş bölgeleri 10–22 mm, burundaki kenar ise yaklaşık 3 mm; her geçiş 3–7 halka içeriyor. Prototipte en büyük normal değişimi 18,7° ve hiç ters dönen yüz yoktu. Jürinin "geçiş yumuşak mı" sorusu esas olarak geçiş fonksiyonunun sürekliliğine bağlı, vertex yoğunluğuna değil. Ön ve alt görünümde pürüzsüz vertex normalleri kırıklığı gizler. Kırıklık yalnız ±90° profilde, uç silüetinde görünür. A3 (profil) puanını bu etkiler, ama asıl belirleyen fit'in doğruluğu.
- **Yapılacaksa (yaklaşık 1–2 saat), kırılmadan yapmanın yolu:**
  1. Alt bölümleme bütün kafaya uygulanır (seçici bölmede 114 T-kavşağı çıkıyor; kırmızı-yeşil kapatma ya da √3 uyarlamalı yöntem ek iş).
  2. Konumlar dikişsiz 5023 vertex'lik topolojik mesh üzerinde Loop ile hesaplanır: `X_sub = S·X`, burada S sabit ve seyrek (yaklaşık 20k × 5k). S'nin satır toplamı 1.
  3. UV'ler aynı yüz yapısı üzerinde, dikiş-bilinçli "corner/face-varying" mesh'te doğrusal orta noktayla bölünür (OpenSubdiv'deki `FVAR_LINEAR_ALL` karşılığı). Doku görüntüsü yeniden pişirilmez: yeni UV'ler eski üçgenlerin doğrusal interpolasyonu olduğu için aynı texel'lere bakar. Loop'un vertex'leri en çok 0,9 mm kaydırması, dokunun en fazla o kadar "kaymasına" yol açar.
  4. Araçlar taban mesh'te uygulanır ve sonuç S ile yukarı taşınır. S doğrusal ve satır toplamı 1 olduğundan, aracın çekirdeği (w = 1) çapanın 1 halkasını (2 seviyede 2 halkasını) kapsıyorsa alt bölümlenmiş mesh'teki çapa da tam s kadar hareket eder. Yalnız uç noktanın kendisi Loop yüzünden 0,43 mm geride görünür; ölçüm çizgileri taban mesh'ten çizilmeli ya da tutarlılık için her ikisi de S ile çizilmeli.
  5. Fit ve doku pişirme 5023 vertex'te kalır; alt bölümleme yalnız render adımıdır. JS'de her slider değişiminde 20k vertex için `S·X` (seyrek, yaklaşık 200k işlem) ve normal hesabı yine 1–2 ms'de biter (tahmin).
  - Daha ucuz bir alternatif: profil görünümünde yalnız silüet çizgisini (orta çizgi zinciri) Catmull-Rom ile yumuşatıp ölçüm katmanına çizmek. Mesh değişmez; yalnız ölçüm çizgisi pürüzsüz görünür.
- **Ayrıntı için doğru yol topoloji değil:** Yüksek frekanslı ayrıntı (gözenek, alar oluk keskinliği) gerekiyorsa normal ya da yer değiştirme haritası FLAME'e dokunmadan daha uygun. DECA'nın UV detay yer değiştirme haritası bu yaklaşımın bilinen örneği (bu oturumda doğrulanmadı). Fotoğraftan bunu güvenilir çıkarmak hackathon kapsamı dışında.
- **Alt bölümlemenin fit'e etkisi:** Fit 5023 vertex'te yapılıp sonra Loop uygulanırsa burun ucu yaklaşık 0,4–0,5 mm geri çekilir ve profil hafifçe "yumuşar". Bunu önlemenin yolları: interpolating bir şema (modified butterfly; trimesh'te yok, doğrulanmadı), ya da fit kaybını `S·X` üzerinden hesaplamak (fit'i alt bölümlenmiş yüzeye yapmak). İkincisi fit kodunda değişiklik demek.

### Gaps
- Alt bölümlemenin jüri gözüyle profil görünümündeki etkisini render ederek görsel olarak değerlendirmedim; yalnız açısal kırıklık ve uç kayması ölçüldü.
- three.js için hazır bir Loop alt bölümleme eklentisi ve lisansı bu oturumda doğrulanmadı. Python'da trimesh Loop UV taşımıyor; S matrisinin dikiş-bilinçli UV ile kurulması kendi kodumuzu gerektiriyor (süre tahmini doğrulanmadı).
- NHA, HeadCraft, LAM ve ProgressiveAvatars ayrıntıları arama özeti düzeyinde; bu topolojilerin indirilebilir ve ticari kullanıma uygun dosya olarak sunulup sunulmadığı kontrol edilmedi.
- DECA'nın yer değiştirme haritası yaklaşımı ve lisansı bu oturumda açılmadı.
