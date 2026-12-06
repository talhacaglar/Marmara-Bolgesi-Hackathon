# Karar ve Kapsam Sözleşmesi

Bu dosya **ekibin sözleşmesidir**. Kapsamı değiştirmek için ekipçe kısa bir senkronda karar verilir;
tek kişi kapsamı genişletmez. Gerekçeler ve seçenekler: [araştırma raporu](<reports/Fotoğraftan 3D kafa yaklaşım seçenekleri.md>).

## Seçilen fikir

**Ad:** Fotoğraftan 3D Burun Simülasyonu (Pro Sicht yarışma konusu)
**Tek cümle:** Telefonla çekilmiş birkaç fotoğraftan kişinin kendi burnunu taşıyan dokulu bir 3D kafa çıkarıp
burnu milimetre ve derece cinsinden düzenleten, öncesini sonrasıyla aynı kameradan karşılaştıran yerel bir uygulama.
**Kimin problemi:** Burun estetiği düşünen hasta ve hekimi; sonucu ameliyattan önce 3D ve her açıdan görmek istiyorlar.
**Wow anı:** Kişinin profil fotoğrafının üstüne bindirilen modelde burnun birebir oturması, ardından aynı profilden kemerin kaydırıcıyla alçaltılması.
**Neden bu yol:** Jürinin baktığı iki şeyi (±90° burun profili ve fotoğrafa benzeyen doku) büyük modeller değil,
doğru kameralar ve profil silüeti belirliyor. Lisansı temiz taban hat saniyeler sürüyor; fazladan süre güvenceye harcanıyor.

## Kesin yapacağız (MVP)

- [ ] Kişi 1 için her durumda dokulu, kişiye özgü kafa (S1 + S6 + S9, L0–L4 merdiveniyle)
- [ ] 6 temel burun aracı, slider değeri modeldeki gerçek değişiklik (S12)
- [ ] Altı görünümde yan yana + perde karşılaştırma, araca göre kamera, sıfırla/geri al, GLB + JSON dışa aktarma (S14)

## Zaman kalırsa

Sadece MVP demoda uçtan uca çalıştıktan sonra, sırayla.

1. S8 video kareleri (+5 bonus)
2. 6 ek araç
3. Ölçüm çizgileri, fark haritası, pafta
4. "Fotoğrafla doğrula" görünümü
5. S7 DAViD normalleri
6. Saç kabuğu geometrisi
7. S13 düzenlenmiş GLB dışa aktarımı

## Yapmayacağız

Bilerek dışarıda bıraktıklarımız. Gece 3'te "şunu da ekleyelim mi" diyene bu listeyi gösterin.

- Kullanıcı hesabı, bulut, Colab: fotoğraflar makineden çıkmaz (S17)
- Pixel3DMM, VGGT tabanlı fit, tek görüntü regresörleri, Gaussian ya da üretken kafalar (S3, S4, S5)
- Nöral doku tamamlama ve yüz restorasyonu: OpenDelight, FreeUV, FFHQ-UV, GFPGAN, CodeFormer (S10)
- Tel tel saç modelleme
- React / model-viewer / WebGPU (S15)
- Model eğitmek

## Teknik kararlar

| Konu | Karar | Neden |
|---|---|---|
| Frontend | Düz three.js r187, WebGL2, ES modülleri, bağımlılıklar yerelde (S14) | Tek renderer'la scissor; az hareketli parça; Wi-Fi'siz çalışır |
| Backend | Yerel FastAPI, aynı kökenden statik servis (S16) | HEIC/EXIF/video Python'da; fotoğraflar yerelde kalır |
| Veri / DB | Dosya sistemi: `jobs/<id>/` | Gerek yok |
| AI / model | MediaPipe + FLAME 2023 Open fit (S1), profil silüeti (S6); RealDenseFace (S2) 04.30 kapısıyla | Kişiye özgü burun, temiz lisans, saniyeler |
| Doku | `flame_uv.npz` üzerinde klasik çok görüşlü izdüşüm, ışık dokuda (S9) | Kimlik fotoğrafın kendi piksellerinde; nvdiffrast yok |
| Araçlar | Şablonda önceden hesaplanmış simetrik alanlar, tarayıcıda CPU'da (S12) | Slider = gerçek mm; testle kanıtlanır |
| Deploy / demo ortamı | İki RTX 4060: A kalite modu, B güvenli mod; Kişi 1 ikisinde aynı anda (S18) | Kişi 1 güvencesi |

## Karar günlüğü

Sonradan verilen önemli kararlar (saat, karar, kim).

- 6 Ara 02.45 — Proje sıfırdan `hackathon_2` reposunda; eski repo kullanılmıyor. (Talha)
- 6 Ara 02.45 — Hız bonusu öncelik değil; kalite önce, kişi başı ~5 dk bütçe, sınır 10 dk kapısı. (Talha)
- 6 Ara 02.45 — K1–K8 araştırma raporundaki gibi kabul edildi; roller: G Talha, D Abdulsamet, Ö Musa, A Enes. (Talha)
- 6 Ara 02.45 — Talha'nın geometri görevi Antigravity CLI'a (Gemini 4 Neon XHigh) devredildi, Claude denetliyor. (Talha)
- 6 Ara 05.10 — Kalite turu: karartı/binme ölçüldü (B1–B5), P1–P7 paketleri dağıtıldı (doku Abdulsamet, yüz ovali Talha, kabul testi Enes, görüntüleyici ışığı Musa); her paket `tools/kalite_tani.py` eşikleriyle kabul edilir. Gönüllü görselleri hiçbir AI aracına/buluta verilmez; AI yalnız kod ve metrik görür. (Talha)
- 6 Ara 06.15 — P2 yüz ovali ağırlığı 0.2, tüm görüşlerde (0.3/0.5/1 ve agy'nin "yalnız ön" önerisi altı kişide ölçüldü; yalnız ön 45° binme kazancını kaybettiriyor). agy'nin ifade sızıntısı ve görüntü kenarı bulguları düzeltildi. (Talha)
- 6 Ara 07.00 — Musa'nın MoGe dalı (MoGe-2 yoğun iyileştirme, saç kabuğu, profil kulak hizası) temel alındı; takımın doku paketleri (P1–P5) ve P2 bununla `talha/moge-p2` dalında birleşti. MoGe-2 yeni bir model olduğu için README lisans tablosuna girer; saç kabuğu "Zaman kalırsa" listesinden öne alındı. (Talha)
- 6 Ara 07.35 — Yoğun iyileştirme: ±90° profil oyması yüz/çene noktalarını yalnız ön foto "çene aşağıda" derse yukarı çeker (C çenesi −10.3→−6.7 mm, D −5.9→−5.4); yüz noktaları ten+saç sınırına çekilir (45° çene-arka plan altı kişide ≤%1.8). Doku: görünmeyen kulak texel'i rengini 3B'de en yakın fotoğraflı yüzeyden alır (düz ten yaması %20–26→%8–19); göz küresi 2 mm derinlik testiyle boyanır (kapak altına fotoğraftaki kapak çizgisi düşmüyor). (Talha)
- 6 Ara 08.30 — F'nin çene farkı (−12 mm) çene kemiği değil çene altı dolgunluğu: MediaPipe çene noktası modelin 7 mm üstünde, profilde modelin kaçırdığı derinin yarısı çenenin 40 mm altına kadar. Profilde çene altını fotoğraf siluetine çeken bir doldurma terimi F'yi −8 mm'ye getirdi ama yeni yüzey gölgeyi alıp P3'ü E ve F'de %29–40'a çıkardı (P3 aydınlatması bunu kurtarmadı); alınmadı. (Talha)
