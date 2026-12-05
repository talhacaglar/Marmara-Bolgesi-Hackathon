# Kafa kalitesi ölçümü (K0)

1. Çalıştır (repo kökünden): `python -m vision.eval.diag data/talha data/eval/<ad>` → `report.json`, `front/right/left.jpg` (7'li pano), `texture.png`.
2. Önce/sonra: `--compare data/eval/baseline/report.json` ekle → `compare.md` (✅ iyileşti, ❌ kötüleşti, `=` |Δ| ≤ 0,05). PR'a bu tabloyu koy; kabul: ❌ yok.
3. Yeni metrikler (görünüm başına): `cene_bandi_dE_p95` (çene hattı ±12 px, model–foto), `boyun_yanak_dE` (model içi), `boyun_dE_model_foto`, `kulak_gri_orani`, `kulak_yanak_dE`, `dis_hat.{yanak,cene}` (foto yüz ovali → model FLAME `face` bölgesi sınırı, px ve mm); `seconds_fit/nose/texture/total`.
4. Süreler makine yüküne bağlı: başka hat/oturum çalışırken ölçme; kıyas için aynı makinede boşta koş.
5. Baseline (main 45220ed, Talha seti): `data/eval/baseline/` (git dışı). `data/enes` aynı fotoğraflar; ikinci kişi seti yok.
