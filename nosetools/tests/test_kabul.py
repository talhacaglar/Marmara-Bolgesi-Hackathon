"""P6: tools/kabul.py eşik mantığı, metrics.json / ozet.json biçiminde sahte sayılarla."""

from __future__ import annotations

import importlib.util
import json
import tempfile
from pathlib import Path

_KABUL = Path(__file__).resolve().parents[2] / "tools" / "kabul.py"


def _load():
    spec = importlib.util.spec_from_file_location("kabul", _KABUL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Temel (main c4c4418 düzeyinde kötü sayılar) ve düzeltilmiş kişi; metrics.json'daki `ana_sayilar` biçimi.
KOTU = {"ana_sayilar": {
    "boyun_koyu_%": 61.2, "cene_alt_yuzey_koyu_%": 40.0, "cene_ucu_mm": -9.5, "alt_yuz_genislik_mm": 25.0,
    "cene_45_arka_plan_%": 7.0, "cene_45_izdusum_farki": 16.0, "kulak_on_izdusum_farki": 35.0, "kulak_fotosuz_%": 40.0,
}}
IYI = {"ana_sayilar": {
    "boyun_koyu_%": 8.0, "cene_alt_yuzey_koyu_%": 25.0, "cene_ucu_mm": -2.9, "alt_yuz_genislik_mm": 5.0,
    "cene_45_arka_plan_%": 1.0, "cene_45_izdusum_farki": 12.0, "kulak_on_izdusum_farki": 29.0, "kulak_fotosuz_%": 40.0,
}}


def test_p6_kabul_esikleri() -> None:
    k = _load()
    # Eşikler GOREVLER.md → Kalite turu "Kabul" satırlarıyla aynı.
    assert k.ESIKLER["boyun_koyu_%"][0] == 10 and k.ESIKLER["cene_alt_yuzey_koyu_%"][0] == 25
    assert k.ESIKLER["cene_ucu_mm"][:2] == (3, True) and k.ESIKLER["alt_yuz_genislik_mm"][:2] == (5, True)
    assert k.ESIKLER["cene_45_arka_plan_%"][0] == 3 and k.GORELI["cene_45_izdusum_farki"][0] == 0.25
    assert "kulak_fotosuz_%" not in k.OLCUTLER

    # Kötü kişi: mutlak ölçütlerin hepsi FAIL; temel yoksa göreliler "temel yok", FAIL değil.
    r = k.degerlendir(KOTU["ana_sayilar"])
    o = r["olcutler"]
    assert all(o[m]["sonuc"] == "FAIL" for m in k.ESIKLER), o
    assert all(o[m]["sonuc"] == "temel yok" for m in k.GORELI), o
    assert r["genel"] == "FAIL"

    # Düzeltilmiş kişi, sınırda değerler dahil (25.0, 5.0, −2.9 → |x|) PASS; göreli düşüşler temele göre.
    r = k.degerlendir(IYI["ana_sayilar"], KOTU["ana_sayilar"])
    o = r["olcutler"]
    assert all(v["sonuc"] == "PASS" for v in o.values()), o
    assert r["genel"] == "PASS"
    assert o["cene_45_izdusum_farki"]["hedef"] == 12.0 and o["kulak_on_izdusum_farki"]["hedef"] == 29.75

    # Temel yoksa mutlaklar geçse de genel PASS değil YOK: göreli ölçüt uygulanmadan kabul verilmez.
    assert k.degerlendir(IYI["ana_sayilar"])["genel"] == "YOK"

    # İş adı eşleşmesi: GOREVLER komutu diag_kisiA üretir, temel dosyası diag_kisi_a diyebilir.
    assert k.anahtar("diag_kisiA") == k.anahtar("diag_kisi_a") == k.anahtar("DIAG-KISI-A")

    # Negatif sapma mutlak değerle, yetersiz göreli düşüş FAIL, eksik ölçüt YOK.
    a = dict(IYI["ana_sayilar"], cene_ucu_mm=-3.5, cene_45_izdusum_farki=12.1)
    a["alt_yuz_genislik_mm"] = None
    o = k.degerlendir(a, KOTU["ana_sayilar"])["olcutler"]
    assert o["cene_ucu_mm"]["sonuc"] == "FAIL" and o["cene_45_izdusum_farki"]["sonuc"] == "FAIL"
    assert o["alt_yuz_genislik_mm"]["sonuc"] == "YOK"
    b = dict(IYI["ana_sayilar"], alt_yuz_genislik_mm=None)
    assert k.degerlendir(b, KOTU["ana_sayilar"])["genel"] == "YOK"

    # Dosya yolu: ozet.json biçiminde temel ve ölçüm, CLI tablo + çıkış kodu.
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "temel.json").write_text(json.dumps({"diag_x": KOTU, "diag_y": KOTU["ana_sayilar"]}), encoding="utf-8")
        temel = k.temel_yukle(td / "temel.json")
        assert temel["diagx"] == temel["diagy"] == KOTU["ana_sayilar"]
        assert k.temel_yukle(td / "yok.json") == {}
        (td / "ozet.json").write_text(json.dumps({"diag_x": IYI, "diag_y": KOTU}), encoding="utf-8")
        assert k.main([str(td / "ozet.json"), "--temel", str(td / "temel.json")]) == 1
        (td / "iyi.json").write_text(json.dumps({"diag_x": IYI}), encoding="utf-8")
        assert k.main([str(td / "iyi.json"), "--temel", str(td / "temel.json")]) == 0
        # Adı farklı yazılmış iş temelini yine bulur (DIAG-X ↔ diag_x).
        (td / "iyi2.json").write_text(json.dumps({"DIAG-X": IYI}), encoding="utf-8")
        assert k.main([str(td / "iyi2.json"), "--temel", str(td / "temel.json")]) == 0
        # Temel yoksa 2 (eksik), boş özet 2.
        assert k.main([str(td / "iyi.json"), "--temel", str(td / "yok.json")]) == 2
        (td / "bos.json").write_text("{}", encoding="utf-8")
        assert k.main([str(td / "bos.json"), "--temel", str(td / "temel.json")]) == 2
        txt = k.tablo({"diag_x": k.degerlendir(IYI["ana_sayilar"], KOTU["ana_sayilar"])})
        assert "diag_x" in txt and "GENEL" in txt and "FAIL" not in txt and txt.count("PASS") == 8
