#!/usr/bin/env python3
"""P6 kabul testi: kalite_tani `ana_sayilar` değerlerine PASS/FAIL eşikleri (GOREVLER.md → Kalite turu).

Kullanım (repo kökünden):
  python tools/kalite_tani.py [işler...] [--temel tools/kalite_temel.json]   # ölçer, tabloyu da basar
  python tools/kabul.py [jobs/kanit/ozet.json] [--temel tools/kalite_temel.json]  # ölçmeden yalnız tablo
--temel verilmezse tools/kalite_temel.json (main c4c4418 temel sayıları) kullanılır; dosya yoksa
göreli ölçütler "temel yok" olur: FAIL sayılmaz ama genel sonuç PASS da olmaz (YOK).
İş adları temelle büyük/küçük harf ve "_"/"-" yok sayılarak eşleşir (diag_kisiA = diag_kisi_a).
Çıkış kodu: herhangi bir kişide FAIL → 1, FAIL yok ama eksik ölçüt/temel ya da boş özet → 2, hepsi PASS → 0.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
VARSAYILAN_OZET = REPO / "jobs" / "kanit" / "ozet.json"
VARSAYILAN_TEMEL = REPO / "tools" / "kalite_temel.json"

# Mutlak eşikler — paket sahipleri buradan bakar. ölçüt: (üst sınır, mutlak değeri mi alınır, paket).
# Değer (ya da |değer|) ≤ sınır ise PASS.
ESIKLER = {
    "boyun_koyu_%": (10.0, False, "P1"),
    "cene_alt_yuzey_koyu_%": (25.0, False, "P3"),
    "cene_ucu_mm": (3.0, True, "P2"),
    "alt_yuz_genislik_mm": (5.0, True, "P2"),
    "cene_45_arka_plan_%": (3.0, False, "P2"),
}
# Göreli eşikler: ölçüt: (temele göre en az düşüş oranı, paket). Değer ≤ temel·(1−oran) ise PASS.
GORELI = {
    "cene_45_izdusum_farki": (0.25, "P2"),
    "kulak_on_izdusum_farki": (0.15, "P4"),  # "belirgin düşer" = en az %15 (varsayım; P4 sahibi değiştirebilir)
}
OLCUTLER = list(ESIKLER) + list(GORELI)


def esik_metni(k):
    if k in ESIKLER:
        sinir, mutlak, paket = ESIKLER[k]
        return f"{paket} {'|x|' if mutlak else 'x'}<={sinir:g}"
    oran, paket = GORELI[k]
    return f"{paket} temel-%{oran * 100:.0f}"


def degerlendir(ana, temel_ana=None):
    """ana: bir kişinin `ana_sayilar` sözlüğü. temel_ana: aynı kişinin temel `ana_sayilar`ı ya da None."""
    temel_ana = temel_ana or {}
    olc = {}
    for k, (sinir, mutlak, paket) in ESIKLER.items():
        v = ana.get(k)
        if v is None:
            olc[k] = {"deger": None, "esik": esik_metni(k), "paket": paket, "sonuc": "YOK"}
            continue
        x = abs(v) if mutlak else v
        olc[k] = {"deger": v, "esik": esik_metni(k), "paket": paket, "sonuc": "PASS" if x <= sinir else "FAIL"}
    for k, (oran, paket) in GORELI.items():
        v, t = ana.get(k), temel_ana.get(k)
        r = {"deger": v, "temel": t, "esik": esik_metni(k), "paket": paket}
        if v is None:
            r["sonuc"] = "YOK"
        elif t is None:
            r["sonuc"] = "temel yok"
        else:
            r["hedef"] = round(t * (1 - oran), 2)
            r["sonuc"] = "PASS" if v <= r["hedef"] else "FAIL"
        olc[k] = r
    sonuclar = [r["sonuc"] for r in olc.values()]
    # "temel yok" FAIL değildir ama kabul de değildir: göreli ölçüt uygulanmadan paket PASS sayılmaz.
    genel = "FAIL" if "FAIL" in sonuclar else ("PASS" if all(x == "PASS" for x in sonuclar) else "YOK")
    return {"olcutler": olc, "genel": genel}


def anahtar(ad):
    """İş adını eşleştirme için normalleştirir: diag_kisiA, diag_kisi_a, DIAG-KISI-A → diagkisia."""
    return str(ad).lower().replace("_", "").replace("-", "")


def temel_yukle(yol=None):
    """{normalleştirilmiş iş adı: ana_sayilar}. Hem ozet.json ({iş: {ana_sayilar: ...}}) hem düz ({iş: {ölçüt: değer}}) biçimi okunur."""
    p = Path(yol) if yol else VARSAYILAN_TEMEL
    if not p.exists():
        if yol:
            print("Temel dosyasi yok:", p, flush=True)  # ASCII: Windows konsolu cp1252 olabilir
        return {}
    d = json.loads(p.read_text(encoding="utf-8"))
    return {anahtar(k): v.get("ana_sayilar", v) for k, v in d.items() if isinstance(v, dict)}


def tablo(kabuller):
    """kabuller: {iş adı: degerlendir() sonucu}. Konsol için ölçüt × kişi metin tablosu."""
    kisiler = list(kabuller)

    def hucre(r):
        return r["sonuc"] if r["deger"] is None else f"{r['deger']:g} {r['sonuc']}"

    rows = [["olcut", "esik"] + kisiler]
    for k in OLCUTLER:
        rows.append([k, esik_metni(k)] + [hucre(kabuller[p]["olcutler"][k]) for p in kisiler])
    rows.append(["GENEL", ""] + [kabuller[p]["genel"] for p in kisiler])
    w = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(c.ljust(w[i]) for i, c in enumerate(r)).rstrip() for r in rows)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    temel_yolu = None
    if "--temel" in args:
        i = args.index("--temel")
        temel_yolu = args[i + 1]
        del args[i:i + 2]
    ozet_yolu = Path(args[0]) if args else VARSAYILAN_OZET
    ozet = json.loads(ozet_yolu.read_text(encoding="utf-8"))
    temel = temel_yukle(temel_yolu)
    kabuller = {p: degerlendir(m.get("ana_sayilar", m), temel.get(anahtar(p))) for p, m in sorted(ozet.items())}
    if not kabuller:
        print("Ozet bos: olculecek is yok.", flush=True)
        return 2
    print(tablo(kabuller))
    if any(k["genel"] == "FAIL" for k in kabuller.values()):
        return 1
    return 0 if all(k["genel"] == "PASS" for k in kabuller.values()) else 2


if __name__ == "__main__":
    sys.exit(main())
