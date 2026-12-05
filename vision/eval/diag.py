"""Kafa kalitesi teşhisi: güncel hattı bir foto setinde koşturur, modeli fotoğrafın kendi
kamerasından çizer, bindirme/silüet görselleri ve report.json yazar.

Çalıştırma (repo kökünden):
    python -m vision.eval.diag <foto_klasoru> <cikti> [--compare eski/report.json]
Fotoğraflar: front, right, left, right_profile, left_profile (.jpg).
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from vision import pipeline
from vision.fit.landmark_fit import fit_with_report
from vision.fit.pose import LandmarkEmbedding
from vision.fit.tests.real_eval import _load, _render
from vision.landmarks import detect
from vision.segment import BACKGROUND, BODY_SKIN, FACE_SKIN, HAIR, segment
from vision.texture import bake_texture

VIEWS = ("front", "right", "left", "right_profile", "left_profile")

# MediaPipe yüz bölgeleri (478 indeks): kaba gruplar. Yalnız 105 noktalık gömmede olanlar ölçülür.
REGIONS = {
    "alin": [10, 67, 109, 338, 297, 103, 332, 151, 108, 337],
    "kas_goz": [70, 63, 105, 66, 107, 336, 296, 334, 293, 300, 33, 133, 362, 263, 159, 145, 386, 374],
    "burun": [168, 6, 197, 195, 5, 4, 1, 2, 98, 327, 129, 358],
    "yanak": [50, 280, 116, 345, 123, 352, 187, 411, 205, 425],
    "agiz": [61, 291, 0, 17, 13, 14, 39, 269],
    "cene_hatti": [172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361, 132, 58],
}
# Çene hattı sıralı polyline (soldan sağa); bant ölçümü için.
JAW_LINE = [132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361]
# Yüz dış hattı (MediaPipe FACE_OVAL) bölgeleri; gömmede yoklar, model yüz bölgesi (FLAME face maskesi)
# sınırına uzaklıkla ölçülür. Alın yok: face maskesinin üst sınırı saç çizgisi değil (anlamsız ~100 px çıkıyor);
# alın/saç için eksik_sac_orani ve tasma_orani_model kullanılır.
OVAL = {
    "yanak": [389, 356, 454, 323, 127, 234, 93, 132],
    "cene": [361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58],
}
BAND_PX = 12        # çene bandı yarı genişliği (render pikseli)
CHEEK_R = 25        # yanak örnekleme dairesi yarıçapı (render pikseli)
MIN_PX = 50         # bölge bundan az pikselse metrik null


def lab(rgb):
    a = (np.asarray(rgb, np.float32) / 255.0).reshape(-1, 1, 3)
    return cv2.cvtColor(a, cv2.COLOR_RGB2LAB).reshape(-1, 3)


def mean_dE(a_rgb, b_rgb):
    if len(a_rgb) < MIN_PX or len(b_rgb) < MIN_PX:
        return None
    return round(float(np.linalg.norm(lab(a_rgb).mean(0) - lab(b_rgb).mean(0))), 2)


def region_texture(uv, tri, masks, size=1024):
    """UV'de bölge üçgenlerini boyar: R=boyun, G=kulaklar, B=yüz. _render ile çizilince görünür bölge pikselleri çıkar."""
    groups = [
        masks["neck"],
        np.concatenate([masks["left_ear"], masks["right_ear"]]),
        masks["face"],
    ]
    tex = np.zeros((size, size, 3), np.uint8)
    for ch, ids in enumerate(groups):
        inside = np.isin(tri, ids).all(1)
        im = Image.new("L", (size, size), 0)
        d = ImageDraw.Draw(im)
        for f in np.flatnonzero(inside):
            t = uv.vt[uv.ft[f]]
            d.polygon([(float(u * size), float((1 - q) * size)) for u, q in t], fill=255)
        tex[..., ch] = np.asarray(im)
    return tex


def git_sha():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return None


def run(src: Path, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    images = {k: _load(src / f"{k}.jpg") for k in VIEWS}
    faces = {k: detect(images[k]) for k in ("front", "right", "left")}
    t0 = time.perf_counter()
    flame = pipeline._flame()
    fit, rep = fit_with_report(images, faces, flame=flame)
    t_fit = time.perf_counter() - t0
    refine = pipeline._optional(".nose", "refine_nose_with_status")
    v = np.asarray(fit.vertices, np.float64)
    nose_ok = False
    t1 = time.perf_counter()
    if refine is not None:
        new, nose_ok = refine(fit, images, faces)
        v = np.asarray(new, np.float64)
    t_nose = time.perf_counter() - t1
    uv = pipeline._uv()
    t2 = time.perf_counter()
    tex = np.asarray(bake_texture(v.astype(np.float32), fit.cameras, images, uv).convert("RGB"))
    t_tex = time.perf_counter() - t2
    secs = time.perf_counter() - t0
    Image.fromarray(tex).save(out / "texture.png")
    tri = uv.flame_id[uv.ft].astype(np.int64)
    emb = LandmarkEmbedding.load()
    faces_np = np.asarray(fit.faces, np.int64)
    mark_tex = region_texture(uv, tri, flame.masks)

    report = {"seconds_total": round(secs, 1), "seconds_fit": round(t_fit, 1),
              "seconds_nose": round(t_nose, 1), "seconds_texture": round(t_tex, 1),
              "nose_refined": bool(nose_ok),
              "landmark_rms_px": {k: round(x, 2) for k, x in rep.rms_px.items()},
              "contour_rms_px": {k: round(x, 2) for k, x in getattr(rep, "contour_px", {}).items()},
              "views": {},
              "meta": {"git_sha": git_sha(), "foto_klasoru": str(src), "not": ""}}

    P_all = emb.points(v, faces_np)
    mp_idx = list(emb.mp_idx)
    for key in ("front", "right", "left"):
        cam = fit.cameras[key]
        img = images[key]
        w, h = cam.size
        s = min(1.0, 900 / max(w, h))
        W, H = int(w * s), int(h * s)
        photo = np.asarray(Image.fromarray(img).resize((W, H)))
        rend = _render(v, tri, cam, tex, uv)
        shape = _render(v, tri, cam, None)
        marks = _render(v, tri, cam, mark_tex, uv) > 128
        bg = np.all(rend == np.array([235, 236, 240]), axis=2)
        model_mask = ~bg
        seg = segment(img)
        lab_map = np.asarray(Image.fromarray(seg.labels.astype(np.uint8)).resize((W, H), Image.NEAREST))
        person = lab_map != BACKGROUND
        skin = lab_map == FACE_SKIN
        any_skin = skin | (lab_map == BODY_SKIN)
        hair = lab_map == HAIR
        over = model_mask & ~person
        miss_skin = skin & ~model_mask
        miss_hair = hair & ~model_mask
        both = skin & model_mask
        L1, L2 = lab(photo[both].astype(float)), lab(rend[both].astype(float))
        dmean = (L2 - L1).mean(0)
        dE = np.linalg.norm(L2 - L1, axis=1)
        f = faces[key]
        pts = np.asarray(f.points)[:, :2] * np.array([w, h])
        z = (P_all @ cam.R.T + cam.t)[:, 2].mean()
        ppm = np.sqrt(abs(np.linalg.det(cam.K[:2, :2]))) / z
        reg = {}
        for name, ids in REGIONS.items():
            d = []
            for i in ids:
                if i in mp_idx:
                    j = mp_idx.index(i)
                    d.append(cam.project(P_all[j:j + 1])[0] - pts[i])
            if d:
                d = np.array(d) / ppm
                reg[name] = {"n": len(d), "ort_kayma_mm": np.round(d.mean(0), 2).tolist(),
                             "rms_mm": round(float(np.sqrt((d ** 2).sum(1).mean())), 2)}

        # --- Yeni metrikler (K0) ---
        pr = pts * s  # foto noktaları render ölçeğinde
        neck_px = marks[..., 0] & model_mask
        ear_px = marks[..., 1] & model_mask
        face_px = marks[..., 2] & model_mask
        # Çene bandı: çene polyline'ına <= BAND_PX, model içinde, fotoda ten (yüz ya da boyun).
        line = np.zeros((H, W), np.uint8)
        cv2.polylines(line, [np.round(pr[JAW_LINE]).astype(np.int32)], False, 1, 1)
        band = (ndimage.distance_transform_edt(line == 0) <= BAND_PX) & model_mask & any_skin
        if band.sum() >= MIN_PX:
            bdE = np.linalg.norm(lab(rend[band].astype(float)) - lab(photo[band].astype(float)), axis=1)
            band_p95, band_med = round(float(np.percentile(bdE, 95)), 2), round(float(np.median(bdE)), 2)
        else:
            band_p95 = band_med = None
        # Yanak: MediaPipe yanak noktaları çevresinde daireler ∩ model ∩ foto yüz teni.
        yy, xx = np.mgrid[:H, :W]
        cheek = np.zeros((H, W), bool)
        for i in REGIONS["yanak"]:
            cheek |= (xx - pr[i, 0]) ** 2 + (yy - pr[i, 1]) ** 2 <= CHEEK_R ** 2
        cheek &= model_mask & skin
        neck_photo = neck_px & any_skin
        # Kulak gri/beyaz: HSV doygunluk < 0.12 ve L > 60.
        if ear_px.sum() >= MIN_PX:
            ear_rgb = rend[ear_px]
            sat = cv2.cvtColor(ear_rgb.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV).reshape(-1, 3)[:, 1] / 255.0
            gray = (sat < 0.12) & (lab(ear_rgb.astype(float))[:, 0] > 60)
            ear_gray = round(float(gray.mean()), 4)
        else:
            ear_gray = None
        # Dış hat: foto FACE_OVAL noktasından model yüz bölgesi (FLAME face maskesi) sınırına uzaklık.
        fb = face_px ^ ndimage.binary_erosion(face_px)
        dist_fb = ndimage.distance_transform_edt(~fb) if fb.any() else None
        oval = {}
        for name, ids in OVAL.items():
            if dist_fb is None:
                oval[name] = None
                continue
            q = np.clip(np.round(pr[ids]).astype(int), 0, [W - 1, H - 1])
            dpx = dist_fb[q[:, 1], q[:, 0]]
            rms = float(np.sqrt((dpx ** 2).mean()))
            oval[name] = {"n": len(ids), "rms_px": round(rms / s, 2), "rms_mm": round(rms / s / ppm, 2)}

        report["views"][key] = {
            "tasma_orani_model": round(float(over.sum() / max(model_mask.sum(), 1)), 4),
            "eksik_ten_orani": round(float(miss_skin.sum() / max(skin.sum(), 1)), 4),
            "eksik_sac_orani": round(float(miss_hair.sum() / max(hair.sum(), 1)), 4),
            "ten_Lab_fark_ort(model-foto)": np.round(dmean, 1).tolist(),
            "ten_dE_medyan": round(float(np.median(dE)), 1),
            "bolge_kayma": reg,
            "cene_bandi_dE_p95": band_p95,
            "cene_bandi_dE_medyan": band_med,
            "cene_bandi_n": int(band.sum()),
            "boyun_yanak_dE": mean_dE(rend[neck_px], rend[cheek]),
            "boyun_yanak_dE_foto": mean_dE(photo[neck_photo], photo[cheek]),
            "boyun_dE_model_foto": mean_dE(rend[neck_photo], photo[neck_photo]),
            "kulak_gri_orani": ear_gray,
            "kulak_yanak_dE": mean_dE(rend[ear_px], rend[cheek]),
            "dis_hat": oval,
        }
        # Görseller: foto | model | %50 bindirme | silüet farkı | model dış hattı | şekil | bölgeler
        blend = (0.5 * photo + 0.5 * rend).astype(np.uint8)
        diff = (0.6 * photo).astype(np.uint8)
        diff[over] = [230, 40, 40]
        diff[miss_skin] = [40, 90, 230]
        diff[miss_hair] = [240, 200, 30]
        edges = photo.copy()
        me = model_mask ^ ndimage.binary_erosion(model_mask, iterations=2)
        edges[me] = [0, 255, 0]
        regions = (0.5 * photo).astype(np.uint8)
        regions[band] = [255, 0, 255]
        regions[neck_px & ~band] = [255, 140, 0]
        regions[ear_px] = [0, 200, 255]
        regions[cheek] = [0, 255, 0]
        regions[ndimage.binary_dilation(fb, iterations=1)] = [255, 255, 255]
        for q in np.round(pr[sum(OVAL.values(), [])]).astype(int):
            cv2.circle(regions, (int(q[0]), int(q[1])), 3, (255, 0, 0), -1)
        tiles = [photo, rend, blend, diff, edges, shape, regions]
        labels = ["foto", "model (doku)", "%50 bindirme", "kirmizi=tasma mavi=eksik ten sari=eksik sac",
                  "yesil=model dis hatti", "sekil",
                  "pembe=cene bandi turuncu=boyun camgobegi=kulak yesil=yanak beyaz=yuz siniri kirmizi=oval"]
        sheet = Image.new("RGB", (W * len(tiles), H), "white")
        for i, t in enumerate(tiles):
            sheet.paste(Image.fromarray(t), (i * W, 0))
        dr = ImageDraw.Draw(sheet)
        for i, lbl in enumerate(labels):
            dr.text((i * W + 8, 8), f"{key}: {lbl}", fill=(255, 0, 0))
        sheet.save(out / f"{key}.jpg", quality=88)

    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return report


# --- Önce/sonra karşılaştırma ---

def flatten(d, prefix=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(flatten(v, f"{prefix}.{k}" if prefix else k))
    elif isinstance(d, list):
        for i, v in enumerate(d):
            out.update(flatten(v, f"{prefix}[{i}]"))
    else:
        out[prefix] = d
    return out


def direction(key):
    """'low': düşük iyi, 'abs': mutlak değer düşük iyi, None: yönsüz."""
    last = key.split(".")[-1]
    if key.startswith("meta") or last in ("n", "nose_refined") or last.endswith("_n") or "_foto" in last:
        return None
    if "ort_kayma_mm" in key or "ten_Lab_fark_ort" in key:
        return "abs"
    return "low"


def compare(old: dict, new: dict, eps=0.05) -> str:
    fo, fn = flatten(old), flatten(new)
    rows, good, bad = [], 0, 0
    for k in list(fn) + [k for k in fo if k not in fn]:
        a, b = fo.get(k), fn.get(k)
        dirn = direction(k)
        num = isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) \
            and not isinstance(b, bool)
        if k not in fo:
            st, delta = "yeni", ""
        elif k not in fn:
            st, delta = "silindi", ""
        elif not num:
            st, delta = ("=" if a == b else "farklı"), ""
        else:
            delta = f"{b - a:+.2f}"
            if dirn is None:
                st = "—"
            else:
                ea, eb = (abs(a), abs(b)) if dirn == "abs" else (a, b)
                st = "=" if abs(eb - ea) <= eps else ("✅" if eb < ea else "❌")
                if not k.startswith("seconds"):
                    good += st == "✅"
                    bad += st == "❌"
        rows.append(f"| {k} | {a} | {b} | {delta} | {st} |")
    head = [f"**Özet:** {good} ✅, {bad} ❌ (seconds_* sayılmaz)", "",
            "| metrik | eski | yeni | Δ | durum |", "|---|---|---|---|---|"]
    return "\n".join(head + rows) + "\n"


def main():
    ap = argparse.ArgumentParser(description="Kafa kalitesi ölçümü")
    ap.add_argument("photos", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--compare", type=Path, help="eski report.json; önce/sonra tablosu compare.md'ye yazılır")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    report = run(args.photos, args.out)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    if args.compare:
        md = compare(json.loads(args.compare.read_text(encoding="utf-8")), report)
        (args.out / "compare.md").write_text(md, encoding="utf-8")
        print(md)


if __name__ == "__main__":
    main()
