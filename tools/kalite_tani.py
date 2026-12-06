#!/usr/bin/env python3
"""Kalite tanısı: doku karartısı, görüşler arası binme, fotoğraf sınıfı sızması ve çene/yüz ovali uyumu.

Kullanım (repo kökünden):
  python -m server.cli --input data/kisiC --out jobs/diag_kisiC --mode quality   # önce iş üret
  python tools/kalite_tani.py jobs/diag_kisiC [jobs/diag_kisiD ...] [--temel tools/kalite_temel.json]
Çıktı: jobs/kanit/<iş>/metrics.json, kanıt görselleri ve jobs/kanit/index.html.
P6 kabul: eşikler tools/kabul.py → ESIKLER/GORELI; konsolda PASS/FAIL tablosu, metrics/ozet.json'da `kabul`.

GİZLİLİK: Görseller gönüllü yüzü içerir; yalnız bu makinede açılır. Repoya girmez, hiçbir buluta ya da
AI aracına (Gemini/agy, Claude vb.) gönderilmez. AI ile çalışırken yalnız metrics.json ve kodu paylaşın.
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from texture import blend as B  # noqa: E402
from texture.uv_geometry import compute_seam_aware_normals, evaluate_uv_geometry, load_uv_layout  # noqa: E402
from texture.visibility import project_view_to_uv  # noqa: E402
from server.checks import FaceInspector  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kabul  # noqa: E402

ASSETS = REPO / "assets"
CACHE = REPO / "jobs" / "_cache"
OUT = REPO / "jobs" / "kanit"
# Yerel FLAME maske dosyası (assets/, repoya girmez); güvenilir kaynak.
MASKS = pickle.load(open(ASSETS / "FLAME_masks.pkl", "rb"), encoding="latin1")

REG = ["yuz", "cene_alt", "boyun", "kulak", "sac_kafa", "goz", "diger"]
SEG = ["arka_plan", "sac", "vucut_deri", "yuz_deri", "kiyafet", "aksesuar"]
VIEW_COL = {  # BGR
    "front": (90, 200, 90), "right45": (40, 140, 255), "left45": (255, 140, 40),
    "right90": (60, 60, 230), "left90": (220, 80, 200),
}


def vmask(*keys):
    m = np.zeros(5023, bool)
    for k in keys:
        m[np.asarray(MASKS[k])] = True
    return m


def vertex_regions(V):
    lab = np.full(5023, 6, np.int8)
    face = vmask("face", "forehead")
    lips_y = V[np.asarray(MASKS["lips"]), 1].mean()
    lab[vmask("scalp") & ~face] = 4
    lab[vmask("neck") & ~face] = 2
    lab[face] = 0
    lab[face & (V[:, 1] < lips_y)] = 1
    lab[vmask("left_ear", "right_ear")] = 3
    lab[vmask("left_eyeball", "right_eyeball")] = 5
    return lab


def tri_regions(F, vlab):
    t = vlab[F]
    a, b, c = t[:, 0], t[:, 1], t[:, 2]
    return np.where((a == b) | (a == c), a, np.where(b == c, b, a)).astype(np.int8)


def lum(x):
    return 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]


def outward_normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    cen = V[F].mean(1)
    if np.mean(np.einsum("ij,ij->i", n, cen - V.mean(0))) < 0:
        n = -n
    return n, cen


def raster(V, F, K, R, t, w, h):
    """Painter + backface-cull triangle-id buffer. Returns ids (h,w), uv px (N,2), z (N,)."""
    pc = V @ R.T + t
    z = pc[:, 2]
    uv = np.stack([K[0, 0] * pc[:, 0] / z + K[0, 2], K[1, 1] * pc[:, 1] / z + K[1, 2]], 1)
    n, cen = outward_normals(V, F)
    C = -(R.T @ t)
    front = np.einsum("ij,ij->i", n, C - cen) > 0
    order = np.argsort(-z[F].mean(1))
    order = order[front[order]]
    ids = np.full((h, w), -1, np.int32)
    P = np.round(uv * 16).astype(np.int32)
    for f in order:
        cv2.fillConvexPoly(ids, P[F[f]], int(f), cv2.LINE_8, 4)
    return ids, uv, z


def bary(ids, uv, z, F):
    ys, xs = np.nonzero(ids >= 0)
    f = ids[ys, xs]
    p0, p1, p2 = uv[F[f, 0]], uv[F[f, 1]], uv[F[f, 2]]
    v0, v1 = p1 - p0, p2 - p0
    dx, dy = xs - p0[:, 0], ys - p0[:, 1]
    den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    den = np.where(np.abs(den) < 1e-9, 1.0, den)
    w1 = (dx * v1[:, 1] - v1[:, 0] * dy) / den
    w2 = (v0[:, 0] * dy - dx * v0[:, 1]) / den
    W = np.clip(np.stack([1 - w1 - w2, w1, w2], 1), 0, 1)
    W = W / np.maximum(z[F[f]], 1e-4)  # perspective-correct
    W /= np.maximum(W.sum(1, keepdims=True), 1e-12)
    return ys, xs, f, W


def render_tex(V, F, K, R, t, w, h, layout, tex, shade=False, light_dir=None):
    ids, uv, z = raster(V, F, K, R, t, w, h)
    out = np.zeros((h, w, 3), np.float32)
    mask = ids >= 0
    if not mask.any():
        return out.astype(np.uint8), mask, ids
    ys, xs, f, W = bary(ids, uv, z, F)
    vt = layout.vt[layout.ft[f]]  # (M,3,2)
    tc = np.einsum("mk,mkd->md", W, vt)
    S = tex.shape[0]
    mx = np.full((h, w), -1, np.float32)
    my = np.full((h, w), -1, np.float32)
    mx[ys, xs] = tc[:, 0] * (S - 1)
    my[ys, xs] = (1 - tc[:, 1]) * (S - 1)
    col = cv2.remap(tex.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    if shade:
        vn = compute_seam_aware_normals(V.astype(np.float32), F)
        n = np.einsum("mk,mkd->md", W, vn[F[f]])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        L = light_dir / np.linalg.norm(light_dir)
        s = 0.5 + 0.5 * np.clip(n @ L, 0, 1)
        col[ys, xs] *= s[:, None]
    out[mask] = col[mask]
    return np.clip(out, 0, 255).astype(np.uint8), mask, ids


def look_at(pos, target, up):
    f = target - pos
    f = f / np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    d = np.cross(f, r)
    R = np.stack([r, d, f])
    return R, -R @ pos


def std_cameras(V, w, h):
    sel = vmask("face", "scalp", "left_ear", "right_ear")
    tgt = 0.5 * (V[sel].min(0) + V[sel].max(0))
    tgt[1] -= 0.02
    d = 0.9
    fpx = h * d / 0.36
    K = np.array([[fpx, 0, w / 2], [0, fpx, h / 2], [0, 0, 1]], np.float64)
    s45 = np.sin(np.radians(45))
    dirs = {
        "front": ((0, 0, 1), (0, 1, 0)),
        "right45": ((-s45, 0, s45), (0, 1, 0)),
        "right90": ((-1, 0, 0), (0, 1, 0)),
        "left45": ((s45, 0, s45), (0, 1, 0)),
        "left90": ((1, 0, 0), (0, 1, 0)),
        "bottom": ((0, -np.cos(np.radians(15)), np.sin(np.radians(15))), (0, 0, 1)),
    }
    cams = {}
    for k, (dv, up) in dirs.items():
        pos = tgt + d * np.asarray(dv, float)
        R, t = look_at(pos, tgt, np.asarray(up, float))
        cams[k] = (K, R, t, -(np.asarray(dv, float)))
    return cams


_FONT = None


def put_text(img, text, org, size=22, color=(255, 255, 255)):
    global _FONT
    from PIL import Image, ImageDraw, ImageFont
    if _FONT is None:
        for cand in ("/usr/share/fonts/TTF/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans.ttf",
                     "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/noto/NotoSans-Regular.ttf",
                     "/usr/share/fonts/TTF/JetBrainsMonoNerdFont-Regular.ttf"):
            if Path(cand).exists():
                _FONT = cand
                break
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(pil)
    font = ImageFont.truetype(_FONT, size) if _FONT else ImageFont.load_default()
    x, y = org
    dr.text((x + 1, y + 1), text, font=font, fill=(0, 0, 0))
    dr.text((x, y), text, font=font, fill=tuple(int(c) for c in color[::-1]))
    img[:] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def _img_path(p):
    q = Path(str(p))
    return q if q.is_absolute() or q.exists() else REPO / q


def run_person(job, inspector, layout):
    t0 = time.time()
    job = Path(job).resolve()
    name = job.name
    fit = dict(np.load(job / "fit.npz", allow_pickle=True))
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    names = [str(v) for v in fit["view_names"]]
    F = np.asarray(fit["faces"], np.int32)
    Vn = np.asarray(fit["verts"], np.float32)
    vlab = vertex_regions(Vn.astype(np.float64))
    treg = tri_regions(F, vlab)
    S = layout.valid.shape[0]
    texreg = np.full((S, S), 255, np.uint8)
    texreg[layout.valid] = treg[layout.tri_id[layout.valid]]
    rm = layout.region_masks

    still = [i for i, n in enumerate(names) if not n.startswith("video_")]
    vids = [i for i, n in enumerate(names) if n.startswith("video_")]
    sel = still if still else list(range(len(names)))
    if len(still) < 3 and vids:
        sel = sel + vids[:2]

    imgs, segs, rgbs, ws, hits, vnames = [], [], [], [], [], []
    ys_v, xs_v = np.nonzero(layout.valid)
    for i in sel:
        vn = names[i]
        img = cv2.cvtColor(cv2.imread(str(_img_path(fit["image_paths"][i]))), cv2.COLOR_BGR2RGB)
        seg = inspector.segment_multiclass(img)
        H, W = img.shape[:2]
        if seg.shape != (H, W):
            seg = cv2.resize(seg, (W, H), interpolation=cv2.INTER_NEAREST)
        vv = np.asarray(fit["view_verts"][i], np.float32)
        K = np.asarray(fit["K"][i], np.float32)
        R = np.asarray(fit["R"][i], np.float32)
        t = np.asarray(fit["t"][i], np.float32)
        pos, nrm = evaluate_uv_geometry(layout, vv, F)
        pm = ((seg == 1) | (seg == 2) | (seg == 3)).astype(np.uint8)
        rgb, w = project_view_to_uv(img, pos, nrm, layout.valid, vv, F, K, R, t, person_mask=pm,
                                    seg_class_map=seg, region_masks=rm, is_front=(vn == "front"))
        pc = pos[ys_v, xs_v] @ R.T + t
        z = np.maximum(pc[:, 2], 1e-4)
        u = np.clip(np.rint(K[0, 0] * pc[:, 0] / z + K[0, 2]), 0, W - 1).astype(int)
        v = np.clip(np.rint(K[1, 1] * pc[:, 1] / z + K[1, 2]), 0, H - 1).astype(int)
        hit = np.full((S, S), 255, np.uint8)
        hit[ys_v, xs_v] = seg[v, u]
        imgs.append(img); segs.append(seg); rgbs.append(rgb); ws.append(w); hits.append(hit); vnames.append(vn)

    hair_c, skin_c = B.estimate_hair_and_skin_colors(imgs, segs)
    tex = B.blend_multiview_texture(vnames, rgbs, ws, layout.valid, rm, hair_color=hair_c, skin_color=skin_c, mode="full",
                                   pos_map=evaluate_uv_geometry(layout, Vn, F)[0])

    # --- replicate blend intermediates (dominant view, soft shares, prefilled) ---
    fi = vnames.index("front") if "front" in vnames else 0
    matched = [r if k == fi else B.color_match_to_front(rgbs[fi], ws[fi], r, ws[k], skin_uv_mask=rm.get("face"))
               for k, r in enumerate(rgbs)]
    matched = B.suppress_specular_overlaps(matched, ws)
    adj = B._apply_region_rules(vnames, ws, rm, rgbs=matched)
    wst = np.stack(adj, 0)
    covered = layout.valid & (wst.max(0) > 0.02)
    labels = np.argmax(wst, 0).astype(np.uint8)
    lab_s = cv2.medianBlur(labels, 5)
    sw = wst[lab_s, np.arange(S)[:, None], np.arange(S)[None, :]]
    labels = np.where(sw > 0.015, lab_s, labels)
    if len(vnames) == 1:
        # A single source has no transition where two views can overlap.
        trans = np.zeros_like(layout.valid, dtype=bool)
        ghost = np.zeros_like(wst[0])
    else:
        soft = np.stack([cv2.GaussianBlur((labels == k).astype(np.float32), (0, 0), 5.0) for k in range(len(vnames))], 0)
        share = soft / np.maximum(soft.sum(0, keepdims=True), 1e-6)
        pf = []
        for k in range(len(vnames)):
            cov_k = layout.valid & (adj[k] > 0.015)
            pf.append(B.push_pull_fill(matched[k], cov_k) if cov_k.any() else np.zeros_like(matched[k]))
        hp = [lum(p) - cv2.GaussianBlur(lum(p), (0, 0), 3.0) for p in pf]
        order = np.argsort(-share, 0)
        a_idx, b_idx = order[0], order[1]
        sh_b = np.take_along_axis(share, b_idx[None], 0)[0]
        hp_st = np.stack(hp, 0)
        cov_st = np.stack([layout.valid & (adj[k] > 0.015) for k in range(len(vnames))], 0)
        hp_a = np.take_along_axis(hp_st, a_idx[None], 0)[0]
        hp_b = np.take_along_axis(hp_st, b_idx[None], 0)[0]
        both = np.take_along_axis(cov_st, a_idx[None], 0)[0] & np.take_along_axis(cov_st, b_idx[None], 0)[0]
        trans = layout.valid & both & (sh_b > 0.2)
        ghost = np.where(trans, np.abs(hp_a - hp_b), 0.0)

    dom = labels  # dominant view per texel
    src_cls = np.full((S, S), 255, np.uint8)
    for k in range(len(vnames)):
        sel_k = covered & (dom == k)
        src_cls[sel_k] = hits[k][sel_k]

    L = lum(tex.astype(np.float32))
    skin_ref_m = covered & (texreg == 0)
    for kk in ("eye_region", "nose", "lips"):
        if kk in rm:
            skin_ref_m &= ~rm[kk]
    skin_ref = float(np.median(L[skin_ref_m]))
    skin_expected = (texreg == 1) | (texreg == 2) | (texreg == 3) | (texreg == 0)
    for kk in ("eye_region", "nose", "lips"):
        if kk in rm:
            skin_expected &= ~rm[kk]
    dark = layout.valid & skin_expected & (L < 0.6 * skin_ref)

    metrics = {"skin_ref_lum": round(skin_ref, 1), "views": vnames, "regions": {}}
    _, nrm_n = evaluate_uv_geometry(layout, Vn, F)
    under = layout.valid & (texreg == 1) & (nrm_n[..., 1] < -0.6)
    if "lips" in rm:
        under &= ~rm["lips"]
    metrics["cene_alt_yuzey_koyu_%"] = round(float((under & (L < 0.6 * skin_ref)).sum()) / max(1, int(under.sum())) * 100, 1)
    for r_i, r_n in enumerate(REG):
        m = layout.valid & (texreg == r_i)
        if r_n == "yuz":
            for kk in ("eye_region", "nose", "lips"):
                if kk in rm:
                    m = m & ~rm[kk]
        n = int(m.sum())
        if n == 0 or r_n in ("goz", "diger"):
            continue
        cls_hist = {SEG[c]: round(float(((src_cls == c) & m).sum()) / n * 100, 1) for c in range(6)}
        dk = dark & m
        metrics["regions"][r_n] = {
            "texel": n,
            "foto_kapsama_%": round(float((covered & m).sum()) / n * 100, 1),
            "parlaklik_orani": round(float(np.median(L[m])) / skin_ref, 2),
            "karanlik_%": round(float(dk.sum()) / n * 100, 1) if r_n != "sac_kafa" else None,
            "karanlik_kaynak_%": {
                "boyun_pikseli": round(float((dk & (src_cls == 2)).sum()) / max(1, dk.sum()) * 100, 1),
                "yuz_pikseli": round(float((dk & (src_cls == 3)).sum()) / max(1, dk.sum()) * 100, 1),
                "sac_pikseli": round(float((dk & (src_cls == 1)).sum()) / max(1, dk.sum()) * 100, 1),
                "fotosuz_dolgu": round(float((dk & ~covered).sum()) / max(1, dk.sum()) * 100, 1),
            } if r_n != "sac_kafa" else None,
            "kaynak_sinif_%": cls_hist,
            "binme_gecis_%": round(float((trans & m).sum()) / n * 100, 1),
            "binme_guclu_%": round(float(((ghost > 14) & m).sum()) / n * 100, 2),
            "binme_ort_lum": round(float(ghost[trans & m].mean()), 1) if (trans & m).any() else 0.0,
        }

    # --- photo-space geometry confusion per view ---
    geo = {}
    for k, i in enumerate(sel):
        vn = vnames[k]
        img, seg = imgs[k], segs[k]
        H, W = img.shape[:2]
        sc = 900.0 / max(H, W)
        w_, h_ = int(round(W * sc)), int(round(H * sc))
        K = np.asarray(fit["K"][i], np.float64).copy()
        K[:2] *= sc
        R = np.asarray(fit["R"][i], np.float64)
        t = np.asarray(fit["t"][i], np.float64)
        vv = np.asarray(fit["view_verts"][i], np.float64)
        ids, uvp, zz = raster(vv, F, K, R, t, w_, h_)
        mreg = np.full((h_, w_), 255, np.uint8)
        mreg[ids >= 0] = treg[ids[ids >= 0]]
        seg_s = cv2.resize(seg, (w_, h_), interpolation=cv2.INTER_NEAREST)
        mm_px = float(np.median(zz)) / K[0, 0] * 1000
        g = {"mm_per_px": round(mm_px, 3)}
        for r_i, r_n in ((0, "yuz"), (1, "cene_alt"), (3, "kulak"), (4, "sac_kafa"), (2, "boyun")):
            m = mreg == r_i
            n = int(m.sum())
            if n < 50:
                continue
            g[r_n] = {SEG[c]: round(float(((seg_s == c) & m).sum()) / n * 100, 1) for c in range(6)}
        photo_face = seg_s == 3
        n_pf = int(photo_face.sum())
        model_face = (mreg == 0) | (mreg == 1) | (mreg == 3) | (mreg == 5)
        g["foto_yuz_modelce_ortulmeyen_%"] = round(float((photo_face & ~model_face).sum()) / max(1, n_pf) * 100, 1)
        # chin / width offsets in front view
        if vn == "front":
            cols = np.nonzero(((mreg == 1) | (mreg == 0)).any(0))[0]
            nose_x = int(np.median(np.nonzero((mreg == 0).any(0))[0])) if cols.size else w_ // 2
            band = slice(max(0, nose_x - int(8 / mm_px)), nose_x + int(8 / mm_px))
            mod_rows = np.nonzero(((mreg[:, band] == 1) | (mreg[:, band] == 0)).any(1))[0]
            ph = photo_face[:, band] | ((seg_s[:, band] == 1) & (np.arange(h_)[:, None] > (mod_rows.max() - int(40 / mm_px) if mod_rows.size else 0)))
            ph_rows = np.nonzero(ph.any(1))[0]
            if mod_rows.size and ph_rows.size:
                g["cene_ucu_model_eksi_foto_mm"] = round((mod_rows.max() - ph_rows.max()) * mm_px, 1)
            lips_rows = np.nonzero((mreg == 1).any(1))[0]
            if lips_rows.size:
                for frac, key in ((0.15, "yuz_genisligi_agiz_hizasi"), (0.55, "yuz_genisligi_cene_alti")):
                    row = int(lips_rows.min() + frac * (lips_rows.max() - lips_rows.min()))
                    mc = np.nonzero(model_face[row])[0]
                    pcol = np.nonzero(photo_face[row])[0]
                    if mc.size and pcol.size:
                        g[key + "_model_eksi_foto_mm"] = round(((mc.max() - mc.min()) - (pcol.max() - pcol.min())) * mm_px, 1)
        geo[vn] = g

        # evidence image: photo dimmed + confusion overlay + outlines
        im = cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), (w_, h_), interpolation=cv2.INTER_AREA)
        ov = (im.astype(np.float32) * 0.55).astype(np.uint8)
        faceish = (mreg == 0) | (mreg == 1)
        red = faceish & ((seg_s == 2) | (seg_s == 0) | (seg_s == 4))
        mag = (mreg == 3) & ((seg_s == 1) | (seg_s == 0))
        blue = photo_face & ~model_face & ~(mreg == 2)
        for mk, colr in ((red, (40, 40, 255)), (mag, (255, 60, 255)), (blue, (255, 150, 30))):
            ov[mk] = (0.45 * ov[mk] + 0.55 * np.array(colr)).astype(np.uint8)
        for mk, colr, th in (((mreg == 0) | (mreg == 1), (80, 255, 80), 2), (mreg == 3, (0, 230, 255), 2), (mreg == 1, (0, 180, 0), 1)):
            cs, _ = cv2.findContours(mk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(ov, cs, -1, colr, th)
        cs, _ = cv2.findContours(photo_face.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(ov, cs, -1, (255, 255, 255), 1)
        put_text(ov, f"{name} · {vn}", (10, 8), 24)
        put_text(ov, "kırmızı: model yüzü/çenesi foto boynu/arka plan üstünde", (10, h_ - 92), 17, (120, 120, 255))
        put_text(ov, "mor: model kulağı saç/arka plan üstünde", (10, h_ - 70), 17, (255, 120, 255))
        put_text(ov, "turuncu: fotoğraftaki yüz modelce örtülmüyor", (10, h_ - 48), 17, (255, 170, 60))
        put_text(ov, "yeşil: model yüz sınırı · beyaz: foto yüz sınırı · sarı: model kulak", (10, h_ - 26), 17)
        cv2.imwrite(str(out / f"02_foto_model_{vn}.jpg"), ov, [cv2.IMWRITE_JPEG_QUALITY, 88])

        # re-projection: photo | render of final texture | diff
        rend, rmask, rids = render_tex(vv, F, K, R, t, w_, h_, layout, tex)
        rend = cv2.cvtColor(rend, cv2.COLOR_RGB2BGR)
        person = (seg_s == 1) | (seg_s == 2) | (seg_s == 3)
        m_ok = rmask & person
        dif = np.abs(lum(rend[..., ::-1].astype(np.float32)) - lum(im[..., ::-1].astype(np.float32)))
        dif = cv2.GaussianBlur(dif, (0, 0), 1.0)
        heat = cv2.applyColorMap(np.clip(dif * 4, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
        heat[~m_ok] = (im[~m_ok] * 0.3).astype(np.uint8)
        for r_i, r_n in ((0, "yuz"), (1, "cene_alt"), (3, "kulak"), (4, "sac_kafa"), (2, "boyun")):
            mm = m_ok & (mreg == r_i)
            if mm.sum() > 50:
                g.setdefault("yeniden_izdusum_lum_farki", {})[r_n] = round(float(np.median(dif[mm])), 1)
        trip = np.concatenate([im, rend, heat], 1)
        put_text(trip, "fotoğraf", (10, 8), 22)
        put_text(trip, "son doku, aynı kamerayla", (w_ + 10, 8), 22)
        put_text(trip, "fark (mavi az, kırmızı çok)", (2 * w_ + 10, 8), 22)
        cv2.imwrite(str(out / f"03_yeniden_izdusum_{vn}.jpg"), trip, [cv2.IMWRITE_JPEG_QUALITY, 85])

    # --- six standard views: texture / source map / problem map ---
    tw, th = 420, 520
    cams = std_cameras(Vn.astype(np.float64), tw, th)
    gray = np.repeat(L[..., None], 3, 2) * 0.75
    src_tex = gray.copy()
    for k, vn in enumerate(vnames):
        col = np.array(VIEW_COL.get(vn, (200, 200, 60))[::-1], np.float32)
        mk = covered & (dom == k)
        src_tex[mk] = 0.45 * src_tex[mk] + 0.55 * col
    src_tex[layout.valid & ~covered] = (40, 40, 40)
    prob = gray.copy() * 0.8
    prob[layout.valid & ~covered] = (70, 110, 200)
    gh = ghost > 14
    prob[gh] = (255, 220, 0)
    prob[dark] = (230, 40, 40)
    prob[dark & (src_cls == 2)] = (255, 120, 0)
    rows = []
    for tx, shade in ((tex.astype(np.float32), True), (src_tex, False), (prob, False)):
        tiles = []
        for cv_name, (K, R, t, ldir) in cams.items():
            ldir2 = ldir + np.array([0, 0.35, 0])
            im_r, _, _ = render_tex(Vn.astype(np.float64), F, K, R, t, tw, th, layout, tx, shade=shade, light_dir=ldir2)
            tile = cv2.cvtColor(im_r, cv2.COLOR_RGB2BGR)
            tile[(im_r.sum(2) == 0)] = (30, 30, 30)
            put_text(tile, cv_name, (8, 6), 20)
            tiles.append(tile)
        rows.append(np.concatenate(tiles, 1))
    sheet = np.concatenate(rows, 0)
    lg = np.full((70, sheet.shape[1], 3), 20, np.uint8)
    x = 10
    for vn in vnames:
        cv2.rectangle(lg, (x, 12), (x + 18, 30), VIEW_COL.get(vn, (60, 200, 200)), -1)
        put_text(lg, vn, (x + 24, 8), 17)
        x += 130
    cv2.rectangle(lg, (x, 12), (x + 18, 30), (40, 40, 40), -1); put_text(lg, "fotoğrafsız dolgu", (x + 24, 8), 17)
    put_text(lg, "3. satır: kırmızı=koyu deri, turuncu=koyu ve foto boynundan gelmiş, sarı=iki görüş üst üste (binme), mavi=fotoğrafsız dolgu", (10, 40), 17)
    sheet = np.concatenate([sheet, lg], 0)
    put_text(sheet, name, (8, th - 30), 20)
    cv2.imwrite(str(out / "01_alti_gorunum.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])

    # cross-check: our texture vs the GLB texture written by the real pipeline
    try:
        import trimesh
        sc_ = trimesh.load(str(job / "model.glb"))
        geom = list(sc_.geometry.values())[0]
        gt = np.asarray(geom.visual.material.baseColorTexture.convert("RGB"), np.float32)
        metrics["glb_doku_farki_ort"] = round(float(np.abs(gt - tex.astype(np.float32)).mean()), 2)
    except Exception as e:  # noqa: BLE001
        metrics["glb_doku_farki_ort"] = f"hata: {e}"
    metrics["geometri"] = geo
    metrics["sure_s"] = round(time.time() - t0, 1)
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8")
    return metrics


def _max_or_none(values):
    vals = [v for v in values if v is not None]
    return max(vals) if vals else None


def key_numbers(m):
    """Paket kabul eşiklerinde kullanılan ana sayılar (GOREVLER.md → Kalite turu)."""
    r, g = m["regions"], m["geometri"]
    f = g.get("front", {})
    s45 = [g[v] for v in ("right45", "left45") if v in g]
    return {
        "boyun_koyu_%": r.get("boyun", {}).get("karanlik_%"),
        "cene_alt_yuzey_koyu_%": m.get("cene_alt_yuzey_koyu_%"),
        "cene_ucu_mm": f.get("cene_ucu_model_eksi_foto_mm"),
        "alt_yuz_genislik_mm": f.get("yuz_genisligi_cene_alti_model_eksi_foto_mm"),
        # Eksik ölçüm 0 sayılmaz (0 eşiği geçerdi): None kalır, kabul tablosunda YOK olur.
        "cene_45_arka_plan_%": _max_or_none(x.get("cene_alt", {}).get("arka_plan") for x in s45),
        "cene_45_izdusum_farki": _max_or_none(x.get("yeniden_izdusum_lum_farki", {}).get("cene_alt") for x in s45),
        "kulak_on_izdusum_farki": f.get("yeniden_izdusum_lum_farki", {}).get("kulak"),
        "kulak_fotosuz_%": round(100 - r["kulak"]["foto_kapsama_%"], 1) if "kulak" in r else None,
    }


def write_index(allm):
    import html
    cols = list(next(iter(allm.values()))["ana_sayilar"].keys()) if allm else []
    css = {"PASS": "ok", "FAIL": "kotu"}

    def cell(m, c):
        r = m.get("kabul", {}).get("olcutler", {}).get(c)
        if r is None:
            return f"<td>{m['ana_sayilar'][c]}</td>"
        return f"<td class='{css.get(r['sonuc'], 'bos')}'>{m['ana_sayilar'][c]} {html.escape(r['sonuc'])}</td>"

    rows = "".join("<tr><td>" + html.escape(p) + "</td>" + "".join(cell(m, c) for c in cols)
                   + f"<td class='{css.get(m.get('kabul', {}).get('genel'), 'bos')}'>{m.get('kabul', {}).get('genel', '')}</td></tr>"
                   for p, m in allm.items())
    esik = "<tr><th>eşik</th>" + "".join(f"<th>{html.escape(kabul.esik_metni(c)) if c in kabul.OLCUTLER else ''}</th>" for c in cols) + "<th></th></tr>"
    figs = []
    for p in allm:
        imgs = sorted((OUT / p).glob("*.jpg"))
        order = sorted(imgs, key=lambda i: ("04", "01", "02", "03").index(i.name[:2]) if i.name[:2] in ("01", "02", "03", "04") else 9)
        figs.append(f"<h2 id='{html.escape(p)}'>{html.escape(p)}</h2>" + "".join(
            f"<figure><img src='{p}/{i.name}' loading='lazy'><figcaption>{i.name}</figcaption></figure>" for i in order))
    doc = f"""<!DOCTYPE html><html lang="tr"><head><meta charset="utf-8"><title>Kalite tanısı</title>
<style>body{{font:15px/1.5 system-ui,sans-serif;margin:24px auto;max-width:1600px;padding:0 16px;background:#111;color:#ddd}}
table{{border-collapse:collapse;margin:8px 0 24px}}td,th{{border:1px solid #333;padding:4px 8px;text-align:right}}th{{background:#222}}
img{{max-width:100%;border:1px solid #333}}figcaption{{color:#888;font-size:13px}}
.ok{{background:#16391f}}.kotu{{background:#4a1616}}.bos{{background:#3a3416}}</style></head><body>
<h1>Kalite tanısı (yalnız yerel; buluta/AI'ye gönderme)</h1>
<p>01: altı görünüm (doku / hangi fotoğraftan geldi / sorun haritası) · 02: fotoğraf üstünde model ve foto yüz sınırları ·
03: son doku aynı kamerayla yeniden çizildi, fotoğrafla fark. Eşikler: GOREVLER.md → Kalite turu.</p>
<table><tr><th>iş</th>{''.join(f'<th>{html.escape(c)}</th>' for c in cols)}<th>P6 genel</th></tr>{esik}{rows}</table>{''.join(figs)}</body></html>"""
    (OUT / "index.html").write_text(doc, encoding="utf-8")


def main():
    jobs = sys.argv[1:]
    temel_yolu = None
    if "--temel" in jobs:
        i = jobs.index("--temel")
        temel_yolu = jobs[i + 1]
        del jobs[i:i + 2]
    temel = kabul.temel_yukle(temel_yolu)
    if not jobs:
        jobs = sorted(str(p) for p in (REPO / "jobs").glob("diag_*") if (p / "fit.npz").exists())
    layout = load_uv_layout(ASSETS, size=2048, cache_dir=CACHE)
    insp = FaceInspector(ASSETS)
    allm = {}
    for j in jobs:
        if not (Path(j) / "fit.npz").exists():
            print(j, "fit.npz yok, atlandı", flush=True)
            continue
        m = run_person(j, insp, layout)
        m["ana_sayilar"] = key_numbers(m)
        m["kabul"] = kabul.degerlendir(m["ana_sayilar"], temel.get(kabul.anahtar(Path(j).resolve().name)))
        (OUT / Path(j).resolve().name / "metrics.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
        allm[Path(j).resolve().name] = m
        print(Path(j).name, json.dumps(m["ana_sayilar"], ensure_ascii=False), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ozet.json").write_text(json.dumps(allm, ensure_ascii=False, indent=1), encoding="utf-8")
    write_index(allm)
    if allm:
        print("\nP6 kabul (tools/kabul.py):\n" + kabul.tablo({p: m["kabul"] for p, m in allm.items()}), flush=True)
    print("Kanıt sayfası:", OUT / "index.html")


if __name__ == "__main__":
    main()
