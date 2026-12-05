"""FLAME 2023 Open ağı için kendi UV düzenimizi bir kez üretir.

FLAME'in resmî UV'si NC lisanslı doku paketinde geldiği için kullanmıyoruz (KARAR.md).
Topoloji sabit olduğundan UV'yi bir kez üretip dosyaya yazıyoruz; hattın geri kalanı bu dosyayı okur.

Yüz bölgesi (FLAME_masks 'face', burun dahil) LSCM ile tek parça açılır, böylece yüzden ve
burundan dikiş geçmez. Kafanın geri kalanını xatlas (MIT) parçalara ayırır; iki kısım aynı
dokuya xatlas ile yerleştirilir. Yüz, dokuda diğer bölgelere göre FACE_BOOST kat daha
yüksek çözünürlük alır.

Çıktı: vision/models/flame_uv.npz
  vt        (N, 2)    float32  UV koordinatları, [0, 1], v yukarı (glTF'e yazarken 1 - v)
  ft        (9976, 3) int32    üçgen başına vt indeksleri, FLAME üçgen sırasıyla aynı
  flame_id  (N,)      uint16   her UV vertex'inin karşılık geldiği FLAME vertex'i (GLB'de _FLAME_ID)

Çalıştırma: .venv/bin/python vision/fit/make_uv.py
"""

import pickle
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import lsqr
import xatlas

MODELS = Path(__file__).resolve().parent.parent / "models"
FLAME_PKL = MODELS / "flame2023_Open.pkl"
MASKS_PKL = MODELS / "FLAME_masks.pkl"
OUT = MODELS / "flame_uv.npz"

FACE_BOOST = 1.6  # yüzün dokudaki doğrusal çözünürlük çarpanı
LIP_FRONT_Z = 0.6  # normali öne bundan az bakan dudak üçgenleri yüz parçasına girmez


def load_pickle(path):
    # FLAME ve maskeleri resmî olarak yalnız pickle biçiminde dağıtılıyor. Dosyalar
    # flame.is.tue.mpg.de'den indirildi; içlerinde yalnız numpy ve scipy.sparse nesneleri var
    # (opcode'larla kontrol edildi). Başka kaynaktan gelen pkl'yi bununla açma.
    with open(path, "rb") as fh:
        return pickle.load(fh, encoding="latin1")


def tri_area(p, f):
    e1, e2 = p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]
    if p.shape[1] == 2:
        return 0.5 * (e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])  # işaretli
    return 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)


def lscm(v, f):
    """Disk benzeri (delikli olabilir) bir ağı açılı-korur biçimde düzleme açar.

    v: (n, 3), f: (m, 3) yerel indeksler. Dönen (n, 2) UV, 3B ile aynı ölçekte.
    """
    n, m = len(v), len(f)
    p0, p1, p2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    ex = p1 - p0
    ex /= np.linalg.norm(ex, axis=1, keepdims=True)
    nrm = np.cross(p1 - p0, p2 - p0)
    area2 = np.linalg.norm(nrm, axis=1)
    ey = np.cross(nrm / area2[:, None], ex)
    # Üçgen köşelerinin kendi düzlemindeki karmaşık koordinatları.
    z = [((q - p0) * ex).sum(1) + 1j * ((q - p0) * ey).sum(1) for q in (p0, p1, p2)]
    w = np.stack([z[2] - z[1], z[0] - z[2], z[1] - z[0]], 1) / np.sqrt(area2)[:, None]

    rows = np.repeat(np.arange(m), 3)
    cols = f.ravel()
    a, b = w.real.ravel(), w.imag.ravel()
    # Gerçek kısım: a*u - b*v ; sanal kısım: b*u + a*v
    A = sp.vstack([
        sp.csr_matrix((np.r_[a, -b], (np.r_[rows, rows], np.r_[cols, cols + n])), shape=(m, 2 * n)),
        sp.csr_matrix((np.r_[b, a], (np.r_[rows, rows], np.r_[cols, cols + n])), shape=(m, 2 * n)),
    ]).tocsc()

    # İki uzak noktayı (sağ ve sol yanak ucu) 3B'deki x,y konumlarına sabitle.
    pins = [int(np.argmin(v[:, 0])), int(np.argmax(v[:, 0]))]
    pin_cols = pins + [i + n for i in pins]
    pin_vals = np.r_[v[pins, 0], v[pins, 1]]
    free = np.setdiff1d(np.arange(2 * n), pin_cols)
    rhs = -A[:, pin_cols] @ pin_vals
    x = np.zeros(2 * n)
    x[pin_cols] = pin_vals
    x[free] = lsqr(A[:, free], rhs, atol=1e-12, btol=1e-12, iter_lim=20000)[0]
    uv = np.c_[x[:n], x[n:]]
    if tri_area(uv, f).sum() < 0:  # ayna görüntüsü çıktıysa çevir
        uv[:, 0] *= -1
    # 3B alanıyla aynı ölçeğe getir.
    uv *= np.sqrt(tri_area(v, f).sum() / tri_area(uv, f).sum())
    return uv


def unwrap_rest(v, f):
    """Yüz dışındaki üçgenleri xatlas ile parçalara ayırıp açar; UV'yi 3B ölçeğine getirir."""
    atlas = xatlas.Atlas()
    atlas.add_mesh(v, f.astype(np.uint32))
    chart = xatlas.ChartOptions()
    chart.fix_winding = True  # parçalar ayna görüntüsü çıkmasın
    atlas.generate(chart_options=chart)
    vmap, ft, vt = atlas[0]
    vt = vt * np.sqrt(tri_area(v, f).sum() / np.abs(tri_area(vt, ft)).sum())
    return vt, ft, vmap


def face_triangles(v, f, face_mask, lips_mask):
    """Yüz parçasına girecek üçgenler: yüz maskesi, dudakların ağız içine dönük yüzeyi hariç.

    Dudak iç yüzeyi düzleme açılınca üst üste biniyor; fotoğrafta da görünmediği için
    xatlas'a bırakılır.
    """
    face_set = np.zeros(len(v), bool)
    face_set[face_mask] = True
    lips_set = np.zeros(len(v), bool)
    lips_set[lips_mask] = True
    nrm = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    is_face = face_set[f].all(1)
    if np.median(nrm[is_face, 2]) < 0:  # sarım yönü içe bakıyorsa normali çevir
        nrm = -nrm
    is_face &= ~(lips_set[f].any(1) & (nrm[:, 2] < LIP_FRONT_Z))
    # Yalnız en büyük bağlı parçayı tut; kopuk kalan küçük adalar xatlas'a gider.
    idx = np.where(is_face)[0]
    n = len(v)
    tri_of = np.repeat(idx, 3)
    adj = sp.coo_matrix((np.ones(len(tri_of)), (tri_of, f[idx].ravel())), shape=(len(f), n)).tocsr()
    tt = (adj @ adj.T).tocoo()
    _, lab = connected_components(sp.coo_matrix((np.ones(tt.nnz), (tt.row, tt.col)), shape=(len(f), len(f))), directed=False)
    main_label = np.bincount(lab[idx]).argmax()
    return is_face & (lab == main_label)


def make_uv(v, f, face_mask, lips_mask):
    is_face_tri = face_triangles(v, f, face_mask, lips_mask)

    # Yüz parçası: yerel indekslerle LSCM.
    ff = f[is_face_tri]
    face_ids, ff_local = np.unique(ff, return_inverse=True)
    ff_local = ff_local.reshape(-1, 3)
    uv_face = lscm(v[face_ids], ff_local) * FACE_BOOST

    # Geri kalan: xatlas.
    fr = f[~is_face_tri]
    uv_rest, fr_local, rest_ids = unwrap_rest(v, fr)

    # İki kısmı tek UV ağında birleştirip xatlas ile tek dokuya yerleştir.
    uv_all = np.r_[uv_face, uv_rest].astype(np.float32)
    ids_all = np.r_[face_ids, rest_ids]
    ft_all = np.empty_like(f)
    ft_all[is_face_tri] = ff_local
    ft_all[~is_face_tri] = fr_local + len(uv_face)

    pack = xatlas.PackOptions()
    pack.resolution = 2048
    pack.padding = 4
    pack.bilinear = True
    atlas = xatlas.Atlas()
    atlas.add_uv_mesh(uv_all, ft_all.astype(np.uint32))
    atlas.generate(pack_options=pack)
    vmap, ft, vt = atlas[0]
    return vt.astype(np.float32), ft.astype(np.int32), ids_all[vmap].astype(np.uint16)


def overlap_pixels(vt, ft, size=2048):
    """UV'de birden fazla üçgenin düştüğü piksel sayısı (piksel merkezleriyle)."""
    cnt = np.zeros((size, size), np.uint8)
    pts = vt * size
    for tri in ft:
        q = pts[tri]
        x0, y0 = np.floor(q.min(0)).astype(int)
        x1, y1 = np.ceil(q.max(0)).astype(int)
        xs, ys = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
        w = [(b[0] - a[0]) * (ys - a[1]) - (b[1] - a[1]) * (xs - a[0])
             for a, b in ((q[0], q[1]), (q[1], q[2]), (q[2], q[0]))]
        inside = ((w[0] > 0) & (w[1] > 0) & (w[2] > 0)) | ((w[0] < 0) & (w[1] < 0) & (w[2] < 0))
        cnt[y0:y1, x0:x1] += inside
    return int((cnt > 1).sum())


def check(v, f, vt, ft, flame_id, face_mask):
    assert ft.shape == f.shape, (ft.shape, f.shape)
    # Üçgen sırası ve köşe sırası FLAME ile birebir aynı olmalı.
    assert np.array_equal(flame_id[ft], f.astype(np.int64)), "üçgen sırası değişmiş"
    assert set(np.unique(flame_id)) == set(range(len(v))), "eksik FLAME vertex'i var"
    assert vt.min() >= 0.0 and vt.max() <= 1.0, (vt.min(), vt.max())
    overlap = overlap_pixels(vt, ft)
    assert overlap == 0, f"UV'de {overlap} piksel üst üste biniyor"


def main():
    model = load_pickle(FLAME_PKL)
    masks = load_pickle(MASKS_PKL)
    v = np.asarray(model["v_template"], dtype=np.float64)
    f = np.asarray(model["f"], dtype=np.int64)
    face_mask = np.asarray(masks["face"])

    vt, ft, flame_id = make_uv(v, f, face_mask, np.asarray(masks["lips"]))
    check(v, f, vt, ft, flame_id, face_mask)
    np.savez(OUT, vt=vt, ft=ft, flame_id=flame_id)
    print(f"FLAME: {len(v)} vertex, {len(f)} üçgen")
    print(f"UV:    {len(vt)} vertex ({len(vt) - len(v)} dikiş kopyası) -> {OUT}")
    nose_tris = np.isin(f, masks["nose"]).all(1)
    is_face_tri = face_triangles(v, f, face_mask, masks["lips"])
    area = tri_area(v, f)
    share = area[nose_tris & is_face_tri].sum() / area[nose_tris].sum()
    print(f"Yüz tek parça; burun yüzeyinin %{share * 100:.0f}'i bu parçada "
          f"(kalanı burun deliği içi). Üst üste binme yok.")


if __name__ == "__main__":
    main()
