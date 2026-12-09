"""Logika inferensi untuk web Cek Penyakit Kulit (model v10).

Praproses, prediksi, aturan keputusan, dan penanda area dibuat sama dengan
notebook pelatihan, supaya angka di web setara dengan hasil uji.
"""
from __future__ import annotations

import io
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy import ndimage

import keras
import tensorflow as tf

NAMA_MODEL = "v10_320_degradasi.keras"
WARNA_PENANDA = (255, 106, 0)
WARNA_TEPI = (0, 0, 0)
SISI_MAKS = 4000

# (kata kunci pada nama folder kelas, nama tampil, penjelasan singkat)
INFO_KELAS = [
    (("eczema",), "Eksim (dermatitis)",
     "Kulit merah, kering, dan gatal, kadang bersisik atau melepuh. Sering kambuh dan dipicu iritasi atau alergi."),
    (("atopic",), "Dermatitis atopik",
     "Peradangan kulit kronis yang membuat kulit sangat kering dan gatal. Sering muncul sejak kecil dan mudah kambuh."),
    (("melanoma",), "Melanoma",
     "Kanker kulit yang berasal dari sel pigmen dan berbahaya bila terlambat ditangani. Segera periksakan ke dokter kulit."),
    (("basal", "bcc"), "Karsinoma sel basal (BCC)",
     "Kanker kulit yang tumbuh lambat, sering berupa benjolan mengilap atau luka yang tidak kunjung sembuh. Perlu diperiksa dokter."),
    (("nevi", "melanocytic"), "Tahi lalat (nevus melanositik)",
     "Kumpulan sel pigmen yang umumnya jinak. Pantau bila berubah bentuk, warna, atau ukuran."),
    (("seborrheic",), "Keratosis seboroik dan tumor jinak lain",
     "Bintil cokelat atau hitam yang tampak seperti menempel di kulit. Umumnya jinak dan sering muncul seiring usia."),
    (("keratosis-like", "bkl"), "Lesi mirip keratosis jinak",
     "Bercak atau benjolan jinak akibat penebalan kulit, termasuk bercak akibat sinar matahari."),
    (("psoriasis", "lichen"), "Psoriasis dan lichen planus",
     "Bercak merah dengan sisik tebal akibat peradangan kronis. Lichen planus tampak sebagai bintik ungu yang gatal."),
    (("tinea", "fungal", "ringworm"), "Infeksi jamur (tinea, kurap, kandidiasis)",
     "Ruam melingkar bersisik dan gatal akibat jamur. Biasanya membaik dengan obat antijamur dari dokter."),
    (("wart", "molluscum", "viral"), "Kutil, molluscum, dan infeksi virus lain",
     "Benjolan kecil akibat infeksi virus, misalnya kutil atau molluscum contagiosum."),
]


def info_kelas(nama_folder: str) -> tuple[str, str]:
    low = nama_folder.lower()
    for kunci, nama, deskripsi in INFO_KELAS:
        if any(k in low for k in kunci):
            return nama, deskripsi
    return nama_folder, ""


@dataclass
class Bundle:
    model: keras.Model
    kelas: list
    nama: list
    deskripsi: list
    ambang: dict
    img_size: int
    idx_grup: list
    idx_mel: int
    versi: str


@dataclass
class Hasil:
    probs: np.ndarray
    status: str            # "kelas" | "kelompok" | "tidak_yakin"
    top: int
    p_top: float
    p_grup: float
    p_mel: float
    peringatan_mel: bool
    kotak: tuple | None
    sumber_kotak: str | None   # "warna" | "gradcam" | None
    ukuran: tuple
    catatan_foto: list = field(default_factory=list)
    detik: float = 0.0


def cari_folder_model(induk: Path) -> Path | None:
    for kandidat in (induk / "model", induk):
        if (kandidat / NAMA_MODEL).exists():
            return kandidat
    return None


def muat_bundle(folder: Path) -> Bundle:
    kelas = json.loads((folder / "class_names.json").read_text(encoding="utf-8"))
    ambang = json.loads((folder / "ambang.json").read_text(encoding="utf-8"))
    img_size = 320
    cfg = folder / "config_v10.json"
    if cfg.exists():
        img_size = int(json.loads(cfg.read_text(encoding="utf-8")).get("img_size", 320))

    def cari(kata):
        for i, n in enumerate(kelas):
            if kata in n.lower():
                return i
        return -1

    idx_grup = [i for i in (cari("eczema"), cari("atopic"), cari("psoriasis"), cari("tinea")) if i >= 0]
    idx_mel = cari("melanoma")
    pasangan = [info_kelas(n) for n in kelas]
    model = keras.models.load_model(folder / NAMA_MODEL, compile=False)
    versi = f"{NAMA_MODEL}:{(folder / NAMA_MODEL).stat().st_mtime_ns}:{json.dumps(ambang, sort_keys=True)}"
    return Bundle(model, kelas, [p[0] for p in pasangan], [p[1] for p in pasangan],
                  ambang, img_size, idx_grup, idx_mel, versi)


def buka_gambar(data: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(data))
    img = ImageOps.exif_transpose(img).convert("RGB")
    if max(img.size) > SISI_MAKS:
        img.thumbnail((SISI_MAKS, SISI_MAKS), Image.LANCZOS)
    return img


def siapkan(img: Image.Image, img_size: int):
    """Potong persegi dari tengah lalu resize bicubic, rentang 0-255 (sama dengan notebook)."""
    arr = np.asarray(img, dtype=np.float32)
    h, w = arr.shape[:2]
    sisi = min(h, w)
    off_h, off_w = (h - sisi) // 2, (w - sisi) // 2
    crop = tf.image.crop_to_bounding_box(tf.constant(arr), off_h, off_w, sisi, sisi)
    x = tf.image.resize(crop, [img_size, img_size], method="bicubic", antialias=True)
    x = tf.clip_by_value(x, 0.0, 255.0).numpy()
    return x, (off_w, off_h, sisi)


def putuskan(p: np.ndarray, ambang: dict, idx_grup: list, idx_mel: int):
    p_top = float(p.max())
    p_grup = float(p[idx_grup].sum()) if idx_grup else 0.0
    if p_top >= ambang["kelas"]:
        status = "kelas"
    elif p_grup >= ambang["grup"]:
        status = "kelompok"
    else:
        status = "tidak_yakin"
    p_mel = float(p[idx_mel]) if idx_mel >= 0 else 0.0
    return status, p_top, p_grup, p_mel, p_mel >= ambang["melanoma"]


def grad_cam(model: keras.Model, x: np.ndarray, kelas: int):
    base = next(l for l in model.layers if isinstance(l, keras.Model))
    kepala = model.layers[model.layers.index(base) + 1:]
    batch = tf.convert_to_tensor(x[None])
    with tf.GradientTape() as tape:
        fmap = base(batch, training=False)
        tape.watch(fmap)
        z = fmap
        for layer in kepala:
            z = layer(z)
        skor = z[0, kelas]
    grad = tape.gradient(skor, fmap)
    bobot = tf.reduce_mean(grad, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(fmap * bobot, axis=-1))[0].numpy()
    return cam / (cam.max() + 1e-8)


def kotak_dari_cam(cam: np.ndarray, img_size: int, ambang: float = 0.6):
    besar = tf.image.resize(cam[..., None], [img_size, img_size], method="bilinear").numpy()[..., 0]
    label, _ = ndimage.label(besar >= ambang)
    puncak = np.unravel_index(besar.argmax(), besar.shape)
    ys, xs = np.where(label == label[puncak])
    return xs.min(), ys.min(), xs.max(), ys.max()


def _isi_non_kulit(a: np.ndarray) -> np.ndarray:
    """Ganti piksel yang jelas bukan kulit (rambut, latar hitam, sudut gelap) dengan warna kulit tipikal.

    Piksel sangat gelap dengan warna netral (kehitaman, tanpa semburat cokelat atau merah)
    dianggap bukan lesi. Tahi lalat cokelat tidak ikut terhapus karena warnanya tidak netral.
    """
    y, cb, cr = a[..., 0], a[..., 1], a[..., 2]
    gelap = (y < 50) & (np.abs(cb - 128) <= 12) & (np.abs(cr - 128) <= 12)
    # Hanya gumpalan gelap yang menyentuh tepi foto (rambut, latar, sudut). Gumpalan gelap di
    # tengah foto bisa saja tahi lalat yang gelap, jadi tidak dihapus.
    lab, n = ndimage.label(gelap)
    if n:
        di_tepi = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
        gelap = np.isin(lab, di_tepi[di_tepi > 0])
    gelap = ndimage.binary_dilation(gelap, iterations=2)
    if gelap.mean() > 0.6 or not gelap.any() or not (~gelap).any():
        return a
    hasil = a.copy()
    hasil[gelap] = np.median(a[~gelap].reshape(-1, 3), axis=0)
    return hasil


def _kotak_kontras(img: Image.Image, ukuran: int = 256, pad: float = 0.08):
    """Cari area lesi dari kontras warna terhadap kulit di sekitarnya.

    Mengembalikan (x0, y0, x1, y1) pada koordinat gambar asli, atau None bila
    lesi tidak cukup jelas terpisah dari kulit sekitarnya.
    """
    img = img.convert("RGB")
    w, h = img.size
    sk = ukuran / max(w, h)
    kecil = img.resize((max(8, int(w * sk)), max(8, int(h * sk))), Image.BILINEAR)
    a = _isi_non_kulit(np.asarray(kecil.convert("YCbCr"), dtype="float32"))
    a[..., 0] *= 0.35
    H, W = a.shape[:2]
    a = np.stack([ndimage.gaussian_filter(a[..., c], sigma=2.0) for c in range(3)], -1)
    asli = a.copy()
    asli[..., 0] /= 0.35  # warna dengan kecerahan penuh, untuk membandingkan antar gumpalan
    yy, xx = np.mgrid[0:H, 0:W]
    r = np.sqrt(((yy - H / 2) / (H / 2)) ** 2 + ((xx - W / 2) / (W / 2)) ** 2)
    latar = np.median(a[r < 0.95].reshape(-1, 3), axis=0)
    d = np.sqrt(((a - latar) ** 2).sum(-1))
    d[r >= 0.95] = 0.0
    v = d[r < 0.95]
    hist, edges = np.histogram(v, bins=64)
    if hist.sum() == 0:
        return None
    p = hist / hist.sum()
    om = np.cumsum(p)
    mu = np.cumsum(p * (edges[:-1] + edges[1:]) / 2)
    sb = (mu[-1] * om - mu) ** 2 / (om * (1 - om) + 1e-9)
    t = (edges[:-1] + edges[1:])[np.argmax(sb)] / 2
    mask = d > t
    mask = ndimage.binary_opening(mask, iterations=2)
    mask = ndimage.binary_closing(mask, iterations=3)
    mask = ndimage.binary_fill_holes(mask)
    lab, n = ndimage.label(mask)
    kand = []
    for k in range(1, n + 1):
        ys, xs = np.where(lab == k)
        area = len(ys) / (H * W)
        if area < 0.01 or area > 0.80:
            continue
        dc = np.sqrt((ys.mean() / H - 0.5) ** 2 + (xs.mean() / W - 0.5) ** 2)
        kand.append((area * (1 - 1.2 * dc), area, k, asli[lab == k].mean(0)))
    if not kand:
        return None
    kand.sort(key=lambda c: -c[0])
    terbaik = kand[0]
    # Gabungkan gumpalan lain hanya bila ukurannya sepadan DAN warnanya mirip lesi utama.
    # Dengan begitu sarung tangan, kain, atau bayangan di pinggir foto tidak ikut terbingkai.
    pilih = [k for sc, ar, k, warna in kand
             if sc > 0 and ar >= 0.25 * terbaik[1] and sc >= 0.3 * terbaik[0]
             and float(np.linalg.norm(warna - terbaik[3])) <= 20.0]
    if not pilih:
        return None
    sel = np.isin(lab, pilih)
    ys, xs = np.where(sel)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    # Area yang menempel ke bingkai biasanya bayangan, gradasi cahaya, atau benda lain, bukan lesi.
    if x0 < 0.03 * W or x1 > 0.97 * W or y0 < 0.03 * H or y1 > 0.97 * H:
        return None
    bw, bh = x1 - x0, y1 - y0
    x0 = max(0, x0 - pad * bw)
    x1 = min(W - 1, x1 + pad * bw)
    y0 = max(0, y0 - pad * bh)
    y1 = min(H - 1, y1 + pad * bh)
    if (x1 - x0) * (y1 - y0) > 0.6 * W * H:
        return None
    return (float(x0 / W * w), float(y0 / H * h), float(x1 / W * w), float(y1 / H * h))


def _kotak_kmeans(img: Image.Image, ukuran: int = 192, pad: float = 0.06):
    """Cadangan untuk lesi besar yang hampir memenuhi bingkai foto (foto jarak dekat).

    Memisahkan kulit dan lesi dengan k-means dua warna. Lesi dipilih sebagai klaster
    yang paling sedikit menempel ke tepi bingkai.
    """
    img = img.convert("RGB")
    w, h = img.size
    sk = ukuran / max(w, h)
    kecil = img.resize((max(8, int(w * sk)), max(8, int(h * sk))), Image.BILINEAR)
    a = _isi_non_kulit(np.asarray(kecil.convert("YCbCr"), dtype="float32"))
    a[..., 0] *= 0.5
    a = np.stack([ndimage.gaussian_filter(a[..., c], sigma=1.5) for c in range(3)], -1)
    H, W = a.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W]
    r = np.sqrt(((yy - H / 2) / (H / 2)) ** 2 + ((xx - W / 2) / (W / 2)) ** 2)
    pakai = r < 0.95
    X = a[pakai]
    med = np.median(X, axis=0)
    c1 = X[np.argmax(np.linalg.norm(X - med, axis=1))]
    c2 = X[np.argmax(np.linalg.norm(X - c1, axis=1))]
    C = np.stack([c1, c2])
    for _ in range(12):
        lab = np.argmin(((X[:, None, :] - C[None]) ** 2).sum(-1), axis=1)
        for k in (0, 1):
            if (lab == k).any():
                C[k] = X[lab == k].mean(0)
    if float(np.linalg.norm(C[0] - C[1])) < 30:
        return None  # warna kulit dan "lesi" nyaris sama: tidak ada lesi yang jelas
    full = np.zeros((H, W), dtype=int)
    full[pakai] = np.argmin(((X[:, None, :] - C[None]) ** 2).sum(-1), axis=1)
    tepi = (r > 0.8) & pakai
    frak = [((full == k) & pakai & tepi).sum() / max(1, ((full == k) & pakai).sum()) for k in (0, 1)]
    frak_lesi = float(min(frak))
    mask = (full == int(np.argmin(frak))) & pakai
    mask = ndimage.binary_opening(mask, iterations=2)
    mask = ndimage.binary_closing(mask, iterations=3)
    mask = ndimage.binary_fill_holes(mask)
    lab2, n = ndimage.label(mask)
    kand = []
    for k in range(1, n + 1):
        ar = (lab2 == k).sum() / (H * W)
        if ar >= 0.02:
            kand.append((ar, k))
    if not kand:
        return None
    kand.sort(reverse=True)
    pilih = [k for ar, k in kand if ar >= 0.25 * kand[0][0]]
    ys, xs = np.where(np.isin(lab2, pilih))
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    bw, bh = x1 - x0, y1 - y0
    x0 = max(0, x0 - pad * bw)
    x1 = min(W - 1, x1 + pad * bw)
    y0 = max(0, y0 - pad * bh)
    y1 = min(H - 1, y1 + pad * bh)
    if (x1 - x0) * (y1 - y0) > 0.92 * W * H:
        return None
    return (float(x0 / W * w), float(y0 / H * h), float(x1 / W * w), float(y1 / H * h)), frak_lesi


def _kotak_blob(img: Image.Image, ukuran: int = 256, pad: float = 0.12, puncak_min: float = 14.0):
    """Cari gumpalan kecil-sedang yang menonjol dari kulit di sekitarnya (misalnya tahi lalat).

    Memakai selisih dua blur Gaussian pada beberapa skala, sehingga gradasi cahaya, bayangan
    lebar, dan pita warna di tepi foto tidak ikut terhitung sebagai lesi.
    """
    img = img.convert("RGB")
    w, h = img.size
    sk = ukuran / max(w, h)
    kecil = img.resize((max(8, int(w * sk)), max(8, int(h * sk))), Image.BILINEAR)
    a = _isi_non_kulit(np.asarray(kecil.convert("YCbCr"), dtype="float32"))
    a[..., 0] *= 0.5
    H, W = a.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W]
    r = np.sqrt(((yy - H / 2) / (H / 2)) ** 2 + ((xx - W / 2) / (W / 2)) ** 2)
    bobot_tengah = 1.0 - 0.35 * np.clip(r, 0, 1.2)
    m = max(2, int(0.05 * min(H, W)))
    tepi = np.zeros((H, W), bool)
    tepi[:m] = tepi[-m:] = True
    tepi[:, :m] = tepi[:, -m:] = True
    terbaik = None
    for s in (2.5, 4, 6, 9, 13, 19, 27):
        gs = np.stack([ndimage.gaussian_filter(a[..., c], s) for c in range(3)], -1)
        gb = np.stack([ndimage.gaussian_filter(a[..., c], 2.5 * s) for c in range(3)], -1)
        resp = np.linalg.norm(gs - gb, axis=-1)
        resp[tepi] = 0.0
        skor = resp * bobot_tengah
        loc = np.unravel_index(np.argmax(skor), skor.shape)
        if terbaik is None or skor[loc] > terbaik[0]:
            terbaik = (float(skor[loc]), s, loc, resp)
    _, s, loc, resp = terbaik
    puncak = float(resp[loc])
    if puncak < puncak_min:
        return None  # tidak ada gumpalan yang cukup menonjol
    lab, _ = ndimage.label(resp >= 0.5 * puncak)
    ys, xs = np.where(lab == lab[loc])
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    bw, bh = x1 - x0, y1 - y0
    x0 = max(0, x0 - pad * bw - s)
    x1 = min(W - 1, x1 + pad * bw + s)
    y0 = max(0, y0 - pad * bh - s)
    y1 = min(H - 1, y1 + pad * bh + s)
    if (x1 - x0) * (y1 - y0) > 0.55 * W * H:
        return None
    return (float(x0 / W * w), float(y0 / H * h), float(x1 / W * w), float(y1 / H * h))


def _kotak_kemerahan(img: Image.Image, ukuran: int = 256, pad: float = 0.06, kontras_min: float = 8.0):
    """Cari area kulit yang lebih merah dari kulit di sekitarnya (ruam yang menyebar)."""
    img = img.convert("RGB")
    w, h = img.size
    sk = ukuran / max(w, h)
    kecil = img.resize((max(8, int(w * sk)), max(8, int(h * sk))), Image.BILINEAR)
    a = np.asarray(kecil.convert("YCbCr"), dtype="float32")
    a2 = _isi_non_kulit(a)
    kulit = ~(a2 != a).any(-1)
    H, W = a.shape[:2]
    merah = ndimage.gaussian_filter(a2[..., 2] - a2[..., 1], 3.0)  # Cr - Cb: semburat merah
    med = float(np.median(merah[kulit]))
    mad = float(np.median(np.abs(merah[kulit] - med))) + 1e-6
    z = (merah - med) / (1.4826 * mad)
    mask = (z > 1.2) & kulit
    mask = ndimage.binary_opening(mask, iterations=2)
    mask = ndimage.binary_closing(mask, iterations=4)
    mask = ndimage.binary_fill_holes(mask)
    lab, n = ndimage.label(mask)
    kand = []
    for k in range(1, n + 1):
        ar = (lab == k).sum() / (H * W)
        if ar >= 0.02:
            kand.append((ar, k))
    if not kand:
        return None
    kand.sort(reverse=True)
    sel = np.isin(lab, [k for ar, k in kand if ar >= 0.25 * kand[0][0]])
    if float(merah[sel].mean() - med) < kontras_min:
        return None  # nyaris tidak lebih merah dari kulit sekitarnya
    ys, xs = np.where(sel)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    bw, bh = x1 - x0, y1 - y0
    x0 = max(0, x0 - pad * bw)
    x1 = min(W - 1, x1 + pad * bw)
    y0 = max(0, y0 - pad * bh)
    y1 = min(H - 1, y1 + pad * bh)
    if (x1 - x0) * (y1 - y0) > 0.7 * W * H:
        return None
    return (float(x0 / W * w), float(y0 / H * h), float(x1 / W * w), float(y1 / H * h))


def kotak_lesi(img: Image.Image):
    """Perkiraan lokasi lesi dari warna. Mengembalikan (x0, y0, x1, y1) atau None."""
    w, h = img.size

    def luas(k):
        return (k[2] - k[0]) * (k[3] - k[1]) / (w * h)

    hasil_km = _kotak_kmeans(img)
    penuh, frak = hasil_km if hasil_km is not None else (None, 1.0)
    # Lesi besar yang hampir memenuhi bingkai: gumpalannya hampir tidak menyentuh tepi foto.
    # Gradasi cahaya pada kulit biasanya menyebar sampai ke tepi, jadi ditolak di sini.
    if penuh is not None and luas(penuh) >= 0.6 and frak <= 0.15:
        return penuh
    gumpalan = _kotak_blob(img)
    if gumpalan is not None:
        lebar, tinggi = (gumpalan[2] - gumpalan[0]) / w, (gumpalan[3] - gumpalan[1]) / h
        # Strip tipis biasanya pinggiran rambut atau bayangan, bukan lesi.
        if min(lebar, tinggi) < 0.1 and max(lebar, tinggi) > 3 * min(lebar, tinggi):
            gumpalan = None
    area = _kotak_kontras(img)
    if gumpalan is not None:
        cx, cy = (gumpalan[0] + gumpalan[2]) / 2, (gumpalan[1] + gumpalan[3]) / 2
        # Bila pencari area menemukan kotak sepadan yang memuat gumpalan (misalnya dua lesi
        # berdekatan), pakai itu. Kalau terlalu besar, itu kulit di sekitarnya, bukan lesi.
        if (area is not None and area[0] <= cx <= area[2] and area[1] <= cy <= area[3]
                and 0.9 * luas(gumpalan) <= luas(area) <= min(0.35, 4 * luas(gumpalan))):
            return area
        return gumpalan
    return area or (penuh if penuh is not None and frak <= 0.15 else None) or _kotak_kemerahan(img)


def kotak_gradcam(model: keras.Model, x: np.ndarray, offset: tuple, kelas: int, img_size: int,
                  ambang: float = 0.5, pad: float = 0.15):
    cam = grad_cam(model, x, kelas)
    if min(cam.shape) >= 5:
        cam = cam.copy()
        cam[:1, :] = 0
        cam[-1:, :] = 0
        cam[:, :1] = 0
        cam[:, -1:] = 0
    if cam.max() < 1e-6:
        return None
    cam = cam / cam.max()
    xmin, ymin, xmax, ymax = kotak_dari_cam(cam, img_size, ambang)
    bw, bh = xmax - xmin, ymax - ymin
    xmin = max(0, xmin - pad * bw)
    ymin = max(0, ymin - pad * bh)
    xmax = min(img_size - 1, xmax + pad * bw)
    ymax = min(img_size - 1, ymax + pad * bh)
    x0, y0, sisi = offset
    s = sisi / img_size
    return (float(x0 + xmin * s), float(y0 + ymin * s), float(x0 + xmax * s), float(y0 + ymax * s))


def catatan_kualitas(img: Image.Image) -> list:
    catatan = []
    w, h = img.size
    if min(w, h) < 224:
        catatan.append("Resolusi foto kecil. Gunakan foto yang sisi terpendeknya minimal 224 piksel.")
    g = img.convert("L")
    g.thumbnail((384, 384), Image.BILINEAR)
    arr = np.asarray(g, dtype="float32")
    rata = float(arr.mean())
    # Ketajaman diukur setelah kontras dinormalkan, supaya foto gelap atau terang tidak salah dikira buram.
    normal = (arr - rata) / (arr.std() + 1e-6)
    if ndimage.laplace(normal).var() < 0.008:
        catatan.append("Foto tampak buram. Coba foto ulang dengan fokus pada area yang bermasalah.")
    if rata < 55:
        catatan.append("Foto terlalu gelap. Gunakan cahaya yang lebih terang dan merata.")
    elif rata > 215:
        catatan.append("Foto terlalu terang. Hindari blitz yang langsung mengenai kulit.")
    return catatan


def analisis(b: Bundle, data: bytes) -> Hasil:
    mulai = time.perf_counter()
    img = buka_gambar(data)
    x, offset = siapkan(img, b.img_size)
    p = b.model(x[None], training=False).numpy()[0]
    status, p_top, p_grup, p_mel, peringatan = putuskan(p, b.ambang, b.idx_grup, b.idx_mel)
    top = int(p.argmax())

    kotak, sumber = kotak_lesi(img), "warna"
    if kotak is None:
        kotak = kotak_gradcam(b.model, x, offset, top, b.img_size)
        sumber = "gradcam" if kotak is not None else None

    return Hasil(p, status, top, p_top, p_grup, p_mel, peringatan, kotak, sumber,
                 img.size, catatan_kualitas(img), time.perf_counter() - mulai)


def gambar_penanda(img: Image.Image, kotak: tuple) -> Image.Image:
    hasil = img.convert("RGB").copy()
    d = ImageDraw.Draw(hasil)
    t = max(3, min(img.size) // 170)
    x0, y0, x1, y1 = kotak
    d.rectangle((x0 - 1, y0 - 1, x1 + 1, y1 + 1), outline=WARNA_TEPI, width=t + 2)
    d.rectangle(kotak, outline=WARNA_PENANDA, width=t)
    return hasil
