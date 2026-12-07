"""Modul 1b-2 - Praproses dan segmentasi: foto -> tampak atas -> potongan kotak 28x28.

Foto hanya diproses di memori; tidak ada yang ditulis ke disk.
"""
import cv2
import numpy as np

from template import ARUCO_DICT, H, W, sudut_marker_px

AMBANG_KEYAKINAN = 0.90   # keputusan proposal
AMBANG_TINTA = 0.008      # rasio piksel tinta; di bawahnya = kotak kosong. BELUM disetel (proposal: setel di data validasi)
MIN_KOMPONEN = 40         # piksel; komponen lebih kecil dianggap derau
MARGIN = 14               # px dibuang di tepi kotak agar garis cetak tidak ikut
AMBANG_BLUR = 30.0        # variansi Laplacian; BELUM dikalibrasi, hanya dipakai untuk peringatan


class FotoDitolak(Exception):
    """Foto tidak layak diproses; pesan berisi alasan untuk guru."""


def rapikan_foto(citra):
    """Foto (BGR/abu) -> (citra abu tampak-atas W x H, daftar peringatan)."""
    abu = cv2.cvtColor(citra, cv2.COLOR_BGR2GRAY) if citra.ndim == 3 else citra
    peringatan = []
    if abu.shape[0] * abu.shape[1] < 8_000_000:
        peringatan.append("Resolusi di bawah 8 MP (syarat proposal); akurasi bisa menurun.")

    detektor = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(ARUCO_DICT),
                                       cv2.aruco.DetectorParameters())
    sudut, ids, _ = detektor.detectMarkers(abu)
    ref = sudut_marker_px()
    ketemu = {}
    if ids is not None:
        for c, i in zip(sudut, ids.flatten()):
            if int(i) in ref:
                ketemu[int(i)] = c.reshape(4, 2)
    if len(ketemu) < 4:
        raise FotoDitolak(f"Hanya {len(ketemu)} dari 4 penanda sudut terdeteksi. Foto ulang: "
                          "keempat sudut harus terlihat utuh, tidak buram, tanpa bayangan.")

    src = np.vstack([ketemu[i] for i in range(4)]).astype(np.float32)   # 16 titik sudut
    dst = np.vstack([ref[i] for i in range(4)]).astype(np.float32)
    mat, _ = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    if mat is None:
        raise FotoDitolak("Koreksi perspektif gagal. Foto ulang dengan posisi lebih tegak lurus.")
    rapi = cv2.warpPerspective(abu, mat, (W, H), flags=cv2.INTER_LINEAR, borderValue=255)

    if cv2.Laplacian(rapi, cv2.CV_64F).var() < AMBANG_BLUR:
        peringatan.append("Foto tampak buram (ambang awal, belum dikalibrasi); cek hasil dengan teliti.")
    return rapi, peringatan


def binarisasi(rapi):
    """Binarisasi adaptif (tahan pencahayaan tidak merata): tinta = 255."""
    blur = cv2.GaussianBlur(rapi, (5, 5), 0)
    return cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, 51, 12)


def bersihkan(crop):
    """Buang derau kecil dan sisa garis kotak cetak yang menempel di tepi potongan."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(crop, connectivity=8)
    ch, cw = crop.shape
    out = np.zeros_like(crop)
    for k in range(1, n):
        x, y, w, h, area = st[k]
        if area < MIN_KOMPONEN:
            continue
        garis_h = (y == 0 or y + h == ch) and w >= 0.9 * cw and h <= 0.2 * ch
        garis_v = (x == 0 or x + w == cw) and h >= 0.9 * ch and w <= 0.2 * cw
        if garis_h or garis_v:
            continue
        out[lab == k] = 255
    return out


def ke_28x28(bersih):
    """Gaya MNIST: bounding box -> sisi terpanjang 20 px (rasio dipertahankan) -> pusat massa di tengah."""
    ys, xs = np.nonzero(bersih)
    roi = bersih[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = roi.shape
    s = 20.0 / max(h, w)
    roi = cv2.resize(roi, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    kanvas = np.zeros((28, 28), np.uint8)
    y0, x0 = (28 - roi.shape[0]) // 2, (28 - roi.shape[1]) // 2
    kanvas[y0:y0 + roi.shape[0], x0:x0 + roi.shape[1]] = roi
    m = cv2.moments(kanvas)
    if m["m00"] > 0:
        T = np.float32([[1, 0, 14 - m["m10"] / m["m00"]], [0, 1, 14 - m["m01"] / m["m00"]]])
        kanvas = cv2.warpAffine(kanvas, T, (28, 28))
    return kanvas


def siapkan_kotak(rapi, biner, rect):
    """-> (citra 28x28 atau None bila kosong, rasio tinta, potongan abu untuk ditampilkan ke guru)."""
    x, y, w, h = rect
    sl = (slice(y + MARGIN, y + h - MARGIN), slice(x + MARGIN, x + w - MARGIN))
    bersih = bersihkan(biner[sl])
    tinta = float(np.count_nonzero(bersih)) / bersih.size
    if tinta < AMBANG_TINTA:
        return None, tinta, rapi[sl]
    return ke_28x28(bersih), tinta, rapi[sl]
