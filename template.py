"""Modul 1a - Template: tata letak lembar, generator soal, render lembar jawaban.

Satuan tata letak: 1 mm = 10 px  ->  A4 = 2100 x 2970 px.
Cetak pada skala 100% (JANGAN "fit to page") agar kotak 15x15 mm sesuai koordinat.
Perlu OpenCV >= 4.7 (API ArucoDetector / generateImageMarker).
"""
import random

import cv2
import numpy as np
from PIL import Image

PX = 10
W_MM, H_MM = 210, 297
W, H = W_MM * PX, H_MM * PX
ARUCO_DICT = cv2.aruco.DICT_4X4_50
MARKER_MM, MARGIN_MM = 15, 10
BOX_MM, GAP_MM, ROW_MM = 15, 3, 18
MAKS_SOAL = 10
Y_KODE, Y_SOAL0, X_KODE = 40, 88, 60
X_KOTAK = {"SD": 125, "SMP": 115}   # x awal kotak jawaban (mm)
N_KOTAK = {"SD": 3, "SMP": 4}       # SD: 3 digit; SMP: tanda + 3 digit


# ---------- tata letak ----------
def posisi_marker():
    """Sudut kiri-atas tiap marker (mm). ID 0=KiriAtas 1=KananAtas 2=KananBawah 3=KiriBawah."""
    m, s = MARGIN_MM, MARKER_MM
    return {0: (m, m), 1: (W_MM - m - s, m),
            2: (W_MM - m - s, H_MM - m - s), 3: (m, H_MM - m - s)}


def sudut_marker_px():
    """Empat sudut tiap marker di koordinat template (px), urutan KA, KN, BN, BK."""
    out = {}
    for i, (x, y) in posisi_marker().items():
        x, y, s = x * PX, y * PX, MARKER_MM * PX
        out[i] = np.array([[x, y], [x + s, y], [x + s, y + s], [x, y + s]], np.float32)
    return out


def _rect(x_mm, y_mm):
    return (int(x_mm * PX), int(y_mm * PX), BOX_MM * PX, BOX_MM * PX)


def tata_letak(jenjang, n):
    """-> (4 kotak kode siswa, [kotak per soal]); tiap kotak = (x, y, w, h) px."""
    kode = [_rect(X_KODE + k * (BOX_MM + GAP_MM), Y_KODE) for k in range(4)]
    soal = [[_rect(X_KOTAK[jenjang] + k * (BOX_MM + GAP_MM), Y_SOAL0 + i * ROW_MM)
             for k in range(N_KOTAK[jenjang])] for i in range(n)]
    return kode, soal


# ---------- soal ----------
def hitung(a, op, b):
    return a + b if op == "+" else a - b if op == "-" else a * b


def buat_soal(jenjang, n, seed):
    """Deterministik: (jenjang, n, seed) yang sama selalu menghasilkan soal + kunci yang sama."""
    assert jenjang in ("SD", "SMP") and 1 <= n <= MAKS_SOAL
    rng = random.Random(seed)
    hasil = []
    for i in range(n):
        if jenjang == "SD":                      # operand 10-99, hasil <= 3 digit
            op = rng.choice("+-")
            a, b = rng.randint(10, 99), rng.randint(10, 99)
            while a == b:
                b = rng.randint(10, 99)
            if op == "-" and a < b:
                a, b = b, a
        else:                                    # SMP: +/- operand -20..20, x operand -12..12
            op = rng.choice("+-*")
            lim = 12 if op == "*" else 20
            pilihan = [v for v in range(-lim, lim + 1) if v != 0]
            a, b = rng.choice(pilihan), rng.choice(pilihan)
        hasil.append({"no": i + 1, "a": a, "op": op, "b": b, "kunci": hitung(a, op, b)})
    return hasil


def teks_soal(a, op, b):
    f = lambda v, kurung: f"({v})" if (v < 0 and kurung) else str(v)
    return f"{f(a, op == '*')} {'x' if op == '*' else op} {f(b, True)} ="


# ---------- render ----------
def _teks(img, s, x_mm, y_mm, skala, tebal=2):
    cv2.putText(img, s, (int(x_mm * PX), int(y_mm * PX)),
                cv2.FONT_HERSHEY_SIMPLEX, skala, 0, tebal, cv2.LINE_AA)


def render_lembar(jenjang, soal):
    """-> citra abu-abu uint8 (H, W) siap cetak."""
    img = np.full((H, W), 255, np.uint8)
    kamus = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    for i, (x, y) in posisi_marker().items():
        m = cv2.aruco.generateImageMarker(kamus, i, MARKER_MM * PX, borderBits=1)
        img[y * PX:y * PX + m.shape[0], x * PX:x * PX + m.shape[1]] = m

    _teks(img, f"MathVision - Lembar Jawaban {jenjang}", 20, 36, 2.0, 4)
    _teks(img, "Kode siswa:", 15, Y_KODE + 10, 1.4, 3)
    _teks(img, "Tulis SATU angka per kotak, pena/pensil gelap. Jangan menyentuh garis kotak.",
          15, 68, 0.9)
    if jenjang == "SMP":
        _teks(img, "Kotak pertama khusus tanda minus (-). Kosongkan jika jawaban positif.", 15, 75, 0.9)
        _teks(img, "tanda", X_KOTAK["SMP"], Y_SOAL0 - 2, 0.7)
        _teks(img, "angka", X_KOTAK["SMP"] + BOX_MM + GAP_MM, Y_SOAL0 - 2, 0.7)
    else:
        _teks(img, "angka", X_KOTAK["SD"], Y_SOAL0 - 2, 0.7)

    kode, kotak_soal = tata_letak(jenjang, len(soal))
    for (x, y, w, h) in kode + [r for baris in kotak_soal for r in baris]:
        cv2.rectangle(img, (x, y), (x + w, y + h), 0, 3)
    for s in soal:
        yb = Y_SOAL0 + (s["no"] - 1) * ROW_MM + 10.5
        _teks(img, f"{s['no']}.", 15, yb, 1.6, 3)
        _teks(img, teks_soal(s["a"], s["op"], s["b"]), 30, yb, 1.7, 3)
    return img


def simpan_pdf(img, tujuan):
    """Simpan ke PDF A4 skala 100% (10 px/mm = 254 dpi). `tujuan` = path atau BytesIO."""
    Image.fromarray(img).convert("RGB").save(tujuan, "PDF", resolution=254.0)
