"""Uji lokal TANPA model CNN: python tes_lokal.py

1) Aturan analisis kesalahan: 8 contoh dari proposal.
2) Praproses/segmentasi: lembar dicetak -> "ditulis" -> difoto miring (simulasi: perspektif,
   gradasi cahaya, derau) -> dirapikan -> kotak dibaca oleh pengenal PENGGANTI (nearest-prototype).
   Ini hanya menguji geometri dan urutan kotak, BUKAN akurasi CNN pada tulisan tangan.
"""
import os

import cv2
import numpy as np

from grader import POLA, kandidat, susun
from pipeline import LABEL, proses_foto
from template import PX, buat_soal, hitung, render_lembar, tata_letak
from vision import FotoDitolak, binarisasi, siapkan_kotak


def tes_aturan():
    kasus = [  # (a, op, b, jawaban siswa, kode yang diharapkan)
        (47, "+", 38, 75, ["S1"]), (47, "+", 38, 715, ["S2"]), (47, "+", 38, 9, ["S4"]),
        (52, "-", 27, 35, ["S3"]),
        (-3, "+", 8, 11, ["M1"]), (-8, "+", 3, 5, ["M2"]),
        (5, "-", -3, 2, ["M1", "M3"]),            # dua pola cocok -> keduanya jadi kandidat
        (-4, "*", -3, -12, ["M4"]),
    ]
    for a, op, b, jwb, harap in kasus:
        jj = "SD" if harap[0].startswith("S") else "SMP"
        got = kandidat(jj, a, op, b, jwb)
        assert got == harap, (a, op, b, jwb, got, harap)
    assert kandidat("SD", 47, "+", 38, 85) == []          # jawaban benar -> tanpa kandidat
    assert kandidat("SD", 47, "+", 38, 1) == []           # tidak ada pola -> "tidak teridentifikasi"
    assert susun("SMP", [("-", .99), ("1", .99), ("2", .99), None]) == (-12, None)
    assert susun("SMP", [None, None, ("7", .99), ("5", .99)]) == (75, None)
    assert susun("SD", [("8", .99), ("5", .99), None]) == (85, None)
    assert susun("SMP", [("3", .99), None, None, None])[0] is None
    print("OK  aturan analisis kesalahan + penyusun bilangan")


# ---------- simulasi ----------
def tulis(img, rect, ch):
    x, y, w, h = rect
    if ch == "-":
        cv2.line(img, (x + 38, y + h // 2), (x + w - 38, y + h // 2), 0, 9, cv2.LINE_AA)
        return
    (tw, th), _ = cv2.getTextSize(ch, cv2.FONT_HERSHEY_SIMPLEX, 3.6, 9)
    cv2.putText(img, ch, (x + (w - tw) // 2, y + (h + th) // 2), cv2.FONT_HERSHEY_SIMPLEX, 3.6, 0, 9, cv2.LINE_AA)


def foto_simulasi(halaman, rng, miring=1.0):
    h, w = halaman.shape
    tujuan = np.float32([[350, 250], [2650, 420 * miring], [2780, 3750], [180, 3600]])
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), tujuan)
    foto = cv2.warpPerspective(halaman, M, (3000, 4000), borderValue=110).astype(np.float32)
    foto *= np.linspace(0.65, 1.0, 3000)[None, :] * np.linspace(0.9, 1.0, 4000)[:, None]   # cahaya tidak merata
    foto += rng.normal(0, 4, foto.shape)
    foto = cv2.GaussianBlur(foto, (3, 3), 0)
    return cv2.cvtColor(np.clip(foto, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


class PengenalPengganti:
    """Nearest-prototype dari render bersih huruf Hershey. HANYA untuk menguji praproses."""

    def __init__(self):
        rect = (800, 800, 150, 150)
        self.proto = []
        for ch in LABEL:
            kanvas = np.full((2970, 2100), 255, np.uint8)
            tulis(kanvas, rect, ch)
            c, _, _ = siapkan_kotak(kanvas, binarisasi(kanvas), rect)
            self.proto.append(c.astype(np.float32).ravel())
        self.proto = np.stack(self.proto)

    def prediksi(self, citra):
        out = []
        for c in citra:
            d = np.linalg.norm(self.proto - c.astype(np.float32).ravel(), axis=1)
            o = np.argsort(d)
            out.append((LABEL[o[0]], 0.99 if d[o[0]] < 0.8 * d[o[1]] else 0.5))
        return out


def tes_praproses():
    rng = np.random.default_rng(0)
    jenjang, n = "SMP", 10
    soal = buat_soal(jenjang, n, seed=7)
    halaman = render_lembar(jenjang, soal)
    rect_kode, rect_soal = tata_letak(jenjang, n)

    for ch, r in zip("4721", rect_kode):
        tulis(halaman, r, ch)
    harap = []                                    # (jawaban yang ditulis, kode pola yang disengaja)
    for i, s in enumerate(soal):
        jwb, pola = s["kunci"], None
        if i in (1, 3, 6, 8):                     # sengaja salah menurut pola katalog bila ada yang berlaku
            for kode in ("M1", "M2", "M3", "M4"):
                p = POLA[kode](s["a"], s["op"], s["b"])
                if p is not None and p != s["kunci"]:
                    jwb, pola = p, kode
                    break
        if i == 4:
            harap.append((None, None))            # dikosongkan
            continue
        harap.append((jwb, pola))
        teks = str(abs(jwb))
        kotak = rect_soal[i]
        if jwb < 0:
            tulis(halaman, kotak[0], "-")
        digit_kotak = kotak[1:]
        mulai = 0 if i % 2 == 0 else len(digit_kotak) - len(teks)     # rata kiri / rata kanan
        for j, ch in enumerate(teks):
            tulis(halaman, digit_kotak[mulai + j], ch)

    foto = foto_simulasi(halaman, rng)
    os.makedirs("debug", exist_ok=True)
    cv2.imwrite("debug/foto_simulasi.jpg", cv2.resize(foto, None, fx=0.25, fy=0.25))

    hasil = proses_foto(foto, jenjang, soal, PengenalPengganti())
    assert hasil.kode == "4721", hasil.kode
    for (jwb, pola), (_, r) in zip(harap, hasil.df.iterrows()):
        if jwb is None:
            assert r.status == "tidak dijawab", r.to_dict()
        else:
            assert r.status == "otomatis" and int(r.jawaban_final) == jwb, r.to_dict()
    print("OK  foto miring -> rapi -> kotak -> bilangan (kode siswa 4721 + 10 soal SMP)")
    print(hasil.df[["no", "soal", "kunci", "bacaan", "status", "jawaban_final"]].to_string(index=False))
    for p in hasil.peringatan:
        print("peringatan:", p)

    # foto yang sudutnya terpotong harus ditolak dengan alasan
    potong = foto.copy()
    potong[:900, :900] = 110
    try:
        proses_foto(potong, jenjang, soal, PengenalPengganti())
        raise SystemExit("GAGAL: foto dengan penanda tertutup seharusnya ditolak")
    except FotoDitolak as e:
        print("OK  foto ditolak:", e)


if __name__ == "__main__":
    tes_aturan()
    tes_praproses()
