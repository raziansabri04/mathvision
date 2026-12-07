"""Pembuat lembar uji: mengisi lembar PNG secara otomatis dengan jawaban benar dan jawaban salah berpola
(S1-S4, M1-M4), kotak kosong, tulisan tipis/miring, untuk menguji alur dan mengisi dasbor tanpa menggambar manual.

Pakai:   python isi_otomatis.py            -> buat PNG di folder lembar_uji/ (SD seed 1 dan SMP seed 1, 10 soal)
         python isi_otomatis.py --cek      -> sekaligus baca ulang dengan pipeline + cnn.onnx dan bandingkan
Unggah file lembar_uji/SD_*.png saat pengaturan SD (10 soal, seed 1), dan SMP_*.png saat SMP.

CATATAN: ini angka bergaya huruf cetak (font Hershey), BUKAN tulisan tangan. Cocok untuk uji fungsional dan
demo alur, bukan untuk mengukur akurasi pada tulisan siswa.
"""
import os
import random
import sys

import cv2
import numpy as np

from grader import KATALOG, POLA, kandidat
from template import buat_soal, hitung, render_lembar, tata_letak

N, SEED = 10, 1
FONT = cv2.FONT_HERSHEY_DUPLEX


# ---------------------------------------------------------------- jawaban menurut "mode"
def jawaban_mode(jenjang, s, mode, rng):
    """-> (jawaban atau None, mode yang benar-benar dipakai). Mode pola yang tidak berlaku/sama dengan kunci
    diganti 'salah' (angka salah acak)."""
    a, op, b, kunci = s["a"], s["op"], s["b"], s["kunci"]
    if mode in ("benar", "tipis", "miring", "ragu"):
        return kunci, mode
    if mode == "kosong":
        return None, mode
    if mode in POLA and KATALOG[mode][0] == jenjang:
        j = POLA[mode](a, op, b)
        if j is not None and j != kunci and abs(j) <= 999 and (jenjang == "SMP" or j >= 0):
            return j, mode
    while True:                                           # 'salah' acak (atau pola yang tidak berlaku)
        j = kunci + rng.choice([-10, -2, -1, 1, 2, 3, 10])
        if j != kunci and abs(j) <= 999 and (jenjang == "SMP" or j >= 0):
            return j, "salah"


# ---------------------------------------------------------------- menggambar
def _kanvas_digit(ch, gaya, rng):
    """Satu digit pada kanvas kotak 150x150 (putih, tinta hitam)."""
    k = np.full((150, 150), 255, np.uint8)
    tinggi = rng.uniform(78, 98)
    (_, h0), _ = cv2.getTextSize("0", FONT, 1.0, 1)
    skala = tinggi / h0
    tebal = rng.randint(8, 11)
    warna = 0
    sudut = rng.uniform(-8, 8)
    if gaya == "tipis":
        tebal, warna = 2, 150
    elif gaya == "miring":
        sudut = rng.choice([-1, 1]) * rng.uniform(28, 38)
    (w, h), _ = cv2.getTextSize(ch, FONT, skala, tebal)
    org = (75 - w // 2 + rng.randint(-6, 6), 75 + h // 2 + rng.randint(-5, 5))
    cv2.putText(k, ch, org, FONT, skala, warna, tebal, cv2.LINE_AA)
    M = cv2.getRotationMatrix2D((75, 75), sudut, 1)
    return cv2.warpAffine(k, M, (150, 150), borderValue=255)


def _kanvas_minus(rng):
    k = np.full((150, 150), 255, np.uint8)
    L, ang = rng.uniform(45, 70), np.radians(rng.uniform(-8, 8))
    cx, cy = 75 + rng.uniform(-6, 6), 75 + rng.uniform(-6, 6)
    dx, dy = L / 2 * np.cos(ang), L / 2 * np.sin(ang)
    cv2.line(k, (int(cx - dx), int(cy - dy)), (int(cx + dx), int(cy + dy)), 0, rng.randint(8, 11), cv2.LINE_AA)
    return k


_MODEL = []


def _model():
    if not _MODEL:
        try:
            from pipeline import Pengenal
            _MODEL.append(Pengenal("cnn.onnx"))
        except Exception:
            _MODEL.append(None)
    return _MODEL[0]


def _keyakinan_pipeline(kv):
    """Keyakinan model untuk satu kotak, lewat jalur praproses yang SAMA dengan aplikasi (siapkan_kotak)."""
    from template import H, W
    from vision import binarisasi, siapkan_kotak
    hal = np.full((H, W), 255, np.uint8)
    rect = (900, 700, 150, 150)
    cv2.rectangle(hal, (900, 700), (1050, 850), 0, 3)
    _tempel(hal, rect, kv)
    crop = siapkan_kotak(hal, binarisasi(hal), rect)[0]
    return 0.0 if crop is None else _model().prediksi([crop])[0][1]


def _coretan_ragu(ch, rng):
    """Digit dengan coretan. Bila cnn.onnx ada, dicoba berulang sampai keyakinan < 0,90 lewat jalur aplikasi
    (memicu 'perlu dicek'); tanpa model, satu percobaan saja (hasil bacaan tidak terjamin ragu)."""
    kv = None
    for _ in range(60):
        kv = _kanvas_digit(ch, "normal", rng)
        for _ in range(4):
            cv2.line(kv, (rng.randint(30, 120), rng.randint(30, 120)), (rng.randint(30, 120), rng.randint(30, 120)),
                     0, 7, cv2.LINE_AA)
        if _model() is None or _keyakinan_pipeline(kv) < 0.90:
            break
    return kv


def _tempel(img, rect, kanvas):
    x, y, w, h = rect
    sub = img[y:y + h, x:x + w]
    img[y:y + h, x:x + w] = np.minimum(sub, kanvas[:h, :w])


def isi_lembar(jenjang, soal, kode, jawaban, gaya, rng):
    """jawaban: {no: int|None}; gaya: {no: 'tipis'|'miring'|'normal'}."""
    img = render_lembar(jenjang, soal)
    r_kode, r_soal = tata_letak(jenjang, len(soal))
    for r, ch in zip(r_kode, kode):
        _tempel(img, r, _kanvas_digit(ch, "normal", rng))
    for s, baris in zip(soal, r_soal):
        j = jawaban[s["no"]]
        if j is None:
            continue
        teks = str(abs(j))
        kotak_digit = baris[1:] if jenjang == "SMP" else baris
        if jenjang == "SMP" and j < 0:
            _tempel(img, baris[0], _kanvas_minus(rng))
        for k, (r, ch) in enumerate(zip(kotak_digit, teks)):
            g = gaya.get(s["no"], "normal")
            kv = _kanvas_digit(ch, "normal" if g == "ragu" else g, rng)
            if g == "ragu" and k == 0:        # coretan di atas digit; diulang sampai model ragu (keyakinan < 0,90)
                kv = _coretan_ragu(ch, rng)
            _tempel(img, r, kv)
    return img


# ---------------------------------------------------------------- skenario siswa
def _plus(s):
    return s["op"] == "+"


def _min(s):
    return s["op"] == "-"


def skenario(jenjang):
    """-> daftar (kode siswa, deskripsi, fungsi s -> mode)."""
    if jenjang == "SD":
        return [
            ("1101", "sempurna", lambda s: "benar"),
            ("1102", "lupa menyimpan angka (S1) pada penjumlahan", lambda s: "S1" if _plus(s) else "benar"),
            ("1103", "pengurangan: S3; penjumlahan: S4", lambda s: "S3" if _min(s) else "S4"),
            ("1104", "campur: S1, S3, salah, kosong, tipis, miring, S4, ragu, S2",
             lambda s: ["S1", "S3", "salah", "benar", "kosong", "tipis", "miring", "S4", "ragu", "S2"][s["no"] - 1]),
            ("1105", "banyak salah acak", lambda s: "benar" if s["no"] % 4 == 0 else "salah"),
        ]
    return [
        ("2101", "sempurna", lambda s: "benar"),
        ("2102", "tanda negatif diabaikan (M1)", lambda s: "M1"),
        ("2103", "M3 dan M4 (pengurangan negatif, kali dua negatif)",
         lambda s: "M3" if s["op"] == "-" else "M4" if s["op"] == "*" else "benar"),
        ("2104", "campur: M1, M2, M3, M4, kosong, tipis, miring, salah, ragu",
         lambda s: ["M1", "M2", "M3", "M4", "kosong", "tipis", "miring", "salah", "ragu", "benar"][s["no"] - 1]),
        ("2105", "banyak salah acak", lambda s: "benar" if s["no"] % 4 == 0 else "salah"),
    ]


def main():
    cek = "--cek" in sys.argv
    os.makedirs("lembar_uji", exist_ok=True)
    pengenal = None
    if cek:
        from pipeline import Pengenal
        pengenal = Pengenal("cnn.onnx")
    for jenjang in ("SD", "SMP"):
        soal = buat_soal(jenjang, N, SEED)
        print(f"\n=== {jenjang} (10 soal, seed {SEED}) ===")
        for kode, desk, fmode in skenario(jenjang):
            rng = random.Random(int(kode))
            jawaban, pakai, gaya = {}, {}, {}
            for s in soal:
                j, m = jawaban_mode(jenjang, s, fmode(s), rng)
                jawaban[s["no"]], pakai[s["no"]] = j, m
                if m in ("tipis", "miring", "ragu"):
                    gaya[s["no"]] = m
            img = isi_lembar(jenjang, soal, kode, jawaban, gaya, rng)
            nama = f"lembar_uji/{jenjang}_{kode}.png"
            cv2.imwrite(nama, img)
            benar = sum(1 for s in soal if jawaban[s["no"]] == s["kunci"])
            print(f"\n{nama}  [{desk}]   skor harapan (jika semua terbaca): {100 * benar / N:.0f}")
            for s in soal:
                j = jawaban[s["no"]]
                kand = (", ".join(kandidat(jenjang, s["a"], s["op"], s["b"], j)) or "-") \
                    if (j is not None and j != s["kunci"]) else ""
                print(f"   {s['no']:>2}. {pakai[s['no']]:<7} jawaban={j!s:>5} kunci={s['kunci']:>5}  {kand}")
            if cek:
                import cv2 as _cv
                from pipeline import proses_foto
                hasil = proses_foto(_cv.imread(nama), jenjang, soal, pengenal)
                salah_baca = []
                for s, r in zip(soal, hasil.df.itertuples(index=False)):
                    j = jawaban[s["no"]]
                    terbaca = None if np.isnan(r.jawaban_final) else int(r.jawaban_final)
                    if r.status == "otomatis" and terbaca != j:
                        salah_baca.append((s["no"], j, terbaca))
                perlu = [s["no"] for s, r in zip(soal, hasil.df.itertuples(index=False)) if r.status == "perlu dicek"]
                print(f"   >> kode terbaca: {hasil.kode} (harapan {kode}); perlu dicek: {perlu or '-'}; "
                      f"SALAH BACA otomatis: {salah_baca or 'tidak ada'}")
    print("\nSelesai. File ada di folder lembar_uji/.")


if __name__ == "__main__":
    main()
