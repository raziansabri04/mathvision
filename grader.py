"""Modul 4-5 - Parsing jawaban, penilaian, dan analisis kesalahan berbasis aturan.

Setiap pola membangkitkan jawaban yang DIHASILKAN pola itu; bila sama dengan jawaban
siswa (dan berbeda dari kunci), pola menjadi KANDIDAT. Semua kandidat ditampilkan,
bukan vonis; guru yang mengonfirmasi. Katalog = katalog awal proposal (akan difinalkan bersama guru).
"""
import pandas as pd

from template import hitung

KATALOG = {
    "S1": ("SD", "Tidak menyimpan angka"),
    "S2": ("SD", "Menulis dua digit pada satu kolom"),
    "S3": ("SD", "Mengurangkan angka kecil dari besar"),
    "S4": ("SD", "Operasi tertukar"),
    "M1": ("SMP", "Tanda negatif diabaikan"),
    "M2": ("SMP", "Tanda hasil hilang"),
    "M3": ("SMP", "Pengurangan bilangan negatif"),
    "M4": ("SMP", "Hasil kali dua negatif bernilai negatif"),
}


def _per_kolom(a, b, f):
    hasil, k = 0, 0
    while a > 0 or b > 0:
        hasil += f(a % 10, b % 10) * 10 ** k
        a, b, k = a // 10, b // 10, k + 1
    return hasil


def _s1(a, op, b):   # 47+38 -> 75 (jumlah per kolom mod 10, tanpa simpan)
    return _per_kolom(a, b, lambda x, y: (x + y) % 10) if op == "+" else None


def _s2(a, op, b):   # 47+38 -> 715 (jumlah puluhan "7" + jumlah satuan "15")
    if op != "+":
        return None
    jumlah = []
    while a > 0 or b > 0:
        jumlah.append(a % 10 + b % 10)
        a, b = a // 10, b // 10
    return int("".join(str(s) for s in reversed(jumlah)))


def _s3(a, op, b):   # 52-27 -> 35 (selisih mutlak per kolom)
    return _per_kolom(a, b, lambda x, y: abs(x - y)) if op == "-" else None


def _s4(a, op, b):   # 47+38 -> 9 (dikerjakan sebagai 47-38)
    return {"+": a - b, "-": a + b}.get(op)


def _m1(a, op, b):   # -3+8 -> 11 (dihitung 3+8)
    return hitung(abs(a), op, abs(b)) if (a < 0 or b < 0) else None


def _m2(a, op, b):   # -8+3 -> 5 (besar benar, tanda hasil hilang)
    c = hitung(a, op, b)
    return abs(c) if c < 0 else None


def _m3(a, op, b):   # 5-(-3) -> 2 (dihitung 5-3)
    return a - abs(b) if (op == "-" and b < 0) else None


def _m4(a, op, b):   # (-4)x(-3) -> -12
    return -(a * b) if (op == "*" and a < 0 and b < 0) else None


POLA = {"S1": _s1, "S2": _s2, "S3": _s3, "S4": _s4, "M1": _m1, "M2": _m2, "M3": _m3, "M4": _m4}


def kandidat(jenjang, a, op, b, jawaban):
    """Kode semua pola yang cocok dengan jawaban salah siswa (bisa lebih dari satu / kosong)."""
    kunci = hitung(a, op, b)
    out = []
    for kode, (jj, _) in KATALOG.items():
        if jj != jenjang:
            continue
        pred = POLA[kode](a, op, b)
        if pred is not None and pred != kunci and pred == jawaban:
            out.append(kode)
    return out


def susun(jenjang, kotak):
    """kotak: daftar None (kosong) atau (label, keyakinan). -> (bilangan atau None, alasan atau None)."""
    tanda = 1
    if jenjang == "SMP":
        s, kotak = kotak[0], kotak[1:]
        if s is not None:
            if s[0] != "-":
                return None, "Kotak tanda berisi angka"
            tanda = -1
    digit = []
    for k in kotak:
        if k is None:
            continue
        if k[0] == "-":
            return None, "Tanda minus di kotak angka"
        digit.append(k[0])
    if not digit:
        return None, "Tidak ada angka"
    return tanda * int("".join(digit)), None


def hitung_ulang(df, jenjang, soal):
    """df hasil pipeline (mungkin sudah diedit guru) -> tabel hasil per soal."""
    baris = []
    for r in df.itertuples(index=False):
        s = soal[int(r.no) - 1]
        selesai = r.status == "otomatis" or bool(r.sudah_dicek)
        jwb = None if pd.isna(r.jawaban_final) else int(r.jawaban_final)
        kand = []
        if not selesai:
            hasil = "menunggu guru"
        elif jwb is None:
            hasil = "tidak dijawab"
        elif jwb == s["kunci"]:
            hasil = "benar"
        else:
            hasil = "salah"
            kand = kandidat(jenjang, s["a"], s["op"], s["b"], jwb)
        baris.append({
            "no": int(r.no), "soal": r.soal, "kunci": s["kunci"], "jawaban": jwb, "hasil": hasil,
            "kandidat": (", ".join(kand) or "tidak teridentifikasi") if hasil == "salah" else "",
            "kesalahan_final": r.kesalahan_final if hasil == "salah" else "belum",
        })
    return pd.DataFrame(baris)


def skor(res):
    """Persentase benar dari seluruh soal; soal 'menunggu guru' belum dihitung benar."""
    return round(100.0 * (res["hasil"] == "benar").sum() / max(len(res), 1), 1)
