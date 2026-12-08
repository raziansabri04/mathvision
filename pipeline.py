"""Pengenal karakter (ONNX, CPU) dan orkestrasi: foto -> tabel hasil per soal."""
from dataclasses import dataclass, field

import cv2
import numpy as np
import pandas as pd

from grader import susun
from template import N_KOTAK, tata_letak, teks_soal
from vision import AMBANG_KEYAKINAN, binarisasi, rapikan_foto, siapkan_kotak

LABEL = list("0123456789") + ["-"]   # 11 kelas


class Pengenal:
    """Pembungkus model ONNX: daftar citra 28x28 uint8 -> [(label, keyakinan)]."""

    def __init__(self, path="cnn.onnx"):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        self.nama_masukan = self.sess.get_inputs()[0].name

    def prediksi(self, citra):
        x = (np.stack(citra).astype(np.float32) / 255.0)[:, None, :, :]
        logit = self.sess.run(None, {self.nama_masukan: x})[0]
        e = np.exp(logit - logit.max(axis=1, keepdims=True))
        p = e / e.sum(axis=1, keepdims=True)
        return [(LABEL[k], float(p[j, k])) for j, k in enumerate(p.argmax(axis=1))]


@dataclass
class HasilLembar:
    kode: str | None                      # None = tidak terbaca, guru isi manual
    df: pd.DataFrame                      # satu baris per soal
    strips: dict = field(default_factory=dict)   # no soal -> potongan kotak (untuk guru); 0 = kode siswa
    peringatan: list = field(default_factory=list)
    kode_saran: str = ""                  # tebakan kode siswa ("?" = tidak terbaca) bila kode belum yakin
    detik: float | None = None            # waktu proses; diisi oleh aplikasi


def _strip(potongan):
    pemisah = np.full((potongan[0].shape[0], 8), 255, np.uint8)
    baris = []
    for p in potongan:
        baris += [p, pemisah]
    s = np.hstack(baris[:-1])
    return cv2.resize(s, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)


def proses_foto(citra, jenjang, soal, pengenal):
    """Satu foto lembar -> HasilLembar. Melempar FotoDitolak bila foto tidak layak."""
    rapi, peringatan = rapikan_foto(citra)
    biner = binarisasi(rapi)
    rect_kode, rect_soal = tata_letak(jenjang, len(soal))
    semua = rect_kode + [r for baris in rect_soal for r in baris]
    siap = [siapkan_kotak(rapi, biner, r) for r in semua]

    idx = [k for k, (c, _, _, _) in enumerate(siap) if c is not None]
    baca = [None] * len(semua)                       # None = kosong, atau (label, keyakinan)
    if idx:
        for k, p in zip(idx, pengenal.prediksi([siap[k][0] for k in idx])):
            baca[k] = p

    # kode siswa: harus 4 digit, semuanya yakin dan bergoresan jelas; selain itu guru isi manual
    kb = baca[:4]
    kode = None
    if all(k is not None and k[0] != "-" and k[1] >= AMBANG_KEYAKINAN and siap[j][3] == ""
           for j, k in enumerate(kb)):
        kode = "".join(k[0] for k in kb)
    kode_saran = "".join(k[0] if (k is not None and k[0] != "-") else "?" for k in kb)
    strips = {0: _strip([siap[k][2] for k in range(4)])}

    nb = N_KOTAK[jenjang]
    baris = []
    n_samar = 0
    for i, s in enumerate(soal):
        ks = baca[4 + i * nb: 4 + (i + 1) * nb]
        cat = [siap[4 + i * nb + j][3] for j in range(nb)]
        samar, ragu = "samar" in cat, "ragu_kosong" in cat
        isi = [k for k in ks if k is not None]
        nilai, catatan, kmin = None, "", None
        if not isi and not ragu:
            status, catatan = "tidak dijawab", "Semua kotak kosong"
        elif not isi:
            status, catatan = "perlu dicek", "Kotak tampak kosong, tetapi ada goresan sangat samar"
            n_samar += 1
        else:
            kmin = min(k[1] for k in isi)
            nilai, alasan = susun(jenjang, ks)
            if alasan or kmin < AMBANG_KEYAKINAN or samar or ragu:
                status = "perlu dicek"
                catatan = alasan or ("Keyakinan di bawah ambang" if kmin < AMBANG_KEYAKINAN else "")
                if samar or ragu:
                    n_samar += 1
                    catatan = (catatan + "; " if catatan else "") + "Goresan tipis/samar, bacaan tidak dipercaya"
            else:
                status = "otomatis"
        baris.append({
            "no": s["no"],
            "soal": teks_soal(s["a"], s["op"], s["b"]),
            "kunci": s["kunci"],
            "bacaan": " ".join(k[0] if k else "_" for k in ks),
            "keyakinan_min": None if kmin is None else round(kmin, 2),
            "status": status,
            "jawaban_final": float("nan") if nilai is None else float(nilai),
            "sudah_dicek": status == "otomatis",
            "kesalahan_final": "belum",
            "catatan": catatan,
        })
        strips[s["no"]] = _strip([siap[4 + i * nb + j][2] for j in range(nb)])
    if n_samar:
        peringatan.append(f"{n_samar} soal bergoresan tipis/samar ditandai perlu dicek. Gunakan pena atau pensil "
                          "yang lebih gelap (2B atau lebih pekat) dan foto langsung dari kamera.")
    return HasilLembar(kode, pd.DataFrame(baris), strips, peringatan, kode_saran=kode_saran)
