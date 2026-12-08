"""MathVision - aplikasi Streamlit versi hari-H.   Jalankan: streamlit run app.py
Foto diproses di memori dan tidak ditulis ke disk. Data hanya hidup selama sesi; ekspor CSV setelah sesi.
Belum ada: login, SQLite, admin katalog (lihat README)."""
import io
import time
import os

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from grader import KATALOG, hitung_ulang, skor
from pipeline import Pengenal, proses_foto
from template import MAKS_SOAL, buat_soal, render_lembar, simpan_pdf, teks_soal
from vision import AMBANG_KEYAKINAN, FotoDitolak

UKURAN_MIN_BYTE = 150_000   # foto kamera asli jauh lebih besar; di bawah ini hampir pasti terkompresi (mis. WhatsApp)
LABEL_BELUM = "Belum dikonfirmasi"
LABEL_LAINNYA = "Lainnya (di luar katalog)"


def label_pola(k):
    """Kode -> teks dropdown. 'S1' -> 'S1 - Tidak menyimpan angka'."""
    if k == "belum":
        return LABEL_BELUM
    if k == "lainnya":
        return LABEL_LAINNYA
    return f"{k} - {KATALOG[k][1]}" if k in KATALOG else str(k)


def opsi_kesalahan(jenjang):
    """Daftar teks dropdown: hanya pola sesuai jenjang lembar (SD: S1-S4, SMP: M1-M4)."""
    return [LABEL_BELUM] + [label_pola(k) for k, (jj, _) in KATALOG.items() if jj == jenjang] + [LABEL_LAINNYA]


def kode_dari_label(teks):
    """Teks dropdown -> kode yang disimpan ('S1', 'belum', 'lainnya')."""
    if teks == LABEL_LAINNYA:
        return "lainnya"
    if teks in (LABEL_BELUM, None) or pd.isna(teks):
        return "belum"
    return str(teks).split(" - ")[0]

st.set_page_config(page_title="MathVision", layout="wide")
st.title("MathVision")
st.caption("Penilaian otomatis dan analisis kesalahan jawaban matematika tulisan tangan (prototipe).")


@st.cache_resource
def muat_model():
    return Pengenal("cnn.onnx")


with st.sidebar:
    st.header("Pengaturan lembar")
    jenjang = st.radio("Jenjang", ["SD", "SMP"], horizontal=True)
    n = st.slider("Jumlah soal", 1, MAKS_SOAL, MAKS_SOAL)
    seed = st.number_input("Seed soal", 0, 99999, 1, help="Soal + kunci dibangkitkan dari (jenjang, jumlah, seed). "
                           "Pakai nilai yang SAMA saat membuat lembar dan saat menilai.")
    st.caption(f"Ambang keyakinan: {AMBANG_KEYAKINAN:.2f} (di bawahnya = perlu dicek guru).")

soal = buat_soal(jenjang, n, int(seed))
tab1, tab2, tab3 = st.tabs(["1. Buat lembar", "2. Nilai foto", "3. Dasbor kelas"])

# ---------------------------------------------------------------- 1. buat lembar
with tab1:
    img = render_lembar(jenjang, soal)
    pdf_buf = io.BytesIO()
    simpan_pdf(img, pdf_buf)
    png_bytes = cv2.imencode(".png", img)[1].tobytes()
    nama_dasar = f"lembar_{jenjang}_{n}_{seed}"

    kiri, kanan = st.columns([5, 6], gap="large")
    with kiri:
        with st.container(border=True):
            st.image(img, use_container_width=True)
        st.caption(f"Pratinjau lembar A4 - jenjang {jenjang}, {n} soal, seed {seed}")
    with kanan:
        st.subheader("Lembar jawaban siap pakai")
        st.markdown("Atur jenjang, jumlah soal, dan seed di panel kiri. Pakai nilai yang **sama** saat "
                    "menilai foto di tab 2.")
        d1, d2 = st.columns(2)
        d1.download_button("Unduh PDF (untuk dicetak)", pdf_buf.getvalue(), f"{nama_dasar}.pdf",
                           "application/pdf", type="primary", use_container_width=True)
        d2.download_button("Unduh PNG (isi di komputer)", png_bytes, f"{nama_dasar}.png",
                           "image/png", use_container_width=True)
        with st.expander("Cara mengisi dan memotret lembar", expanded=True):
            st.markdown(
                "1. **Cetak** PDF pada kertas A4, skala **100%** (bukan *fit to page*). "
                "Atau pakai PNG dan isi di komputer.\n"
                "2. Tulis **satu angka per kotak** dengan pena atau pensil **gelap (2B atau lebih pekat)**, "
                "tekan cukup kuat, jangan menyentuh garis kotak"
                + (". Kotak pertama khusus tanda minus." if jenjang == "SMP" else ".") + "\n"
                "3. Isi **kode siswa** (4 digit) di bagian atas.\n"
                "4. Foto tegak lurus, cahaya merata, **keempat penanda sudut** terlihat utuh.\n"
                "5. Unggah foto **asli dari kamera** di tab **2. Nilai foto** (jangan kirim lewat WhatsApp dulu).")
        st.markdown("##### Kunci jawaban")
        kunci_df = pd.DataFrame([{"No": s["no"], "Soal": teks_soal(s["a"], s["op"], s["b"]).rstrip(" ="),
                                  "Kunci": s["kunci"]} for s in soal])
        st.dataframe(kunci_df, hide_index=True, use_container_width=True, height=min(38 * (len(kunci_df) + 1), 400),
                     column_config={"No": st.column_config.NumberColumn("No", format="%d", width="small"),
                                    "Soal": st.column_config.TextColumn("Soal", width="medium"),
                                    "Kunci": st.column_config.NumberColumn("Kunci", format="%d", width="small")})

# ---------------------------------------------------------------- 2. nilai foto
IKON = {"benar": "✅ benar", "salah": "❌ salah", "menunggu guru": "⏳ menunggu guru", "tidak dijawab": "➖ tidak dijawab"}


def _nama_pola(k):
    return label_pola(k) if k in KATALOG or k in ("belum", "lainnya") else k


final = {}
tanpa_kode = []
with tab2:
    if not os.path.exists("cnn.onnx"):
        st.error("Berkas cnn.onnx belum ada. Jalankan `python train.py` dulu (lihat README).")
    else:
        pengenal = muat_model()
        st.session_state.setdefault("asli", {})
        st.caption(f"Pengaturan aktif: jenjang **{jenjang}**, **{n}** soal, seed **{seed}**. "
                   "Harus sama dengan pengaturan saat lembar dibuat.")
        st.caption("Unggah foto **asli dari kamera/galeri**. Jangan lewat WhatsApp: gambar dikompres dan goresan "
                   "tipis hilang. Tulis dengan pena atau pensil **gelap (2B atau lebih pekat)**.")
        files = st.file_uploader("Foto lembar jawaban (JPG/PNG, satu lembar per foto)", type=["jpg", "jpeg", "png"],
                                 accept_multiple_files=True)
        if not files:
            st.info("Unggah foto lembar jawaban untuk mulai menilai.")
        for f in files or []:
            fid = f"{f.name}|{f.size}|{jenjang}|{n}|{seed}"
            if fid not in st.session_state.asli:
                citra = cv2.imdecode(np.frombuffer(f.getvalue(), np.uint8), cv2.IMREAD_COLOR)
                if citra is None:
                    st.session_state.asli[fid] = "Berkas bukan gambar yang valid."
                else:
                    try:
                        t0 = time.perf_counter()
                        hasil_baru = proses_foto(citra, jenjang, soal, pengenal)
                        hasil_baru.detik = time.perf_counter() - t0
                        st.session_state.asli[fid] = hasil_baru
                    except FotoDitolak as e:
                        st.session_state.asli[fid] = str(e)
            hasil = st.session_state.asli[fid]
            with st.expander(f"Lembar: {f.name}", expanded=True):
                if isinstance(hasil, str):
                    st.error(f"Foto ditolak: {hasil}")
                    continue
                for p in hasil.peringatan:
                    st.warning(p)
                if f.size < UKURAN_MIN_BYTE:
                    st.warning(f"Ukuran berkas hanya {f.size / 1024:.0f} KB: kemungkinan sudah dikompres "
                               "(mis. dikirim lewat WhatsApp) sehingga goresan tipis hilang. "
                               "Unggah foto asli dari kamera.")
                detik = getattr(hasil, "detik", None)
                if detik is not None:
                    st.caption(f"Waktu proses lembar ini: {detik:.2f} detik "
                               f"(target proposal ≤ 10 detik) - {'memenuhi' if detik <= 10 else 'belum memenuhi'}")
                if (hasil.df["status"] != "otomatis").mean() >= 0.8:
                    st.error(f"Hampir semua soal tidak terbaca yakin. Kemungkinan pengaturan di panel kiri "
                             f"(jenjang {jenjang}, {n} soal, seed {seed}) tidak cocok dengan lembar ini, "
                             "atau foto kurang jelas. Periksa pengaturan, lalu coba lagi.")
                if hasil.kode is None:
                    st.info("Kode siswa tidak terbaca otomatis. Isi manual (lihat potongan kotak di bawah).")
                    if hasil.kode_saran.replace("?", ""):
                        st.caption(f"Tebakan sistem (belum yakin): **{hasil.kode_saran}** ('?' = tidak terbaca).")
                    st.image(hasil.strips[0], caption="Kotak kode siswa")

                # --- langkah 1: kode siswa + ringkasan (diisi setelah tabel diedit)
                kode = st.text_input("Kode siswa", value=hasil.kode or "", key=f"kode|{fid}",
                                     help="Dibaca otomatis dari kotak kode siswa. Boleh dikoreksi.")
                ringkasan = st.container()

                # --- langkah 2: periksa bacaan (bisa diedit)
                st.markdown("##### Periksa bacaan")
                st.caption("Ubah **Jawaban** bila bacaan keliru, lalu centang **Sudah dicek** untuk soal yang "
                           "ditandai perlu dicek. Pilih **Jenis kesalahan** untuk mengonfirmasi dugaan.")
                cfg = {
                    "no": st.column_config.NumberColumn("No", format="%d", width="small"),
                    "soal": st.column_config.TextColumn("Soal", width="small"),
                    "kunci": st.column_config.NumberColumn("Kunci", format="%d", width="small"),
                    "bacaan": st.column_config.TextColumn("Bacaan kotak", width="small"),
                    "keyakinan_min": st.column_config.NumberColumn("Keyakinan", format="%.2f", width="small"),
                    "status": st.column_config.TextColumn("Status", width="small"),
                    "jawaban_final": st.column_config.NumberColumn("Jawaban (edit)", format="%d", step=1, width="small"),
                    "sudah_dicek": st.column_config.CheckboxColumn("Sudah dicek", width="small"),
                    "kesalahan_final": st.column_config.SelectboxColumn("Jenis kesalahan", options=opsi_kesalahan(jenjang),
                                                                         width="medium"),
                    "catatan": st.column_config.TextColumn("Catatan", width="medium"),
                }
                urutan = [c for c in cfg if c != "catatan" or hasil.df["catatan"].fillna("").astype(str).str.strip().any()]
                df_tampil = hasil.df.assign(kesalahan_final=hasil.df["kesalahan_final"].map(label_pola))
                editan = st.data_editor(df_tampil, column_config=cfg, column_order=urutan, hide_index=True,
                                        use_container_width=True, key=f"ed|{fid}",
                                        disabled=["no", "soal", "kunci", "bacaan", "keyakinan_min",
                                                  "status", "catatan"])
                editan = editan.assign(kesalahan_final=editan["kesalahan_final"].map(kode_dari_label))
                res = hitung_ulang(editan, jenjang, soal)
                menunggu = int((res["hasil"] == "menunggu guru").sum())

                with ringkasan:
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Skor sementara", f"{skor(res):.0f}")
                    c2.metric("Benar", int((res["hasil"] == "benar").sum()))
                    c3.metric("Salah", int((res["hasil"] == "salah").sum()))
                    c4.metric("Menunggu guru", menunggu)
                    if menunggu:
                        st.warning(f"{menunggu} soal menunggu pemeriksaan guru dan belum dihitung benar.")

                if menunggu:
                    with st.expander("Lihat potongan kotak soal yang menunggu guru"):
                        for no in editan.loc[editan["status"].isin(["perlu dicek", "tidak dijawab"]), "no"]:
                            st.image(hasil.strips[int(no)], caption=f"Soal {int(no)}")

                # --- langkah 3: dugaan kesalahan (fitur utama)
                salah = res[res["hasil"] == "salah"]
                st.markdown("##### Dugaan kesalahan")
                if salah.empty:
                    st.success("Tidak ada jawaban salah pada soal yang sudah dinilai.")
                else:
                    tampil = pd.DataFrame({
                        "No": salah["no"],
                        "Soal": salah["soal"].str.rstrip(" ="),
                        "Jawaban siswa": salah["jawaban"],
                        "Kunci": salah["kunci"],
                        "Dugaan sistem": salah["kandidat"].apply(
                            lambda s: " | ".join(_nama_pola(k) for k in s.split(", "))),
                    })
                    st.dataframe(tampil, hide_index=True, use_container_width=True)
                    st.caption("Dugaan bukan vonis. Konfirmasi lewat kolom **Jenis kesalahan** di tabel atas.")

                with st.expander("Detail hasil penilaian semua soal"):
                    detail = res[["no", "soal", "kunci", "jawaban", "hasil"]].copy()
                    detail["hasil"] = detail["hasil"].map(IKON)
                    st.dataframe(detail, hide_index=True, use_container_width=True)
                kode = kode.strip()
                if kode:
                    final[fid] = (kode, res)
                else:
                    st.warning("Isi kode siswa agar lembar ini masuk ke dasbor. Nama berkas tidak dipakai sebagai kode.")
                    tanpa_kode.append(f.name)

    # satu kode siswa = satu lembar: bila ada unggahan ganda, yang terakhir diunggah yang dihitung
    unik = {}
    nama_terpakai = {}
    ganda = {}
    for fid_, (k_, res_) in final.items():
        if k_ in unik:
            ganda.setdefault(k_, [nama_terpakai[k_]]).append(fid_.split("|")[0])
        unik[k_] = res_
        nama_terpakai[k_] = fid_.split("|")[0]
    for k_, daftar in ganda.items():
        st.warning(f"Kode siswa {k_} dipakai oleh {len(daftar)} lembar. Hanya lembar terakhir "
                   f"({daftar[-1]}) yang dihitung di dasbor. Periksa apakah ada kode yang salah ketik "
                   "atau foto yang terunggah dua kali.")
st.session_state["final"] = final

# ---------------------------------------------------------------- 3. dasbor
with tab3:
    if tanpa_kode:
        st.warning(f"{len(tanpa_kode)} lembar belum diisi kode siswanya dan belum dihitung di dasbor.")
    if not unik:
        st.info("Belum ada lembar yang dinilai. Unggah foto di tab 2 dan isi kode siswa.")
    else:
        import altair as alt

        batas = st.number_input("Batas remedial (skor di bawah ini ditandai)", 0, 100, 60, step=5)
        ringkas = pd.DataFrame([{"siswa": str(k), "skor": skor(r)} for k, r in unik.items()])
        gabung = pd.concat([r.assign(kode_siswa=k) for k, r in unik.items()], ignore_index=True)
        n_salah = int((gabung["hasil"] == "salah").sum())
        n_tunggu = int((gabung["hasil"] == "menunggu guru").sum())

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Lembar diproses", len(ringkas))
        m2.metric("Rata-rata skor", f"{ringkas['skor'].mean():.1f}")
        m3.metric("Siswa perlu remedial", int((ringkas["skor"] < batas).sum()))
        m4.metric("Soal salah / menunggu guru", f"{n_salah} / {n_tunggu}")

        kiri, kanan = st.columns(2)
        with kiri:
            st.subheader("Skor per siswa")
            ringkas["status"] = np.where(ringkas["skor"] < batas, "perlu remedial", "tuntas")
            dasar = alt.Chart(ringkas, height=max(120, 36 * len(ringkas) + 40))
            batang = dasar.mark_bar(size=22, cornerRadiusEnd=3).encode(
                y=alt.Y("siswa:N", title="Kode siswa", sort="-x"),
                x=alt.X("skor:Q", title="Skor (%)", scale=alt.Scale(domain=[0, 100])),
                color=alt.Color("status:N", title=None, scale=alt.Scale(
                    domain=["tuntas", "perlu remedial"], range=["#4C9BE8", "#E8684C"])),
                tooltip=["siswa", "skor", "status"])
            label = dasar.mark_text(align="right", dx=-6, color="white", fontWeight="bold").encode(
                y=alt.Y("siswa:N", sort="-x"), x="skor:Q", text=alt.Text("skor:Q", format=".0f"))
            st.altair_chart(batang + label, use_container_width=True)

        salah = gabung[gabung["hasil"] == "salah"]
        konfirmasi = salah[salah["kesalahan_final"] != "belum"]["kesalahan_final"].value_counts()
        dugaan = (salah[salah["kesalahan_final"] == "belum"]["kandidat"]
                  .str.split(", ").explode().value_counts())
        baris = ([{"pola": _nama_pola(k), "status": "terkonfirmasi guru", "jumlah": int(v)}
                  for k, v in konfirmasi.items()] +
                 [{"pola": _nama_pola(k), "status": "dugaan sistem", "jumlah": int(v)}
                  for k, v in dugaan.items()])
        with kanan:
            st.subheader("Pola kesalahan kelas")
            if not baris:
                st.write("Belum ada jawaban salah.")
            else:
                pola = pd.DataFrame(baris)
                dasar2 = alt.Chart(pola, height=max(120, 40 * pola["pola"].nunique() + 60))
                st.altair_chart(dasar2.mark_bar(size=22, cornerRadiusEnd=3).encode(
                    y=alt.Y("pola:N", title=None, sort="-x", axis=alt.Axis(labelLimit=260)),
                    x=alt.X("sum(jumlah):Q", title="Jumlah soal", axis=alt.Axis(tickMinStep=1, format="d")),
                    color=alt.Color("status:N", title=None, scale=alt.Scale(
                        domain=["terkonfirmasi guru", "dugaan sistem"], range=["#2E6FBF", "#9CC9F5"])),
                    tooltip=["pola", "status", "jumlah"]), use_container_width=True)
                st.caption("'tidak teridentifikasi' = tidak ada pola katalog yang cocok. Satu jawaban bisa cocok "
                           "dengan lebih dari satu pola, jadi jumlah dugaan bisa melebihi jumlah soal salah.")

        perlu = ringkas[ringkas["skor"] < batas][["siswa", "skor"]]
        if len(perlu):
            st.subheader("Siswa yang perlu remedial")
            st.dataframe(perlu.sort_values("skor"), hide_index=True)

        st.subheader("Ekspor")
        st.download_button("Unduh CSV (kode siswa, soal, hasil, kesalahan)",
                           gabung[["kode_siswa", "no", "soal", "kunci", "jawaban", "hasil", "kandidat",
                                   "kesalahan_final"]].to_csv(index=False).encode("utf-8"),
                           "hasil_mathvision.csv", "text/csv")