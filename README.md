# MathVision - versi hari-H (seadanya)

Aplikasi (Streamlit Community Cloud): https://mathvision-infor.streamlit.app
Status: prototipe untuk uji fungsional. Belum ada pengukuran akurasi pada tulisan siswa asli (lihat bagian "Yang BELUM ada").

Alur: lembar bertemplate (ArUco) -> foto atau PNG -> rapikan perspektif -> potong kotak -> CNN 11 kelas (ONNX)
-> susun bilangan -> nilai -> kandidat kesalahan (S1-S4, M1-M4) -> konfirmasi guru -> dasbor.

| Berkas | Modul |
|---|---|
| `template.py` | template lembar, generator soal + kunci, render PDF |
| `vision.py` | koreksi perspektif ArUco, binarisasi adaptif, segmentasi kotak, 28x28 |
| `train.py` | latih CNN (MNIST + minus sintetis), ekspor `cnn.onnx` |
| `pipeline.py` | inferensi ONNX + foto -> tabel hasil |
| `grader.py` | penyusun bilangan, penilai, katalog kesalahan |
| `app.py` | Streamlit: buat lembar (PDF/PNG), nilai foto (dengan waktu proses per lembar), dasbor |
| `isi_otomatis.py` | buat 10 lembar uji terisi otomatis (SD dan SMP; jawaban benar, pola S1-S4/M1-M4, kosong, ragu) di `lembar_uji/` |
| `tes_lokal.py` | uji tanpa model (aturan kesalahan + simulasi foto miring) |
| `cnn.onnx`, `cnn.pt` | model terlatih (dipakai `app.py`; `cnn.pt` tidak perlu di-deploy) |

## Urutan menjalankan
1. `pip install -r requirements.txt` (pakai SATU paket OpenCV saja; uninstall `opencv-python` biasa bila ada).
2. `python tes_lokal.py` -> harus tercetak tiga baris "OK".
3. Model: `cnn.onnx` sudah ada di repo, jadi langkah ini opsional. Untuk melatih ulang:
   `pip install -r requirements-train.txt` lalu `python train.py` (CPU cukup, beberapa menit).
   Di Colab: unggah zip, `!unzip -o mathvision.zip -d mv`, `%cd mv`,
   `!pip install -q onnx onnxscript opencv-contrib-python-headless`, `!python train.py`,
   lalu unduh `cnn.onnx` dan taruh di folder yang sama dengan `app.py`.
4. `streamlit run app.py`
   - **Tab 1 - Buat lembar**: atur jenjang/jumlah soal/seed di panel kiri. Unduh PDF (cetak **A4 skala 100%**)
     atau PNG (isi di komputer dengan mouse/stylus, simpan sebagai PNG, jangan di-crop/diputar/diubah ukurannya).
   - Siswa mengisi satu angka per kotak (SMP: kotak pertama untuk tanda minus), pena/pensil gelap, tidak
     menyentuh garis kotak, dan mengisi 4 kotak kode siswa.
   - Foto lembar: tegak lurus, cahaya merata, keempat penanda sudut utuh, usahakan >= 8 MP.
   - **Tab 2 - Nilai foto**: unggah foto/PNG (jenjang, jumlah soal, seed HARUS sama dengan saat lembar dibuat).
     Aplikasi menampilkan waktu proses per lembar (detik) dibanding target proposal <= 10 detik.
     Urutan tampilan: kode siswa + ringkasan (skor, benar, salah, menunggu) -> tabel "Periksa bacaan" (bisa diedit:
     jawaban, "Sudah dicek", jenis kesalahan) -> tabel "Dugaan kesalahan" -> detail semua soal (expander).
   - **Tab 3 - Dasbor kelas**: kartu ringkasan, skor per siswa (batas remedial bisa diatur, bawaan 60),
     pola kesalahan kelas (terkonfirmasi guru vs dugaan sistem), daftar siswa perlu remedial, unduh CSV.
5. Deploy (sudah dicoba dan berjalan di Streamlit Community Cloud): commit semua berkas termasuk `cnn.onnx`;
   `requirements.txt` sudah tanpa torch. `cnn.pt`, `venv/`, `__pycache__/`, `debug/`, dan `requirements-train.txt`
   tidak perlu untuk aplikasi (diabaikan lewat `.gitignore`). Aplikasi gratis bisa "tidur" bila lama tidak dibuka;
   buka tautannya beberapa menit sebelum demo. Data di cloud tidak permanen, jadi unduh CSV setelah sesi.

## Lembar uji otomatis (`isi_otomatis.py`)
`python isi_otomatis.py` membuat `lembar_uji/SD_1101..1105.png` dan `SMP_2101..2105.png` (10 soal, seed 1);
`python isi_otomatis.py --cek` juga membacanya kembali dengan `cnn.onnx` dan membandingkan dengan jawaban yang ditulis.
Unggah file SD saat pengaturan **SD, 10 soal, seed 1**, dan file SMP saat **SMP, 10 soal, seed 1**.

| Kode | Isi lembar | Yang diharapkan |
|---|---|---|
| 1101 / 2101 | semua benar | skor 100 |
| 1102 | S1 pada penjumlahan | kandidat S1 |
| 1103 | S3 pada pengurangan, S4 pada penjumlahan | kandidat S3/S4 |
| 1104 / 2104 | campuran (pola, salah acak, kosong, tipis, miring, 1 soal "ragu") | soal 9 berstatus "perlu dicek" |
| 2102 | tanda negatif diabaikan | kandidat M1 (kadang M1, M2) |
| 2103 | M3 dan M4 | kandidat M3, M4 |
| 1105 / 2105 | banyak salah acak | "tidak teridentifikasi" |

Catatan penting:
- Angka ini bergaya huruf cetak (font Hershey), BUKAN tulisan tangan. Hanya untuk uji fungsional dan demo alur.
- Hasil `--cek` pada 10 lembar ini: kode siswa dan semua jawaban terbaca sesuai, dan hanya soal "ragu" yang berstatus
  "perlu dicek". Pola yang tidak berlaku pada soal tertentu otomatis diganti salah acak (lihat keluaran skrip).
- Temuan: pada eksperimen dengan coretan/digit bertumpuk, sekitar sepertiga kasus ambigu tetap terbaca SALAH
  dengan keyakinan >= 0,90 (mis. 106 terbaca 506) dan lolos sebagai "otomatis". Ambang 0,90 belum cukup
  menjaring semua bacaan keliru; perlu diukur pada data tulisan siswa asli sebelum diklaim.

## Yang BELUM ada dibanding proposal (sengaja dipotong untuk hari-H)
- Data tulisan siswa dan pembagian per penulis 70/15/15 (model sekarang: MNIST + minus sintetis).
- Login guru, SQLite, admin katalog, kolom nama kelas (data hanya di sesi; ekspor CSV setelah sesi).
- Pemeriksaan kualitas foto penuh: yang menolak hanya penanda < 4. Resolusi < 8 MP dan blur hanya peringatan
  (ambang blur 30 dan ambang tinta 0,008 BELUM dikalibrasi pada foto ponsel asli). Catatan: PNG dari
  Tab 1 berukuran 2100x2970 px (6,2 MP), jadi selalu memunculkan peringatan resolusi; itu wajar.
- Ablasi, SUS, penghematan waktu koreksi, dan uji dengan guru/siswa. Jangan melaporkan angka akurasi apa pun dari versi ini.
- Waktu proses per lembar: fitur tampilan sudah ada di `app.py`, tetapi angka rata-rata pada banyak lembar belum dicatat.
- Katalog pola kesalahan masih katalog awal proposal, belum divalidasi bersama guru.

## Yang sudah/belum diuji
- Diuji (oleh tim): lembar SD yang diisi di komputer (PNG) -> kode siswa dan 10 soal terbaca benar,
  skor sesuai, dasbor dan CSV terbentuk. Ini UJI FUNGSIONAL pada gambar digital bersih, bukan akurasi
  pada tulisan siswa.
- Diuji (otomatis): aturan kesalahan (8 contoh proposal), foto miring simulasi, penolakan foto tanpa
  4 penanda, `cnn.onnx` termuat di onnxruntime (input `[batch,1,28,28]`, output `[batch,11]`).
- Diuji (oleh tim): tampilan Tab 1/2/3 berjalan tanpa error; lembar SMP (7 tanda minus terbaca benar, M4 terdeteksi);
  peringatan saat jenjang tidak cocok dengan lembar.
- Diuji (oleh tim): aplikasi di Streamlit Community Cloud berjalan, model termuat, dan alur dasar berhasil.
- BELUM diuji: dasbor dengan banyak siswa dan koreksi guru (ubah jawaban/pilih jenis kesalahan) pada lembar uji
  otomatis, `train.py` dijalankan ulang, dan foto kertas asli dari ponsel (tulisan tangan sungguhan).

## Goresan samar dan tipis (perubahan terbaru)
Uji pada foto nyata (pensil tipis, foto dikirim lewat WhatsApp) menunjukkan masalah: CNN sering yakin (>= 0,90)
tetapi salah baca, misalnya 77 terbaca 17 dan 63 terbaca 13, karena goresan tipis hilang saat diperkecil ke 28x28.
Perbaikan di `vision.py` dan `pipeline.py`:
- **Penebalan goresan** (`tebalkan`): goresan yang lebih tipis dari `TEBAL_MIN` (2,2 px di ruang 28x28) ditebalkan
  sampai mendekati `TEBAL_TARGET` (2,8 px), seperti gaya MNIST. Goresan yang sudah tebal tidak diubah.
- **Penanda goresan samar** (`kontras_tinta`): bila selisih abu latar dan tinta tergelap < `KONTRAS_SAMAR` (32), soal
  berstatus "perlu dicek" apa pun keyakinan CNN. Soal tidak boleh lagi lolos otomatis dari goresan samar.
- **Kotak tampak kosong tetapi ada goresan sangat samar** (`piksel_samar` >= 60 piksel): bukan "tidak dijawab",
  melainkan "perlu dicek".
- Kode siswa hanya dianggap terbaca bila keempat kotak yakin dan goresan jelas. Tebakan sistem ditampilkan sebagai
  petunjuk ('?' = tidak terbaca).
Perubahan di `app.py`: nama berkas tidak lagi dipakai sebagai kode siswa (lembar tanpa kode tidak masuk dasbor);
kode siswa ganda digabung (yang terakhir diunggah dihitung, disertai peringatan); peringatan bila berkas < 150 KB
(kemungkinan dikompres WhatsApp).

Hasil pada potongan kotak nyata dari antarmuka (1 penulis, 2 lembar, pensil tipis; lihat catatan di bawah):
- Pensil tipis (147 kotak): kotak lolos otomatis dengan bacaan salah turun dari 32 menjadi 3. Per soal (35 soal):
  lolos otomatis dan salah turun dari 7 menjadi 0. Harga yang dibayar: soal dirujuk ke guru naik dari 27 menjadi 33
  dari 35.
- Tinta gelap (69 kotak, regresi): tidak ada salah yang lolos; soal otomatis yang benar naik dari 1 menjadi 11 dari 19.
- Uji lembar sintetis (`isi_otomatis.py --cek`, 10 lembar): tanpa perubahan hasil, waktu rata-rata 0,16 detik.
CATATAN: ambang (`KONTRAS_SAMAR`, `PIKSEL_SAMAR_KOSONG`, `TEBAL_*`) disetel dari data ini dan BELUM divalidasi pada
penulis lain. Set uji hanya berisi soal yang dulu ditandai perlu dicek, sehingga bias ke soal sulit, dan potongan
berasal dari tangkapan layar (resolusi separuh). Setel ulang ambang pada data validasi sebelum melaporkan akurasi.
