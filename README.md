# InvestasiLab

Aplikasi Streamlit untuk membentuk dan menjelaskan model **Categorical Naive Bayes** berdasarkan laporan klasifikasi investasi. Empat fitur digunakan: umur, status, penghasilan, dan hutang konsumtif. Targetnya adalah **Investasi: Ya atau Tidak**.

Antarmuka sederhana menggunakan latar pink muda, panel pink lembut, tombol pink tua, menu samping, dan ringkasan angka tanpa kartu dekoratif. Rincian perhitungan dapat dibuka saat diperlukan. Confusion matrix juga menggunakan gradasi pink.

## Struktur repository

| Berkas atau folder | Kegunaan |
| --- | --- |
| `.streamlit/config.toml` | Konfigurasi tampilan Streamlit |
| `data/investasi.csv` | 19 data asli dari laporan |
| `app.py` | Seluruh fungsi pengolahan dan antarmuka web |
| `requirements.txt` | Versi dependensi yang digunakan |
| `tests/` | Pemeriksaan numerik dan interaksi aplikasi |
| `docs/ANALISIS_RANCANGAN.md` | Analisis kebutuhan, halaman, dan alur pengolahan |
| `docs/PANDUAN_DEPLOY.md` | Langkah unggah GitHub dan hosting Streamlit |

Empat komponen utama mengikuti struktur pada contoh GitHub: `.streamlit`, `data`, `app.py`, dan `requirements.txt`. Aplikasi tidak memerlukan database, API key, atau berkas model terpisah. Model dibentuk dari CSV yang aktif.

## Fitur

1. **Ringkasan:** distribusi data, akurasi OOF, dan prediksi contoh soal.
2. **Data & Model:** melihat dan mengedit tabel, menambah atau menghapus data, menggunakan CSV lain, membentuk model, serta menampilkan encoding, prior, dan likelihood.
3. **Prediksi & Perhitungan:** empat pilihan masukan, prediksi, probabilitas, rincian hitung, dan pembanding tanpa smoothing.
4. **Evaluasi Model:** confusion matrix, akurasi, precision, recall, F1, hasil per fold, serta daftar prediksi salah.
5. **36 Kombinasi:** melengkapi kombinasi kosong sambil mempertahankan label asli.
6. **Unduh Hasil:** mengekspor 17 berkas pengolahan sebagai ZIP beserta CSV terpisah.

## Jalankan secara lokal

Gunakan **Python 3.12**. Dari folder yang berisi `app.py`, jalankan:

```bash
python -m venv .venv
```

Aktifkan lingkungan pada Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Pada macOS atau Linux:

```bash
source .venv/bin/activate
```

Kemudian instal dan jalankan:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Unggah ke GitHub dan Streamlit

1. Ekstrak paket proyek. Buat repository GitHub, misalnya `naive-bayes-investasi`.
2. Unggah **isi folder proyek yang sudah diekstrak**, bukan berkas ZIP-nya. Pastikan `app.py` dan `requirements.txt` berada di root repository.
3. Pastikan CSV berada pada **`data/investasi.csv`** dan konfigurasi berada pada **`.streamlit/config.toml`**.
4. Buka [Streamlit Community Cloud](https://share.streamlit.io/), hubungkan GitHub, lalu pilih **Create app**.
5. Pilih repository Anda, branch **main** (atau branch yang Anda gunakan), dan **Main file path: `app.py`**.
6. Pada **Advanced settings**, pilih **Python 3.12**, kemudian **Deploy**.

Jika folder `.streamlit` tidak ikut terunggah, gunakan **Add file → Create new file** di GitHub dan ketik `.streamlit/config.toml` sebagai nama berkas. Salin isi konfigurasi yang disediakan. GitHub akan membentuk foldernya.

Langkah lebih rinci dan penanganan kesalahan tersedia dalam [panduan deployment](docs/PANDUAN_DEPLOY.md).

## Hasil yang diharapkan pada data laporan

| Komponen | Hasil |
| --- | --- |
| Data pelatihan | 19 baris; Ya 10 dan Tidak 9 |
| Model | CategoricalNB; alpha 1; fit_prior True |
| Validasi | Stratified 5-Fold; shuffle True; random_state 42 |
| Confusion matrix | Baris/kolom Tidak, Ya: `[[4, 5], [4, 6]]` |
| Akurasi OOF | 52,63% |
| Precision Ya | 54,55% |
| Recall Ya | 60,00% |
| F1 Ya | 57,14% |
| Profil contoh | Paruh Baya; Menikah; Rendah; hutang Tidak |
| Prediksi profil contoh | Ya; P(Ya) sekitar 88,42% |
| Pembanding alpha 0 pada contoh | P(Ya) sekitar 94,10% |
| Kombinasi tanpa label | 17; 13 prediksi Ya dan 4 prediksi Tidak |

Angka pada antarmuka dihitung dari data, bukan ditulis sebagai hasil tetap. Jika data diubah, hasil pengolahan akan berubah. `tests/reference_report.json` hanya menjadi pembanding pengujian terhadap laporan.

## Skema unggahan CSV

```csv
Umur,Status,Penghasilan,Hutang_Konsumtif,Investasi
Muda,Lajang,Sedang,Ya,Tidak
```

Kategori yang diterima:

| Kolom | Nilai |
| --- | --- |
| Umur | Muda, Paruh Baya, Tua |
| Status | Lajang, Menikah |
| Penghasilan | Tinggi, Sedang, Rendah |
| Hutang_Konsumtif | Ya, Tidak |
| Investasi | Ya, Tidak |

CSV menggunakan UTF-8, dapat dipisahkan koma atau titik koma, dan harus memuat minimal lima observasi pada setiap kelas untuk evaluasi 5-fold. Baris dengan target `???` bukan data pelatihan. Kolom tambahan seperti `No` tidak digunakan sebagai fitur.

Unggahan hanya berlaku pada sesi aplikasi dan tidak menimpa CSV di GitHub. Profil berulang tetap digunakan sebagai observasi pelatihan. Jika satu profil memiliki kedua label pada data unggahan, tabel kombinasi mempertahankan keterangan label beragam.

Untuk mengubah data langsung, buka **Data & Model → Edit tabel**. Setiap sel menyediakan pilihan kategori. Gunakan baris kosong untuk menambah observasi atau pilih baris untuk menghapusnya. Tekan **Bangun model & evaluasi** untuk menerapkan perubahan. Pilih **Unduh dataset aktif** untuk menyimpan perubahan sebagai CSV; salin CSV tersebut ke `data/investasi.csv` di GitHub jika ingin menggunakannya sebagai data awal aplikasi. Pilihan **Data laporan** memuat CSV bawaan yang tersimpan di repository.

## Menjalankan pengujian

```bash
python -m unittest discover -s tests -v
```

Pengujian membandingkan prediksi OOF, confusion matrix, probabilitas contoh, dan 17 hasil kombinasi dengan laporan. Pengujian juga memeriksa validasi CSV, perubahan data, skor nol tanpa smoothing, isi ZIP, navigasi, formulir prediksi, dan penanganan unggahan yang belum dipilih.

## Interpretasi

Probabilitas profil berbeda dari akurasi validasi. Metrik utama menggunakan gabungan prediksi OOF; setiap baris diprediksi ketika tidak menjadi data pelatihan pada fold tersebut. Model akhir dilatih kembali pada semua data berlabel untuk prediksi baru.

Pada data laporan, akurasi 52,63% sama dengan pembanding sederhana yang selalu memilih kelas Ya. Aplikasi menjelaskan keterbatasan itu secara terbuka. Label dari 17 kombinasi kosong merupakan hasil prediksi dan belum dapat dievaluasi tanpa label aktual.

## Dokumentasi resmi

- [Streamlit Community Cloud: deployment](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
- [Organisasi berkas](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/file-organization)
- [Dependensi aplikasi](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies)
- [Categorical Naive Bayes](https://scikit-learn.org/stable/modules/naive_bayes.html#categorical-naive-bayes)
