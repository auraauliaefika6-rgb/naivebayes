# Analisis dan rancangan aplikasi Naive Bayes Investasi

## Dasar kebutuhan

Laporan yang dilampirkan memuat implementasi analitis dalam notebook. Aplikasi ini menyediakan antarmuka untuk menjalankan proses yang sama: memeriksa 19 data, menghitung probabilitas, melakukan validasi 5-fold, memprediksi profil baru, dan melengkapi kombinasi tanpa label.

Struktur proyek sengaja mempertahankan empat komponen utama pada contoh GitHub pengguna. Seluruh kode aplikasi terdapat pada `app.py`; dataset dan konfigurasi dipisahkan ke foldernya masing-masing.

Tampilan disederhanakan dengan latar pink muda, panel pink lembut, tombol pink tua, menu samping tanpa logo dekoratif, ringkasan angka tanpa kartu, serta formulir tanpa kotak tambahan. Teks gelap menjaga keterbacaan dan confusion matrix menggunakan gradasi pink. Komposisi kelas ditampilkan sebagai tabel singkat. Pada halaman prediksi, rincian perhitungan dapat dibuka melalui **Lihat rincian perhitungan**. Penyederhanaan ini mempertahankan seluruh fungsi, konfigurasi model, dan hasil pengolahan.

## Konfigurasi yang dipertahankan

| Aspek | Keputusan |
| --- | --- |
| Algoritma | Categorical Naive Bayes |
| Fitur | Umur, Status, Penghasilan, Hutang_Konsumtif |
| Target | Investasi, kelas Ya dan Tidak |
| Smoothing model utama | Alpha = 1 |
| Evaluasi | Stratified 5-Fold; shuffle=True; random_state=42 |
| Encoding | OrdinalEncoder dengan domain kategori dari soal |
| Kategori minimum | 3, 2, 3, 2 |
| Model untuk prediksi baru | Dilatih pada seluruh data berlabel setelah evaluasi |
| Perhitungan alpha 0 | Pembanding manual; tidak menggantikan model utama |

## Rancangan alur pengolahan

```mermaid
flowchart TD
    A["CSV berlabel"] --> B["Validasi kategori dan kelas"]
    B --> C["Pipeline pada setiap fold"]
    C --> D["Gabungkan prediksi OOF"]
    D --> E["Confusion matrix dan metrik"]
    E --> F["Latih model akhir pada seluruh data"]
    G["Empat kategori masukan"] --> H["Prediksi dan perhitungan manual"]
    F --> H
    H --> I["Kelas dan probabilitas"]
```

Daftar kategori sudah diketahui dari domain soal. Parameter encoder dan classifier dibentuk dalam pipeline pada bagian pelatihan setiap fold. Label target tidak digunakan sebagai fitur. Angka evaluasi tidak berasal dari prediksi model akhir pada data pelatihan.

## Rancangan halaman

| Halaman | Masukan | Keluaran |
| --- | --- | --- |
| Ringkasan | Dataset aktif | Distribusi kelas, metrik utama, contoh prediksi |
| Data & Model | Data bawaan, tabel yang diedit, atau CSV unggahan | Dataset tervalidasi, encoding, prior, likelihood |
| Prediksi & Perhitungan | Empat pilihan kategori | Label, posterior, frekuensi, perkalian skor, pembanding alpha 0 |
| Evaluasi Model | Hasil validasi OOF | Confusion matrix, metrik, pembagian fold, prediksi salah |
| 36 Kombinasi | Domain kategori dan model akhir | Label asli, hasil model, label lengkap, sumber label |
| Unduh Hasil | Pengolahan aktif dan profil terakhir | ZIP berisi 17 berkas hasil |

## Perhitungan

Probabilitas awal memakai frekuensi kelas. Probabilitas bersyarat dihitung dengan penambahan alpha pada pembilang dan alpha dikalikan jumlah kategori pada penyebut. Skor setiap kelas merupakan perkalian prior dengan empat likelihood, kemudian dinormalisasi menjadi posterior.

Perhitungan manual diperiksa terhadap `predict_proba` model. Jika kedua skor tanpa smoothing nol pada data unggahan, aplikasi menjelaskan bahwa normalisasi alpha 0 tidak terdefinisi. Model utama alpha 1 tetap dipakai.

## Perilaku data dan status

Model awal otomatis dibentuk dari `data/investasi.csv` agar aplikasi langsung dapat digunakan. Tombol **Bangun model & evaluasi** membangun ulang pengolahan menggunakan sumber yang dipilih. Jika unggahan tidak valid, aplikasi menampilkan pesan dan mempertahankan model aktif sebelumnya.

Data unggahan disimpan pada sesi pengunjung, bukan ditulis ke repository. Tidak ada kebutuhan database untuk prototipe ini. Cache menyimpan hasil pengolahan agar perpindahan halaman tidak mengulang seluruh perhitungan. Semua nilai diturunkan dari data aktif.

Editor tabel menyediakan pilihan kategori yang dibatasi domain, penambahan baris, dan penghapusan baris. Perubahan baru dipakai setelah tombol pembentukan model ditekan. Dataset aktif dapat diunduh sebagai CSV. Untuk mengubah data awal secara permanen, CSV tersebut perlu menggantikan `data/investasi.csv` di repository.

Pada tabel 36 kombinasi, label dari data pelatihan dipertahankan. Prediksi hanya mengisi label yang belum tersedia. Jika data unggahan berisi profil dengan label berbeda, keterangan label tersebut tetap dicatat dan tidak dipaksakan menjadi satu jawaban asli.

## Pemeriksaan yang telah dilakukan

Hasil pada data bawaan dibandingkan dengan tabel dalam laporan: seluruh 19 prediksi OOF, confusion matrix, metrik, probabilitas contoh, dan prediksi 17 kombinasi. Navigasi dan formulir diperiksa dengan Streamlit AppTest. Validasi CSV, ekspor hasil, perubahan label melalui editor tabel, serta perhitungan tanpa smoothing juga diuji. Seluruh 14 pengujian otomatis lulus. Kesamaan dataset dan 19 hasil OOF juga diperiksa langsung terhadap tabel dalam dokumen Word yang diunggah.

| Pemeriksaan hasil data laporan | Hasil aplikasi |
| --- | --- |
| Confusion matrix, urutan Tidak lalu Ya | TN 4; FP 5; FN 4; TP 6 |
| Akurasi OOF | 52,63% |
| Precision kelas Ya | 54,55% |
| Recall kelas Ya | 60,00% |
| F1-score kelas Ya | 57,14% |
| Profil Paruh Baya, Menikah, Rendah, hutang Tidak | Ya; probabilitas 88,42% |
| Kombinasi tanpa label | 17; prediksi Ya 13 dan Tidak 4 |

Tampilan ringkasan, formulir prediksi, dan pilihan editor data telah diperiksa melalui browser pada pratinjau lokal. Paket ini disiapkan untuk diunggah oleh pengguna ke GitHub dan Streamlit Community Cloud; deployment pada akun pengguna belum dilakukan.

## Batasan

Data laporan hanya memuat 19 contoh. Akurasi yang sesuai laporan bukan bukti bahwa model sudah memiliki kemampuan prediksi tinggi. Aplikasi tidak mengubah hasil untuk memperbaiki skor. Penggunaan data lain membutuhkan label dan evaluasi yang sesuai. Tidak ada prediksi dari kolom target yang kosong yang diperlakukan sebagai label kebenaran.
