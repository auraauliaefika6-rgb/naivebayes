# Panduan GitHub dan Streamlit Community Cloud

## 1 Membuat repository GitHub

1. Ekstrak paket proyek di komputer Anda.
2. Masuk ke GitHub dan pilih **New repository**.
3. Gunakan nama misalnya **naive-bayes-investasi**. Pengaturan akses mengikuti kebutuhan Anda.
4. Setelah repository dibuat, pilih **Add file → Upload files**.
5. Unggah isi folder proyek. `app.py` dan `requirements.txt` harus terlihat langsung pada halaman utama repository.
6. Pastikan folder `data` berisi `investasi.csv`.
7. Pastikan folder `.streamlit` berisi `config.toml`.
8. Pilih **Commit changes**.

Jangan hanya mengunggah ZIP: Streamlit memerlukan berkas Python dan dependensi yang sudah diekstrak. Jika Anda mengunggah folder induk sekaligus, sesuaikan lokasi main file saat deployment; cara paling mudah adalah menempatkan `app.py` langsung di root.

## 2 Membuat folder melalui halaman GitHub

Jika unggahan folder tidak berhasil, gunakan **Add file → Create new file**. Ketik path lengkap pada kolom nama berkas:

| Nama yang diketik | Isi yang disalin |
| --- | --- |
| `.streamlit/config.toml` | Isi konfigurasi dari paket |
| `data/investasi.csv` | Isi CSV yang disediakan |
| `app.py` | Seluruh kode aplikasi |
| `requirements.txt` | Seluruh baris dependensi |

Tanda `/` membentuk folder pada GitHub. Nama berkas dan folder harus sama dengan paket. `config.toml` perlu berada di dalam `.streamlit`, bukan pada root repository.

README, folder `docs`, dan folder `tests` dapat ikut diunggah untuk dokumentasi dan pemeriksaan. Empat komponen pada tabel sudah mencukupi untuk menjalankan aplikasi.

## 3 Menghubungkan Streamlit

1. Buka [share.streamlit.io](https://share.streamlit.io/) dan masuk menggunakan akun yang terhubung dengan GitHub.
2. Pilih **Create app** dan pilih aplikasi yang sudah ada di GitHub.
3. Isi konfigurasi berikut:

| Pengaturan | Nilai |
| --- | --- |
| Repository | Repository GitHub yang Anda buat |
| Branch | `main`, atau branch tempat berkas berada |
| Main file path | `app.py` |
| Python pada Advanced settings | `3.12` |
| Secrets | Tidak diperlukan untuk aplikasi ini |

4. Pilih **Deploy** dan tunggu instalasi dependensi selesai.
5. Buka URL aplikasi yang diberikan Streamlit.

## 4 Memeriksa hasil setelah hosting

Gunakan sumber **Data laporan** pada halaman Data & Model, kemudian pilih **Bangun model & evaluasi**. Periksa:

- 19 data berlabel, dengan 10 Ya dan 9 Tidak.
- Confusion matrix dengan baris/kolom Tidak dan Ya: `[[4, 5], [4, 6]]`.
- Akurasi OOF 52,63%, precision 54,55%, recall 60,00%, dan F1 57,14%.
- Profil Paruh Baya, Menikah, Rendah, dan hutang Tidak menghasilkan prediksi Ya dengan P(Ya) sekitar 88,42%.
- Halaman kombinasi memperlihatkan 17 profil tanpa label pada data bawaan.
- Tombol ekspor mengunduh ZIP berisi 17 berkas hasil pengolahan.

## 5 Jika aplikasi mengalami kendala

| Gejala | Pemeriksaan |
| --- | --- |
| Main file tidak ditemukan | Pastikan path deployment menunjuk ke lokasi `app.py` yang sebenarnya |
| Dataset tidak ditemukan | Pastikan `data/investasi.csv` ikut diunggah; perhatikan huruf besar dan kecil |
| ModuleNotFoundError | Pastikan `requirements.txt` berada pada root; lihat log instalasi di Streamlit |
| Instalasi dependensi tidak cocok | Pilih Python 3.12 dan gunakan versi dalam requirements.txt |
| Tema tidak diterapkan | Pastikan konfigurasi berada pada `.streamlit/config.toml` |
| CSV ditolak | Periksa nama kolom, kategori, nilai kosong, dan minimal 5 data pada setiap kelas |
| Hasil berbeda dari laporan | Bangun ulang memakai Data laporan; periksa apakah CSV di GitHub telah diubah |
| Perubahan belum terlihat | Pastikan perubahan sudah di-commit pada branch deployment; periksa log dan reboot aplikasi jika diperlukan |

## Dokumentasi resmi

- [Deployment](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
- [Organisasi berkas](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/file-organization)
- [Dependensi](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies)
