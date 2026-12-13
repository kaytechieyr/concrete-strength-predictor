# Panduan demo sesuai laporan

## Google Colab

1. Buka notebook terbaru dari folder `notebooks` atau salinannya di Google Drive.
2. Hubungkan ke runtime Python. CPU cukup untuk proyek ini.
3. Untuk demonstrasi dari awal, gunakan runtime baru atau restart session, lalu pilih **Runtime > Run all**. Cell pertama memasang versi paket eksperimen sebelum melakukan import.
4. Tunggu seluruh cell selesai. Hasil tersimpan bukan pengganti eksekusi pada runtime baru.
5. Tunjukkan pemeriksaan data: 1.030 baris awal, 25 duplikat, 1.005 baris bersih; pembagian 703/151/151.
6. Tunjukkan perbandingan enam jumlah pohon dan hasil pemilihan berdasarkan RMSE validation, kemudian tabel kedua metode.
7. Tunjukkan tabel testing, grafik aktual-prediksi, dan rincian error.
8. Tunjukkan sampel testing baris keenam serta input baru pada cell contoh prediksi. Ubah angka pada dictionary `example`, lalu jalankan ulang cell tersebut untuk mencoba input lain. Tidak perlu training ulang selama model masih ada di runtime.
9. Cell terakhir menyimpan dan mengunduh model. Simpan juga notebook setelah eksekusi.

Hasil acuan laporan: 50 pohon; RMSE validation 4,735492 MPa; MAE test 3,418 MPa; RMSE test 4,765 MPa; R² test 0,917. Contoh testing: aktual 33,000 MPa, prediksi 33,789 MPa, error absolut 0,789 MPa. Input baru bawaan: 35,465 MPa. Angka tersebut adalah hasil eksperimen terukur, bukan nilai yang dipaksakan dalam kode. Perubahan data, paket, pengaturan, atau input dapat mengubah hasil.

## VS Code lokal

Buka terminal pada folder proyek. Environment `.venv` sudah disiapkan pada komputer ini. Untuk pemasangan baru gunakan Python 3.13 dan jalankan:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Untuk training dan pembuatan hasil baru:

```powershell
.\.venv\Scripts\python.exe train.py
```

Model dan metadata diperbarui di `models`, sedangkan tabel, grafik, dan rincian contoh prediksi disimpan di `results`. Versi paket yang dipakai dicatat dalam metadata model. Hasil eksperimen sebelumnya dicadangkan lokal di `results/archive`.

Untuk formulir Streamlit, setelah training selesai:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8502
```

Buka alamat lokal pada terminal. Jika melakukan training ulang ketika aplikasi masih hidup, hentikan server dengan Ctrl+C dan jalankan kembali agar cache memuat model baru. Form memprediksi dari model tersimpan; metrik yang ditampilkan berasal dari evaluasi test, bukan error input baru.

## Berkas dan versi

`requirements-training.txt` menyimpan versi paket numerik dari eksperimen Colab yang digunakan dalam laporan. `requirements.txt` memasang paket tersebut beserta Streamlit. Notebook menggunakan versi numerik yang sama pada cell persiapan. Jangan mengubah jumlah pohon menjadi 50 secara tetap: pemilihan tetap dilakukan lewat perbandingan validation.

Folder kerja utama bukan checkout Git. Salinan repository untuk commit dan push berada pada `.github-publish`; file yang diedit di folder utama perlu disalin ke checkout tersebut sebelum commit. `.venv`, cache, dan arsip hasil lama tidak diunggah.
