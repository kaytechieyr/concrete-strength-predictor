# Concrete Strength Predictor

Implementasi project:

> **Sistem Prediksi Kuat Tekan Beton Berdasarkan Komposisi Campuran dan Umur Menggunakan Multiple Linear Regression dan Random Forest Regression**

Sistem membandingkan dua metode regresi dan menyajikan model terbaik melalui form Streamlit. Target yang diprediksi adalah kuat tekan beton dalam MPa.

## Dataset

Dataset berasal dari [UCI Machine Learning Repository](https://doi.org/10.24432/C5PK67) dan berlisensi CC BY 4.0. Dataset asli memiliki 1.030 baris, delapan fitur numerik, satu target, dan tidak memiliki nilai kosong. Pipeline menghapus 25 duplikat identik sehingga 1.005 baris digunakan.

Delapan fitur terdiri dari semen, blast furnace slag, fly ash, air, superplasticizer, agregat kasar, agregat halus, dan umur beton.

## Hasil Utama

| Model | Split | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| Multiple Linear Regression | Validation | 8,13 MPa | 10,30 MPa | 0,580 |
| Random Forest Regression | Validation | 3,29 MPa | 4,74 MPa | 0,911 |
| Multiple Linear Regression | Test | 8,81 MPa | 11,01 MPa | 0,558 |
| Random Forest Regression | Test | 3,42 MPa | 4,77 MPa | 0,917 |

Random Forest Regression dipilih berdasarkan RMSE validation terendah. Data test tidak digunakan dalam pemilihan model.

## Struktur Folder

```text
concrete-strength-predictor/
├── app.py
├── train.py
├── requirements-training.txt
├── requirements.txt
├── data/
│   ├── README.md
│   └── raw/concrete_compressive_strength.csv
├── models/
│   ├── best_model.joblib
│   └── model_metadata.json
├── notebooks/ConcreteStrength_Colab.ipynb.ipynb
├── results/
│   ├── model_comparison.csv
│   ├── model_comparison.png
│   ├── actual_vs_predicted.csv
│   ├── actual_vs_predicted.png
│   └── feature_importance.csv
├── tests/test_train.py
└── docs/
    ├── PANDUAN_GITHUB.md
    └── PANDUAN_PROYEK_DAN_PRESENTASI.md
```

## Cara Menjalankan di Windows

Gunakan Python 3.13 agar lingkungan sesuai dengan eksperimen laporan. Pastikan Git telah terpasang jika mengambil proyek melalui clone. Buka terminal di folder project, lalu jalankan:

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python train.py
streamlit run app.py
```

Browser akan membuka aplikasi. Jika tidak terbuka otomatis, akses alamat lokal yang tampil pada terminal, biasanya `http://localhost:8501`.

## Menjalankan Pengujian

```powershell
python -m unittest discover -s tests -v
```

## Menjalankan di Google Colab

1. Buka https://colab.research.google.com.
2. Pilih **Upload**.
3. Unggah `notebooks/ConcreteStrength_Colab.ipynb.ipynb`.
4. Pilih **Runtime > Run all**.

Notebook mengambil dataset resmi UCI secara langsung sehingga file CSV tidak perlu diunggah manual.

## Dokumen Pendukung

- [Penjelasan project dan bahan presentasi](docs/PANDUAN_PROYEK_DAN_PRESENTASI.md)
- [Panduan upload ke GitHub](docs/PANDUAN_GITHUB.md)
- [Keterangan dataset](data/README.md)

## Batasan

Model menghasilkan estimasi awal kuat tekan beton berdasarkan delapan variabel pada dataset eksperimen UCI. Penggunaan model dibatasi pada rentang nilai yang terdapat dalam dataset. Faktor di luar dataset, seperti karakteristik bahan dan proses perawatan beton, belum diperhitungkan. Hasil prediksi tidak dapat digunakan sebagai penetapan mutu beton tanpa pengujian tekan di laboratorium.

## Sitasi Dataset

Yeh, I. C. (1998). *Concrete Compressive Strength* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5PK67

## Pemilihan jumlah pohon berdasarkan hasil validation

Hasil acuan di bawah berasal dari notebook Colab yang dieksekusi untuk laporan. Versi paket pelatihan dikunci dalam `requirements-training.txt` dan dicantumkan pada cell persiapan notebook. Hasil lama sebelum penyamaan versi tidak digunakan sebagai angka acuan laporan.

Setiap kandidat dilatih pada 703 data training dan dinilai pada 151 data validation yang sama, dengan random_state=42 dan pengaturan lain tetap. Pilihan ditentukan menggunakan RMSE sebelum pembulatan; jika sama persis, dipilih jumlah pohon lebih sedikit. Data test tidak digunakan untuk memilih konfigurasi.

| Jumlah pohon | RMSE validation (MPa) |
|---:|---:|
| 50 | 4.735492 |
| 100 | 4.765267 |
| 200 | 4.778578 |
| 300 | 4.753521 |
| 500 | 4.792510 |
| 700 | 4.781958 |

Sebanyak 50 pohon dipilih karena memiliki RMSE validation terendah di antara enam kandidat. Ini bukan bukti optimum global. Penambahan pohon tidak selalu menurunkan RMSE. Selisih kandidat belum diuji signifikansinya dan eksperimen hanya menggunakan satu pembagian data.

Kedua metode kemudian dilatih ulang pada 854 baris gabungan training dan validation, lalu dievaluasi pada 151 baris test. Test pernah diperiksa pada eksperimen sebelumnya, sehingga evaluasi ulang bukan validasi eksternal baru. Untuk klaim yang lebih luas diperlukan protokol tambahan dan data eksternal.

Model akhir, metadata, serta hasil lokal diperbarui melalui `train.py`. Rincian contoh prediksi disimpan di `results/prediction_examples.json`, termasuk sampel testing baris keenam dan input baru bawaan. Hasil sebelumnya dicadangkan lokal di `results/archive` dan tidak diunggah ke GitHub.

Panduan demo: [Langkah lengkap Colab dan VS Code](docs/PANDUAN_DEMO.md).
