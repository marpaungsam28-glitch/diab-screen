# DIAB-SCREEN

Prototipe aplikasi web edukasi dan klasifikasi awal terkait diabetes menggunakan model Random Forest yang dilatih dari dataset indikator kesehatan BRFSS 2015.

## Isi repository

```text
.
├── app.py
├── diab_screen_model.joblib
├── requirements.txt
└── README.md
```

File `diab_screen_model.joblib` berasal dari output Kaggle dan harus diunggah ke folder utama repository yang sama dengan `app.py`.

## Menjalankan secara lokal

Gunakan Python yang kompatibel dengan versi scikit-learn saat model dilatih. Dari folder proyek, jalankan:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## Deploy melalui Streamlit Community Cloud

1. Unggah `app.py`, `requirements.txt`, dan `diab_screen_model.joblib` ke folder utama repository GitHub.
2. Buka https://share.streamlit.io/ dan masuk menggunakan akun GitHub.
3. Pilih **Create app** lalu pilih repository `diab-screen`, branch utama (biasanya `main`), dan file utama `app.py`.
4. Tekan **Deploy**.

## Struktur file model yang diharapkan

Aplikasi membaca `diab_screen_model.joblib` sebagai dictionary yang sekurang-kurangnya memiliki tiga key berikut:

- `pipeline`: objek pipeline scikit-learn yang memiliki metode `predict()`.
- `feature_columns`: daftar 21 fitur sesuai urutan yang digunakan saat pelatihan.
- `class_labels`: pemetaan kelas 0, 1, dan 2 ke label hasil.

Kode aplikasi menggunakan `pipeline` sebagai model aktif. File model yang digunakan adalah `diab_screen_model.joblib`, bukan file versi 2.

## Catatan teknis dan keterbatasan

- Model menggunakan 21 fitur: `HighBP`, `HighChol`, `CholCheck`, `BMI`, `Smoker`, `Stroke`, `HeartDiseaseorAttack`, `PhysActivity`, `Fruits`, `Veggies`, `HvyAlcoholConsump`, `AnyHealthcare`, `NoDocbcCost`, `GenHlth`, `MentHlth`, `PhysHlth`, `DiffWalk`, `Sex`, `Age`, `Education`, dan `Income`.
- Nilai kategori mengikuti pengodean dataset BRFSS 2015. Pada variabel `Age`, `Education`, dan `Income`, aplikasi meminta kategori dataset, bukan umur atau pendapatan dalam angka mentah.
- Kategori 0 berarti **tidak ada diabetes yang dilaporkan** dalam klasifikasi dataset; istilah ini tidak sama dengan kepastian bahwa seseorang secara klinis normal.
- BRFSS merupakan data survei berbasis laporan responden, bukan hasil pemeriksaan laboratorium individual yang dikumpulkan aplikasi.
- Hasil validasi model yang pernah diperoleh pada proses pengembangan menunjukkan performa yang rendah untuk kelas prediabetes (recall sekitar 3% pada evaluasi yang dilaporkan). Karena itu, hasil aplikasi tidak boleh digunakan untuk menyingkirkan kemungkinan prediabetes, menentukan diagnosis, atau mengambil keputusan pengobatan.
- Pemeriksaan klinis seperti gula darah puasa atau HbA1c dan penilaian tenaga kesehatan tetap diperlukan untuk mengetahui kondisi seseorang.

## Kompatibilitas scikit-learn

Objek `joblib`/pickle scikit-learn dapat bergantung pada versi library saat model disimpan. Jika aplikasi gagal memuat model karena perbedaan versi scikit-learn, periksa versi di Kaggle pada notebook tempat model dilatih:

```python
import sklearn
print(sklearn.__version__)
```

Kemudian sesuaikan baris `scikit-learn` di `requirements.txt` dengan versi yang sama, lalu commit perubahan ke GitHub dan deploy ulang.

## Tujuan penggunaan

DIAB-SCREEN dibuat untuk demonstrasi alur aplikasi dan edukasi kesehatan, bukan perangkat diagnosis medis atau pengganti layanan kesehatan profesional.
