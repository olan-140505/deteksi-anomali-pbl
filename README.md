# Deteksi Anomali Kegagalan Perangkat Berbasis Data Sensor Harian

Proyek PBL Pembelajaran Mesin, Kelompok 14, Kelas A, TEK1302, Sekolah Vokasi IPB University.

Proyek ini mendeteksi hari ketika sebuah mesin mengalami kegagalan, berdasarkan rekap harian data telemetri sensor. Model utama untuk aplikasi adalah **XGBoost**. Hybrid AE+IF dan Autoencoder dipakai sebagai pembanding yang tidak memerlukan label.

**Aplikasi (Streamlit, dataset Azure):** https://deteksi-anomali-pbl-htpbpeswdgj52rasoqvytq.streamlit.app

## Dataset

Sumber: Microsoft Azure Predictive Maintenance, [arnabbiswas1/microsoft-azure-predictive-maintenance](https://www.kaggle.com/datasets/arnabbiswas1/microsoft-azure-predictive-maintenance).

| Berkas | Isi |
|---|---|
| `PdM_telemetry.csv` | Telemetri per jam: `datetime`, `machineID`, `volt`, `rotate`, `pressure`, `vibration` |
| `PdM_failures.csv` | Kegagalan per komponen: `datetime`, `machineID`, `failure` (comp1 sampai comp4) |
| `PdM_machines.csv` | Metadata mesin: `machineID`, `model`, `age` |

- 876.100 baris telemetri per jam, 100 mesin, periode 1 Januari 2015 sampai 1 Januari 2016.
- 761 kejadian kegagalan dan tidak ada nilai yang hilang atau duplikat.
- Dataset tidak disertakan di repositori. Unduh dari Kaggle lalu letakkan ketiga berkas di folder `azure/`, atau biarkan `train_final_azure.py` mengunduhnya lewat `kagglehub` (perlu kredensial Kaggle).

## Definisi Target dan Fitur

- **Satuan data:** satu baris per mesin per hari (mesin-hari).
- **Label:** `failure = 1` jika mesin mengalami kegagalan pada hari itu (same-day). Model mendeteksi kegagalan yang sedang terjadi, bukan meramalkan kegagalan esok hari.
- **Fitur harian (8 dasar):** rata-rata dan standar deviasi tiap sensor dalam satu hari.
- **Fitur rolling (16):** rata-rata dan standar deviasi 7 hari terakhir, dihitung kausal (hanya memakai data hari itu dan sebelumnya).
- Total **24 fitur**. Enam hari pertama tiap mesin dibuang karena jendela 7 hari belum lengkap.
- Dataset latih: **36.000 baris mesin-hari**, dengan **690 positif (1,92%)** dari 100 mesin.

## Struktur Repositori

| Berkas | Isi |
|---|---|
| `azure/fitur_azure.py` | Fungsi `harian()` untuk membangun 24 fitur harian. Dipakai bersama oleh training, analisis, dan aplikasi |
| `azure/train_final_azure.py` | Training final: validasi silang, threshold, dan penyimpanan model serta file uji |
| `azure/app_azure.py` | Aplikasi Streamlit untuk mendeteksi GAGAL atau NORMAL dari CSV telemetri per jam |
| `azure/train_azure.py` | Skrip evaluasi awal (validasi silang per mesin) |
| `azure/train_azure_v2.py` | Evaluasi dengan uji kebocoran lag t-1 dan validation split untuk Autoencoder |
| `azure/analisis/analisis_azure.py` | Analisis lengkap: EDA, perbandingan lima model, overfitting, error analysis, feature importance |
| `azure/analisis/outlier_azure.py` | Pemeriksaan outlier dengan IQR (1,5 x IQR) pada telemetri dan fitur harian |
| `azure/analisis/tuning_xgb_azure.py` | Tuning XGBoost (24 konfigurasi, 5 fold) untuk mengurangi overfitting |
| `azure/analisis/figures_azure/` | Grafik EDA dan hasil |
| `azure/analisis/hasil_azure/` | Tabel CSV hasil analisis, outlier, dan tuning |
| `azure/models/` | `xgb_azure.joblib`, `scaler_azure.joblib`, `config_azure.json` (berisi threshold dan parameter), dan `oof_azure.csv` |
| `azure/pengujian/` | `uji_sampel_azure.csv` (sampel 4 mesin untuk mencoba aplikasi) |
| `requirements.txt` | Paket dengan versi yang sudah diuji |

## Cara Menjalankan

### 1. Instalasi

```bash
pip install -r requirements.txt
```

Gunakan Python 3.13. TensorFlow `2.21.0` belum tersedia untuk Python 3.14.

### 2. Training (opsional, model sudah tersedia di `azure/models/`)

```bash
python azure/train_final_azure.py
```

### 3. Analisis (opsional, hasil sudah tersedia di `azure/analisis/`)

Jalankan dari folder yang berisi `fitur_azure.py`, misalnya di Google Colab:

```bash
python analisis_azure.py
python outlier_azure.py
python tuning_xgb_azure.py
```

### 4. Menjalankan aplikasi

```bash
streamlit run azure/app_azure.py
```

Unggah CSV dengan kolom `datetime`, `machineID`, `volt`, `rotate`, `pressure`, dan `vibration`. Setiap mesin harus memiliki minimal 7 hari telemetri. Hari ke-1 sampai ke-6 tidak dinilai. Aplikasi menampilkan skor per mesin per hari, status GAGAL atau NORMAL, dan dapat mengunduh hasilnya sebagai CSV.

Untuk mencoba, unggah `azure/pengujian/uji_sampel_azure.csv`. Dengan threshold saat ini, semua hari pada sampel ini berstatus NORMAL, termasuk tiga mesin yang mengalami kegagalan (lihat bagian Hasil).

## Metode

- **Model utama:** XGBoost (200 estimator, `max_depth` 5, `min_child_weight` 10, `reg_lambda` 10, `learning_rate` 0,05, `subsample` 0,8, `colsample_bytree` 0,8, `scale_pos_weight` = jumlah negatif / jumlah positif). Parameter ini dipilih dari 24 konfigurasi dengan PR-AUC test tertinggi (`tuning_xgb_azure.py`).
- **Pembanding:** Random Forest (300 estimator, `class_weight` balanced_subsample), Isolation Forest (300 estimator), Autoencoder (Dense 16-8-4-8-16, MSE, Adam 1e-3, maksimal 30 epoch, EarlyStopping patience 5), dan Hybrid AE+IF (0,5 · AE + 0,5 · IF, dinormalisasi). Autoencoder, Isolation Forest, dan Hybrid hanya dilatih pada data normal.
- **Validasi:** `StratifiedGroupKFold` 5-fold dengan `groups` = `machineID`, sehingga satu mesin tidak pernah muncul di data latih dan data uji sekaligus. Scaler hanya di-fit pada data latih setiap fold.
- **Threshold:** anggaran alarm 1%, yaitu kuantil 99% dari skor out-of-fold. Nilainya **0,9444** untuk model final.
- **Model final** dilatih pada 100% data. Threshold diambil dari skor out-of-fold karena model final tidak memiliki data validasi terpisah.
- **Metrik utama:** PR-AUC. Recall, precision, dan F1 dilaporkan pada threshold 1%. Accuracy tidak dipakai sebagai dasar perbandingan karena data sangat tidak seimbang (model yang selalu NORMAL sudah mencapai accuracy 98,08%).
- **Uji kebocoran:** versi dengan fitur dari hari sebelumnya (lag t-1) dan label hari ini, yaitu prediksi satu hari ke depan. Sinyal model tetap ada pada versi ini, sehingga hasilnya bukan hasil kebocoran data dari hari yang sama.
- **Outlier:** dicek dengan IQR 1,5 x. Outlier tidak dibuang karena baris dengan outlier memiliki persentase kegagalan lebih tinggi (3,82%) dibanding baseline (1,92%).

## Hasil

**Perbandingan lima model (out-of-fold, threshold 1%):**

| Model | PR-AUC | ROC-AUC | Recall | Precision | F1 |
|---|---|---|---|---|---|
| XGBoost (model final) | 0,417 | 0,974 | 0,265 | 0,508 | 0,349 |
| Random Forest | 0,366 | 0,969 | 0,258 | 0,485 | 0,337 |
| Isolation Forest | 0,076 | 0,821 | 0,070 | 0,133 | 0,091 |
| Hybrid AE+IF | 0,052 | 0,774 | 0,045 | 0,086 | 0,059 |
| Autoencoder | 0,033 | 0,620 | 0,030 | 0,058 | 0,040 |

PR-AUC per fold XGBoost: 0,425 ± 0,047. Baseline acak adalah 0,019 (proporsi kegagalan).

**Overfitting:** PR-AUC train-test XGBoost adalah 0,812 vs 0,425 (selisih 0,387). Random Forest lebih buruk: 1,000 vs 0,372 (selisih 0,628). Konfigurasi default XGBoost (`max_depth` 5, 400 estimator) memiliki selisih 0,607. Tuning menurunkan selisih tetapi tidak menghilangkannya.

**Error analysis XGBoost (threshold 1%):** TP 183, FP 177, FN 507, TN 35.133. Recall per tipe mesin: model1 33,5%, model2 29,4%, model3 21,6%, dan model4 23,1%. Recall per umur mesin: sekitar 20% untuk umur 5 tahun ke bawah, dan 26–30% untuk umur di atas 5 tahun.

**Feature importance (gain):** tiga teratas adalah `vibration_mean_rmean7`, `volt_mean_rmean7`, dan `rotate_mean_rmean7`. Ini menunjukkan tren getaran, tegangan, dan rotasi selama 7 hari terakhir lebih informatif daripada nilai satu hari.

**Uji sampel aplikasi:** 4 mesin, 8 hari dinilai per mesin (32 hari). Dengan threshold 0,9444, tidak ada hari yang berstatus GAGAL. Skor maksimum mesin 15, 64, dan 90 (yang mengalami kegagalan pada 31 Desember 2015) adalah 0,939, 0,914, dan 0,937, sedikit di bawah threshold. Mesin 6 (tanpa kegagalan) memiliki skor maksimum 0,697. Ini konsisten dengan recall 26,5%: model melewatkan sebagian besar kegagalan.

## Keterbatasan

- Label kegagalan hanya 690 hari positif dari 36.000 baris, sehingga estimasi PR-AUC memiliki ketidakpastian yang cukup besar. Standar deviasi antar fold XGBoost adalah 0,047.
- Recall 26,5% pada threshold 1% berarti sebagian besar kegagalan tidak terdeteksi. Sampel uji aplikasi juga tidak mendeteksi ketiga kegagalannya.
- Overfitting belum hilang sepenuhnya (selisih train-test 0,387).
- Konfigurasi XGBoost dipilih dengan fold yang sama dengan evaluasi, sehingga angka tuning sedikit optimistis.
- Label bersifat same-day. Model mendeteksi kegagalan yang sudah berlangsung, bukan meramalkan kegagalan yang akan datang.
- Data berasal dari simulasi Microsoft Azure dan belum diuji pada data perangkat nyata. Satuan sensor tidak tercantum dalam dataset.
- TensorFlow di CPU tidak sepenuhnya deterministik, sehingga Autoencoder dan Hybrid dapat sedikit berbeda antar run. XGBoost deterministik dengan `random_state` tetap.

## Referensi

Lihat daftar pustaka di naskah jurnal dan tabel studi literatur.
