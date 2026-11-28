# Deteksi Anomali Kegagalan Perangkat Berbasis Data Sensor Harian

Proyek PBL Pembelajaran Mesin, Kelompok 14, Kelas A, TEK1302, Sekolah Vokasi IPB University.

Proyek ini mendeteksi hari ketika sebuah mesin mengalami kegagalan, berdasarkan rekap harian data telemetri sensor. Model utama untuk aplikasi adalah **XGBoost**. Hybrid AE+IF dipakai sebagai pembanding yang tidak memerlukan label.

**Aplikasi (Streamlit, dataset Azure):** https://deteksi-anomali-pbl-htpbpeswdgj52rasoqvytq.streamlit.app

## Dataset

Sumber: Microsoft Azure Predictive Maintenance, [arnabbiswas1/microsoft-azure-predictive-maintenance](https://www.kaggle.com/datasets/arnabbiswas1/microsoft-azure-predictive-maintenance).

| Berkas | Isi |
|---|---|
| `PdM_telemetry.csv` | Telemetri per jam: `datetime`, `machineID`, `volt`, `rotate`, `pressure`, `vibration` |
| `PdM_failures.csv` | Kegagalan per komponen: `datetime`, `machineID`, `failure` (comp1 sampai comp4) |
| `PdM_machines.csv` | Metadata mesin: `machineID`, `model`, `age` |

- 876.100 baris telemetri per jam, 100 mesin, periode 1 Januari 2015 sampai 1 Januari 2016.
- 761 kejadian kegagalan dan tidak ada nilai yang hilang.
- Makna setiap sensor tercantum di dokumentasi dataset: `volt` (tegangan), `rotate` (putaran), `pressure` (tekanan), dan `vibration` (getaran).

Dataset tidak disertakan di repositori. Unduh dari Kaggle lalu letakkan ketiga berkas di folder `azure/`, atau biarkan `train_final_azure.py` mengunduhnya lewat `kagglehub` (perlu kredensial Kaggle).

## Definisi Target dan Fitur

- **Satuan data:** satu baris per mesin per hari (mesin-hari).
- **Label:** `failure = 1` jika mesin mengalami kegagalan pada hari itu (same-day). Model mendeteksi kegagalan yang sedang terjadi, bukan meramalkan kegagalan besok.
- **Fitur harian (8 dasar):** rata-rata dan standar deviasi tiap sensor dalam satu hari.
- **Fitur rolling (16):** rata-rata dan standar deviasi 7 hari terakhir, dihitung kausal (hanya memakai data hari itu dan sebelumnya).
- Total **24 fitur**. Enam hari pertama tiap mesin dibuang karena jendela 7 hari belum lengkap.
- Dataset latih: **36.000 baris mesin-hari**, dengan **690 positif (1,92%)** dari 100 mesin.

## Struktur Repositori

| Berkas | Isi |
|---|---|
| `azure/fitur_azure.py` | Fungsi `harian()` untuk membangun 24 fitur harian. Dipakai bersama oleh training dan aplikasi |
| `azure/train_final_azure.py` | Training final: validasi silang, threshold, dan penyimpanan model |
| `azure/app_azure.py` | Aplikasi Streamlit untuk mendeteksi GAGAL atau NORMAL dari CSV telemetri per jam |
| `azure/train_azure.py` | Skrip evaluasi awal (validasi silang per mesin) |
| `azure/train_azure_v2.py` | Evaluasi lengkap: uji kebocoran dengan lag t-1 dan validation split untuk Autoencoder |
| `azure/models/` | `xgb_azure.joblib`, `scaler_azure.joblib`, `config_azure.json`, dan `oof_azure.csv` |
| `azure/pengujian/` | `uji_sampel_azure.csv` (sampel 4 mesin untuk mencoba aplikasi) |
| `requirements.txt` | Paket dengan versi yang sudah diuji |

Folder di root (`eda.py`, `pm_features.py`, `train_v2_fixed.py`, `app.py`, dan seterusnya) adalah pipeline versi awal dengan dataset Kaggle `metric1–9`. Pipeline itu dipertahankan sebagai pembanding.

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

### 3. Menjalankan aplikasi

```bash
streamlit run azure/app_azure.py
```

Unggah CSV dengan kolom `datetime`, `machineID`, `volt`, `rotate`, `pressure`, dan `vibration`. Setiap mesin harus memiliki minimal 7 hari telemetri. Hari ke-1 sampai ke-6 tidak dinilai. Aplikasi menampilkan skor per mesin per hari, status GAGAL atau NORMAL, dan dapat mengunduh hasilnya sebagai CSV.

Untuk mencoba, unggah `azure/pengujian/uji_sampel_azure.csv`. Hasil yang diharapkan: mesin 15, 64, dan 90 berstatus GAGAL pada 31 Desember 2015, sedangkan mesin 6 NORMAL di semua hari.

## Metode

- **Model utama:** XGBoost (400 estimator, `max_depth` 5, `learning_rate` 0,05, `subsample` 0,8, `colsample_bytree` 0,8, `scale_pos_weight` = jumlah negatif / jumlah positif).
- **Pembanding:** Autoencoder (Dense 16-8-4-8-16, MSE, Adam 1e-3, maksimal 30 epoch, EarlyStopping patience 5), Isolation Forest (300 estimator), Hybrid AE+IF (0,5 · AE + 0,5 · IF, dinormalisasi), dan Random Forest (300 estimator, `class_weight` balanced_subsample). Autoencoder, Isolation Forest, dan Hybrid hanya dilatih pada data normal.
- **Validasi:** `StratifiedGroupKFold` 5-fold dengan `groups` = `machineID`, sehingga satu mesin tidak pernah muncul di data latih dan data uji sekaligus. Scaler hanya di-fit pada data latih setiap fold.
- **Threshold:** anggaran alarm 1%, yaitu kuantil 99% dari skor out-of-fold. Nilainya **0,8789** untuk model final.
- **Model final** dilatih pada 100% data. Threshold diambil dari skor out-of-fold karena model final tidak memiliki data validasi terpisah.
- **Metrik utama:** PR-AUC. Recall@1% dan precision juga dilaporkan. Accuracy tidak dipakai karena data sangat tidak seimbang.
- **Uji kebocoran:** versi dengan fitur dari hari sebelumnya (lag t-1) dan label hari ini, yaitu prediksi satu hari ke depan. Sinyal model tetap ada pada versi ini, sehingga hasilnya bukan hasil kebocoran data dari hari yang sama.

## Hasil

| Model | PR-AUC (OOF) | Keterangan |
|---|---|---|
| XGBoost (model final) | 0,384 | Model untuk aplikasi |

Threshold 0,8789 menghasilkan anggaran alarm 1%. Tabel perbandingan lengkap seluruh model pada dataset Azure dilaporkan di naskah jurnal.

Pada sampel uji (4 mesin, 32 hari dinilai), aplikasi memberi status GAGAL untuk tiga mesin pada 31 Desember 2015 dengan skor 0,95 sampai 0,98, dan semua hari mesin 6 berstatus NORMAL.

## Keterbatasan

- Label kegagalan hanya 690 hari positif dari 36.000 baris, sehingga estimasi PR-AUC memiliki ketidakpastian yang cukup besar.
- Label bersifat same-day. Model mendeteksi kegagalan yang sudah berlangsung, bukan meramalkan kegagalan yang akan datang.
- Data berasal dari simulasi Microsoft Azure dan belum diuji pada data perangkat nyata.
- Threshold model final diambil dari skor out-of-fold, sedangkan skala skor antar fold sedikit berbeda.
- TensorFlow di CPU tidak sepenuhnya deterministik, sehingga Autoencoder dan Hybrid dapat sedikit berbeda antar run. XGBoost deterministik dengan `random_state` tetap.

## Referensi

Lihat daftar pustaka di naskah jurnal dan tabel studi literatur.
