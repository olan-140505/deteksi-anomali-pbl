# Pemeriksaan outlier dengan metode IQR pada dataset Azure Predictive Maintenance.
# Dua level: (a) telemetri per jam per sensor, (b) fitur harian (24 fitur).
# Keputusan yang dicatat: outlier TIDAK dibuang, karena nilai ekstrem bisa menjadi
# sinyal kegagalan. Skrip ini hanya melaporkan jumlah dan hubungannya dengan label.
# Jalankan di Google Colab, letakkan fitur_azure.py di folder kerja yang sama.
# Hasil: hasil_azure/outlier_iqr_telemetri.csv, hasil_azure/outlier_iqr_harian.csv,
#        figures_azure/07_outlier_telemetri.png

import os, sys, subprocess
try:
    import kagglehub
except ImportError:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'kagglehub'], check=True)
    import kagglehub

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fitur_azure import harian, FEAT, BASE, SENS

K = 1.5  # pengali IQR standar (Tukey)
os.makedirs('figures_azure', exist_ok=True)
os.makedirs('hasil_azure', exist_ok=True)

def batas_iqr(s, k=K):
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return q1, q3, iqr, q1 - k * iqr, q3 + k * iqr

# ---------- Data ----------
path = kagglehub.dataset_download('arnabbiswas1/microsoft-azure-predictive-maintenance')
tel = pd.read_csv(os.path.join(path, 'PdM_telemetry.csv'))
fail = pd.read_csv(os.path.join(path, 'PdM_failures.csv'))
tel['date'] = pd.to_datetime(tel['datetime']).dt.normalize()
fail['date'] = pd.to_datetime(fail['datetime']).dt.normalize()

# ---------- (a) Telemetri per jam ----------
rows = []
for s in SENS:
    q1, q3, iqr, lo, hi = batas_iqr(tel[s])
    n_out = int(((tel[s] < lo) | (tel[s] > hi)).sum())
    rows.append({'sensor': s, 'Q1': q1, 'Q3': q3, 'IQR': iqr,
                 'batas_bawah': lo, 'batas_atas': hi,
                 'jumlah_outlier': n_out, 'persen': round(100 * n_out / len(tel), 3),
                 'min': tel[s].min(), 'maks': tel[s].max()})
tab_tel = pd.DataFrame(rows).round(3)
tab_tel.to_csv('hasil_azure/outlier_iqr_telemetri.csv', index=False)
print('== Outlier IQR telemetri per jam (k = %.1f) ==' % K)
print(tab_tel.to_string(index=False))

fig, axes = plt.subplots(1, 4, figsize=(14, 4))
for ax, s in zip(axes, SENS):
    ax.boxplot(tel[s], whis=K)
    ax.set_title(s); ax.set_xticks([])
plt.suptitle('Sebaran telemetri per jam (whisker = %.1f x IQR)' % K)
plt.tight_layout(); plt.savefig('figures_azure/07_outlier_telemetri.png', dpi=150); plt.close()

# ---------- (b) Fitur harian: outlier dan hubungannya dengan label ----------
daily = harian(tel)
fd = fail[['machineID', 'date']].drop_duplicates().assign(failure=1)
daily = daily.merge(fd, on=['machineID', 'date'], how='left')
daily['failure'] = daily['failure'].fillna(0).astype(int)

base_rate = daily['failure'].mean()
rows = []
out_any = np.zeros(len(daily), dtype=bool)
for c in FEAT:
    q1, q3, iqr, lo, hi = batas_iqr(daily[c])
    is_out = ((daily[c] < lo) | (daily[c] > hi)).values
    out_any |= is_out
    n_out = int(is_out.sum())
    rate_out = daily.loc[is_out, 'failure'].mean() if n_out else np.nan
    rows.append({'fitur': c, 'jumlah_outlier': n_out, 'persen': round(100 * n_out / len(daily), 2),
                 'persen_gagal_di_outlier': round(100 * rate_out, 2) if n_out else np.nan,
                 'persen_gagal_di_normal': round(100 * daily.loc[~is_out, 'failure'].mean(), 2)})
tab_h = pd.DataFrame(rows)
tab_h.to_csv('hasil_azure/outlier_iqr_harian.csv', index=False)
print('\n== Outlier IQR fitur harian (k = %.1f) ==' % K)
print(tab_h.to_string(index=False))
print(f'\nBaris mesin-hari dengan outlier di minimal satu fitur: {out_any.sum()} '
      f'({100 * out_any.mean():.2f}%)')
print(f'Persen gagal pada baris dengan outlier: {100 * daily.loc[out_any, "failure"].mean():.2f}% '
      f'| baseline seluruh data: {100 * base_rate:.2f}%')
print('Catatan: outlier tidak dibuang. Jika persen gagal di outlier lebih tinggi dari baseline,'
      ' nilai ekstrem membawa sinyal kegagalan.')
