# Tuning XGBoost untuk mengurangi overfitting (selisih PR-AUC train vs test).
# Memakai folds yang sama dengan analisis_azure.py (StratifiedGroupKFold, groups = machineID).
# Pemilihan konfigurasi memakai PR-AUC OOF rata-rata per fold. Konfigurasi default
# (max_depth 5, min_child_weight 1, n_estimators 400, reg_lambda 1) selalu disertakan sebagai pembanding.
# Catatan: karena konfigurasi dipilih dengan data validasi yang sama, angka terbaik sedikit optimistis.
# Hasil: hasil_azure/tuning_xgboost.csv
# Jalankan di Google Colab, letakkan fitur_azure.py di folder kerja yang sama.

import os, sys, subprocess, itertools
try:
    import kagglehub
except ImportError:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'kagglehub'], check=True)
    import kagglehub

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier
from fitur_azure import harian, FEAT

SEED = 42
os.makedirs('hasil_azure', exist_ok=True)

# ---------- Data (sama dengan analisis_azure.py) ----------
path = kagglehub.dataset_download('arnabbiswas1/microsoft-azure-predictive-maintenance')
tel = pd.read_csv(os.path.join(path, 'PdM_telemetry.csv'))
fail = pd.read_csv(os.path.join(path, 'PdM_failures.csv'))
mach = pd.read_csv(os.path.join(path, 'PdM_machines.csv'))
tel['date'] = pd.to_datetime(tel['datetime']).dt.normalize()
fail['date'] = pd.to_datetime(fail['datetime']).dt.normalize()

daily = harian(tel)
fd = fail[['machineID', 'date']].drop_duplicates().assign(failure=1)
daily = daily.merge(fd, on=['machineID', 'date'], how='left')
daily['failure'] = daily['failure'].fillna(0).astype(int)

X = daily[FEAT].values.astype(np.float32)
y = daily['failure'].values
groups = daily['machineID'].values

# ---------- Grid kecil ----------
grid = {
    'max_depth': [3, 5],
    'min_child_weight': [1, 5, 10],
    'n_estimators': [200, 400],
    'reg_lambda': [1, 10],
}
DEFAULT = {'max_depth': 5, 'min_child_weight': 1, 'n_estimators': 400, 'reg_lambda': 1}
configs = [dict(zip(grid, v)) for v in itertools.product(*grid.values())]
if DEFAULT not in configs:
    configs.append(DEFAULT)

folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(X, y, groups))

rows = []
for cfg in configs:
    te_scores, tr_scores = [], []
    for tr, te in folds:
        pos_w = (y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1)
        m = XGBClassifier(learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                          scale_pos_weight=pos_w, eval_metric='logloss',
                          random_state=SEED, n_jobs=-1, **cfg).fit(X[tr], y[tr])
        te_scores.append(average_precision_score(y[te], m.predict_proba(X[te])[:, 1]))
        tr_scores.append(average_precision_score(y[tr], m.predict_proba(X[tr])[:, 1]))
    rows.append({**cfg,
                 'test_mean': np.mean(te_scores), 'test_std': np.std(te_scores),
                 'train_mean': np.mean(tr_scores),
                 'selisih_train_test': np.mean(tr_scores) - np.mean(te_scores),
                 'default': cfg == DEFAULT})
    print(f"{cfg} -> test {np.mean(te_scores):.3f} ± {np.std(te_scores):.3f}, "
          f"train {np.mean(tr_scores):.3f}")

res = pd.DataFrame(rows).sort_values('test_mean', ascending=False).round(4)
res.to_csv('hasil_azure/tuning_xgboost.csv', index=False)
print('\n== Urutan berdasarkan PR-AUC test (rata-rata 5 fold) ==')
print(res.to_string(index=False))

best = res.iloc[0]
base = res[res['default']].iloc[0]
print(f"\nDefault : test {base.test_mean:.3f}, selisih {base.selisih_train_test:.3f}")
print(f"Terbaik : test {best.test_mean:.3f}, selisih {best.selisih_train_test:.3f}")
print('Pilih konfigurasi yang selisihnya lebih kecil bila PR-AUC test-nya tidak lebih buruk'
      ' dari default lebih dari satu std fold.')
