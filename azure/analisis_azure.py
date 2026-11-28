# Analisis lengkap dataset Azure Predictive Maintenance (harian).
# Isi: (1) EDA dengan grafik, (2) perbandingan 5 model dengan threshold 1%,
#      (3) cek overfitting per fold, (4) error analysis FP/FN, (5) feature importance.
# Jalankan di Google Colab. Letakkan fitur_azure.py di folder kerja yang sama.
# Hasil: folder figures_azure/ (grafik) dan hasil_azure/ (tabel CSV).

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
from sklearn.metrics import (average_precision_score, roc_auc_score, accuracy_score,
                             precision_score, recall_score, f1_score, confusion_matrix)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from xgboost import XGBClassifier
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from fitur_azure import harian, FEAT, BASE, SENS

SEED = 42
BUDGET = 0.01
XGB_PARAMS = {'n_estimators': 200, 'max_depth': 5, 'min_child_weight': 10, 'reg_lambda': 10}  # hasil tuning
np.random.seed(SEED)
tf.random.set_seed(SEED)
os.makedirs('figures_azure', exist_ok=True)
os.makedirs('hasil_azure', exist_ok=True)

# ---------- Data ----------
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
daily = daily.merge(mach, on='machineID', how='left')

X = daily[FEAT].values.astype(np.float32)
y = daily['failure'].values
groups = daily['machineID'].values
print('Baris mesin-hari:', len(daily), '| mesin:', daily['machineID'].nunique(),
      '| gagal:', int(y.sum()), f'({y.mean():.2%})')

# ---------- 1. EDA ----------
print('\n== EDA ==')
print('Telemetri:', tel.shape, '| nilai hilang:', int(tel.isna().sum().sum()),
      '| duplikat (datetime, machineID):', int(tel.duplicated(['datetime', 'machineID']).sum()))
print(tel[SENS].describe().round(2).to_string())
print('\nKegagalan per komponen:')
print(fail['failure'].value_counts().to_string())

ax = fail.groupby(fail['date'].dt.to_period('M')).size().plot(kind='bar', figsize=(9, 4))
ax.set_title('Jumlah kejadian kegagalan per bulan'); ax.set_xlabel('Bulan'); ax.set_ylabel('Kejadian')
plt.tight_layout(); plt.savefig('figures_azure/01_kegagalan_per_bulan.png', dpi=150); plt.close()

means = [f'{s}_mean' for s in SENS]
fig, axes = plt.subplots(1, 4, figsize=(14, 4))
for ax, c in zip(axes, means):
    ax.boxplot([daily.loc[daily.failure == 0, c], daily.loc[daily.failure == 1, c]], showfliers=False)
    ax.set_xticklabels(['Normal', 'Gagal']); ax.set_title(c)
plt.suptitle('Rata-rata harian sensor: normal vs hari gagal')
plt.tight_layout(); plt.savefig('figures_azure/02_boxplot_normal_vs_gagal.png', dpi=150); plt.close()

corr = daily[BASE].corr()
fig, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1)
for i in range(len(BASE)):
    for j in range(len(BASE)):
        ax.text(j, i, f'{corr.iloc[i, j]:.2f}', ha='center', va='center', fontsize=7)
ax.set_xticks(range(len(BASE))); ax.set_xticklabels(BASE, rotation=90)
ax.set_yticks(range(len(BASE))); ax.set_yticklabels(BASE)
fig.colorbar(im); ax.set_title('Korelasi fitur harian dasar')
plt.tight_layout(); plt.savefig('figures_azure/03_korelasi.png', dpi=150); plt.close()

r = fail.sort_values('date').iloc[len(fail) // 2]
m, d = r['machineID'], r['date']
sub = tel[(tel.machineID == m) & (tel.date >= d - pd.Timedelta(days=13)) & (tel.date <= d)]
dm = sub.groupby('date')[SENS].mean()
fig, axes = plt.subplots(4, 1, figsize=(10, 8), sharex=True)
for ax, s in zip(axes, SENS):
    ax.plot(dm.index, dm[s], marker='o'); ax.axvline(d, color='red', ls='--'); ax.set_ylabel(s)
axes[0].set_title(f'Mesin {m}: rata-rata harian 14 hari sebelum kegagalan ({d.date()})')
plt.tight_layout(); plt.savefig('figures_azure/04_contoh_mesin_gagal.png', dpi=150); plt.close()

tab = daily.groupby('model')['failure'].agg(['size', 'sum'])
tab['persen'] = (tab['sum'] / tab['size'] * 100).round(2)
print('\nKegagalan per model mesin:'); print(tab.to_string())
tab.to_csv('hasil_azure/eda_per_model_mesin.csv')

# ---------- 2. Lima model dengan validasi silang ----------
def ae_scores(Xtr, ytr, Xte):
    normal = Xtr[ytr == 0]
    sc = StandardScaler().fit(normal)
    ntr, nte = sc.transform(normal), sc.transform(Xte)
    inp = keras.Input(shape=(ntr.shape[1],))
    h = layers.Dense(16, activation='relu')(inp)
    h = layers.Dense(8, activation='relu')(h)
    h = layers.Dense(4, activation='relu')(h)
    h = layers.Dense(8, activation='relu')(h)
    out = layers.Dense(ntr.shape[1])(h)
    ae = keras.Model(inp, out)
    ae.compile(optimizer=keras.optimizers.Adam(1e-3), loss='mse')
    es = keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    ae.fit(ntr, ntr, epochs=30, batch_size=64, validation_split=0.15, callbacks=[es], verbose=0)
    err_normal = np.mean((ntr - ae.predict(ntr, verbose=0)) ** 2, axis=1)
    err_te = np.mean((nte - ae.predict(nte, verbose=0)) ** 2, axis=1)
    return err_normal, err_te

def fit_norm(s):
    return s.min(), np.quantile(s, 0.999)

def apply_norm(s, p):
    lo, hi = p
    return np.clip((s - lo) / (hi - lo + 1e-12), 0, 1)

names = ['Autoencoder', 'Isolation Forest', 'Hybrid AE+IF', 'Random Forest', 'XGBoost']
oof = {n: np.zeros(len(y)) for n in names}
fold_rows, train_rows = [], []
skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
for k, (tr, te) in enumerate(skf.split(X, y, groups), 1):
    sc = StandardScaler().fit(X[tr])
    Xtr, Xte, ytr, yte = sc.transform(X[tr]), sc.transform(X[te]), y[tr], y[te]

    ae_n, ae_te = ae_scores(X[tr], ytr, X[te])
    iff = IsolationForest(n_estimators=300, random_state=SEED).fit(Xtr[ytr == 0])
    if_n = -iff.decision_function(Xtr[ytr == 0]); if_te = -iff.decision_function(Xte)
    p_ae, p_if = fit_norm(ae_n), fit_norm(if_n)
    hyb_te = 0.5 * apply_norm(ae_te, p_ae) + 0.5 * apply_norm(if_te, p_if)

    rf = RandomForestClassifier(n_estimators=300, class_weight='balanced_subsample',
                                random_state=SEED, n_jobs=-1).fit(Xtr, ytr)
    pos_w = (ytr == 0).sum() / max((ytr == 1).sum(), 1)
    xgb = XGBClassifier(**XGB_PARAMS, learning_rate=0.05, subsample=0.8,
                        colsample_bytree=0.8, scale_pos_weight=pos_w,
                        eval_metric='logloss', random_state=SEED).fit(Xtr, ytr)

    oof['Autoencoder'][te] = ae_te
    oof['Isolation Forest'][te] = if_te
    oof['Hybrid AE+IF'][te] = hyb_te
    oof['Random Forest'][te] = rf.predict_proba(Xte)[:, 1]
    oof['XGBoost'][te] = xgb.predict_proba(Xte)[:, 1]

    row = {'fold': k}
    for n in names:
        row[n] = average_precision_score(yte, oof[n][te])
    fold_rows.append(row)

    train_rows.append({
        'fold': k,
        'RF_train': average_precision_score(ytr, rf.predict_proba(Xtr)[:, 1]),
        'RF_test': average_precision_score(yte, oof['Random Forest'][te]),
        'XGB_train': average_precision_score(ytr, xgb.predict_proba(Xtr)[:, 1]),
        'XGB_test': average_precision_score(yte, oof['XGBoost'][te]),
    })
    print(f'fold {k} selesai')

# ---------- Tabel perbandingan (OOF, threshold = kuantil 99%) ----------
rows = []
for n in names:
    s = oof[n]
    thr = float(np.quantile(s, 1 - BUDGET))
    pred = (s >= thr).astype(int)
    rows.append({
        'Model': n,
        'PR-AUC': average_precision_score(y, s),
        'ROC-AUC': roc_auc_score(y, s),
        'Threshold': thr,
        'Accuracy': accuracy_score(y, pred),
        'Precision': precision_score(y, pred, zero_division=0),
        'Recall': recall_score(y, pred, zero_division=0),
        'F1': f1_score(y, pred, zero_division=0),
    })
perbandingan = pd.DataFrame(rows).round(4)
perbandingan.to_csv('hasil_azure/perbandingan_model.csv', index=False)
print('\n== Perbandingan model (OOF, threshold 1%) ==')
print(perbandingan.to_string(index=False))

fold_df = pd.DataFrame(fold_rows)
print('\n== PR-AUC per fold (mean ± std) ==')
for n in names:
    print(f'{n:18s} {fold_df[n].mean():.3f} ± {fold_df[n].std():.3f}')
fold_df.to_csv('hasil_azure/pr_auc_per_fold.csv', index=False)

# ---------- 3. Overfitting: PR-AUC train vs test ----------
tr_df = pd.DataFrame(train_rows)
print('\n== Cek overfitting (PR-AUC rata-rata) ==')
print(tr_df.mean(numeric_only=True).round(3).to_string())
print('Selisih train - test  RF:', round(tr_df['RF_train'].mean() - tr_df['RF_test'].mean(), 3),
      '| XGB:', round(tr_df['XGB_train'].mean() - tr_df['XGB_test'].mean(), 3))
tr_df.to_csv('hasil_azure/overfitting_train_vs_test.csv', index=False)

# ---------- 4. Error analysis (XGBoost, threshold OOF) ----------
s = oof['XGBoost']
thr = float(np.quantile(s, 1 - BUDGET))
pred = (s >= thr).astype(int)
tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
print(f'\n== Error analysis XGBoost ==\nTP={tp} FP={fp} TN={tn} FN={fn}')
ea = daily[['machineID', 'model', 'age', 'failure']].copy()
ea['pred'] = pred
ea['jenis'] = np.select([(ea.failure == 1) & (ea.pred == 1), (ea.failure == 0) & (ea.pred == 1),
                         (ea.failure == 1) & (ea.pred == 0)], ['TP', 'FP', 'FN'], 'TN')
ea_model = ea.groupby('model')['jenis'].value_counts().unstack(fill_value=0)
ea_model.to_csv('hasil_azure/error_analysis_per_model.csv')
print(ea_model.to_string())
ea['kelompok_umur'] = pd.cut(ea['age'], bins=[0, 5, 10, 15, 25], include_lowest=True)
ea_umur = ea.groupby('kelompok_umur', observed=True)['jenis'].value_counts().unstack(fill_value=0)
ea_umur.to_csv('hasil_azure/error_analysis_per_umur.csv')
print(ea_umur.to_string())

# ---------- 5. Feature importance (model final pada 100% data) ----------
sc_all = StandardScaler().fit(X)
xgb_all = XGBClassifier(**XGB_PARAMS, learning_rate=0.05, subsample=0.8,
                        colsample_bytree=0.8, scale_pos_weight=(y == 0).sum() / (y == 1).sum(),
                        eval_metric='logloss', random_state=SEED).fit(sc_all.transform(X), y)
gain = xgb_all.get_booster().get_score(importance_type='gain')
imp = pd.Series({FEAT[int(k[1:])]: v for k, v in gain.items()}).sort_values(ascending=False)
imp = imp / imp.sum()
imp.to_csv('hasil_azure/feature_importance_xgboost.csv', header=['gain_relatif'])
top = imp.head(15)[::-1]
fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(top.index, top.values); ax.set_xlabel('Gain relatif'); ax.set_title('Feature importance XGBoost (15 teratas)')
plt.tight_layout(); plt.savefig('figures_azure/05_feature_importance.png', dpi=150); plt.close()
print('\n== 10 fitur teratas ==')
print(imp.head(10).round(3).to_string())

# ---------- Grafik perbandingan ----------
fig, ax = plt.subplots(figsize=(9, 4.5))
bars = ax.bar(perbandingan['Model'], perbandingan['PR-AUC'], color='#1f77b4')
ax.bar_label(bars, fmt='%.3f', padding=2)
ax.axhline(y.mean(), color='red', ls='--', label=f'Acak = {y.mean():.4f}')
ax.set_ylabel('PR-AUC (OOF)'); ax.set_title('Perbandingan PR-AUC lima model'); ax.legend()
plt.xticks(rotation=20); plt.tight_layout(); plt.savefig('figures_azure/06_perbandingan_pr_auc.png', dpi=150); plt.close()

print('\nSelesai. Grafik di figures_azure/, tabel di hasil_azure/.')
