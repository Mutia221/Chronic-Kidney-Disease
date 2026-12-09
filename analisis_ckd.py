# =============================================================================
# EDA & PREPROCESSING DATASET CKD (Chronic Kidney Disease)
# File input : updated_ckd_dataset_with_stages.csv (satu folder dengan skrip ini)
# Target     : ckd_stage (0 = tanpa CKD, 1-5 = stadium CKD)
# Output     : ckd_clean_preprocessed.csv  (+ ckd_clean_unscaled.csv)
#
# Urutan tahapan:
#   1. Informasi dataset
#   2. Analisis setiap atribut (numerik & kategorikal)
#   3. Analisis sebaran data
#   4. Analisis korelasi
#   5. Agregasi data
#   6. Preprocessing
#      6.1 Cek missing value
#      6.2 Cek & hapus duplikat
#      6.3 Deteksi & penanganan outlier (IQR + winsorizing)
#      6.4 Transformasi data (log1p untuk skewness tinggi)
#      6.5 Encoding data kategorikal  <-- WAJIB sebelum SMOTE & Min-Max
#      6.6 Balancing data (SMOTE)
#      6.7 Normalisasi (Min-Max Scaling)
#   7. Pemeriksaan akhir
#   8. Simpan data bersih
#
# Install (sekali saja):  pip install pandas numpy matplotlib seaborn scipy scikit-learn imbalanced-learn
# =============================================================================
# %% [CELL 0] UPLOAD DATASET (Choose File) - jalankan cell ini PERTAMA
import os
import pandas as pd

_FOLDER = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
DEFAULT_PATH = os.path.join(_FOLDER, "updated_ckd_dataset_with_stages.csv")   # cadangan jika dialog pilih file tidak tersedia
EXT_DIDUKUNG = (".csv", ".tsv", ".xlsx", ".xls")

def pilih_file():
    """Meminta pengguna memilih file dataset.
    - Google Colab    : tombol 'Choose Files' (files.upload)
    - Komputer lokal  : jendela dialog pilih file (tkinter)
    - Cadangan        : DEFAULT_PATH, atau ketik path secara manual
    """
    path = None
    try:                                                    # 1) Google Colab
        from google.colab import files
        print("Klik 'Choose Files', lalu pilih file dataset (CSV/Excel)...")
        diunggah = files.upload()
        if diunggah:
            path = list(diunggah.keys())[0]
    except ImportError:
        try:                                                # 2) Komputer lokal
            import tkinter as tk
            from tkinter import filedialog
            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            path = filedialog.askopenfilename(
                title="Pilih file dataset CKD",
                filetypes=[("Dataset", "*.csv *.tsv *.xlsx *.xls"), ("Semua file", "*.*")]) or None
            root.destroy()
        except Exception:
            path = None
    if not path:                                            # 3) Cadangan
        if os.path.exists(DEFAULT_PATH):
            print(f"Dialog pilih file tidak tersedia -> memakai {DEFAULT_PATH}")
            path = DEFAULT_PATH
        else:
            try:
                path = input("Ketik path file dataset: ").strip().strip('"')
            except Exception:
                path = None
    if not path or not os.path.exists(path):
        raise FileNotFoundError("Tidak ada file yang dipilih / file tidak ditemukan. Jalankan ulang cell ini.")
    if not path.lower().endswith(EXT_DIDUKUNG):
        raise ValueError(f"Format tidak didukung: {path}. Gunakan {EXT_DIDUKUNG}")
    return path

def baca_dataset(path):
    """Membaca CSV/TSV/Excel menjadi DataFrame."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(path)
    if ext == ".tsv":
        return pd.read_csv(path, sep="\t")
    d = pd.read_csv(path)
    if d.shape[1] == 1:                                     # kemungkinan pemisah bukan koma (; atau tab)
        d = pd.read_csv(path, sep=None, engine="python")
    return d

INPUT_PATH = pilih_file()
df_upload = baca_dataset(INPUT_PATH)
print(f"\nFile dipilih : {INPUT_PATH}")
print(f"Ukuran data  : {df_upload.shape[0]} baris x {df_upload.shape[1]} kolom")
print("Kolom        :", list(df_upload.columns))
print(df_upload.head())

# %% [CELL 1] Import library, konfigurasi & fungsi bantu
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import MinMaxScaler
from imblearn.over_sampling import SMOTE

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)
sns.set_style("whitegrid")

# ----------------------------- KONFIGURASI -----------------------------------
OUTPUT_DIR = "output_ckd"
TARGET = "ckd_stage"
LEAK_COLS = ["ckd_pred"]      # ckd_pred == (ckd_stage > 0) -> kebocoran target, dibuang dari fitur
RANDOM_STATE = 42
os.makedirs(OUTPUT_DIR, exist_ok=True)

def judul(teks):
    print("\n" + "=" * 90 + f"\n{teks}\n" + "=" * 90)

def simpan(nama):
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, nama), dpi=130)
    plt.show()

# =============================================================================
# 1. INFORMASI DATASET
# =============================================================================
judul("1. INFORMASI DATASET")
df = df_upload.copy()                      # dari CELL 0 (file hasil Choose File)
print("Sumber data:", INPUT_PATH)
kolom_wajib = [TARGET] + LEAK_COLS
kurang = [c for c in kolom_wajib if c not in df.columns]
assert not kurang, f"Kolom wajib tidak ada di dataset: {kurang}. Periksa file yang dipilih / ubah TARGET."
df_raw = df.copy()

print(f"Jumlah baris  : {df.shape[0]}")
print(f"Jumlah kolom  : {df.shape[1]}")
print(f"Ukuran memori : {df.memory_usage(deep=True).sum() / 1024:.1f} KB\n")
df.info()
print("\n5 data teratas:")
print(df.head())
print("\n5 data terbawah:")
print(df.tail())

# Pemisahan tipe atribut
kolom_kategorikal = df.select_dtypes(include=["object", "string"]).columns.tolist()
kolom_numerik = [c for c in df.select_dtypes(include=np.number).columns if c != TARGET]
# Kolom numerik yang sebenarnya biner / label nominal
kolom_biner_num = [c for c in kolom_numerik if df[c].nunique() == 2]          # ana, hematuria
kolom_nominal_num = ["cluster"]                                                # label klaster (tidak berurutan)
kolom_kontinu = [c for c in kolom_numerik
                 if c not in kolom_biner_num + kolom_nominal_num + ["months"]]
kolom_kategorikal = [c for c in kolom_kategorikal if c not in LEAK_COLS]

print("\nKolom kontinu       :", kolom_kontinu)
print("Kolom biner (0/1)   :", kolom_biner_num)
print("Kolom diskret       : ['months'], nominal numerik:", kolom_nominal_num)
print("Kolom kategorikal   :", kolom_kategorikal)
print("Kolom bocor target  :", LEAK_COLS)
print("Target              :", TARGET)

# =============================================================================
# 2. ANALISIS SETIAP ATRIBUT
# =============================================================================
judul("2A. ANALISIS ATRIBUT NUMERIK (statistik deskriptif terperinci)")
rows = []
for c in kolom_numerik + [TARGET]:
    x = df[c]
    q1, q3 = x.quantile(0.25), x.quantile(0.75)
    rows.append({
        "atribut": c, "count": x.count(), "unique": x.nunique(),
        "mean": x.mean(), "median": x.median(), "modus": x.mode().iloc[0],
        "std": x.std(), "variance": x.var(), "min": x.min(), "Q1": q1, "Q3": q3,
        "max": x.max(), "range": x.max() - x.min(), "IQR": q3 - q1,
        "CV(%)": x.std() / x.mean() * 100 if x.mean() != 0 else np.nan,
        "skewness": x.skew(), "kurtosis": x.kurt(),
    })
desc_num = pd.DataFrame(rows).set_index("atribut").round(4)
print(desc_num.T)

judul("2B. UJI NORMALITAS (D'Agostino-Pearson, alpha = 0.05)")
norm_rows = []
for c in kolom_kontinu + ["months"]:
    stat, p = stats.normaltest(df[c])
    norm_rows.append({"atribut": c, "statistik": stat, "p-value": p,
                      "keputusan": "Normal" if p > 0.05 else "Tidak normal"})
print(pd.DataFrame(norm_rows).set_index("atribut").round(6))

judul("2C. ANALISIS ATRIBUT KATEGORIKAL (frekuensi, persentase, entropi)")
for c in kolom_kategorikal + LEAK_COLS + [TARGET]:
    vc = df[c].value_counts()
    pr = df[c].value_counts(normalize=True)
    tabel = pd.DataFrame({"frekuensi": vc, "persentase(%)": (pr * 100).round(2)})
    ent = stats.entropy(pr, base=2)
    print(f"\n[{c}]  unique={df[c].nunique()}  modus={df[c].mode().iloc[0]}  "
          f"entropi={ent:.4f} bit (maks={np.log2(df[c].nunique()):.4f})")
    print(tabel)

# =============================================================================
# 3. ANALISIS SEBARAN DATA
# =============================================================================
judul("3. ANALISIS SEBARAN DATA")

# 3.1 Histogram + KDE atribut kontinu
n = len(kolom_kontinu + ["months"])
fig, axes = plt.subplots(int(np.ceil(n / 3)), 3, figsize=(16, 4 * int(np.ceil(n / 3))))
for ax, c in zip(axes.ravel(), kolom_kontinu + ["months"]):
    sns.histplot(df[c], kde=True, ax=ax, color="steelblue")
    ax.axvline(df[c].mean(), color="red", ls="--", label="mean")
    ax.axvline(df[c].median(), color="green", ls="-.", label="median")
    ax.set_title(f"{c} (skew={df[c].skew():.2f})")
    ax.legend()
for ax in axes.ravel()[n:]:
    ax.axis("off")
simpan("03_histogram_numerik.png")

# 3.2 Boxplot atribut kontinu
fig, axes = plt.subplots(int(np.ceil(len(kolom_kontinu) / 3)), 3,
                         figsize=(16, 3.5 * int(np.ceil(len(kolom_kontinu) / 3))))
for ax, c in zip(axes.ravel(), kolom_kontinu):
    sns.boxplot(x=df[c], ax=ax, color="lightcoral")
    ax.set_title(f"Boxplot {c}")
for ax in axes.ravel()[len(kolom_kontinu):]:
    ax.axis("off")
simpan("03_boxplot_numerik.png")

# 3.3 Countplot atribut kategorikal
kat_plot = kolom_kategorikal + ["ana", "hematuria", "cluster"]
fig, axes = plt.subplots(int(np.ceil(len(kat_plot) / 4)), 4,
                         figsize=(18, 3.8 * int(np.ceil(len(kat_plot) / 4))))
for ax, c in zip(axes.ravel(), kat_plot):
    sns.countplot(x=df[c], ax=ax, palette="viridis")
    ax.set_title(c)
    ax.tick_params(axis="x", rotation=20)
for ax in axes.ravel()[len(kat_plot):]:
    ax.axis("off")
simpan("03_countplot_kategorikal.png")

# 3.4 Sebaran target (cek ketidakseimbangan kelas)
dist_target = df[TARGET].value_counts().sort_index()
print("Sebaran target sebelum balancing:")
print(pd.DataFrame({"jumlah": dist_target,
                    "persen(%)": (dist_target / len(df) * 100).round(2)}))
print(f"Rasio imbalance (mayoritas : minoritas) = "
      f"{dist_target.max() / dist_target.min():.2f} : 1")
plt.figure(figsize=(6, 4))
sns.barplot(x=dist_target.index, y=dist_target.values, palette="magma")
plt.title("Distribusi ckd_stage (sebelum SMOTE)")
simpan("03_target_sebelum_smote.png")

# 3.5 Sebaran atribut kontinu per stadium (violin)
fig, axes = plt.subplots(int(np.ceil(len(kolom_kontinu) / 3)), 3,
                         figsize=(16, 4 * int(np.ceil(len(kolom_kontinu) / 3))))
for ax, c in zip(axes.ravel(), kolom_kontinu):
    sns.violinplot(data=df, x=TARGET, y=c, ax=ax, palette="Set2")
    ax.set_title(f"{c} per ckd_stage")
for ax in axes.ravel()[len(kolom_kontinu):]:
    ax.axis("off")
simpan("03_violin_per_stage.png")

# =============================================================================
# 4. ANALISIS KORELASI
# =============================================================================
judul("4. ANALISIS KORELASI")

fitur_korelasi = kolom_numerik + [TARGET]

# 4.1 Pearson (hubungan linear)
corr_p = df[fitur_korelasi].corr(method="pearson")
# 4.2 Spearman (hubungan monotonik, tahan outlier)
corr_s = df[fitur_korelasi].corr(method="spearman")

fig, axes = plt.subplots(1, 2, figsize=(20, 8))
sns.heatmap(corr_p, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=axes[0], annot_kws={"size": 7})
axes[0].set_title("Korelasi Pearson")
sns.heatmap(corr_s, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=axes[1], annot_kws={"size": 7})
axes[1].set_title("Korelasi Spearman")
simpan("04_heatmap_korelasi.png")

# 4.3 Korelasi tiap fitur numerik terhadap target + signifikansi
kor_target = []
for c in kolom_numerik:
    r, p = stats.pearsonr(df[c], df[TARGET])
    rho, p_s = stats.spearmanr(df[c], df[TARGET])
    kor_target.append({"fitur": c, "pearson_r": r, "p_pearson": p,
                       "spearman_rho": rho, "p_spearman": p_s,
                       "signifikan(0.05)": p < 0.05})
kor_target = pd.DataFrame(kor_target).set_index("fitur").sort_values(
    "pearson_r", key=np.abs, ascending=False)
print("Korelasi fitur numerik terhadap ckd_stage:")
print(kor_target.round(4))

# 4.4 Pasangan fitur berkorelasi tinggi (|r| >= 0.7) -> indikasi multikolinearitas
pasangan = [(a, b, corr_p.loc[a, b]) for i, a in enumerate(kolom_numerik)
            for b in kolom_numerik[i + 1:] if abs(corr_p.loc[a, b]) >= 0.7]
print("\nPasangan fitur dengan |Pearson| >= 0.7:",
      pasangan if pasangan else "tidak ada")

# 4.5 Atribut kategorikal vs target: Chi-square + Cramer's V
def cramers_v(a, b):
    ct = pd.crosstab(a, b)
    chi2, p, dof, _ = stats.chi2_contingency(ct)
    n_ = ct.values.sum()
    v = np.sqrt((chi2 / n_) / (min(ct.shape) - 1))
    return chi2, p, dof, v

kat_rows = []
for c in kolom_kategorikal + ["ana", "hematuria", "cluster"]:
    chi2, p, dof, v = cramers_v(df[c], df[TARGET])
    kat_rows.append({"atribut": c, "chi2": chi2, "dof": dof, "p-value": p,
                     "Cramer_V": v, "signifikan(0.05)": p < 0.05})
print("\nUji Chi-square & Cramer's V terhadap ckd_stage:")
print(pd.DataFrame(kat_rows).set_index("atribut").round(4))

# 4.6 ANOVA satu arah: apakah rata-rata fitur kontinu berbeda antar stadium?
anova_rows = []
for c in kolom_kontinu:
    grup = [g[c].values for _, g in df.groupby(TARGET)]
    f, p = stats.f_oneway(*grup)
    ss_between = sum(len(g) * (g.mean() - df[c].mean()) ** 2 for g in grup)
    ss_total = ((df[c] - df[c].mean()) ** 2).sum()
    anova_rows.append({"fitur": c, "F": f, "p-value": p, "eta_squared": ss_between / ss_total})
print("\nANOVA fitur kontinu antar ckd_stage:")
print(pd.DataFrame(anova_rows).set_index("fitur").sort_values("F", ascending=False).round(4))

print("\nCATATAN: stadium CKD ditentukan dari nilai GFR, sehingga 'gfr' berkorelasi sangat kuat "
      "dengan target (potensi kebocoran informasi). Pertimbangkan membuangnya jika ingin "
      "model yang tidak sekadar mengulang aturan klinis.")

# =============================================================================
# 5. AGREGASI DATA
# =============================================================================
judul("5. AGREGASI DATA")

# 5.1 Statistik fitur kontinu per stadium
agg = df.groupby(TARGET)[kolom_kontinu].agg(["count", "mean", "median", "std", "min", "max"]).round(3)
print("5.1 Agregasi fitur kontinu per ckd_stage:")
print(agg.T)

# 5.2 Rata-rata ringkas per stadium
print("\n5.2 Rata-rata per ckd_stage:")
print(df.groupby(TARGET)[kolom_kontinu + ["months"]].mean().round(3))

# 5.3 Proporsi kategori per stadium (crosstab dinormalisasi per baris)
for c in kolom_kategorikal:
    print(f"\n5.3 Proporsi {c} per ckd_stage (%):")
    print((pd.crosstab(df[TARGET], df[c], normalize="index") * 100).round(2))

# 5.4 Agregasi per cluster
print("\n5.4 Agregasi per cluster:")
print(df.groupby("cluster").agg(
    jumlah=(TARGET, "size"), rata_stage=(TARGET, "mean"),
    rata_gfr=("gfr", "mean"), rata_creatinine=("serum_creatinine", "mean"),
    rata_bun=("bun", "mean")).round(3))

# 5.5 Pivot table: rata-rata GFR berdasarkan diet x stress
print("\n5.5 Pivot rata-rata GFR (diet x stress_level):")
print(pd.pivot_table(df, values="gfr", index="diet", columns="stress_level",
                     aggfunc="mean").round(2))

# 5.6 Heatmap rata-rata fitur (di-standarisasi z-score) per stadium
z_mean = df.groupby(TARGET)[kolom_kontinu].mean()
z_mean = (z_mean - z_mean.mean()) / z_mean.std()
plt.figure(figsize=(10, 4.5))
sns.heatmap(z_mean.T, annot=True, fmt=".2f", cmap="RdBu_r", center=0)
plt.title("Rata-rata fitur per ckd_stage (z-score antar stadium)")
simpan("05_heatmap_agregasi.png")

# =============================================================================
# 6. PREPROCESSING
# =============================================================================
judul("6. PREPROCESSING")

# Buang kolom bocor target
df = df.drop(columns=LEAK_COLS)
print(f"Kolom {LEAK_COLS} dibuang (ckd_pred identik dengan ckd_stage > 0).")

# ---------------------------------------------------------------- 6.1 Missing
judul("6.1 CEK MISSING VALUE")
mv = pd.DataFrame({"jumlah_missing": df.isnull().sum(),
                   "persen(%)": (df.isnull().mean() * 100).round(3)})
print(mv)
print("Total missing value:", int(df.isnull().sum().sum()))
if df.isnull().sum().sum() > 0:
    # Numerik -> median (tahan outlier); kategorikal -> modus
    for c in df.columns:
        if df[c].isnull().any():
            if df[c].dtype.kind in "if":
                df[c] = df[c].fillna(df[c].median())
            else:
                df[c] = df[c].fillna(df[c].mode().iloc[0])
    print("Missing value ditangani (median untuk numerik, modus untuk kategorikal).")
else:
    print("-> Tidak ada missing value, tidak perlu imputasi.")

# --------------------------------------------------------------- 6.2 Duplikat
judul("6.2 CEK & HAPUS DUPLIKAT")
n_dup = df.duplicated().sum()
print(f"Jumlah baris duplikat: {n_dup}")
if n_dup > 0:
    print(df[df.duplicated(keep=False)].sort_values(list(df.columns)).head(10))
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Duplikat dihapus. Ukuran data sekarang: {df.shape}")
else:
    print("-> Tidak ada duplikat.")

# ---------------------------------------------------------------- 6.3 Outlier
judul("6.3 DETEKSI & PENANGANAN OUTLIER (metode IQR)")
print("Batas bawah = Q1 - 1.5*IQR ; Batas atas = Q3 + 1.5*IQR\n")
out_rows, batas = [], {}
for c in kolom_kontinu:
    q1, q3 = df[c].quantile(0.25), df[c].quantile(0.75)
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    batas[c] = (lo, hi)
    n_low, n_high = (df[c] < lo).sum(), (df[c] > hi).sum()
    # Pembanding: Z-score |z| > 3
    n_z = (np.abs(stats.zscore(df[c])) > 3).sum()
    out_rows.append({"atribut": c, "Q1": q1, "Q3": q3, "IQR": iqr,
                     "batas_bawah": lo, "batas_atas": hi,
                     "outlier_bawah": n_low, "outlier_atas": n_high,
                     "total_IQR": n_low + n_high,
                     "persen(%)": (n_low + n_high) / len(df) * 100,
                     "outlier_Zscore>3": n_z})
out_tbl = pd.DataFrame(out_rows).set_index("atribut")
print(out_tbl.round(4))
total_out = int(out_tbl["total_IQR"].sum())
print(f"\nTotal outlier (IQR) seluruh atribut kontinu: {total_out}")

if total_out > 0:
    # Winsorizing (capping): nilai di luar batas diganti batas -> jumlah data tetap
    for c, (lo, hi) in batas.items():
        df[c] = df[c].clip(lower=lo, upper=hi)
    print("Outlier ditangani dengan capping/winsorizing ke batas IQR (jumlah baris tetap).")
    sisa = sum(((df[c] < lo) | (df[c] > hi)).sum() for c, (lo, hi) in batas.items())
    print("Sisa outlier setelah penanganan:", int(sisa))
else:
    print("-> Tidak ada outlier menurut IQR, tidak ada data yang diubah.")

# ------------------------------------------------------------- 6.4 Transformasi
judul("6.4 TRANSFORMASI DATA (mengurangi skewness)")
# Aturan: |skew| > 0.75 -> transformasi.
#   skew positif -> log1p(x) ; skew negatif -> log1p(max - x) lalu dibalik arahnya
skew_awal = df[kolom_kontinu].skew()
transformasi = {}
for c in kolom_kontinu:
    s = skew_awal[c]
    if s > 0.75:
        df[c] = np.log1p(df[c] - min(0, df[c].min()))   # geser jika ada nilai negatif
        transformasi[c] = "log1p"
    elif s < -0.75:
        df[c] = -np.log1p(df[c].max() - df[c])
        transformasi[c] = "reflect-log1p"
skew_akhir = df[kolom_kontinu].skew()
print(pd.DataFrame({"skew_sebelum": skew_awal, "skew_sesudah": skew_akhir,
                    "transformasi": pd.Series(transformasi)}).fillna({"transformasi": "-"}).round(4))
if not transformasi:
    print("-> Semua atribut |skew| <= 0.75 (cukup simetris), tidak ada transformasi.")

# -------------------------------------------------------------- 6.5 Encoding
judul("6.5 ENCODING DATA KATEGORIKAL")
# Posisi encoding: setelah outlier/transformasi, SEBELUM SMOTE dan Min-Max,
# karena SMOTE (interpolasi jarak) dan scaler hanya bisa bekerja pada angka.
#
#  a) Biner (2 kategori)           -> Label 0/1
#  b) Ordinal (ada urutan)         -> Ordinal encoding sesuai urutan makna
#  c) Nominal (tanpa urutan)       -> One-Hot Encoding (drop_first=True agar tidak multikolinear)
biner_map = {
    "smoking": {"no": 0, "yes": 1},
    "painkiller_usage": {"no": 0, "yes": 1},
    "family_history": {"no": 0, "yes": 1},
}
ordinal_map = {
    "physical_activity": {"rarely": 0, "weekly": 1, "daily": 2},
    "alcohol": {"never": 0, "occasionally": 1, "daily": 2},
    "stress_level": {"low": 0, "moderate": 1, "high": 2},
}
nominal_cols = ["diet", "weight_changes", "cluster"]   # cluster = label klaster (tanpa urutan)

for c, m in {**biner_map, **ordinal_map}.items():
    df[c] = df[c].map(m)
    assert df[c].notnull().all(), f"Ada kategori tak terpetakan di {c}"

df["cluster"] = df["cluster"].astype(str)   # agar diperlakukan sebagai kategori
df = pd.get_dummies(df, columns=nominal_cols, drop_first=True, dtype=int)

print("Mapping biner  :", biner_map)
print("Mapping ordinal:", ordinal_map)
print("One-hot        :", nominal_cols)
print("\nKolom setelah encoding:", df.shape[1])
print(df.dtypes.value_counts())
print("Masih ada kolom non-numerik?:",
      df.select_dtypes(exclude=np.number).columns.tolist() or "tidak ada")

# Daftar kolom diskret (biner/ordinal/one-hot) -> dibulatkan kembali setelah SMOTE
kolom_diskret = [c for c in df.columns if c not in kolom_kontinu + [TARGET, "months"]]

# ----------------------------------------------------------------- 6.6 SMOTE
judul("6.6 BALANCING DATA (SMOTE)")
X = df.drop(columns=[TARGET])
y = df[TARGET]
print("Sebelum SMOTE:")
print(y.value_counts().sort_index())

k_tetangga = min(5, y.value_counts().min() - 1)   # k harus < jumlah sampel kelas minoritas
smote = SMOTE(sampling_strategy="auto", k_neighbors=k_tetangga, random_state=RANDOM_STATE)
X_res, y_res = smote.fit_resample(X, y)
X_res = pd.DataFrame(X_res, columns=X.columns)
y_res = pd.Series(y_res, name=TARGET)

# SMOTE membuat nilai interpolasi (mis. 0.37) pada kolom diskret -> bulatkan & batasi
for c in kolom_diskret:
    X_res[c] = X_res[c].round().clip(X[c].min(), X[c].max()).astype(int)
X_res["months"] = X_res["months"].round().clip(X["months"].min(), X["months"].max()).astype(int)

print(f"\nk_neighbors = {k_tetangga}")
print("Sesudah SMOTE:")
print(y_res.value_counts().sort_index())
print(f"Data sintetis ditambahkan: {len(X_res) - len(X)} baris "
      f"(total {len(X_res)} baris)")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
sns.barplot(x=y.value_counts().sort_index().index, y=y.value_counts().sort_index().values,
            ax=axes[0], palette="magma")
axes[0].set_title("Sebelum SMOTE")
sns.barplot(x=y_res.value_counts().sort_index().index, y=y_res.value_counts().sort_index().values,
            ax=axes[1], palette="viridis")
axes[1].set_title("Sesudah SMOTE")
simpan("06_smote_sebelum_sesudah.png")

# ------------------------------------------------------- 6.7 Normalisasi MinMax
judul("6.7 NORMALISASI (MIN-MAX SCALING)")
# Rumus: x' = (x - x_min) / (x_max - x_min)  -> rentang [0, 1]
# Hanya fitur yang diskalakan; target TIDAK diskalakan.
df_unscaled = pd.concat([X_res, y_res], axis=1)    # versi sebelum scaling (untuk referensi)

kolom_scale = kolom_kontinu + ["months"] + [c for c in kolom_diskret if X_res[c].max() > 1]
print("Kolom yang diskalakan:", kolom_scale)
print("(kolom biner/one-hot sudah 0-1 sehingga tidak berubah)\n")

scaler = MinMaxScaler(feature_range=(0, 1))
X_scaled = X_res.copy()
X_scaled[kolom_scale] = scaler.fit_transform(X_res[kolom_scale])

# Verifikasi manual satu kolom terhadap rumus
c0 = kolom_scale[0]
manual = (X_res[c0] - X_res[c0].min()) / (X_res[c0].max() - X_res[c0].min())
print(f"Verifikasi rumus manual pada '{c0}': "
      f"selisih maksimum dengan sklearn = {np.abs(manual - X_scaled[c0]).max():.2e}")
print(pd.DataFrame({"min_asli": scaler.data_min_, "max_asli": scaler.data_max_,
                    "range": scaler.data_range_}, index=kolom_scale).round(4))

df_clean = pd.concat([X_scaled, y_res], axis=1)

# =============================================================================
# 7. PEMERIKSAAN AKHIR
# =============================================================================
judul("7. PEMERIKSAAN AKHIR")
print("Ukuran data akhir :", df_clean.shape)
print("Missing value     :", int(df_clean.isnull().sum().sum()))
print("Duplikat          :", int(df_clean.duplicated().sum()))
print("Kolom non-numerik :", df_clean.select_dtypes(exclude=np.number).columns.tolist() or "tidak ada")
print("Nilai tak hingga  :", int(np.isinf(df_clean.select_dtypes(include=np.number)).sum().sum()))
print("Rentang fitur     : min =", float(X_scaled.min().min()), " max =", float(X_scaled.max().max()))
print("\nDistribusi target akhir:")
print(df_clean[TARGET].value_counts().sort_index())

print("\nStatistik deskriptif akhir:")
print(df_clean.describe().T.round(4))

duplikat_akhir = int(df_clean.duplicated().sum())
if duplikat_akhir > 0:
    print(f"Peringatan: {duplikat_akhir} duplikat muncul setelah SMOTE (jarang terjadi); dihapus.")
    df_clean = df_clean.drop_duplicates().reset_index(drop=True)

assert df_clean.isnull().sum().sum() == 0
assert X_scaled.min().min() >= 0 and X_scaled.max().max() <= 1 + 1e-9
assert df_clean[TARGET].value_counts().nunique() == 1, "Kelas belum seimbang"

# Heatmap korelasi akhir
plt.figure(figsize=(14, 11))
sns.heatmap(df_clean.corr(), cmap="coolwarm", center=0)
plt.title("Korelasi data bersih")
simpan("07_korelasi_akhir.png")

# =============================================================================
# 8. SIMPAN / DOWNLOAD DATA BERSIH
# =============================================================================
judul("8. SIMPAN DATA BERSIH")
path_clean = os.path.join(OUTPUT_DIR, "ckd_clean_preprocessed.csv")
path_unscaled = os.path.join(OUTPUT_DIR, "ckd_clean_unscaled.csv")
df_clean.to_csv(path_clean, index=False)
df_unscaled.to_csv(path_unscaled, index=False)
print("Tersimpan:", path_clean)
print("Tersimpan:", path_unscaled)

# Unduh otomatis jika dijalankan di Google Colab
try:
    from google.colab import files
    files.download(path_clean)
    files.download(path_unscaled)
except ImportError:
    print("(Bukan Colab: file ada di folder", os.path.abspath(OUTPUT_DIR) + ")")


# %% [CELL 9.0] Banner, import library & konfigurasi AdaBoost
# =============================================================================
# 9. ENSEMBLE LEARNING: ADABOOST (lanjutan dari preprocessing)
# =============================================================================
# Alur:
#   9.1 Persiapan data & pembagian train/test 80:20 (SEBELUM SMOTE dan scaling)
#   9.2 Konsep & perhitungan manual AdaBoost (SAMME) pada beberapa iterasi awal
#   9.3 Baseline: Decision Stump & Decision Tree tunggal
#   9.4 Training AdaBoost default
#   9.5 Tuning hyperparameter (GridSearchCV + Stratified K-Fold)
#   9.5b Cross-validation pada DATA TRAINING (train vs validasi per fold)
#   9.6 Evaluasi model akhir pada data uji
#   9.6e Cross-validation pada DATA TESTING (per-fold + bootstrap CI)
#   9.6f Cross-validation pada SELURUH DATA (uji ketahanan)
#   9.7 Analisis internal AdaBoost (bobot estimator, error, feature importance)
#   9.8 Simpan model & hasil
#
# PETUNJUK CELL:
#   Baris '# %% [CELL x.x]' menandai awal satu cell (VS Code, Spyder, PyCharm, Jupytext).
#   Di Google Colab: buat cell baru lalu salin kode dari satu tanda ke tanda berikutnya.
#   Jalankan berurutan 9.0 -> 9.8 SETELAH bagian 1-8 (cell 9.1 memakai variabel X, y,
#   SMOTE, MinMaxScaler, df_clean dll. dari bagian 6).
#
# CATATAN PENTING (mencegah data leakage):
#   Pada bagian 6.6-6.7, SMOTE & Min-Max dijalankan pada seluruh data agar
#   menghasilkan satu file bersih. Untuk MELATIH & MENGUJI model, hal itu tidak
#   boleh dipakai: data sintetis hasil interpolasi bisa "bocor" ke data uji dan
#   membuat skor terlalu optimis. Maka di sini data dibagi DULU, lalu SMOTE dan
#   scaler dipasang hanya pada data latih (di dalam pipeline).
# =============================================================================
import joblib
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_score, cross_validate
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_recall_fscore_support,
                             classification_report, confusion_matrix, roc_auc_score, cohen_kappa_score,
                             matthews_corrcoef, ConfusionMatrixDisplay, multilabel_confusion_matrix)
from sklearn.preprocessing import label_binarize
from imblearn.pipeline import Pipeline as ImbPipeline

# ------------------------------ Konfigurasi model ----------------------------
DROP_GFR = False      # True = buang 'gfr' (stadium CKD ditentukan dari GFR -> model jadi terlalu mudah)
TEST_SIZE = 0.20
N_FOLDS = 5
SCORING = "f1_macro"  # metrik pemilihan model terbaik (adil untuk 6 kelas)

# %% [CELL 9.1] Persiapan data & split train/test (SMOTE + Min-Max hanya pada train)
# ---------------------------------------------------------------- 9.1 Data
judul("9.1 PERSIAPAN DATA & PEMBAGIAN TRAIN/TEST")
# X, y = data hasil encoding, SEBELUM SMOTE & scaling (dibuat di bagian 6.6)
X_model = X.copy()
if DROP_GFR:
    X_model = X_model.drop(columns=["gfr"])
    print("Kolom 'gfr' dibuang dari fitur.")
kelas = sorted(y.unique())
nama_kelas = [f"Stage {k}" for k in kelas]
print(f"Jumlah fitur: {X_model.shape[1]}  |  Jumlah kelas: {len(kelas)}  |  Jumlah sampel: {len(X_model)}")

X_train, X_test, y_train, y_test = train_test_split(
    X_model, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
print(f"\nData latih: {X_train.shape}  |  Data uji: {X_test.shape}")
print(pd.DataFrame({"train": y_train.value_counts().sort_index(),
                    "test": y_test.value_counts().sort_index()}))

# Data latih setelah SMOTE + MinMax (untuk perhitungan manual & baseline)
smote_tr = SMOTE(k_neighbors=min(5, y_train.value_counts().min() - 1), random_state=RANDOM_STATE)
Xtr_res, ytr_res = smote_tr.fit_resample(X_train, y_train)
scaler_tr = MinMaxScaler().fit(Xtr_res)
Xtr_s = scaler_tr.transform(Xtr_res)
Xte_s = scaler_tr.transform(X_test)          # data uji hanya di-transform (memakai min/max data latih)
print("\nData latih setelah SMOTE (hanya pada train):", Xtr_s.shape)
print(pd.Series(ytr_res).value_counts().sort_index().to_dict())

# Verifikasi rasio 80:20 & stratifikasi (proporsi kelas harus hampir sama di train, test, dan data asli)
print(f"\nRasio split -> train: {len(X_train) / len(X_model) * 100:.1f}% ({len(X_train)} baris) | "
      f"test: {len(X_test) / len(X_model) * 100:.1f}% ({len(X_test)} baris)")
prop = pd.DataFrame({"train(%)": y_train.value_counts(normalize=True).sort_index() * 100,
                     "test(%)": y_test.value_counts(normalize=True).sort_index() * 100,
                     "seluruh_data(%)": y.value_counts(normalize=True).sort_index() * 100}).round(2)
print("Proporsi kelas per subset (stratified):")
print(prop)

# Simpan hasil pembagian data
X_train.assign(**{TARGET: y_train}).to_csv(os.path.join(OUTPUT_DIR, "data_train_80.csv"), index=False)
X_test.assign(**{TARGET: y_test}).to_csv(os.path.join(OUTPUT_DIR, "data_test_20.csv"), index=False)
pd.DataFrame(Xtr_s, columns=X_model.columns).assign(**{TARGET: np.asarray(ytr_res)}).to_csv(
    os.path.join(OUTPUT_DIR, "data_train_80_smote_minmax.csv"), index=False)
pd.DataFrame(Xte_s, columns=X_model.columns).assign(**{TARGET: y_test.values}).to_csv(
    os.path.join(OUTPUT_DIR, "data_test_20_minmax.csv"), index=False)
print("\nTersimpan: data_train_80.csv, data_test_20.csv (sebelum SMOTE/scaling) dan "
      "data_train_80_smote_minmax.csv, data_test_20_minmax.csv (siap latih)")

# %% [CELL 9.2] Perhitungan manual AdaBoost SAMME (5 iterasi)
# ---------------------------------------------------- 9.2 Perhitungan manual
judul("9.2 PERHITUNGAN MANUAL ADABOOST (SAMME) - 5 ITERASI AWAL")
print("""Rumus AdaBoost multikelas (SAMME), K = jumlah kelas:
  1. Bobot awal tiap sampel      : w_i = 1 / N
  2. Latih weak learner h_t dengan bobot w
  3. Error berbobot              : eps_t = sum(w_i * [h_t(x_i) != y_i]) / sum(w_i)
  4. Bobot learner (alpha)       : alpha_t = lr * ( ln((1 - eps_t) / eps_t) + ln(K - 1) )
  5. Update bobot sampel         : w_i <- w_i * exp(alpha_t * [h_t(x_i) != y_i])
  6. Normalisasi bobot           : w_i <- w_i / sum(w)
  7. Prediksi akhir              : H(x) = argmax_k sum_t alpha_t * [h_t(x) = k]
Syarat weak learner berguna: eps_t < 1 - 1/K (lebih baik dari tebakan acak).
""")
K = len(kelas)
ytr_arr = np.asarray(ytr_res)
w = np.full(len(ytr_arr), 1 / len(ytr_arr))
print(f"N = {len(ytr_arr)}, K = {K}, bobot awal = 1/N = {w[0]:.6e}, batas acak 1-1/K = {1 - 1 / K:.4f}\n")

manual_rows, votes = [], np.zeros((len(Xte_s), K))
for t in range(1, 6):
    stump = DecisionTreeClassifier(max_depth=1, random_state=RANDOM_STATE)
    stump.fit(Xtr_s, ytr_arr, sample_weight=w)
    salah = stump.predict(Xtr_s) != ytr_arr
    eps = np.sum(w[salah]) / np.sum(w)
    alpha = np.log((1 - eps) / eps) + np.log(K - 1)
    w_sebelum = w.copy()
    w = w * np.exp(alpha * salah)
    w = w / w.sum()
    fitur_split = X_model.columns[stump.tree_.feature[0]]
    manual_rows.append({
        "iterasi": t, "fitur_split": fitur_split,
        "threshold": round(stump.tree_.threshold[0], 4),
        "n_salah": int(salah.sum()), "epsilon": round(eps, 4), "alpha": round(alpha, 4),
        "bobot_maks_sebelum": f"{w_sebelum.max():.2e}", "bobot_maks_sesudah": f"{w.max():.2e}",
        "total_bobot_salah_sesudah": round(w[salah].sum(), 4)})
    pred_te = stump.predict(Xte_s)
    for i, k in enumerate(pred_te):
        votes[i, kelas.index(k)] += alpha
manual_df = pd.DataFrame(manual_rows).set_index("iterasi")
print(manual_df.T)
acc_manual = accuracy_score(y_test, [kelas[i] for i in votes.argmax(axis=1)])
print(f"\nAkurasi data uji dengan 5 stump manual (weighted vote): {acc_manual:.4f}")
print("Perhatikan: sampel yang salah ditebak mendapat bobot lebih besar, sehingga")
print("learner berikutnya dipaksa fokus pada sampel sulit tersebut.")

# %% [CELL 9.3] Baseline: Decision Stump & Decision Tree
# -------------------------------------------------------------- 9.3 Baseline
judul("9.3 BASELINE: DECISION STUMP & DECISION TREE TUNGGAL")
hasil_baseline = {}
for nama, mdl in {"Decision Stump (depth=1)": DecisionTreeClassifier(max_depth=1, random_state=RANDOM_STATE),
                  "Decision Tree (depth=5)": DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE)}.items():
    mdl.fit(Xtr_s, ytr_res)
    p = mdl.predict(Xte_s)
    hasil_baseline[nama] = {"accuracy": accuracy_score(y_test, p),
                            "balanced_acc": balanced_accuracy_score(y_test, p),
                            "f1_macro": precision_recall_fscore_support(y_test, p, average="macro", zero_division=0)[2]}
print(pd.DataFrame(hasil_baseline).T.round(4))

# %% [CELL 9.4] Training AdaBoost default
# --------------------------------------------------------- 9.4 AdaBoost default
judul("9.4 TRAINING ADABOOST DEFAULT")
def buat_pipeline(n_est=100, lr=1.0, depth=1):
    return ImbPipeline([
        ("smote", SMOTE(k_neighbors=min(5, y_train.value_counts().min() - 1), random_state=RANDOM_STATE)),
        ("scaler", MinMaxScaler()),
        ("ada", AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE),
            n_estimators=n_est, learning_rate=lr, random_state=RANDOM_STATE)),
    ])

pipe_default = buat_pipeline()
pipe_default.fit(X_train, y_train)
pred_def = pipe_default.predict(X_test)
print("Parameter: n_estimators=100, learning_rate=1.0, base estimator = Decision Stump")
print(f"Akurasi train: {accuracy_score(y_train, pipe_default.predict(X_train)):.4f}")
print(f"Akurasi test : {accuracy_score(y_test, pred_def):.4f}")
print(f"F1-macro test: {precision_recall_fscore_support(y_test, pred_def, average='macro', zero_division=0)[2]:.4f}")

# %% [CELL 9.5] Tuning hyperparameter GridSearchCV (butuh beberapa menit)
# ------------------------------------------------------------- 9.5 Tuning
judul(f"9.5 TUNING HYPERPARAMETER (GridSearchCV, Stratified {N_FOLDS}-Fold)")
# SMOTE & scaler berada DI DALAM pipeline -> dipasang ulang di tiap fold latih,
# sehingga fold validasi tidak pernah melihat data sintetis (tanpa leakage).
param_grid = {
    "ada__n_estimators": [50, 100, 200],
    "ada__learning_rate": [0.1, 0.5, 1.0],
    "ada__estimator__max_depth": [1, 2, 3],
}
cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
grid = GridSearchCV(buat_pipeline(), param_grid, scoring=SCORING, cv=cv, n_jobs=-1, refit=True, verbose=1)
grid.fit(X_train, y_train)

cv_res = pd.DataFrame(grid.cv_results_)
tabel_cv = cv_res[["param_ada__n_estimators", "param_ada__learning_rate", "param_ada__estimator__max_depth",
                   "mean_test_score", "std_test_score", "rank_test_score"]].sort_values("rank_test_score")
tabel_cv.columns = ["n_estimators", "learning_rate", "max_depth", f"mean_{SCORING}", "std", "rank"]
print("\n10 kombinasi terbaik:")
print(tabel_cv.head(10).round(4).to_string(index=False))
print("\nParameter terbaik:", grid.best_params_)
print(f"Skor CV terbaik ({SCORING}): {grid.best_score_:.4f}")
best_model = grid.best_estimator_

# %% [CELL 9.5b] Cross-validation pada DATA TRAINING (model terbaik)
judul(f"9.5b CROSS-VALIDATION PADA DATA TRAINING (Stratified {N_FOLDS}-Fold)")
print("""Cara kerja:
  - Data training (80%) dibagi menjadi K fold berstrata (proporsi kelas tiap fold sama).
  - Tiap iterasi: K-1 fold untuk melatih (SMOTE + Min-Max dipasang ulang DI DALAM fold latih),
    1 fold untuk validasi (tanpa data sintetis).
  - Skor validasi dirata-rata -> estimasi performa stabil, tidak bergantung pada satu pembagian.
  - Selisih skor train dan validasi menunjukkan tingkat overfitting.
""")
metrik_cv = {"accuracy": "accuracy", "balanced_acc": "balanced_accuracy",
             "precision_macro": "precision_macro", "recall_macro": "recall_macro", "f1_macro": "f1_macro"}
cv_train = cross_validate(best_model, X_train, y_train, cv=cv, scoring=metrik_cv,
                          return_train_score=True, n_jobs=-1)
tabel_cv_train = pd.DataFrame({
    "train_accuracy": cv_train["train_accuracy"], "val_accuracy": cv_train["test_accuracy"],
    "val_balanced_acc": cv_train["test_balanced_acc"],
    "val_precision_macro": cv_train["test_precision_macro"],
    "val_recall_macro": cv_train["test_recall_macro"],
    "train_f1_macro": cv_train["train_f1_macro"], "val_f1_macro": cv_train["test_f1_macro"],
    "waktu_fit(detik)": cv_train["fit_time"]}, index=pd.RangeIndex(1, N_FOLDS + 1, name="fold"))
print("Hasil tiap fold:")
print(tabel_cv_train.round(4))
ring_cv_train = pd.DataFrame({"mean": tabel_cv_train.mean(), "std": tabel_cv_train.std(),
                              "min": tabel_cv_train.min(), "max": tabel_cv_train.max()})
print("\nRingkasan (rata-rata ± std antar fold):")
print(ring_cv_train.round(4))
gap = tabel_cv_train["train_accuracy"].mean() - tabel_cv_train["val_accuracy"].mean()
print(f"\nGap akurasi train - validasi = {gap:.4f}  "
      f"({'indikasi overfitting' if gap > 0.05 else 'overfitting rendah'}; ambang 0.05)")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for ax, (kt, kv, jd) in zip(axes, [("train_accuracy", "val_accuracy", "Akurasi"),
                                   ("train_f1_macro", "val_f1_macro", "F1-macro")]):
    ax.plot(tabel_cv_train.index, tabel_cv_train[kt], "o-", label="Train")
    ax.plot(tabel_cv_train.index, tabel_cv_train[kv], "s-", label="Validasi")
    ax.set_xticks(tabel_cv_train.index); ax.set_xlabel("Fold"); ax.set_ylabel(jd)
    ax.set_title(f"CV data training: {jd} per fold"); ax.legend()
simpan("09_cv_training.png")

# %% [CELL 9.6a] Evaluasi: metrik utama pada data uji
# ------------------------------------------------------------- 9.6 Evaluasi
judul("9.6 EVALUASI MODEL AKHIR PADA DATA UJI")
y_pred = best_model.predict(X_test)
y_proba = best_model.predict_proba(X_test)

prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(y_test, y_pred, average="macro", zero_division=0)
prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(y_test, y_pred, average="weighted", zero_division=0)
y_bin = label_binarize(y_test, classes=kelas)
auc_macro = roc_auc_score(y_bin, y_proba, average="macro", multi_class="ovr")
ringkas = {
    "Accuracy": accuracy_score(y_test, y_pred),
    "Balanced Accuracy": balanced_accuracy_score(y_test, y_pred),
    "Precision (macro)": prec_m, "Recall (macro)": rec_m, "F1 (macro)": f1_m,
    "Precision (weighted)": prec_w, "Recall (weighted)": rec_w, "F1 (weighted)": f1_w,
    "ROC-AUC (OvR macro)": auc_macro,
    "Cohen's Kappa": cohen_kappa_score(y_test, y_pred),
    "Matthews Corr. Coef.": matthews_corrcoef(y_test, y_pred),
}
print(pd.Series(ringkas).round(4).to_string())
print(f"\nCek overfitting -> akurasi train: {accuracy_score(y_train, best_model.predict(X_train)):.4f} | "
      f"akurasi test: {accuracy_score(y_test, y_pred):.4f}")

# %% [CELL 9.6b] Evaluasi: classification report & confusion matrix
print("\nClassification report per kelas:")
print(classification_report(y_test, y_pred, target_names=nama_kelas, digits=4, zero_division=0))

cm = confusion_matrix(y_test, y_pred, labels=kelas)
print("Confusion matrix (baris = aktual, kolom = prediksi):")
print(pd.DataFrame(cm, index=[f"aktual_{k}" for k in kelas], columns=[f"pred_{k}" for k in kelas]))

# (Cross-validation lengkap pada data training ada di CELL 9.5b; pada data testing di CELL 9.6e)

# %% [CELL 9.6b2] Evaluasi: TP, FP, FN, TN per stadium (one-vs-rest) dan spesifisitas
judul("9.6b2 TP, FP, FN, TN PER STADIUM (ONE-VS-REST)")
print("""Untuk target banyak kelas, tiap stadium dianggap POSITIF dan stadium lain NEGATIF.
  TP = stadium ini benar dikenali      FP = stadium lain salah dikenali sebagai stadium ini
  FN = stadium ini salah dikenali      TN = bukan stadium ini dan tidak diprediksi sebagai stadium ini
  Sensitivitas = TP/(TP+FN)   Spesifisitas = TN/(TN+FP)   Presisi = TP/(TP+FP)   NPV = TN/(TN+FN)
""")
mcm = multilabel_confusion_matrix(y_test, y_pred, labels=kelas)
tn_, fp_, fn_, tp_ = mcm[:, 0, 0], mcm[:, 0, 1], mcm[:, 1, 0], mcm[:, 1, 1]
def _bagi(a, b):
    return np.where(b > 0, a / np.maximum(b, 1), np.nan)
tabel_ovr = pd.DataFrame({"TP": tp_, "FP": fp_, "FN": fn_, "TN": tn_,
                          "Sensitivitas": _bagi(tp_, tp_ + fn_), "Spesifisitas": _bagi(tn_, tn_ + fp_),
                          "Presisi": _bagi(tp_, tp_ + fp_), "NPV": _bagi(tn_, tn_ + fn_)}, index=nama_kelas)
print(tabel_ovr.round(4))
print(f"\nTotal TP = {tp_.sum()} (jumlah prediksi benar) | total FP = {fp_.sum()} | total FN = {fn_.sum()} "
      f"(sama dengan jumlah kesalahan) | rata-rata spesifisitas = {np.nanmean(_bagi(tn_, tn_ + fp_)):.4f}")
assert (tp_ + fp_ + fn_ + tn_ == len(y_test)).all(), "TP+FP+FN+TN harus sama dengan jumlah data uji"
tabel_ovr.round(4).to_csv(os.path.join(OUTPUT_DIR, "tp_fp_fn_tn_per_kelas.csv"))

fig, ax = plt.subplots(figsize=(9, 3.8))
xs = np.arange(len(nama_kelas))
ax.bar(xs - 0.27, tp_, 0.27, label="TP", color="#3F9B6B")
ax.bar(xs, fp_, 0.27, label="FP", color="#E2A62E")
ax.bar(xs + 0.27, fn_, 0.27, label="FN", color="#A93545")
ax.set_xticks(xs); ax.set_xticklabels(nama_kelas); ax.set_title("TP, FP, dan FN per stadium (data uji)"); ax.legend()
simpan("09_tp_fp_fn_per_stadium.png")

# %% [CELL 9.6c] Visualisasi confusion matrix
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
ConfusionMatrixDisplay(cm, display_labels=nama_kelas).plot(ax=axes[0], cmap="Blues", colorbar=False)
axes[0].set_title("Confusion Matrix (jumlah)")
cm_norm = confusion_matrix(y_test, y_pred, labels=kelas, normalize="true")
ConfusionMatrixDisplay(cm_norm, display_labels=nama_kelas).plot(ax=axes[1], cmap="Greens", colorbar=False, values_format=".2f")
axes[1].set_title("Confusion Matrix (dinormalisasi per kelas)")
simpan("09_confusion_matrix.png")

# %% [CELL 9.6d] Perbandingan Stump vs Tree vs AdaBoost
# Perbandingan model
bandingan = pd.DataFrame(hasil_baseline).T
bandingan.loc["AdaBoost default"] = [accuracy_score(y_test, pred_def), balanced_accuracy_score(y_test, pred_def),
                                     precision_recall_fscore_support(y_test, pred_def, average="macro", zero_division=0)[2]]
bandingan.loc["AdaBoost tuned"] = [ringkas["Accuracy"], ringkas["Balanced Accuracy"], ringkas["F1 (macro)"]]
print("\nPerbandingan model (data uji):")
print(bandingan.round(4))
bandingan.plot(kind="bar", figsize=(9, 4.5), rot=15, colormap="viridis")
plt.ylim(0, 1.05); plt.title("Perbandingan performa model"); plt.ylabel("Skor")
simpan("09_perbandingan_model.png")

# %% [CELL 9.6e] Cross-validation pada DATA TESTING (per-fold + bootstrap)
judul(f"9.6e CROSS-VALIDATION PADA DATA TESTING (Stratified {N_FOLDS}-Fold)")
print("""Catatan: model TIDAK dilatih ulang. Data uji (20%) dibagi menjadi K fold berstrata, lalu model
final dinilai pada tiap fold. Variasi antar fold menunjukkan seberapa stabil performa pada
data yang belum pernah dilihat. Bootstrap (1000x resampling) memberi selang kepercayaan 95%.
""")
skf_te = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
baris = []
for i, (_, idx) in enumerate(skf_te.split(X_test, y_test), 1):
    yt, yp = y_test.values[idx], y_pred[idx]
    pm, rm, fm, _ = precision_recall_fscore_support(yt, yp, average="macro", zero_division=0)
    baris.append({"fold": i, "n_sampel": len(idx), "accuracy": accuracy_score(yt, yp),
                  "balanced_acc": balanced_accuracy_score(yt, yp),
                  "precision_macro": pm, "recall_macro": rm, "f1_macro": fm})
tabel_cv_test = pd.DataFrame(baris).set_index("fold")
print("Hasil tiap fold data testing:")
print(tabel_cv_test.round(4))
met_cols = ["accuracy", "balanced_acc", "precision_macro", "recall_macro", "f1_macro"]
t_krit = stats.t.ppf(0.975, df=N_FOLDS - 1)
ring_cv_test = pd.DataFrame({"mean": tabel_cv_test[met_cols].mean(), "std": tabel_cv_test[met_cols].std()})
ring_cv_test["CI95_bawah"] = ring_cv_test["mean"] - t_krit * ring_cv_test["std"] / np.sqrt(N_FOLDS)
ring_cv_test["CI95_atas"] = ring_cv_test["mean"] + t_krit * ring_cv_test["std"] / np.sqrt(N_FOLDS)
print("\nRingkasan antar fold (CI 95% memakai distribusi t):")
print(ring_cv_test.round(4))

rng = np.random.default_rng(RANDOM_STATE)
yt_all, n_te = y_test.values, len(y_test)
boot_acc, boot_f1 = [], []
for _ in range(1000):
    ib = rng.integers(0, n_te, n_te)
    boot_acc.append(accuracy_score(yt_all[ib], y_pred[ib]))
    boot_f1.append(precision_recall_fscore_support(yt_all[ib], y_pred[ib], average="macro", zero_division=0)[2])
print(f"\nBootstrap CI 95% (1000x): akurasi = [{np.percentile(boot_acc, 2.5):.4f}, {np.percentile(boot_acc, 97.5):.4f}] | "
      f"F1-macro = [{np.percentile(boot_f1, 2.5):.4f}, {np.percentile(boot_f1, 97.5):.4f}]")

fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
tabel_cv_test[met_cols].plot(kind="bar", ax=axes[0], rot=0, colormap="viridis")
axes[0].set_ylim(0, 1.05); axes[0].set_title("CV data testing: metrik per fold"); axes[0].legend(fontsize=8)
sns.histplot(boot_acc, kde=True, ax=axes[1], color="steelblue")
axes[1].axvline(np.percentile(boot_acc, 2.5), color="red", ls="--"); axes[1].axvline(np.percentile(boot_acc, 97.5), color="red", ls="--")
axes[1].set_title("Distribusi akurasi bootstrap (garis = CI 95%)")
simpan("09_cv_testing.png")

# %% [CELL 9.6f] Cross-validation pada SELURUH DATA (uji ketahanan) & ringkasan validasi
judul(f"9.6f CROSS-VALIDATION SELURUH DATA (Stratified {N_FOLDS}-Fold, train + test)")
print("Pipeline yang sama (SMOTE + Min-Max + AdaBoost terbaik) diuji pada 5 pembagian berbeda dari seluruh data.\n")
cv_all = cross_validate(best_model, X_model, y, cv=cv, scoring=metrik_cv, n_jobs=-1)
tabel_cv_all = pd.DataFrame({k.replace("test_", ""): v for k, v in cv_all.items()
                             if k.startswith("test_")}, index=pd.RangeIndex(1, N_FOLDS + 1, name="fold"))
print(tabel_cv_all.round(4))
print("\nRata-rata ± std:")
print(pd.DataFrame({"mean": tabel_cv_all.mean(), "std": tabel_cv_all.std()}).round(4))

print("\n--- RINGKASAN SEMUA SKEMA VALIDASI ---")
ringkasan_validasi = pd.DataFrame({
    "CV training (val)": [tabel_cv_train["val_accuracy"].mean(), tabel_cv_train["val_balanced_acc"].mean(), tabel_cv_train["val_f1_macro"].mean()],
    "Hold-out test 20%": [ringkas["Accuracy"], ringkas["Balanced Accuracy"], ringkas["F1 (macro)"]],
    "CV data testing": [tabel_cv_test["accuracy"].mean(), tabel_cv_test["balanced_acc"].mean(), tabel_cv_test["f1_macro"].mean()],
    "CV seluruh data": [tabel_cv_all["accuracy"].mean(), tabel_cv_all["balanced_acc"].mean(), tabel_cv_all["f1_macro"].mean()],
}, index=["Accuracy", "Balanced Acc", "F1-macro"])
print(ringkasan_validasi.round(4))
print("Jika angka antar skema berdekatan -> model konsisten/generalisasi baik.")

# %% [CELL 9.7a] Analisis internal: alpha & epsilon tiap estimator
# ----------------------------------------------------- 9.7 Analisis internal
judul("9.7 ANALISIS INTERNAL ADABOOST")
ada = best_model.named_steps["ada"]
scaler_best = best_model.named_steps["scaler"]
n_used = len(ada.estimators_)
info = pd.DataFrame({"estimator_weight(alpha)": ada.estimator_weights_[:n_used],
                     "estimator_error(epsilon)": ada.estimator_errors_[:n_used]})
info.index += 1
print("Ringkasan 10 estimator pertama:")
print(info.head(10).round(4))
print(f"\nTotal estimator terpakai: {n_used}")
print(f"Rata-rata epsilon: {info.iloc[:, 1].mean():.4f} | rata-rata alpha: {info.iloc[:, 0].mean():.4f}")

# %% [CELL 9.7b] Kurva akurasi vs jumlah estimator
# Kurva akurasi bertahap (staged) -> melihat berapa estimator yang dibutuhkan
Xte_best = scaler_best.transform(X_test)
Xtr_best = scaler_best.transform(best_model.named_steps["smote"].fit_resample(X_train, y_train)[0])
ytr_best = best_model.named_steps["smote"].fit_resample(X_train, y_train)[1]
acc_test_staged = [accuracy_score(y_test, p) for p in ada.staged_predict(Xte_best)]
acc_train_staged = [accuracy_score(ytr_best, p) for p in ada.staged_predict(Xtr_best)]

fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
axes[0].plot(range(1, n_used + 1), acc_train_staged, label="Train (SMOTE)")
axes[0].plot(range(1, n_used + 1), acc_test_staged, label="Test")
axes[0].set_xlabel("Jumlah estimator"); axes[0].set_ylabel("Akurasi"); axes[0].legend()
axes[0].set_title("Akurasi vs jumlah estimator")
axes[1].plot(info.index, info["estimator_error(epsilon)"], color="crimson")
axes[1].set_xlabel("Estimator ke-t"); axes[1].set_ylabel("epsilon"); axes[1].set_title("Error berbobot tiap estimator")
axes[2].plot(info.index, info["estimator_weight(alpha)"], color="darkgreen")
axes[2].set_xlabel("Estimator ke-t"); axes[2].set_ylabel("alpha"); axes[2].set_title("Bobot suara tiap estimator")
simpan("09_dinamika_adaboost.png")

# %% [CELL 9.7c] Feature importance
# Feature importance
fi = pd.Series(ada.feature_importances_, index=X_model.columns).sort_values(ascending=False)
print("\nFeature importance (10 teratas):")
print(fi.head(10).round(4))
plt.figure(figsize=(9, 7))
sns.barplot(x=fi.head(15).values, y=fi.head(15).index, palette="mako")
plt.title("15 fitur terpenting AdaBoost"); plt.xlabel("Importance")
simpan("09_feature_importance.png")

# %% [CELL 9.8] Simpan model & hasil
# ------------------------------------------------------------ 9.8 Simpan
judul("9.8 SIMPAN MODEL & HASIL")
joblib.dump(best_model, os.path.join(OUTPUT_DIR, "adaboost_ckd_model.joblib"))
pd.DataFrame({"y_aktual": y_test.values, "y_prediksi": y_pred,
              "benar": (y_test.values == y_pred)}).to_csv(os.path.join(OUTPUT_DIR, "prediksi_data_uji.csv"), index=False)
pd.Series(ringkas, name="nilai").round(4).to_csv(os.path.join(OUTPUT_DIR, "metrik_adaboost.csv"))
tabel_cv.to_csv(os.path.join(OUTPUT_DIR, "hasil_gridsearch.csv"), index=False)
tabel_cv_train.round(4).to_csv(os.path.join(OUTPUT_DIR, "cv_training.csv"))
tabel_cv_test.round(4).to_csv(os.path.join(OUTPUT_DIR, "cv_testing.csv"))
tabel_cv_all.round(4).to_csv(os.path.join(OUTPUT_DIR, "cv_seluruh_data.csv"))
ringkasan_validasi.round(4).to_csv(os.path.join(OUTPUT_DIR, "ringkasan_validasi.csv"))
fi.rename("importance").to_csv(os.path.join(OUTPUT_DIR, "feature_importance.csv"))
print("Tersimpan di folder", OUTPUT_DIR, ": adaboost_ckd_model.joblib, prediksi_data_uji.csv, "
      "metrik_adaboost.csv, hasil_gridsearch.csv, feature_importance.csv")
print("Cara memakai model: model = joblib.load('adaboost_ckd_model.joblib'); model.predict(data_baru)")
