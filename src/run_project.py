# %% [markdown]
# # Veri Madenciliği Projesi — Melbourne Housing Snapshot
# **Problem:** Regresyon (konut satış fiyatı tahmini)
# **Algoritma:** Gradient Boosting Regression (`GradientBoostingRegressor`)
#
# Bu dosya hem Python betiği (`python src/run_project.py`) hem de `# %%` hücreleriyle
# Jupyter/VS Code'da hücre hücre çalıştırılabilir. Bütün tablolar `outputs/tables`,
# grafikler `outputs/figures`, işlenmiş veri `outputs/processed` klasörüne yazılır.
#
# Akış:
# 1. Veriyi tanıma + istatistiksel analiz + görselleştirme + benzerlik/uzaklık
# 2. **Deney I**  : ön işleme öncesi (baseline) model
# 3. **Deney II** : ön işleme sonrası model (aynı model, aynı parametre, aynı test seti)
# 4. Ek deneyler (adım adım katkı + yöntem karşılaştırmaları)
# 5. Veri kalitesi tablosu ve sonuçların kaydı

# %%
import os, sys, io, gzip, time, json, warnings, argparse
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.spatial.distance import cdist, pdist, squareform
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import (OrdinalEncoder, OneHotEncoder, StandardScaler,
                                   MinMaxScaler, KBinsDiscretizer)
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.feature_selection import (mutual_info_regression, f_regression,
                                       SequentialFeatureSelector)
from sklearn.linear_model import Ridge
from sklearn.decomposition import PCA

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook")
IN_NOTEBOOK = "ipykernel" in sys.modules

# %% [markdown]
# ## 0. Ayarlar
# Aynı tohum (SEED), aynı test oranı ve aynı model parametreleri iki deneyde de kullanılır.

# %%
ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/melb_data.csv")
ap.add_argument("--out", default="outputs")
args, _ = ap.parse_known_args()

SEED = 42
TEST_SIZE = 0.2
TARGET = "Price"
GB_PARAMS = dict(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=SEED)

CAT_COLS = ["Suburb", "Type", "Method", "SellerG", "CouncilArea", "Regionname"]
NUM_FEATS = ["Rooms", "Distance", "Bedroom2", "Bathroom", "Car", "Landsize", "BuildingArea",
             "YearBuilt", "Lattitude", "Longtitude", "Propertycount", "Postcode"]
STAT_COLS = [TARGET, "Rooms", "Distance", "Bedroom2", "Bathroom", "Car", "Landsize",
             "BuildingArea", "YearBuilt", "Lattitude", "Longtitude", "Propertycount"]

OUT = args.out
FIG_DIR = os.path.join(OUT, "figures")
TAB_DIR = os.path.join(OUT, "tables")
PROC_DIR = os.path.join(OUT, "processed")
for d in (FIG_DIR, TAB_DIR, PROC_DIR):
    os.makedirs(d, exist_ok=True)

FIGS = {}


def savefig(name):
    """Grafiği outputs/figures altına kaydeder."""
    path = os.path.join(FIG_DIR, name + ".png")
    plt.tight_layout()
    plt.savefig(path, dpi=130, bbox_inches="tight")
    if IN_NOTEBOOK:
        plt.show()
    plt.close()
    FIGS[name] = path


def savetab(df, name, index=True):
    """Tabloyu CSV olarak kaydeder (Excel'de Türkçe karakterler için utf-8-sig)."""
    df.to_csv(os.path.join(TAB_DIR, name + ".csv"), index=index, encoding="utf-8-sig")


def rec(df):
    return json.loads(df.to_json(orient="records", force_ascii=False))


# %% [markdown]
# ## 1. Veriyi yükleme ve tanıma

# %%
raw = pd.read_csv(args.data)
raw = raw.dropna(subset=[TARGET]).reset_index(drop=True)
print("Boyut:", raw.shape)

# Öznitelik türleri (Attribute Types)
attr_types = pd.DataFrame([
    ("Suburb", "Nominal"), ("Address", "Nominal (metin)"), ("Rooms", "Oran (sayım)"),
    ("Type", "Nominal"), ("Price", "Oran"), ("Method", "Nominal"), ("SellerG", "Nominal"),
    ("Date", "Aralık (tarih)"), ("Distance", "Oran"), ("Postcode", "Nominal (kod)"),
    ("Bedroom2", "Oran (sayım)"), ("Bathroom", "Oran (sayım)"), ("Car", "Oran (sayım)"),
    ("Landsize", "Oran"), ("BuildingArea", "Oran"), ("YearBuilt", "Aralık"),
    ("CouncilArea", "Nominal"), ("Lattitude", "Aralık"), ("Longtitude", "Aralık"),
    ("Regionname", "Nominal"), ("Propertycount", "Oran (sayım)"),
], columns=["Öznitelik", "Tür"])
savetab(attr_types, "01_oznitelik_turleri", index=False)

# %% [markdown]
# ## 2. İstatistiksel analiz
# Ortalama, ağırlıklı ortalama (ağırlık = oda sayısı), kırpılmış ortalama (%10), medyan, mod,
# varyans, standart sapma, ortalama mutlak sapma, çeyrekler, IQR, beş sayı özeti, çarpıklık.

# %%
def stats_table(df, cols):
    rows = []
    for c in cols:
        s = df[c].dropna()
        w = df.loc[s.index, "Rooms"].clip(lower=1)
        q1, q2, q3 = s.quantile([.25, .5, .75])
        rows.append({
            "Sütun": c, "n": len(s), "Eksik": int(df[c].isna().sum()),
            "Ortalama": s.mean(), "Ağırlıklı ort. (w=Rooms)": np.average(s, weights=w),
            "Kırpılmış ort. (%10)": stats.trim_mean(s, 0.1), "Medyan": q2,
            "Mod": s.mode().iloc[0], "Varyans": s.var(), "Std": s.std(),
            "Ort. mutlak sapma": (s - s.mean()).abs().mean(),
            "Min": s.min(), "Q1": q1, "Q3": q3, "Max": s.max(), "IQR": q3 - q1,
            "Çarpıklık": s.skew(), "Basıklık": s.kurt(),
        })
    return pd.DataFrame(rows).set_index("Sütun")


st_raw = stats_table(raw, STAT_COLS)
savetab(st_raw, "02_istatistik_ozet_ham")
print(st_raw[["n", "Eksik", "Ortalama", "Medyan", "Std", "IQR", "Çarpıklık"]].round(2))

# Normal dağılım analizi (D'Agostino K² testi + çarpıklık)
norm_rows = []
for c in ["Price", "Distance", "Landsize", "BuildingArea", "YearBuilt"]:
    s = raw[c].dropna()
    k2, p = stats.normaltest(s)
    norm_rows.append({"Sütun": c, "K2": k2, "p-değeri": p, "Normal mi (p>0.05)": bool(p > 0.05),
                      "Çarpıklık": s.skew()})
s = np.log1p(raw["Price"])
k2, p = stats.normaltest(s)
norm_rows.append({"Sütun": "log1p(Price)", "K2": k2, "p-değeri": p,
                  "Normal mi (p>0.05)": bool(p > 0.05), "Çarpıklık": s.skew()})
norm_tab = pd.DataFrame(norm_rows)
savetab(norm_tab, "03_normallik_testi", index=False)

# Kovaryans ve korelasyon matrisleri
cov_m = raw[STAT_COLS].cov()
corr_p = raw[STAT_COLS].corr(method="pearson")
corr_s = raw[STAT_COLS].corr(method="spearman")
savetab(cov_m, "04_kovaryans_matrisi")
savetab(corr_p, "05_korelasyon_pearson")
savetab(corr_s, "06_korelasyon_spearman")


# Ki-kare testi ve Cramér's V (kategorik değişkenler)
def cramers_v(x, y):
    ct = pd.crosstab(x, y)
    chi2, p, dof, _ = stats.chi2_contingency(ct)
    n = ct.values.sum()
    v = np.sqrt((chi2 / n) / (min(ct.shape) - 1))
    return chi2, p, dof, v


tmp = raw.copy()
tmp["PriceBand"] = pd.qcut(tmp["Price"], 4, labels=["Q1-ucuz", "Q2", "Q3", "Q4-pahalı"])
chi_rows = []
cats = ["Type", "Method", "Regionname", "CouncilArea", "PriceBand"]
for i, a in enumerate(cats):
    for b in cats[i + 1:]:
        d = tmp[[a, b]].dropna()
        chi2, p, dof, v = cramers_v(d[a], d[b])
        chi_rows.append({"Değişken 1": a, "Değişken 2": b, "Ki-kare": chi2, "sd": dof,
                         "p-değeri": p, "Cramér's V": v})
chi_tab = pd.DataFrame(chi_rows).sort_values("Cramér's V", ascending=False)
savetab(chi_tab, "07_kikare_cramerv", index=False)

# %% [markdown]
# ## 3. Veri görselleştirme (temel + ileri düzey)

# %%
# --- Histogramlar
cols6 = ["Price", "Distance", "Landsize", "BuildingArea", "YearBuilt", "Rooms"]
fig, axes = plt.subplots(2, 3, figsize=(14, 7))
for ax, c in zip(axes.ravel(), cols6):
    s = raw[c].dropna()
    if c in ("Landsize", "BuildingArea"):
        s = s[s < s.quantile(0.99)]  # okunabilirlik için %99'a kadar
    if c == "YearBuilt":
        s = s[s > 1800]
    ax.hist(s, bins=40, color="#3b6fb6", edgecolor="white")
    ax.set_title(f"{c} (çarpıklık={raw[c].skew():.2f})")
fig.suptitle("Histogramlar (ham veri)")
savefig("01_histogramlar_ham")

# --- Boxplotlar
fig, axes = plt.subplots(2, 3, figsize=(14, 7))
for ax, c in zip(axes.ravel(), cols6):
    sns.boxplot(y=raw[c], ax=ax, color="#8fb8de")
    ax.set_title(c)
    if c in ("Landsize", "BuildingArea"):
        ax.set_yscale("log")
fig.suptitle("Boxplotlar (ham veri; Landsize ve BuildingArea log ölçekte)")
savefig("02_boxplotlar_ham")

# --- Quantile plot ve Q-Q plot
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
ps = np.sort(raw["Price"].values)
f = (np.arange(1, len(ps) + 1) - 0.5) / len(ps)
axes[0].plot(f, ps, color="#3b6fb6")
axes[0].set_title("Quantile plot: Price")
axes[0].set_xlabel("f-değeri")
stats.probplot(raw["Price"], dist="norm", plot=axes[1])
axes[1].set_title("Q-Q plot: Price")
stats.probplot(np.log1p(raw["Price"]), dist="norm", plot=axes[2])
axes[2].set_title("Q-Q plot: log1p(Price)")
savefig("03_quantile_qq")

# --- Scatter plot ve scatter plot matrix
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, c in zip(axes, ["Distance", "BuildingArea", "Landsize"]):
    d = raw[[c, "Price"]].dropna()
    d = d[d[c] < d[c].quantile(0.99)]
    ax.scatter(d[c], d["Price"], s=4, alpha=.35, color="#3b6fb6")
    ax.set_xlabel(c)
    ax.set_ylabel("Price")
    ax.set_title(f"Price - {c}")
savefig("04_scatter")

sm = raw[["Price", "Rooms", "Distance", "BuildingArea", "Landsize"]].dropna().sample(1500, random_state=SEED)
sm = sm[(sm["Landsize"] < sm["Landsize"].quantile(.99)) & (sm["BuildingArea"] < sm["BuildingArea"].quantile(.99))]
pd.plotting.scatter_matrix(sm, figsize=(10, 10), alpha=.35, diagonal="hist", s=8)
plt.suptitle("Scatter plot matrix (1500 örnek, uç değerler çıkarılmış)", y=1.0)
savefig("05_scatter_matrix")

# --- Bar chart
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
raw.groupby("Regionname")["Price"].mean().sort_values().plot.barh(ax=axes[0], color="#3b6fb6")
axes[0].set_title("Bölgeye göre ortalama fiyat")
raw["Type"].value_counts().plot.bar(ax=axes[1], color="#3b6fb6")
axes[1].set_title("Konut türü (h: ev, u: daire, t: townhouse)")
savefig("06_bar_chart")

# --- Heatmap: korelasyon ve eksik değer
fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
sns.heatmap(corr_p, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=axes[0], cbar=False,
            annot_kws={"size": 7})
axes[0].set_title("Korelasyon matrisi (Pearson) - ham")
sns.heatmap(raw.sample(400, random_state=SEED).isna(), cbar=False, ax=axes[1], yticklabels=False,
            cmap="Greys")
axes[1].set_title("Eksik değer haritası (400 örnek; siyah = eksik)")
savefig("07_heatmap_korelasyon_eksik")

# --- İleri: Pixel-oriented görselleştirme (kayıtlar fiyata göre sıralı; her sütun bir öznitelik)
pcols = ["Price", "Rooms", "Distance", "Landsize", "BuildingArea", "YearBuilt", "Car", "Bathroom"]
side = int(np.sqrt(min(10000, len(raw))))
sub = raw.sort_values("Price").iloc[np.linspace(0, len(raw) - 1, side * side).astype(int)]
cmap = plt.get_cmap("viridis").copy()
cmap.set_bad("white")
fig, axes = plt.subplots(2, 4, figsize=(15, 7.5))
for ax, c in zip(axes.ravel(), pcols):
    v = sub[c].to_numpy(float)
    lo, hi = np.nanpercentile(v, [1, 99])
    z = np.clip((v - lo) / (hi - lo + 1e-9), 0, 1).reshape(side, side)
    ax.imshow(np.ma.masked_invalid(z), cmap=cmap)
    ax.set_title(c)
    ax.axis("off")
fig.suptitle("Pixel-oriented görselleştirme (kayıtlar fiyata göre sıralı; beyaz = eksik)")
savefig("08_pixel_oriented")

# --- İleri: Parallel coordinates
pc_cols = ["Rooms", "Distance", "Bathroom", "Car", "Landsize", "BuildingArea", "YearBuilt"]
pc = raw[pc_cols + ["Price"]].sample(500, random_state=SEED).copy()
for c in pc_cols:
    pc[c] = pc[c].fillna(pc[c].median())
    lo, hi = pc[c].quantile([.02, .98])
    pc[c] = ((pc[c].clip(lo, hi) - lo) / (hi - lo + 1e-9))
pc["Fiyat grubu"] = pd.qcut(pc["Price"], 4, labels=["Q1-ucuz", "Q2", "Q3", "Q4-pahalı"]).astype(str)
plt.figure(figsize=(12, 5))
pd.plotting.parallel_coordinates(pc.drop(columns="Price"), "Fiyat grubu", colormap="viridis", alpha=.35)
plt.title("Parallel coordinates (500 örnek, min-max ölçekli)")
savefig("09_parallel_coordinates")

# --- İleri: Geometric projection (enlem-boylam, renk = log fiyat)
plt.figure(figsize=(8, 7))
sc = plt.scatter(raw["Longtitude"], raw["Lattitude"], c=np.log10(raw["Price"]), s=4, cmap="plasma")
plt.colorbar(sc, label="log10(Price)")
plt.xlabel("Boylam")
plt.ylabel("Enlem")
plt.title("Konumlara göre fiyat dağılımı (geometrik projeksiyon)")
savefig("10_geo_projeksiyon")

# --- İleri: Hiyerarşik özet (Regionname > CouncilArea) için çubuk grafik (tree-map benzeri)
h = raw.groupby(["Regionname", "CouncilArea"]).size().reset_index(name="n").sort_values("n", ascending=False).head(15)
plt.figure(figsize=(11, 5))
plt.barh(h["Regionname"] + " / " + h["CouncilArea"], h["n"], color="#3b6fb6")
plt.gca().invert_yaxis()
plt.title("Hiyerarşik özet: en kalabalık 15 Bölge / Belediye alanı")
savefig("11_hiyerarsik_ozet")

# %% [markdown]
# ## 4. Benzerlik ve uzaklık ölçümleri
# 40 kayıtlık rastgele örnek üzerinde: veri matrisi, uzaklık matrisleri (Öklid, Manhattan,
# Minkowski p=3, Supremum), kosinüs, Gower (karma tür), Basit eşleştirme (Hamming), Jaccard.

# %%
samp = raw.sample(40, random_state=SEED).reset_index(drop=True)
num_s = ["Rooms", "Distance", "Bathroom", "Car", "Landsize", "BuildingArea", "YearBuilt",
         "Lattitude", "Longtitude", "Propertycount"]
data_matrix = samp[num_s].copy()
savetab(data_matrix.head(10), "08_veri_matrisi_ornek")
Z = data_matrix.fillna(data_matrix.median())
Z = (Z - Z.mean()) / Z.std()

dists = {
    "Öklid": squareform(pdist(Z, "euclidean")),
    "Manhattan": squareform(pdist(Z, "cityblock")),
    "Minkowski (p=3)": squareform(pdist(Z, "minkowski", p=3)),
    "Supremum": squareform(pdist(Z, "chebyshev")),
    "Kosinüs": squareform(pdist(Z, "cosine")),
}


def gower_matrix(df, num_cols, cat_cols):
    n = len(df)
    tot, cnt = np.zeros((n, n)), np.zeros((n, n))
    for c in num_cols:
        v = df[c].to_numpy(float)
        rng = np.nanmax(v) - np.nanmin(v)
        if rng == 0:
            continue
        d = np.abs(v[:, None] - v[None, :]) / rng
        ok = ~np.isnan(d)
        tot += np.where(ok, d, 0)
        cnt += ok
    for c in cat_cols:
        v = df[c].astype(str).to_numpy()
        tot += (v[:, None] != v[None, :]).astype(float)
        cnt += 1
    return tot / np.maximum(cnt, 1)


cat_s = ["Type", "Method", "Regionname", "CouncilArea"]
dists["Gower (karma)"] = gower_matrix(samp, num_s, cat_s)
dists["Basit eşleştirme (kategorik)"] = gower_matrix(samp, [], cat_s)  # 1 - eşleşme oranı = Hamming
bin_df = pd.DataFrame({"ev": samp["Type"].eq("h"), "otopark": samp["Car"].fillna(0) > 0,
                       "arsa var": samp["Landsize"] > 0, "BuildingArea bilinir": samp["BuildingArea"].notna(),
                       "YearBuilt bilinir": samp["YearBuilt"].notna(), "CBD'ye uzak (>10 km)": samp["Distance"] > 10}).astype(bool)
dists["Jaccard (ikili)"] = squareform(pdist(bin_df.to_numpy(), "jaccard"))

for k, m in dists.items():
    savetab(pd.DataFrame(m), "09_uzaklik_" + k.split(" ")[0].lower().replace("(", ""))

fig, axes = plt.subplots(2, 4, figsize=(18, 8.5))
for ax, (k, m) in zip(axes.ravel(), dists.items()):
    sns.heatmap(m, ax=ax, cmap="viridis", cbar=False, xticklabels=False, yticklabels=False)
    ax.set_title(k)
for ax in axes.ravel()[len(dists):]:
    ax.axis("off")
fig.suptitle("Uzaklık matrisleri (40 kayıtlık örnek)")
savefig("12_uzaklik_matrisleri")

# Ölçümlerin birbiriyle uyumu (üst üçgen değerlerinin Spearman korelasyonu)
iu = np.triu_indices(40, 1)
names = list(dists)
agree = pd.DataFrame([[stats.spearmanr(dists[a][iu], dists[b][iu])[0] for b in names] for a in names],
                     index=names, columns=names)
savetab(agree, "10_uzaklik_olcumleri_uyum")
plt.figure(figsize=(8, 6))
sns.heatmap(agree, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1)
plt.title("Uzaklık ölçümlerinin sıralama uyumu (Spearman)")
savefig("13_uzaklik_uyum")

# En yakın komşular ve olası aykırı kayıtlar (ortalama 3-NN Öklid uzaklığı)
D = dists["Öklid"].copy()
np.fill_diagonal(D, np.inf)
knn3 = np.sort(D, axis=1)[:, :3].mean(axis=1)
outl = samp.assign(knn3_uzaklik=knn3).sort_values("knn3_uzaklik", ascending=False)[
    ["Suburb", "Type", "Rooms", "Landsize", "BuildingArea", "YearBuilt", "Price", "knn3_uzaklik"]].head(5)
savetab(outl, "11_uzaklik_tabanli_aykirilar", index=False)
nn_rows = []
for k in ["Öklid", "Manhattan", "Supremum", "Gower (karma)"]:
    d = dists[k][0].copy()
    d[0] = np.inf
    nn_rows.append({"Ölçüt": k, "0. kayda en yakın kayıt": int(d.argmin()), "uzaklık": float(d.min())})
savetab(pd.DataFrame(nn_rows), "12_en_yakin_komsu_karsilastirma", index=False)

# %% [markdown]
# ## 5. Veri problemlerinin tespiti

# %%
def iqr_fences(df, cols, k=1.5):
    out = {}
    for c in cols:
        q1, q3 = df[c].quantile([.25, .75])
        out[c] = (q1 - k * (q3 - q1), q3 + k * (q3 - q1))
    return out


def count_out(df, fences):
    return {c: int(((df[c] < lo) | (df[c] > hi)).sum()) for c, (lo, hi) in fences.items() if c in df}


OUT_COLS = ["Rooms", "Distance", "Bedroom2", "Bathroom", "Car", "Landsize", "BuildingArea",
            "YearBuilt", "Propertycount"]
fen_raw = iqr_fences(raw, OUT_COLS)
out_raw = count_out(raw, fen_raw)
zout = {c: int((np.abs(stats.zscore(raw[c].dropna())) > 3).sum()) for c in OUT_COLS}

problems = {
    "Eksik değer (sütun bazında)": raw.isna().sum()[raw.isna().sum() > 0].to_dict(),
    "Toplam eksik hücre": int(raw.isna().sum().sum()),
    "Tekrarlanan kayıt": int(raw.duplicated().sum()),
    "IQR aykırı değer sayısı": out_raw,
    "Z-Score (|z|>3) aykırı sayısı": zout,
    "Geçersiz BuildingArea (<=0)": int((raw["BuildingArea"] <= 0).sum()),
    "Geçersiz YearBuilt (<1800 veya satıştan sonra)": int(((raw["YearBuilt"] < 1800)).sum()),
    "Landsize = 0": int((raw["Landsize"] == 0).sum()),
    "Rooms != Bedroom2 (tutarsız)": int((raw["Rooms"] != raw["Bedroom2"]).sum()),
    "Yüksek kardinalite": {c: int(raw[c].nunique()) for c in ["Suburb", "SellerG", "Address", "CouncilArea"]},
    "Çarpıklığı |1|'den büyük sütunlar": {c: round(float(raw[c].skew()), 2) for c in STAT_COLS
                                          if abs(raw[c].skew()) > 1},
    "Güçlü korelasyonlu (fazlalık) çiftler (|r|>0.8)": [
        [a, b, round(float(corr_p.loc[a, b]), 2)] for i, a in enumerate(corr_p.index)
        for b in corr_p.columns[i + 1:] if abs(corr_p.loc[a, b]) > 0.8],
    "Ölçek farkı (max değer)": {c: float(raw[c].max()) for c in ["Price", "Landsize", "BuildingArea", "Distance", "Rooms"]},
}
print(json.dumps(problems, indent=1, ensure_ascii=False))
with open(os.path.join(TAB_DIR, "13_veri_problemleri.json"), "w", encoding="utf-8") as fh:
    json.dump(problems, fh, indent=1, ensure_ascii=False)

# %% [markdown]
# ## 6. Ortak eğitim/test ayrımı ve değerlendirme fonksiyonu
# Eğitim/test ayrımı **bir kez** yapılır ve iki deneyde de aynen kullanılır.
# Ön işleme sırasında satır silme/örnekleme yalnızca **eğitim** setinde yapılır; test seti
# her deneyde aynı 2716 gözlemdir. Ölçekleme, eksik değer doldurma, özellik seçimi, PCA gibi
# veriden öğrenilen işlemler **yalnızca eğitim setinde** `fit` edilir (data leakage yok).

# %%
idx_tr, idx_te = train_test_split(raw.index, test_size=TEST_SIZE, random_state=SEED)
print("Eğitim:", len(idx_tr), "Test:", len(idx_te))


def evaluate(Xtr, ytr, Xte, yte, name):
    model = GradientBoostingRegressor(**GB_PARAMS)
    t0 = time.perf_counter()
    model.fit(Xtr, ytr)
    t_fit = time.perf_counter() - t0
    pred = model.predict(Xte)
    mse = mean_squared_error(yte, pred)
    res = {"Deney": name, "MAE": mean_absolute_error(yte, pred), "MSE": mse,
           "RMSE": float(np.sqrt(mse)), "R2": r2_score(yte, pred), "Eğitim süresi (sn)": t_fit,
           "Eğitim kaydı": len(Xtr), "Özellik sayısı": Xtr.shape[1]}
    return res, model, pred


# %% [markdown]
# ## 7. DENEY I — Ön işleme öncesi (baseline)
# Yalnızca modelin çalışması için **zorunlu** düzenlemeler yapılır:
# * `Address` (benzersiz metin) ve `Date` (metin) sütunları atılır,
# * kategorik sütunlar sayıya çevrilir (OrdinalEncoder, eğitimde fit),
# * eksik değerler sabit `-1` ile doldurulur (veriden bilgi öğrenmez).

# %%
def baseline_prep(raw, idx_tr, idx_te):
    X = raw.drop(columns=["Address", "Date", TARGET]).copy()
    Xtr, Xte = X.loc[idx_tr].copy(), X.loc[idx_te].copy()
    oe = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                        encoded_missing_value=-1).fit(Xtr[CAT_COLS])
    Xtr[CAT_COLS] = oe.transform(Xtr[CAT_COLS])
    Xte[CAT_COLS] = oe.transform(Xte[CAT_COLS])
    return Xtr.astype(float).fillna(-1), Xte.astype(float).fillna(-1), raw.loc[idx_tr, TARGET], raw.loc[idx_te, TARGET]


Xtr0, Xte0, ytr0, yte0 = baseline_prep(raw, idx_tr, idx_te)
res_base, model_base, pred_base = evaluate(Xtr0, ytr0, Xte0, yte0, "Deney I (baseline)")
print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res_base.items()})

# %% [markdown]
# ## 8. DENEY II — Ön işleme sonrası
# `preprocess()` fonksiyonu tek yerden, bayraklarla (`cfg`) kontrol edilen bir ön işleme hattıdır.
# Böylece her yöntemin etkisini ayrı ayrı ölçebiliriz (ek deneyler).

# %%
DEFAULT_CFG = dict(
    dups=True,              # tekrarlanan kayıtları sil (yalnızca eğitim)
    sample=None,            # veri indirgeme: ("srswor"|"srswr"|"strat", oran)
    outlier="clip",         # "none" | "clip" (3xIQR) | "zclip" (3 std) | "drop" (1.5xIQR, eğitimden satır sil)
    missing="median",       # "median" | "mean" | "mode" | "knn" | "drop"
    indicators=True,        # >%5 eksik olan sütunlar için "_missing" göstergesi
    fe=True,                # özellik üretme
    encode="onehot_freq",   # "ordinal" | "onehot_freq"
    bins=None,              # None | "width" | "freq"
    scale="zscore",         # None | "zscore" | "minmax" | "decimal"
    select=None,            # None | "corr" | "mi" | "f" | "sfs"
    pca=False,              # PCA (%95 varyans)
)


def decimal_scale_fit(df):
    m = df.abs().max().replace(0, 1)
    return (np.floor(np.log10(m)) + 1).astype(int)


def preprocess(raw, idx_tr, idx_te, cfg=None):
    c = dict(DEFAULT_CFG)
    c.update(cfg or {})
    info = {"cfg": c, "log": {}}
    log = info["log"]
    t0 = time.perf_counter()

    # ---- (a) Kural tabanlı temizlik (veriden öğrenme yok): tarih, boşluk, geçersiz değerler
    df = raw.copy()
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    for col in CAT_COLS:
        df[col] = df[col].apply(lambda v: v.strip() if isinstance(v, str) else v)
    bad_ba = df["BuildingArea"] <= 0
    bad_yb = (df["YearBuilt"] < 1800) | (df["YearBuilt"] > df["Date"].dt.year)
    log["geçersiz BuildingArea -> NaN"] = int(bad_ba.sum())
    log["geçersiz YearBuilt -> NaN"] = int(bad_yb.sum())
    df.loc[bad_ba, "BuildingArea"] = np.nan
    df.loc[bad_yb, "YearBuilt"] = np.nan

    tr, te = df.loc[idx_tr].copy(), df.loc[idx_te].copy()

    # ---- (b) Tekrarlanan kayıtlar (yalnızca eğitimde)
    if c["dups"]:
        n0 = len(tr)
        tr = tr.drop_duplicates()
        log["silinen tekrar kayıt"] = n0 - len(tr)

    # ---- (c) Veri indirgeme: örnekleme (yalnızca eğitimde)
    if c["sample"]:
        method, frac = c["sample"]
        n0 = len(tr)
        if method == "srswor":
            tr = tr.sample(frac=frac, random_state=SEED)
        elif method == "srswr":
            tr = tr.sample(frac=frac, replace=True, random_state=SEED).reset_index(drop=True)
        elif method == "strat":
            tr = train_test_split(tr, train_size=frac, stratify=tr["Regionname"], random_state=SEED)[0]
        log["örnekleme"] = f"{method} {frac}: {n0} -> {len(tr)}"

    # ---- (d) Aykırı değer işleme (sınırlar eğitimden öğrenilir)
    OUTT = ["Landsize", "BuildingArea", "Rooms", "Bedroom2", "Bathroom", "Car"]
    if c["outlier"] == "clip":
        for col in OUTT:
            q1, q3 = tr[col].quantile([.25, .75])
            iqr = q3 - q1
            if iqr > 0:
                lo, hi = q1 - 3 * iqr, q3 + 3 * iqr
                tr[col] = tr[col].clip(lo, hi)
                te[col] = te[col].clip(lo, hi)
    elif c["outlier"] == "zclip":
        for col in OUTT:
            m, s = tr[col].mean(), tr[col].std()
            tr[col] = tr[col].clip(m - 3 * s, m + 3 * s)
            te[col] = te[col].clip(m - 3 * s, m + 3 * s)
    elif c["outlier"] == "drop":
        mask = pd.Series(True, index=tr.index)
        for col in OUTT:
            q1, q3 = tr[col].quantile([.25, .75])
            iqr = q3 - q1
            if iqr > 0:
                mask &= tr[col].isna() | tr[col].between(q1 - 1.5 * iqr, q3 + 1.5 * iqr)
        n0 = len(tr)
        tr = tr[mask]
        log["aykırı nedeniyle silinen eğitim kaydı"] = n0 - len(tr)

    # ---- (e) Eksik değerler
    miss_cols = [col for col in NUM_FEATS if tr[col].isna().any() or te[col].isna().any()]
    log["eksik değerli sayısal sütunlar"] = miss_cols
    if c["indicators"]:
        for col in miss_cols:
            if df[col].isna().mean() > 0.05:
                tr[col + "_missing"] = tr[col].isna().astype(int)
                te[col + "_missing"] = te[col].isna().astype(int)
    tr["CouncilArea"] = tr["CouncilArea"].fillna("Unknown")
    te["CouncilArea"] = te["CouncilArea"].fillna("Unknown")
    strat = c["missing"]
    if miss_cols:
        if strat == "drop":
            n0 = len(tr)
            tr = tr.dropna(subset=miss_cols)
            log["eksik nedeniyle silinen eğitim kaydı"] = n0 - len(tr)
        if strat in ("median", "mean", "mode", "drop"):
            how = {"median": "median", "mean": "mean", "mode": "most_frequent", "drop": "median"}[strat]
            imp = SimpleImputer(strategy=how).fit(tr[miss_cols])
            tr[miss_cols] = imp.transform(tr[miss_cols])
            te[miss_cols] = imp.transform(te[miss_cols])
        elif strat == "knn":
            ref = ["Rooms", "Distance", "Bedroom2", "Bathroom", "Car", "Landsize", "BuildingArea",
                   "YearBuilt", "Lattitude", "Longtitude"]
            sc = StandardScaler().fit(tr[ref])
            ki = KNNImputer(n_neighbors=5).fit(sc.transform(tr[ref]))
            tr[ref] = sc.inverse_transform(ki.transform(sc.transform(tr[ref])))
            te[ref] = sc.inverse_transform(ki.transform(sc.transform(te[ref])))

    # ---- (f) Özellik üretme / dönüştürme
    if c["fe"]:
        for d in (tr, te):
            d["sale_year"] = d["Date"].dt.year
            d["sale_month"] = d["Date"].dt.month
        for col in ["sale_year", "sale_month"]:
            med = tr[col].median()
            tr[col] = tr[col].fillna(med)
            te[col] = te[col].fillna(med)
        for d in (tr, te):
            d["house_age"] = (d["sale_year"] - d["YearBuilt"]).clip(lower=0)
            d["rooms_minus_bed2"] = d["Rooms"] - d["Bedroom2"]
            d["bath_per_room"] = d["Bathroom"] / d["Rooms"].clip(lower=1)
            d["log_Landsize"] = np.log1p(d["Landsize"])
            d["log_BuildingArea"] = np.log1p(d["BuildingArea"])
            d["log_build_land"] = d["log_BuildingArea"] - d["log_Landsize"]

    info["clean_df"] = pd.concat([tr, te], ignore_index=True)  # kodlama öncesi, insan okunur hali

    ytr, yte = tr[TARGET], te[TARGET]
    Xtr = tr.drop(columns=["Address", "Date", TARGET])
    Xte = te.drop(columns=["Address", "Date", TARGET])

    # ---- (g) Ayrıklaştırma (eğitimde fit)
    if c["bins"]:
        bcols = ["Distance", "Landsize", "BuildingArea"]
        kb = KBinsDiscretizer(n_bins=10, encode="ordinal",
                              strategy="uniform" if c["bins"] == "width" else "quantile").fit(Xtr[bcols])
        btr, bte = kb.transform(Xtr[bcols]), kb.transform(Xte[bcols])
        for i, col in enumerate(bcols):
            Xtr[col + "_bin"] = btr[:, i]
            Xte[col + "_bin"] = bte[:, i]

    # ---- (h) Kodlama
    if c["encode"] == "ordinal":
        oe = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                            encoded_missing_value=-1).fit(Xtr[CAT_COLS])
        Xtr[CAT_COLS] = oe.transform(Xtr[CAT_COLS])
        Xte[CAT_COLS] = oe.transform(Xte[CAT_COLS])
    else:
        low, high = ["Type", "Method", "Regionname"], ["Suburb", "SellerG", "CouncilArea"]
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(Xtr[low])
        names = ohe.get_feature_names_out(low)
        Otr = pd.DataFrame(ohe.transform(Xtr[low]), columns=names, index=Xtr.index)
        Ote = pd.DataFrame(ohe.transform(Xte[low]), columns=names, index=Xte.index)
        for col in high:  # sıklık kodlaması (eğitim sıklıkları)
            freq = Xtr[col].value_counts(normalize=True)
            Xtr[col + "_freq"] = Xtr[col].map(freq).fillna(0).astype(float)
            Xte[col + "_freq"] = Xte[col].map(freq).fillna(0).astype(float)
        Xtr = pd.concat([Xtr.drop(columns=low + high), Otr], axis=1)
        Xte = pd.concat([Xte.drop(columns=low + high), Ote], axis=1)
    Xtr, Xte = Xtr.astype(float), Xte.astype(float)

    # ---- (i) Normalizasyon (eğitimde fit, test'e uygula)
    binary = [col for col in Xtr.columns
              if col.startswith(("Type_", "Method_", "Regionname_")) or col.endswith("_missing")]
    scale_cols = [col for col in Xtr.columns if col not in binary]
    if c["scale"] == "zscore":
        sc = StandardScaler().fit(Xtr[scale_cols])
        Xtr[scale_cols], Xte[scale_cols] = sc.transform(Xtr[scale_cols]), sc.transform(Xte[scale_cols])
    elif c["scale"] == "minmax":
        sc = MinMaxScaler().fit(Xtr[scale_cols])
        Xtr[scale_cols], Xte[scale_cols] = sc.transform(Xtr[scale_cols]), sc.transform(Xte[scale_cols])
    elif c["scale"] == "decimal":
        j = decimal_scale_fit(Xtr[scale_cols])
        Xtr[scale_cols] = Xtr[scale_cols] / (10.0 ** j)
        Xte[scale_cols] = Xte[scale_cols] / (10.0 ** j)

    # ---- (j) Özellik seçimi (yalnızca eğitimden öğrenilir)
    if c["select"]:
        keep = [col for col in Xtr.columns if Xtr[col].std() > 0]
        log["sabit sütun atıldı"] = [col for col in Xtr.columns if col not in keep]
        r_t = Xtr[keep].corrwith(ytr).abs().fillna(0)
        cm = Xtr[keep].corr().abs().fillna(0)
        dropped = set()
        for i, a in enumerate(keep):  # fazlalık: |r| > 0.9 olan çiftte hedefle daha az ilişkili olanı at
            for b in keep[i + 1:]:
                if a in dropped or b in dropped:
                    continue
                if cm.loc[a, b] > 0.9:
                    dropped.add(a if r_t[a] < r_t[b] else b)
        keep = [col for col in keep if col not in dropped]
        log["fazlalık nedeniyle atılan"] = sorted(dropped)
        if c["select"] in ("mi", "f", "sfs"):
            sub = Xtr[keep].sample(min(4000, len(Xtr)), random_state=SEED)
            ysub = ytr.loc[sub.index] if ytr.index.is_unique else ytr.iloc[:len(sub)]
            mi = pd.Series(mutual_info_regression(sub, ysub, random_state=SEED),
                           index=keep).sort_values(ascending=False)
            k = int((mi.cumsum() / mi.sum() < 0.95).sum() + 1)  # MI'nın %95'ini taşıyan en küçük küme
            info["mi"] = mi
            if c["select"] == "mi":
                keep = list(mi.index[:k])
            elif c["select"] == "f":
                F, _ = f_regression(Xtr[keep], ytr)
                keep = list(pd.Series(F, index=keep).fillna(0).sort_values(ascending=False).index[:k])
            else:
                sub3 = Xtr[keep].sample(min(3000, len(Xtr)), random_state=SEED)
                y3 = ytr.loc[sub3.index] if ytr.index.is_unique else ytr.iloc[:len(sub3)]
                sfs = SequentialFeatureSelector(Ridge(alpha=1.0), n_features_to_select=k, direction="forward",
                                                cv=3, scoring="neg_root_mean_squared_error").fit(sub3, y3)
                keep = list(np.array(keep)[sfs.get_support()])
        log["seçilen özellik sayısı"] = len(keep)
        Xtr, Xte = Xtr[keep], Xte[keep]

    # ---- (k) Boyut indirgeme: PCA
    if c["pca"]:
        if c["scale"] is None:
            zs = StandardScaler().fit(Xtr)
            Xtr = pd.DataFrame(zs.transform(Xtr), columns=Xtr.columns, index=Xtr.index)
            Xte = pd.DataFrame(zs.transform(Xte), columns=Xte.columns, index=Xte.index)
        pca = PCA(n_components=0.95, random_state=SEED).fit(Xtr)
        cols = [f"PC{i + 1}" for i in range(pca.n_components_)]
        Xtr = pd.DataFrame(pca.transform(Xtr), columns=cols, index=Xtr.index)
        Xte = pd.DataFrame(pca.transform(Xte), columns=cols, index=Xte.index)
        info["pca"] = pca

    info["prep_time"] = time.perf_counter() - t0
    return Xtr, Xte, ytr, yte, info


def run_exp(name, cfg):
    Xtr, Xte, ytr, yte, info = preprocess(raw, idx_tr, idx_te, cfg)
    assert list(yte.index) == list(yte0.index), "Test seti değişmemeli!"
    res, model, pred = evaluate(Xtr, ytr, Xte, yte, name)
    res["Ön işleme süresi (sn)"] = info["prep_time"]
    return res, model, pred, (Xtr, Xte, ytr, yte, info)


# DENEY II = temizleme + özellik üretme + kodlama + Z-Score + özellik seçimi (MI)
FINAL_CFG = dict(select="mi")
res_final, model_final, pred_final, pack_final = run_exp("Deney II (ön işleme sonrası)", FINAL_CFG)
Xtr2, Xte2, ytr2, yte2, info2 = pack_final
print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res_final.items()})
print("Seçilen özellikler:", list(Xtr2.columns))

main_cmp = pd.DataFrame([res_base, res_final]).set_index("Deney")
main_cmp.loc["Değişim (%)"] = [(main_cmp.loc[main_cmp.index[1], c] / main_cmp.loc[main_cmp.index[0], c] - 1) * 100
                               if c not in ("R2",) else
                               (main_cmp.loc[main_cmp.index[1], c] - main_cmp.loc[main_cmp.index[0], c])
                               for c in main_cmp.columns]
savetab(main_cmp, "14_deney1_deney2_karsilastirma")
print(main_cmp.round(3).T)

# %% [markdown]
# ## 9. Ek deneyler
# 9.1 Adım adım katkı (kümülatif) • 9.2 Yöntem karşılaştırmaları

# %%
# 9.1 Kümülatif ablation
abl_defs = [
    ("1. Orijinal veri (baseline)", None),
    ("2. + Veri temizleme", dict(fe=False, encode="ordinal", scale=None)),
    ("3. + Özellik üretme + kodlama", dict(scale=None)),
    ("4. + Normalizasyon (Z-Score)", dict()),
    ("5. + Özellik seçimi (MI) = Deney II", dict(select="mi")),
    ("6. + Boyut indirgeme (PCA, %95)", dict(select="mi", pca=True)),
]
ablation, abl_preds = [], {}
for name, cfg in abl_defs:
    if cfg is None:
        r = dict(res_base)
        r["Deney"] = name
        abl_preds[name] = pred_base
    else:
        r, _, p, _ = run_exp(name, cfg)
        abl_preds[name] = p
    ablation.append(r)
    print(name, round(r["RMSE"]), round(r["R2"], 4))
abl_df = pd.DataFrame(ablation).set_index("Deney")
savetab(abl_df, "15_ablation_adim_adim")


# 9.2 Yöntem karşılaştırmaları (diğer tüm adımlar sabit: temizleme + FE + kodlama + Z-Score)
def compare(title, options, base_cfg=None):
    rows = []
    for label, cfg in options:
        full = dict(base_cfg or {})
        full.update(cfg)
        r, _, _, pack = run_exp(label, full)
        r["Yöntem grubu"] = title
        rows.append(r)
        print(f"  {title} | {label}: RMSE={r['RMSE']:.0f} R2={r['R2']:.4f}")
    return rows


extra = []
print("Eksik değer yöntemleri")
extra += compare("Eksik değer", [("Satırı sil", dict(missing="drop")), ("Ortalama", dict(missing="mean")),
                                 ("Medyan", dict(missing="median")), ("Mod", dict(missing="mode")),
                                 ("KNN (tahmin tabanlı)", dict(missing="knn"))])
print("Aykırı değer yöntemleri")
extra += compare("Aykırı değer", [("İşlem yok", dict(outlier="none")), ("3xIQR kırpma", dict(outlier="clip")),
                                  ("3 std (Z-Score) kırpma", dict(outlier="zclip")),
                                  ("1.5xIQR satır silme (eğitim)", dict(outlier="drop"))])
print("Normalizasyon yöntemleri")
extra += compare("Normalizasyon", [("Yok", dict(scale=None)), ("Min-Max", dict(scale="minmax")),
                                   ("Z-Score", dict(scale="zscore")), ("Decimal Scaling", dict(scale="decimal"))])
print("Ayrıklaştırma yöntemleri")
extra += compare("Ayrıklaştırma", [("Yok", dict(bins=None)), ("Equal-Width (10)", dict(bins="width")),
                                   ("Equal-Frequency (10)", dict(bins="freq"))])
print("Özellik seçimi yöntemleri")
extra += compare("Özellik seçimi", [("Yok", dict(select=None)), ("Yalnızca korelasyon (fazlalık)", dict(select="corr")),
                                    ("MI (bilgi kazancı)", dict(select="mi")), ("F-testi", dict(select="f")),
                                    ("Forward selection (Ridge)", dict(select="sfs"))])
print("Veri indirgeme (örnekleme)")
extra += compare("Örnekleme", [("Tüm eğitim verisi", dict(sample=None)),
                               ("SRSWOR %50", dict(sample=("srswor", .5))),
                               ("SRSWR %50", dict(sample=("srswr", .5))),
                               ("Katmanlı (Regionname) %50", dict(sample=("strat", .5))),
                               ("SRSWOR %25", dict(sample=("srswor", .25)))])
extra_df = pd.DataFrame(extra)
savetab(extra_df, "16_ek_deneyler_yontem_karsilastirma", index=False)

# %% [markdown]
# ## 10. Veri kalitesi tablosu (ön işleme öncesi / sonrası)

# %%
clean = info2["clean_df"]
fen = fen_raw
TREATED = ["Landsize", "BuildingArea", "Rooms", "Bedroom2", "Bathroom", "Car"]
qual = pd.DataFrame([
    ("Kayıt sayısı (eğitim+test)", len(raw), len(Xtr2) + len(Xte2),
     "Tekrarlanan kayıtların (eğitimde) silinmesi"),
    ("Özellik sayısı", raw.shape[1] - 1, Xtr2.shape[1],
     "Kodlama (one-hot) + özellik üretme + fazlalık/ilgisiz özellik çıkarma"),
    ("Eksik hücre sayısı", int(raw.isna().sum().sum()),
     int(clean.drop(columns=["Date", "Address"]).isna().sum().sum()),
     "Medyan ile doldurma; CouncilArea için 'Unknown'; geçersiz değerler önce NaN yapıldı"),
    ("Tekrarlanan kayıt sayısı", int(raw.duplicated().sum()), int(clean.duplicated().sum()), "drop_duplicates (eğitim)"),
    ("Aykırı değer sayısı (ham IQR sınırlarına göre)", int(sum(out_raw.values())),
     int(sum(count_out(clean, fen).values())), "3xIQR kırpma (eğitimden öğrenilen sınırlar)"),
    ("Uç aykırı değer sayısı (3xIQR; işlenen 6 sütun)", int(sum(count_out(raw, iqr_fences(raw, TREATED, 3)).values())),
     int(sum(count_out(clean, iqr_fences(raw, TREATED, 3)).values())), "3xIQR kırpma: uç değerler sınıra çekildi (sınırlar eğitimden)"),
    ("Geçersiz değer (BuildingArea<=0 / YearBuilt<1800)", int((raw["BuildingArea"] <= 0).sum() + (raw["YearBuilt"] < 1800).sum()),
     int((clean["BuildingArea"] <= 0).sum() + (clean["YearBuilt"] < 1800).sum()), "Kural tabanlı: NaN yap, sonra doldur"),
    ("Veri boyutu (MB, bellekte)", round(raw.memory_usage(deep=True).sum() / 1e6, 2),
     round((Xtr2.memory_usage(deep=True).sum() + Xte2.memory_usage(deep=True).sum()) / 1e6, 2),
     "Metin sütunları sayısallaştı, seçilmeyen sütunlar atıldı"),
], columns=["Veri seti özelliği", "Ön işleme öncesi", "Ön işleme sonrası", "Hangi yöntem?"])
savetab(qual, "17_veri_kalitesi", index=False)
print(qual.to_string(index=False))

# Çarpıklık (dönüşüm etkisi)
skew_rows = []
for c in ["Landsize", "BuildingArea", "Price"]:
    skew_rows.append({"Sütun": c, "Çarpıklık (ham)": raw[c].skew(),
                      "Çarpıklık (işlenmiş)": clean[c].skew() if c in clean else np.nan})
for c in ["log_Landsize", "log_BuildingArea"]:
    skew_rows.append({"Sütun": c, "Çarpıklık (ham)": np.nan, "Çarpıklık (işlenmiş)": clean[c].skew()})
savetab(pd.DataFrame(skew_rows), "18_carpiklik_oncesi_sonrasi", index=False)

# %% [markdown]
# ## 11. Veri indirgeme, düzleştirme ve toplulaştırma örnekleri

# %%
# Ayrıklaştırma ile düzleştirme (smoothing by bin means / medians / boundaries) — Distance
def smooth_bins(s, n_bins=10, how="mean"):
    s = s.sort_values()
    bins = pd.qcut(s.rank(method="first"), n_bins, labels=False)
    out = s.copy()
    for b in range(n_bins):
        v = s[bins == b]
        if how == "mean":
            out[v.index] = v.mean()
        elif how == "median":
            out[v.index] = v.median()
        else:
            lo, hi = v.min(), v.max()
            out[v.index] = np.where((v - lo) < (hi - v), lo, hi)
    return out.sort_index()


dist = raw["Distance"]
sm_rows, example = [], pd.DataFrame({"Orijinal": dist.sort_values().iloc[::700].values[:12]})
for how in ["mean", "median", "boundary"]:
    sm = smooth_bins(dist, 10, how)
    sm_rows.append({"Yöntem": {"mean": "Bin ortalaması", "median": "Bin medyanı", "boundary": "Bin sınırları"}[how],
                    "Ortalama mutlak hata": float((sm - dist).abs().mean()),
                    "Farklı değer sayısı": int(sm.nunique())})
    example[how] = sm.loc[dist.sort_values().iloc[::700].index].values[:12]
savetab(pd.DataFrame(sm_rows), "19_duzlestirme_karsilastirma", index=False)
savetab(example, "20_duzlestirme_ornek_12_deger", index=False)

# Toplulaştırma (data cube / roll-up / drill-down) ve kavram hiyerarşisi
cube = raw.groupby(["Regionname", "Type"])["Price"].agg(["count", "mean", "median"]).round(0)
savetab(cube, "21_data_cube_bolge_tur")
rollup = raw.groupby("Regionname")["Price"].agg(["count", "mean"]).round(0)
drill = raw[raw["Regionname"] == "Southern Metropolitan"].groupby("Suburb")["Price"].agg(["count", "mean"]).round(0) \
    .sort_values("count", ascending=False).head(10)
savetab(rollup, "22_rollup_bolge")
savetab(drill, "23_drilldown_southern_metropolitan")
hier = pd.DataFrame({"Düzey": ["Suburb", "CouncilArea", "Regionname"],
                     "Farklı değer sayısı": [raw["Suburb"].nunique(), raw["CouncilArea"].nunique(),
                                             raw["Regionname"].nunique()]})
savetab(hier, "24_kavram_hiyerarsisi", index=False)

# Sıkıştırma (kayıpsız ve kayıplı) ve indirgeme oranı
def csv_bytes(d):
    b = d.to_csv(index=False).encode()
    return len(b), len(gzip.compress(b))


num_only = raw.select_dtypes("number")
b0, g0 = csv_bytes(num_only)
lossy = num_only.astype("float32").copy()
lossy[["Lattitude", "Longtitude"]] = lossy[["Lattitude", "Longtitude"]].round(3)
b1, g1 = csv_bytes(lossy)
max_err = float((num_only[["Lattitude", "Longtitude"]] - lossy[["Lattitude", "Longtitude"]]).abs().max().max())
comp = pd.DataFrame([
    {"Yöntem": "Ham (sayısal sütunlar, CSV)", "Boyut (bayt)": b0, "Oran": 1.0, "Bilgi kaybı": "yok"},
    {"Yöntem": "Kayıpsız sıkıştırma (gzip)", "Boyut (bayt)": g0, "Oran": g0 / b0, "Bilgi kaybı": "yok"},
    {"Yöntem": "Kayıplı: float32 + enlem/boylam 3 hane", "Boyut (bayt)": b1, "Oran": b1 / b0,
     "Bilgi kaybı": f"enlem/boylamda en çok {max_err:.4f} derece (~100 m)"},
    {"Yöntem": "Kayıplı + gzip", "Boyut (bayt)": g1, "Oran": g1 / b0, "Bilgi kaybı": "aynı"},
])
savetab(comp, "25_sikistirma", index=False)

# %% [markdown]
# ## 12. Karşılaştırma grafikleri

# %%
# 12.1 Önce / sonra dağılımlar
fig, axes = plt.subplots(2, 4, figsize=(17, 7))
pairs = [("Landsize", "Landsize"), ("BuildingArea", "BuildingArea"), ("Landsize", "log_Landsize"),
         ("BuildingArea", "log_BuildingArea")]
for j, (a, b) in enumerate(pairs):
    s1 = raw[a].dropna()
    s2 = clean[b].dropna()
    axes[0, j].hist(s1[s1 < s1.quantile(.99)], bins=40, color="#c0504d")
    axes[0, j].set_title(f"ÖNCE: {a}")
    axes[1, j].hist(s2, bins=40, color="#3b6fb6")
    axes[1, j].set_title(f"SONRA: {b}")
fig.suptitle("Histogram: ön işleme öncesi (üst) ve sonrası (alt)")
savefig("20_histogram_once_sonra")

fig, axes = plt.subplots(1, 4, figsize=(16, 4.5))
for ax, c in zip(axes, ["Landsize", "BuildingArea", "Car", "Bathroom"]):
    ax.boxplot([raw[c].dropna(), clean[c].dropna()])
    ax.set_xticklabels(["Önce", "Sonra"])
    ax.set_title(c)
    if c in ("Landsize", "BuildingArea"):
        ax.set_yscale("symlog")
fig.suptitle("Boxplot: aykırı değer işleme öncesi/sonrası")
savefig("21_boxplot_once_sonra")

# 12.2 Eksik ve aykırı değer sayıları
miss_b = raw.isna().sum()
miss_b = miss_b[miss_b > 0]
miss_a = clean.drop(columns=["Date", "Address"]).isna().sum().reindex(miss_b.index).fillna(0)
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
pd.DataFrame({"Önce": miss_b, "Sonra": miss_a}).plot.bar(ax=axes[0], color=["#c0504d", "#3b6fb6"])
axes[0].set_title("Eksik değer sayısı")
oa = count_out(clean, fen)
pd.DataFrame({"Önce": pd.Series(out_raw), "Sonra": pd.Series(oa)}).plot.bar(ax=axes[1], color=["#c0504d", "#3b6fb6"])
axes[1].set_title("Aykırı değer sayısı (ham IQR sınırlarına göre)")
savefig("22_eksik_aykiri_once_sonra")

# 12.3 Korelasyon heatmap (önce/sonra) ve normalizasyon öncesi/sonrası dağılım
cols_after = ["Price", "Rooms", "Distance", "Bathroom", "Car", "log_Landsize", "log_BuildingArea",
              "house_age", "Lattitude", "Longtitude", "Propertycount"]
fig, axes = plt.subplots(1, 2, figsize=(17, 6.5))
sns.heatmap(corr_p, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=axes[0], cbar=False, annot_kws={"size": 7})
axes[0].set_title("Korelasyon - ÖNCE")
sns.heatmap(clean[cols_after].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=axes[1], cbar=False,
            annot_kws={"size": 7})
axes[1].set_title("Korelasyon - SONRA (üretilen özelliklerle)")
savefig("23_korelasyon_once_sonra")

xs, _, _, _, _ = preprocess(raw, idx_tr, idx_te, dict(scale=None))
xz, _, _, _, _ = preprocess(raw, idx_tr, idx_te, dict(scale="zscore"))
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, (d, t) in zip(axes, [(xs, "Normalizasyon öncesi"), (xz, "Z-Score sonrası")]):
    for c in ["Distance", "log_Landsize", "house_age"]:
        sns.kdeplot(d[c], ax=ax, label=c)
    ax.set_title(t)
    ax.legend()
savefig("24_normalizasyon_once_sonra")

# 12.4 Özellik seçimi (MI) ve PCA
mi = info2["mi"]
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
sel = set(Xtr2.columns)
colors = ["#3b6fb6" if f in sel else "#bbbbbb" for f in mi.index[::-1]]
axes[0].barh(mi.index[::-1], mi.values[::-1], color=colors)
axes[0].set_title("Karşılıklı bilgi (MI) skorları (mavi = seçilenler)")
axes[0].tick_params(axis="y", labelsize=7)
_, _, _, _, info_pca = preprocess(raw, idx_tr, idx_te, dict(select="mi", pca=True))
pca = info_pca["pca"]
axes[1].plot(np.arange(1, len(pca.explained_variance_ratio_) + 1), np.cumsum(pca.explained_variance_ratio_), marker="o")
axes[1].axhline(.95, color="red", ls="--")
axes[1].set_title(f"PCA kümülatif açıklanan varyans ({pca.n_components_} bileşen = %95)")
axes[1].set_xlabel("Bileşen sayısı")
savefig("25_ozellik_secimi_pca")

Xp_tr, _, ytr_p, _, _ = preprocess(raw, idx_tr, idx_te, dict(select="mi", pca=True))
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
Xs, _, ys, _, _ = (Xtr2, None, ytr2, None, None)
# PCA öncesi: seçilen iki özellik, PCA sonrası: ilk iki bileşen (renk = log fiyat)
a, b = [f for f in mi.index if f in Xs.columns][:2]  # MI skoru en yüksek iki özellik
axes[0].scatter(Xs[a], Xs[b], c=np.log10(ys), s=4, cmap="plasma")
axes[0].set_xlabel(a)
axes[0].set_ylabel(b)
axes[0].set_title("PCA öncesi (MI skoru en yüksek 2 özellik)")
axes[1].scatter(Xp_tr["PC1"], Xp_tr["PC2"], c=np.log10(ytr_p), s=4, cmap="plasma")
axes[1].set_xlabel("PC1")
axes[1].set_ylabel("PC2")
axes[1].set_title("PCA sonrası (PC1-PC2)")
savefig("26_pca_once_sonra")

# 12.5 Model sonuçları
fig, axes = plt.subplots(1, 3, figsize=(17, 5))
for ax, (p, t) in zip(axes[:2], [(pred_base, "Deney I (ön işleme öncesi)"), (pred_final, "Deney II (ön işleme sonrası)")]):
    ax.scatter(yte0 / 1e6, p / 1e6, s=5, alpha=.4, color="#3b6fb6")
    m = max(yte0.max(), p.max()) / 1e6
    ax.plot([0, m], [0, m], "r--")
    ax.set_xlabel("Gerçek fiyat (milyon AUD)")
    ax.set_ylabel("Tahmin (milyon AUD)")
    ax.set_title(t)
axes[2].hist((yte0 - pred_base) / 1e3, bins=60, alpha=.6, label="Deney I", color="#c0504d")
axes[2].hist((yte0 - pred_final) / 1e3, bins=60, alpha=.6, label="Deney II", color="#3b6fb6")
axes[2].set_xlabel("Hata (bin AUD)")
axes[2].set_title("Hata dağılımları (gerçek - tahmin)")
axes[2].legend()
savefig("27_gercek_vs_tahmin_hata")

fig, axes = plt.subplots(1, 4, figsize=(17, 4.2))
for ax, m in zip(axes, ["MAE", "RMSE", "R2", "Eğitim süresi (sn)"]):
    vals = [res_base[m], res_final[m]]
    ax.bar(["Deney I", "Deney II"], vals, color=["#c0504d", "#3b6fb6"])
    ax.set_title(m)
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:,.3f}" if m in ("R2", "Eğitim süresi (sn)") else f"{v:,.0f}", ha="center", va="bottom")
savefig("28_metrik_karsilastirma")

fig, ax = plt.subplots(1, 2, figsize=(15, 5))
abl_df["RMSE"].plot.barh(ax=ax[0], color="#3b6fb6")
ax[0].invert_yaxis()
ax[0].xaxis.set_major_formatter(lambda x, p: f"{x / 1000:.0f}k")
ax[0].set_title("Adım adım RMSE (düşük = iyi)")
abl_df["R2"].plot.barh(ax=ax[1], color="#3b6fb6")
ax[1].invert_yaxis()
ax[1].set_xlim(max(0, abl_df["R2"].min() - .05), abl_df["R2"].max() + .02)
ax[1].set_title("Adım adım R² (yüksek = iyi)")
savefig("29_ablation")

g = extra_df.groupby("Yöntem grubu", sort=False)
fig, axes = plt.subplots(2, 3, figsize=(18, 9))
for ax, (name, d) in zip(axes.ravel(), g):
    ax.barh(d["Deney"], d["RMSE"], color="#3b6fb6")
    ax.invert_yaxis()
    ax.set_xlim(d["RMSE"].min() * 0.95, d["RMSE"].max() * 1.03)
    ax.set_title(f"{name} (RMSE)")
savefig("30_yontem_karsilastirmalari")

fi = pd.Series(model_final.feature_importances_, index=Xtr2.columns).sort_values().tail(15)
plt.figure(figsize=(9, 6))
fi.plot.barh(color="#3b6fb6")
plt.title("Deney II modeli: özellik önemleri (ilk 15)")
savefig("31_ozellik_onemleri")

times = pd.DataFrame({"Deney I": [res_base["Eğitim süresi (sn)"]], "Deney II": [res_final["Eğitim süresi (sn)"]]})
plt.figure(figsize=(5, 4))
times.plot.bar(legend=False, color=["#c0504d", "#3b6fb6"], ax=plt.gca())
plt.xticks([])
plt.ylabel("sn")
plt.title("Model eğitim süresi")
savefig("32_egitim_suresi")

# %% [markdown]
# ## 13. İşlenmiş veriyi ve sonuçları kaydet

# %%
proc = pd.concat([Xtr2.assign(split="train", Price=ytr2), Xte2.assign(split="test", Price=yte2)])
proc.to_csv(os.path.join(PROC_DIR, "melb_data_processed.csv"), index=False)
Xtr2.assign(Price=ytr2).to_csv(os.path.join(PROC_DIR, "processed_train.csv"), index=False)
Xte2.assign(Price=yte2).to_csv(os.path.join(PROC_DIR, "processed_test.csv"), index=False)
info2["clean_df"].to_csv(os.path.join(PROC_DIR, "melb_data_cleaned_before_encoding.csv"), index=False)

results = {
    "meta": {"n_rows": int(raw.shape[0]), "n_cols": int(raw.shape[1]), "n_train": int(len(idx_tr)),
             "n_test": int(len(idx_te)), "seed": SEED, "gb_params": GB_PARAMS,
             "final_cfg": {k: (list(v) if isinstance(v, tuple) else v) for k, v in info2["cfg"].items()},
             "prep_log": {k: v for k, v in info2["log"].items()},
             "selected_features": list(Xtr2.columns)},
    "problems": problems,
    "stats": rec(st_raw.reset_index()),
    "normality": rec(norm_tab),
    "chi_square": rec(chi_tab.head(6)),
    "baseline": res_base, "final": res_final,
    "ablation": rec(abl_df.reset_index()),
    "extra": rec(extra_df),
    "quality": rec(qual),
    "smoothing": sm_rows,
    "compression": rec(comp),
    "distance_agreement": rec(agree.reset_index().rename(columns={"index": "Ölçüt"})),
    "figures": FIGS,
}
with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as fh:
    json.dump(results, fh, indent=1, ensure_ascii=False, default=float)
print("\nBitti. Sonuçlar:", os.path.abspath(OUT))
