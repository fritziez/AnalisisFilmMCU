import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/mcu_films.csv", sep=";")

# Fitur turunan
df["musim_panas"] = df["bulan_rilis"].between(5,8).astype(int)
df["liburan"] = df["bulan_rilis"].between(11,12).astype(int)
df["roi"] = df["gross_dunia"] / df["budget"]
df["budget_juta"] = df["budget"] / 1000000

FITUR = ["budget_juta", "durasi", "musim_panas", "liburan", "sekuel", "jumlah_crossover", "tomatometer", "audience_score", "pasca_covid"]

# Fungsi PCA via SVD
def pca(df, fitur, standar=True):
    X = df[fitur].to_numpy(float)
    n, p = X.shape
    Xc = X - X.mean(axis=0)
    Z = Xc / X.std(axis=0, ddof=1) if standar else Xc

    U, E, Vt = np.linalg.svd(Z, full_matrices=False)
    V = Vt.T

    idx = np.abs(V).argmax(axis=0)
    sign = np.sign(V[idx, range(p)])
    V, U = V * sign, U * sign

    eigen_val = E**2 / (n-1)
    eta = np.cumsum(eigen_val) / eigen_val.sum()
    T = Z @ V
    return dict(Z=Z, U=U, E=E, V=V, eigen_val=eigen_val, eta=eta, T=T, n=n, p=p)

h = pca(df, FITUR)

Z, n, p = h["Z"], h["n"], h["p"]
R = Z.T @ Z / (n - 1) 

# Tabel Nilai Eigen
tabel_eigen = pd.DataFrame({
    "PC": [f"PC{k+1}" for k in range(p)],
    "sigma": h["E"],
    "lambda": h["eigen_val"],
    "proporsi": h["eigen_val"] / p,
    "kumulatif": h["eta"]
}).round(3)
# print(tabel_eigen)

# Tabel Loading
loading = pd.DataFrame(
    h["V"][:, :3],
    index=FITUR,
    columns=["PC1", "PC2", "PC3"]
).round(3)
# print(loading)

tabel_eigen.to_csv("out/eigen.csv", index=False)
loading.to_csv("out/loading.csv")

# Scree Plot
k = np.arange(1, p+1)
plt.figure(figsize=(5, 3.2))
plt.plot(k, h["eigen_val"], "o-")
plt.axhline(1, ls="--", c="gray", label="Kaiser (λ = 1)")
plt.xlabel("Komponen ke-k")
plt.ylabel("Nilai Eigen λ")
plt.xticks(k)
plt.legend()
plt.tight_layout()
plt.savefig("out/scree.png", dpi=200)

# Peta 2D
T = h["T"]
plt.figure(figsize=(6.5, 5))
for f in sorted(df["fase"].unique()):
    m = df["fase"] == f
    plt.scatter(T[m,0], T[m,1], label=f"Fase {f}", s=30)
for i,j in enumerate(df["judul"]):
    plt.annotate(j[:18], (T[i,0], T[i,1]), fontsize=6)
plt.axhline(0, c="lightgray")
plt.axvline(0, c="lightgray")
plt.xlabel(f"PC1 ({h['eigen_val'][0]/p:.0%})")
plt.ylabel(f"PC2 ({h['eigen_val'][1]/p:.0%})")
plt.legend()
plt.tight_layout()
plt.savefig("out/peta2d.png", dpi=200)