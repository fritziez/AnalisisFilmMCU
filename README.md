# Analisis Faktor Kesuksesan Film Marvel Cinematic Universe Antarfase dengan Principal Component Analysis Berbasis SVD

Pasaribu Fritz Togihon Ari Matorang

## Deskripsi

Penelitian ini menggunakan *Principal Component Analysis* (PCA) berbasis *Singular Value Decomposition* (SVD) untuk:

1. mereduksi 10 fitur karakteristik dari 38 film MCU menjadi beberapa komponen utama;
2. mengidentifikasi hubungan komponen utama dengan pendapatan box office dunia dan ROI;
3. membandingkan pola karakteristik dan kesuksesan film antarfase.

Data mencakup 38 film MCU, dari *Iron Man* (2008) hingga *Spider-Man: Brand New Day* (2026).

## Struktur Repositori

```
AnalisisFilmMCU/
├── data/
│   ├── mcu_films.csv   
│   └── sumber.csv        
├── src/
│   └── pca_mcu.py    
├── out/                  
├── requirements.txt
└── README.md
```

## Data

Sumber data:
- pendapatan box office: [Box Office Mojo](https://www.boxofficemojo.com/)
- anggaran produksi: [The Numbers](https://www.the-numbers.com/)
- skor kritikus dan penonton: [Rotten Tomatoes](https://www.rottentomatoes.com/)

Fitur yang digunakan dalam matriks data X (38 × 10):
 
| Fitur | Tipe | Keterangan |
|---|---|---|
| `budget_juta` | numerik | anggaran produksi (juta USD) |
| `durasi` | numerik | durasi film (menit) |
| `musim_panas` | 0/1 | 1 jika dirilis Mei–Agustus |
| `liburan` | 0/1 | 1 jika dirilis November–Desember |
| `sekuel` | 0/1 | 1 jika merupakan sekuel dari film MCU berjudul atau franchise sama |
| `jumlah_crossover` | numerik | jumlah tokoh dari franchise MCU lain dengan peran bermakna |
| `ensemble` | 0/1 | 1 jika merupakan film tim |
| `tomatometer` | numerik | skor kritikus Rotten Tomatoes (0–100) |
| `audience_score` | numerik | skor penonton Rotten Tomatoes (0–100) |
| `pasca_covid` | 0/1 | 1 jika dirilis tahun 2021 atau sesudahnya |

## Metode

1. Standardisasi setiap fitur menjadi matriks Z.
2. Dekomposisi Z = UΣVᵀ menggunakan `numpy.linalg.svd`.
3. Nilai eigen matriks korelasi: λⱼ = σⱼ² / (n − 1), serta proporsi variansi kumulatif η(k).
4. Pemilihan jumlah komponen dengan kriteria Kaiser (λ > 1), η(k) ≥ 70%, dan *scree plot*.
5. Interpretasi *loading* (kolom matriks V) dan perhitungan skor T = ZV.
6. Korelasi Pearson dan Spearman antara skor komponen utama dengan pendapatan box office dunia dan ROI.

## Cara Menjalankan
 
Program membutuhkan Python 3.10 atau lebih baru.
 
```bash
# 1. Buat dan aktifkan virtual environment
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
 
# 2. Install dependensi
pip install -r requirements.txt
 
# 3. Jalankan program dari folder root repositori
mkdir -p out
python src/pca_mcu.py
```
 
Program harus dijalankan dari folder root, karena path `data/` dan `out/` bersifat relatif terhadap folder tersebut.