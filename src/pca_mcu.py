import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/mcu_films.csv", sep=";")

# Fitur turunan
df["musim_panas"] = df["bulan_rilis"].between(5,8).astype(int)
df["liburan"] = df["bulan_rilis"].between(11,12).astype(int)
df["roi"] = df["gross_dunia"] / df["budget"]
df["budget_juta"] = df["budget"] / 1000000

FITUR = ["budget_juta", "durasi", "musim_panas", "liburan", "sekuel", "solo_pertama", "jumlah_crossover", "tomatometer", "audience_score", "pasca_covid"]

print(df[FITUR].isna().sum())
print(df.shape[0])