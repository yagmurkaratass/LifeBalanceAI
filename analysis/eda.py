# analysis/eda.py
# LifeBalance AI - Rojda: Keşifsel veri analizi (EDA) - Adım 1
# Bu dosya veri setini yükler ve temel bilgilerini ekrana yazdırır.

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model.data_loader import load_dataset

# Tablolar terminalde kesilmesin diye gösterim ayarları
pd.set_option("display.width", 120)
pd.set_option("display.max_columns", None)

# 1) Yerel UCI 544 kopyasından giriş özelliklerini ve hedefi yükle
X, y = load_dataset()

# 2) Giriş özellikleri (X) ve hedef sütununu birleştir
df = pd.concat([X, y], axis=1)

print("=== 1. VERİ SETİ BOYUTU ===")
print(f"Satır sayısı : {df.shape[0]}")
print(f"Sütun sayısı : {df.shape[1]}")

print("\n=== 2. SÜTUN İSİMLERİ ===")
for sira, sutun in enumerate(df.columns, start=1):
    print(sira, sutun)

print("\n=== 3. VERİ TİPLERİ ===")
print(df.dtypes)

print("\n=== 4. İLK 5 KAYIT ===")
print(df.head())

print("\n=== 5. EKSİK DEĞERLER ===")
print(df.isnull().sum())
print(f"Toplam eksik değer: {df.isnull().sum().sum()}")

print("\n=== 6. TEKRAR EDEN KAYITLAR ===")
tekrar_sayisi = df.duplicated().sum()
print(f"Tekrar eden satır sayısı: {tekrar_sayisi}")

print("\n=== 7. OBEZİTE SINIFLARININ DAĞILIMI ===")
sinif_sayilari = df["NObeyesdad"].value_counts()
sinif_yuzdeleri = (df["NObeyesdad"].value_counts(normalize=True) * 100).round(2)
print(pd.concat([sinif_sayilari, sinif_yuzdeleri], axis=1, keys=["Kayıt sayısı", "Yüzde (%)"]))

print("\n=== 8. SAYISAL DEĞİŞKENLERİN TEMEL İSTATİSTİKLERİ ===")
print(df.describe().round(2))

print("\n=== 9. AYKIRI DEĞER KONTROLÜ (IQR YÖNTEMİ) ===")
for sutun in ["Age", "Height", "Weight"]:
    q1 = df[sutun].quantile(0.25)
    q3 = df[sutun].quantile(0.75)
    iqr = q3 - q1
    alt_sinir = q1 - 1.5 * iqr
    ust_sinir = q3 + 1.5 * iqr
    aykiri_sayisi = ((df[sutun] < alt_sinir) | (df[sutun] > ust_sinir)).sum()
    print(f"{sutun}: alt sınır={alt_sinir:.2f}, üst sınır={ust_sinir:.2f}, aykırı sayısı={aykiri_sayisi}")

print("\n=== 10. ANKET SÜTUNLARINDA ONDALIKLI DEĞER SAYISI ===")
for sutun in ["FCVC", "NCP", "CH2O", "FAF", "TUE"]:
    ondalikli = (df[sutun] != df[sutun].round()).sum()
    print(f"{sutun}: tam sayı olmayan kayıt = {ondalikli} (%{ondalikli / len(df) * 100:.1f})")



# ===== GRAFİKLER =====
import os
import matplotlib.pyplot as plt
import seaborn as sns

# Grafikler analysis/figures/ klasörüne kaydedilecek
klasor = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(klasor, exist_ok=True)

sns.set_theme(style="whitegrid")

# Sınıfları BKİ sırasına göre dizelim (düşükten yükseğe)
sinif_sirasi = [
    "Insufficient_Weight",
    "Normal_Weight",
    "Overweight_Level_I",
    "Overweight_Level_II",
    "Obesity_Type_I",
    "Obesity_Type_II",
    "Obesity_Type_III",
]

print("\n=== GRAFİK 1: OBEZİTE SINIFLARININ DAĞILIMI ===")
plt.figure(figsize=(10, 6))
ax = sns.countplot(data=df, x="NObeyesdad", order=sinif_sirasi, color="steelblue")
for kap in ax.containers:
    ax.bar_label(kap)
plt.title("Obezite Sınıflarının Dağılımı")
plt.xlabel("Obezite sınıfı")
plt.ylabel("Kayıt sayısı")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(klasor, "01_sinif_dagilimi.png"), dpi=150)
plt.close()
print("Kaydedildi: analysis/figures/01_sinif_dagilimi.png")


print("\n=== GRAFİK 2: YAŞ DAĞILIMI ===")
plt.figure(figsize=(10, 6))
sns.histplot(data=df, x="Age", bins=30, color="steelblue")
plt.axvline(df["Age"].median(), color="red", linestyle="--", label=f"Ortanca: {df['Age'].median():.1f}")
plt.title("Yaş Dağılımı")
plt.xlabel("Yaş")
plt.ylabel("Kayıt sayısı")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(klasor, "02_yas_dagilimi.png"), dpi=150)
plt.close()
print("Kaydedildi: analysis/figures/02_yas_dagilimi.png")


print("\n=== GRAFİK 3: FİZİKSEL AKTİVİTE (FAF) VE OBEZİTE SINIFI ===")
plt.figure(figsize=(11, 6))
sns.boxplot(data=df, x="NObeyesdad", y="FAF", order=sinif_sirasi, color="lightsteelblue")
plt.title("Fiziksel Aktivite Sıklığı (FAF) ve Obezite Sınıfı")
plt.xlabel("Obezite sınıfı")
plt.ylabel("FAF (0 = hiç, 3 = haftada 4-5 gün)")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(klasor, "03_faf_obezite.png"), dpi=150)
plt.close()
print("Kaydedildi: analysis/figures/03_faf_obezite.png")

print("\nSınıf bazında ortalama FAF:")
print(df.groupby("NObeyesdad")["FAF"].mean().reindex(sinif_sirasi).round(2))


print("\n=== GRAFİK 4: SEBZE TÜKETİMİ (FCVC) VE OBEZİTE SINIFI ===")
plt.figure(figsize=(11, 6))
sns.boxplot(data=df, x="NObeyesdad", y="FCVC", order=sinif_sirasi, color="lightsteelblue")
plt.title("Sebze Tüketim Sıklığı (FCVC) ve Obezite Sınıfı")
plt.xlabel("Obezite sınıfı")
plt.ylabel("FCVC (1 = hiç, 3 = her öğünde)")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(klasor, "04_fcvc_obezite.png"), dpi=150)
plt.close()
print("Kaydedildi: analysis/figures/04_fcvc_obezite.png")

print("\nSınıf bazında ortalama FCVC:")
print(df.groupby("NObeyesdad")["FCVC"].mean().reindex(sinif_sirasi).round(2))


print("\n=== GRAFİK 5: SU TÜKETİMİ (CH2O) VE OBEZİTE SINIFI ===")
plt.figure(figsize=(11, 6))
sns.boxplot(data=df, x="NObeyesdad", y="CH2O", order=sinif_sirasi, color="lightsteelblue")
plt.title("Günlük Su Tüketimi (CH2O) ve Obezite Sınıfı")
plt.xlabel("Obezite sınıfı")
plt.ylabel("CH2O (1 = günde 1 litreden az, 3 = 2 litreden fazla)")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(klasor, "05_ch2o_obezite.png"), dpi=150)
plt.close()
print("Kaydedildi: analysis/figures/05_ch2o_obezite.png")

print("\nSınıf bazında ortalama CH2O:")
print(df.groupby("NObeyesdad")["CH2O"].mean().reindex(sinif_sirasi).round(2))

