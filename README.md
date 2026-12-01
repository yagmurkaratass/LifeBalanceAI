# LifeBalance AI

LifeBalance AI, beslenme alışkanlıkları, fiziksel aktivite ve kişisel
özelliklerden yararlanarak obezite düzeylerini sınıflandıran iki kişilik bir
makine öğrenmesi dönem projesidir. Proje; tekrarlanabilir veri ön işleme,
karşılaştırmalı model geliştirme, duplicate-aware bilimsel değerlendirme ve
Streamlit tabanlı bir tanıtım arayüzü içerir.

> **Tıbbi uyarı:** Bu proje tıbbi teşhis, tedavi veya klinik karar amacı
> taşımaz. Yalnızca akademik bir makine öğrenmesi çalışmasıdır.

## Kullanılan teknolojiler

- Python 3.11.9
- pandas ve NumPy
- scikit-learn ve joblib
- Matplotlib ve Seaborn
- Streamlit
- ucimlrepo
- Python `unittest` ve Streamlit AppTest

Teslim ortamında doğrulanan tam paket sürümleri `requirements.txt` dosyasında
sabitlenmiştir.

## Veri seti

Projede UCI Machine Learning Repository'deki 544 numaralı
**Estimation of Obesity Levels Based on Eating Habits and Physical Condition**
veri seti kullanılmıştır.

- UCI sayfası: <https://archive.ics.uci.edu/dataset/544/estimation+of+obesity+levels+based+on+eating+habits+and+physical+condition>
- DOI: <https://doi.org/10.24432/C5H31Z>
- Lisans: Creative Commons Attribution 4.0 International (CC BY 4.0)
- 2.111 kayıt, 16 giriş özelliği ve 7 hedef sınıf

UCI açıklamasına göre kayıtların yaklaşık %77'si sentetik olarak
üretilmiştir. Kaynak ve lisans bilgileri `data/README.md` dosyasında da
korunur. Yerel CSV sayesinde uygulama ve testler internet bağlantısı olmadan
çalışabilir. Veri yükleyici yerel dosya bulunmazsa `ucimlrepo` ile UCI kaynağına
geri döner.

## Veri ön işleme

Ön işleme adımları scikit-learn `Pipeline` ve `ColumnTransformer` içinde
tutulur. Böylece her çapraz doğrulama katında dönüşümler yalnızca ilgili
eğitim bölümüne fit edilir.

- Sayısal özellikler: medyan ile eksik değer tamamlama ve `StandardScaler`
- Kategorik özellikler: en sık değerle tamamlama ve
  `OneHotEncoder(handle_unknown="ignore")`
- Sayısal ve kategorik sütunların otomatik belirlenmesi
- Model ve ön işlemenin tek Pipeline olarak saklanması

## Modeller ve deneyler

Üç algoritma karşılaştırılmıştır:

1. Logistic Regression
2. Decision Tree
3. Random Forest

Her algoritma iki ayrı deneyde değerlendirilmiştir:

- **Boy/kilo dahil:** Veri setindeki 16 giriş özelliğinin tamamı kullanılır.
- **Boy/kilo hariç:** `Height` ve `Weight` çıkarılarak kalan 14 özellik
  kullanılır.

Boy ve kilo, hedef sınıflarla yakından ilişkili BKİ bilgisini taşıdığı için
iki deney ayrı raporlanır.

## Duplicate-aware nested çapraz doğrulama

Tamamen aynı 24 kayıt kaldırıldıktan sonra 2.087 temiz kayıt kalmıştır.
Aynı giriş özelliklerine sahip kayıtların farklı katlara düşmesini engellemek
için grup duyarlı nested çapraz doğrulama uygulanmıştır:

- Dış değerlendirme: 5 katlı `StratifiedGroupKFold`
- İç hiperparametre seçimi: 3 katlı `StratifiedGroupKFold`
- Model seçim ölçütü: Macro F1
- `random_state=42`
- Ön işleme her katın yalnızca eğitim bölümüne fit edilir

Bu protokol iç doğrulamadır; harici veya klinik doğrulama değildir.

## Nihai sonuçlar

Duplicate-aware nested CV sonuçları:

| Deney | Model | Accuracy | Macro F1 |
|---|---|---:|---:|
| Boy/kilo dahil | Logistic Regression | %96,17 | %96,04 |
| Boy/kilo dahil | Random Forest | %94,92 | %94,72 |
| Boy/kilo dahil | Decision Tree | %94,39 | %94,24 |
| Boy/kilo hariç | Random Forest | %84,76 | %84,49 |
| Boy/kilo hariç | Decision Tree | %73,31 | %72,71 |
| Boy/kilo hariç | Logistic Regression | %61,48 | %58,88 |

Nihai uygulama modeli, 16 özellikli Logistic Regression Pipeline'dır:

- `C=100.0`
- `class_weight=None`
- Temiz eğitim kaydı: 2.087
- Nested CV Accuracy: %96,17
- Nested CV Macro F1: %96,04

Modelin temiz verinin tamamıyla eğitilmesi sonrasında hesaplanan eğitim
başarısı, bağımsız test başarısı olarak sunulmaz.

## Proje yapısı

```text
LifeBalanceAI/
├── analysis/                 # EDA betiği ve mevcut analiz grafikleri
│   └── figures/
├── app/
│   ├── app.py                # Beş sayfalı Streamlit uygulaması
│   └── test_app.py           # Streamlit AppTest testleri
├── data/
│   ├── ObesityDataSet_raw_and_data_sinthetic.csv
│   └── README.md             # Veri kaynağı ve lisans bilgileri
├── docs/                      # Ekip dokümanları
├── model/
│   ├── artifacts/            # Eski RF ve nihai LR Pipeline dosyaları
│   ├── final_results/         # Bilimsel sonuç CSV'leri ve figürler
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── cross_validation.py
│   ├── hyperparameter_tuning.py
│   ├── error_analysis.py
│   ├── robust_evaluation.py
│   ├── final_model.py
│   ├── predict.py
│   ├── generate_report_figures.py
│   └── test_integration.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Windows kurulumu

PowerShell'i proje klasöründe açın. Python 3.11 kurulumunun bulunduğunu
doğrulayın:

```powershell
py -3.11 --version
```

Sanal ortamı oluşturun ve etkinleştirin:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

PowerShell betik politikası etkinleştirmeyi engellerse yalnızca açık oturum
için şu komut kullanılabilir:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Bağımlılıkları kurun:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Uygulamayı başlatma

Komutu proje ana klasöründe çalıştırın:

```powershell
streamlit run app/app.py
```

Uygulama beş sayfa içerir:

- Ana Sayfa
- Veri Seti Bilgileri
- Veri Analizi ve Grafikler
- Model Karşılaştırma
- Obezite Düzeyi Tahmini

## Testler

Streamlit arayüz testleri:

```powershell
python -m unittest app.test_app -v
```

Model ve tahmin sistemi entegrasyon testleri:

```powershell
python -m unittest model.test_integration -v
```

Akademik grafikleri mevcut sonuç CSV'lerinden yeniden üretmek için:

```powershell
python model/generate_report_figures.py
```

Bu komut model eğitmez; yalnızca kayıtlı CSV sonuçlarını görselleştirir.

## Bilimsel sınırlamalar

- Veri setinin yaklaşık %77'si sentetik olarak üretilmiştir.
- Veri seti genç yetişkinlerde yoğunlaşır ve tüm toplumu temsil etmez.
- Hedef sınıflar boy ve kilodan hesaplanan BKİ ile yakından ilişkilidir.
- Duplicate-aware nested CV, sızıntı riskini azaltır ancak harici doğrulama
  yerine geçmez.
- Daha önce kullanılan 423 kayıtlık holdout kümesinin sonuçları görülmüş
  olduğundan tamamen bağımsız test kanıtı olarak sunulmaz.
- Manuel kullanıcı profilleri davranış kontrolüdür; bilimsel doğruluk
  ölçümü değildir.
- Uygulama bir tıbbi teşhis aracı değildir.
