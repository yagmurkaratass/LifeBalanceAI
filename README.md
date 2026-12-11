# LifeBalance AI

LifeBalance AI, beslenme alışkanlıkları, fiziksel aktivite ve kişisel
özelliklerden yararlanarak obezite düzeylerini sınıflandıran iki kişilik bir
makine öğrenmesi dönem projesidir. Proje; tekrarlanabilir veri ön işleme,
karşılaştırmalı model geliştirme, duplicate-aware bilimsel değerlendirme ve
Streamlit tabanlı tanıtım arayüzünün yanında PySide6 ile geliştirilmiş,
tamamen çevrimdışı çalışan yerel Windows masaüstü uygulaması içerir.

> **Tıbbi uyarı:** Bu proje tıbbi teşhis, tedavi veya klinik karar amacı
> taşımaz. Yalnızca akademik bir makine öğrenmesi çalışmasıdır.

## Kullanılan teknolojiler

- Python 3.11.9
- pandas ve NumPy
- scikit-learn ve joblib
- Matplotlib ve Seaborn
- Streamlit
- PySide6 (yerel Qt masaüstü arayüzü)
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

Her algoritma üç ayrı deneyde değerlendirilmiştir:

- **Boy/kilo dahil:** Veri setindeki 16 giriş özelliğinin tamamı kullanılır.
- **Boy/kilo hariç:** `Height` ve `Weight` çıkarılarak kalan 14 özellik
  kullanılır.
- **BKİ dahil:** Kullanıcıdan alınan aynı 16 özellik korunur; `BMI = Weight /
  Height²` Pipeline içinde 17. özellik olarak otomatik üretilir.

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
- `n_jobs=1` (kısıtlı ve çevrimdışı ortamlarda güvenilir çıkarım)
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
| BKİ dahil | Random Forest | **%97,80** | **%97,71** |
| BKİ dahil | Decision Tree | %97,32 | %97,30 |
| BKİ dahil | Logistic Regression | %96,69 | %96,57 |

Nihai uygulama modeli, 16 kullanıcı girdisini alan ve BKİ'yi Pipeline içinde
17. özellik olarak üreten Random Forest'tır:

- `n_estimators=100`
- `max_depth=10`
- `max_features=log2`
- `min_samples_split=5`
- `min_samples_leaf=1`
- `class_weight=balanced`
- `random_state=42`
- Temiz eğitim kaydı: 2.087
- Nested CV Accuracy: %97,80
- Nested CV Macro F1: %97,71

Artifact: `model/artifacts/random_forest_bmi_pipeline.joblib`

Kullanıcıdan BKİ istenmez. `model.feature_engineering.BMIAdder`, boy ve kilodan
BKİ'yi model Pipeline'ı içinde hesaplar. Uygulamada gösterilen yetişkin BKİ
referansı model tahmininden ayrıdır ve tahmini zorla değiştirmez.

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
├── desktop/
│   ├── assets/               # Yerel SVG logo ve navigasyon ikonları
│   ├── pages/                # Beş modüler masaüstü sayfası
│   ├── screenshots/          # 1280×800 doğrulama görüntüleri
│   ├── main.py               # python -m desktop.main giriş noktası
│   ├── window.py             # Ana pencere ve navigasyon
│   └── test_desktop.py       # Qt masaüstü testleri
├── docs/                      # Ekip dokümanları
├── model/
│   ├── artifacts/            # Nihai RF+BKİ ve korunan önceki Pipeline dosyaları
│   ├── final_results/         # Bilimsel sonuç CSV'leri ve figürler
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── cross_validation.py
│   ├── hyperparameter_tuning.py
│   ├── error_analysis.py
│   ├── robust_evaluation.py
│   ├── final_model.py
│   ├── feature_engineering.py
│   ├── final_random_forest_model.py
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

Önerilen yerel Windows masaüstü uygulamasını proje ana klasöründe başlatın:

```powershell
python -m desktop.main
```

Uygulama tarayıcı, localhost veya web sunucusu kullanmaz. Model artifact'ı,
veri seti, deney sonuçları ve SVG kaynakları proje içinden yüklenir.

Korunan Streamlit uygulamasını başlatmak için:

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

Masaüstü arayüz testleri (ekransız CI oturumu için):

```powershell
$env:QT_QPA_PLATFORM = "offscreen"
$env:MPLBACKEND = "QtAgg"
python -m unittest desktop.test_desktop -v
```

Tüm otomatik testleri birlikte çalıştırmak için:

```powershell
python -m unittest model.test_integration app.test_app desktop.test_desktop -v
```

Akademik grafikleri mevcut sonuç CSV'lerinden yeniden üretmek için:

```powershell
python model/generate_report_figures.py
```

Bu komut model eğitmez; yalnızca kayıtlı CSV sonuçlarını görselleştirir.

Nihai Random Forest + BKİ artifact'ını yeniden üretmek için:

```powershell
python -m model.final_random_forest_model
```

Bu komut 2.087 temiz kaydın tamamını kullanır. Tam veriyle fit edilen artifact
için bağımsız test başarısı hesaplanmaz; raporlanan %97,80 Accuracy ve %97,71
Macro F1 değerleri duplicate-aware nested CV iç doğrulama sonuçlarıdır.

## Windows EXE ve kurulum paketi

Dağıtım, başlangıç güvenilirliği ve hata ayıklama kolaylığı için PyInstaller
`onedir` biçiminde hazırlanır. Build bağımlılıklarını kurun:

```powershell
python -m pip install -r requirements-build.txt
```

Inno Setup 6 kurulu değilse resmi Windows Package Manager paketiyle kullanıcı
hesabına kurun:

```powershell
winget install --id JRSoftware.InnoSetup --exact --scope user
```

EXE klasörünü ve Türkçe kurulum paketini tek komutla üretin:

```powershell
powershell -ExecutionPolicy Bypass -File installer/build_windows.ps1
```

Oluşan çıktılar:

- `dist/LifeBalance AI/LifeBalance AI.exe`
- `release/LifeBalanceAI_Setup_v1.0.0.exe`

`LifeBalanceAI.spec`, yalnızca nihai RF+BKİ artifact'ını, yerel UCI CSV'sini,
uygulamada kullanılan iki sonuç CSV'sini ve yerel SVG/ICO kaynaklarını pakete
alır. Eski artifact'lar, Streamlit, test dosyaları ve geliştirme çıktıları
dağıtıma eklenmez. `build/`, `dist/` ve `release/` Git tarafından yok sayılır.

Paketin proje dışındaki bir klasörde otomatik smoke testi için:

```powershell
& "dist\LifeBalance AI\LifeBalance AI.exe" --package-smoke-test "$env:TEMP\lifebalance_smoke.json"
```

Bu gizli test modu normal kullanıcı arayüzünü değiştirmez; beş sayfanın,
grafik ve tabloların, yerel kaynakların ve örnek tahmin akışının paket içinde
çalıştığını doğrulayıp JSON raporu üretir.

## Bilimsel sınırlamalar

- Veri setinin yaklaşık %77'si sentetik olarak üretilmiştir.
- Veri seti genç yetişkinlerde yoğunlaşır ve tüm toplumu temsil etmez.
- Hedef sınıflar boy ve kilodan hesaplanan BKİ ile yakından ilişkilidir.
- BKİ'nin 17. özellik olarak eklenmesi hedefe çok yakın bir türetilmiş değişken
  sağlar; performans artışı klinik geçerlilik kanıtı değildir.
- Duplicate-aware nested CV, sızıntı riskini azaltır ancak harici doğrulama
  yerine geçmez.
- Daha önce kullanılan 423 kayıtlık holdout kümesinin sonuçları görülmüş
  olduğundan tamamen bağımsız test kanıtı olarak sunulmaz.
- Manuel kullanıcı profilleri davranış kontrolüdür; bilimsel doğruluk
  ölçümü değildir.
- Uygulama bir tıbbi teşhis aracı değildir.
