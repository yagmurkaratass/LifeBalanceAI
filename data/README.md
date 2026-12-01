# Yerel veri seti

`ObesityDataSet_raw_and_data_sinthetic.csv`, UCI Machine Learning Repository'deki
544 numaralı **Estimation of Obesity Levels Based on Eating Habits and Physical
Condition** veri setinin yerel kopyasıdır.

- Kaynak: https://archive.ics.uci.edu/dataset/544/estimation+of+obesity+levels+based+on+eating+habits+and+physical+condition
- DOI: https://doi.org/10.24432/C5H31Z
- Kayıt sayısı: 2.111
- Giriş özelliği: 16
- Hedef: `NObeyesdad` (7 sınıf)
- Lisans: Creative Commons Attribution 4.0 International (CC BY 4.0)

Yerel dosya uygulamanın, testlerin ve deney betiklerinin internet bağlantısı
olmadan veri setini okuyabilmesini sağlar. `model/data_loader.py` önce bu dosyayı
kullanır; dosya bulunmazsa `ucimlrepo` ile UCI 544 kaynağına bağlanır.

Atıf:

> Estimation of Obesity Levels Based On Eating Habits and Physical Condition
> [Dataset]. (2019). UCI Machine Learning Repository. DOI: 10.24432/C5H31Z.
