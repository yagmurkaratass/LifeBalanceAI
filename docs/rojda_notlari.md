# Rojda'nın Analiz Notları

## 1. Veri Seti Genel Bilgisi
- Kaynak: UCI Machine Learning Repository, Estimation of Obesity Levels (id=544)
- Kayıt sayısı: 2111
- Sütun sayısı: 17 (16 giriş özelliği + 1 hedef sütun: NObeyesdad)
- Sayısal sütunlar: Age, Height, Weight, FCVC, NCP, CH2O, FAF, TUE
- Kategorik sütunlar: Gender, family_history_with_overweight, FAVC, CAEC, SMOKE, SCC, CALC, MTRANS, NObeyesdad

## 2. Veri Kalitesi Bulguları
- Eksik değer: yok (toplam 0)
- Tekrar eden kayıt: 24 (yaklaşık %1,1). Silme kararı Yağmur'un model/veri hazırlama aşamasına aittir.
- Sınıf dağılımı dengeli: en büyük sınıf Obesity_Type_I (351 kayıt, %16,63), en küçük sınıf Insufficient_Weight (272 kayıt, %12,88). Dengeli dağılım verinin büyük kısmının sentetik üretilmesiyle uyumludur.

## 3. Aykırı Değerler (IQR yöntemi)
- Age: 168 aykırı değer (üst sınır 35,08). Veri genç ağırlıklıdır (ortanca 22,78), maksimum 61.
- Height: 1 aykırı değer
- Weight: 1 aykırı değer
- Hiçbir kayıt silinmemiştir.

## 4. Anket Sütunlarında Ondalıklı Değerler
- FCVC %39,1, NCP %30,3, CH2O %61,1, FAF %57,2, TUE %54,6 oranında tam sayı olmayan değer içerir.
- Anket cevapları normalde tam sayı olduğundan bu durum sentetik veri üretiminin izidir.
- Bu sütunlar grafiklerde sürekli sayısal değişken gibi ele alınacaktır.

## 5. Sınırlamalar
- Kayıtların yaklaşık %77'si sentetik üretilmiştir.
- Obezite sınıfları boy ve kilodan hesaplanan BKİ ile yakından ilişkilidir.
- Uygulama tıbbi teşhis aracı değildir.



## 6. Grafik Yorumları

### Grafik 1: Obezite Sınıflarının Dağılımı (01_sinif_dagilimi.png)
- Sınıflar 272 ile 351 kayıt arasında değişir; hiçbir sınıf baskın değildir, dağılım dengelidir.
- Gerçek toplumda sınıfların bu kadar eşit olması beklenmez. Bu durum verinin büyük kısmının sentetik üretilmesinden kaynaklanır.

### Grafik 2: Yaş Dağılımı (02_yas_dagilimi.png)
- Yaş dağılımı sağa çarpıktır. Kayıtların çoğu 18-26 yaş arasındadır, ortanca yaş 22,8'dir.
- 35 yaş üstünde uzun ve alçak bir kuyruk vardır (168 aykırı değer adayı).
- Veri genç yetişkinleri temsil ettiği için sonuçlar tüm topluma genellenmemelidir.



### Grafik 3: Fiziksel Aktivite (FAF) ve Obezite Sınıfı (03_faf_obezite.png)
- Sınıf bazında ortalama FAF: Insufficient_Weight 1,25; Normal_Weight 1,25; Overweight_Level_I 1,06; Overweight_Level_II 0,96; Obesity_Type_I 0,99; Obesity_Type_II 0,97; Obesity_Type_III 0,66.
- Genel eğilim: obezite düzeyi arttıkça fiziksel aktivite azalma eğilimindedir; en düşük değer Obesity_Type_III sınıfındadır (ortanca yaklaşık 0,2).
- Düşüş düzenli değildir ve sınıflar arasında büyük örtüşme vardır; fiziksel aktivite tek başına obezite düzeyini belirlemez.
- Bu ilişki neden-sonuç olarak yorumlanamaz; veri büyük oranda sentetiktir.

