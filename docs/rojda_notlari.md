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



### Grafik 4: Sebze Tüketimi (FCVC) ve Obezite Sınıfı (04_fcvc_obezite.png)
- Sınıf bazında ortalama FCVC: Insufficient_Weight 2,48; Normal_Weight 2,33; Overweight_Level_I 2,26; Overweight_Level_II 2,26; Obesity_Type_I 2,19; Obesity_Type_II 2,39; Obesity_Type_III 3,00.
- Sebze tüketimi ile obezite düzeyi arasında düzenli (tek yönlü) bir ilişki görülmemiştir; Obesity_Type_I'e kadar hafif düşüş, sonra yükseliş vardır.
- Obesity_Type_III sınıfında kayıtların neredeyse tamamı FCVC = 3 değerini almıştır (kutu oluşmamıştır). Gerçek bir toplumda beklenmeyen bu durum, verinin sentetik üretiminin izi olabilir.
- Obesity_Type_I sınıfında düşük sebze tüketimi bildiren uç değerler vardır.


### Grafik 5: Su Tüketimi (CH2O) ve Obezite Sınıfı (05_ch2o_obezite.png)
- Sınıf bazında ortalama CH2O: Insufficient_Weight 1,87; Normal_Weight 1,85; Overweight_Level_I 2,06; Overweight_Level_II 2,03; Obesity_Type_I 2,11; Obesity_Type_II 1,88; Obesity_Type_III 2,21.
- Sınıflar arasındaki farklar küçüktür (1,85 ile 2,21 arası) ve su tüketimi ile obezite düzeyi arasında tutarlı bir ilişki görülmemiştir.
- Kutular büyük oranda örtüşmektedir; su tüketimi tek başına obezite sınıfını ayırt etmemektedir. Obesity_Type_III sınıfında ortanca yaklaşık 2,4 ile en yüksektir.
- Bu durum neden-sonuç olarak yorumlanamaz; veri büyük oranda sentetiktir.



## 7. Streamlit Arayüzü

Arayüz Streamlit ile geliştirilmiş olup `app/app.py` dosyasındadır. Sol menüde beş sayfa bulunur:

- **Ana Sayfa:** Proje tanıtımı, veri seti özeti (2.111 kayıt, 16 giriş özelliği, 7 sınıf), tıbbi teşhis aracı olmadığına dair uyarı ve bilimsel sınırlamalar.
- **Veri Seti Bilgileri:** Sütunların anlamları ve türleri, veri kalitesi bulguları (0 eksik değer, 24 tekrar eden kayıt), sınıf dağılımı grafiği ve anket sütunlarındaki ondalıklı değerlere dair uyarı.
- **Veri Analizi ve Grafikler:** Beş grafik ve her birinin yorumu. Grafikler `analysis/figures/` klasöründeki hazır görsellerden gösterilir, veri sayfada yeniden çizilmez.
- **Model Karşılaştırma:** Model sonuçları henüz hazır olmadığı için yalnızca bilgilendirme metni vardır; hiçbir doğruluk değeri uydurulmamıştır.
- **Obezite Düzeyi Tahmini:** Kullanıcı giriş formu hazırdır. Model bağlanana kadar tahmin üretilmez, sahte sonuç gösterilmez.

### Tasarım kararları
- Form seçenekleri ekranda Türkçe görünür, arka planda modelin beklediği veri seti değerleri (ör. yes, Female, Public_Transportation) korunur. Bunun için `format_func` kullanılmıştır.
- Her tahmin ve model sayfasında uygulamanın tıbbi teşhis aracı olmadığı belirtilmiştir.
- Model bağlantısı, model GitHub'a eklendikten sonra yapılacaktır.s