# Streamlit arayüzü bu dosyada geliştirilecektir.
import sys
from pathlib import Path

import streamlit as st

# Proje ana klasörünü ekle, böylece "model" klasörü bulunabilir
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

st.set_page_config(page_title="LifeBalance AI", layout="wide")


# ---------- SOL MENÜ ----------
st.sidebar.title("LifeBalance AI")
sayfa = st.sidebar.radio(
    "Sayfalar",
    [
        "Ana Sayfa",
        "Veri Seti Bilgileri",
        "Veri Analizi ve Grafikler",
        "Model Karşılaştırma",
        "Obezite Düzeyi Tahmini",
    ],
)

# ---------- ANA SAYFA ----------
if sayfa == "Ana Sayfa":
    st.title("LifeBalance AI")
    st.subheader("Yaşam alışkanlıklarının obezite düzeyi sınıflandırmasına etkisinin makine öğrenmesiyle incelenmesi")

    st.write(
        "Bu uygulama, beslenme alışkanlıkları, fiziksel aktivite düzeyi ve kişisel "
        "özelliklerin obezite düzeyleriyle ilişkisini incelemek amacıyla hazırlanmıştır. "
        "Çalışmada UCI Machine Learning Repository'de bulunan açık bir veri seti kullanılmıştır."
    )

    st.info(
        "Önemli uyarı: Bu uygulama bir tıbbi teşhis aracı değildir. "
        "Yalnızca ders projesi kapsamında hazırlanmış bir makine öğrenmesi çalışmasıdır."
    )

    st.markdown("### Veri seti bir bakışta")
    sutun1, sutun2, sutun3 = st.columns(3)
    sutun1.metric("Kayıt sayısı", "2.111")
    sutun2.metric("Giriş özelliği", "16")
    sutun3.metric("Obezite sınıfı", "7")

    st.markdown("### Bilimsel sınırlamalar")
    st.write(
        "- Veri setindeki kayıtların yaklaşık %77'si sentetik olarak üretilmiştir.\n"
        "- Obezite sınıfları, boy ve kilodan hesaplanan beden kitle indeksi (BKİ) ile yakından ilişkilidir.\n"
        "- Bu nedenle model başarısı yalnızca doğruluk oranıyla değerlendirilmemektedir."
    )



# ---------- VERİ SETİ BİLGİLERİ ----------
elif sayfa == "Veri Seti Bilgileri":
    st.title("Veri Seti Bilgileri")
    st.write(
        "Kaynak: UCI Machine Learning Repository, "
        "*Estimation of Obesity Levels Based on Eating Habits and Physical Condition* (id=544)."
    )

    st.markdown("### Sütunlar ve anlamları")
    sutun_tablosu = {
        "Sütun": [
            "Gender", "Age", "Height", "Weight", "family_history_with_overweight",
            "FAVC", "FCVC", "NCP", "CAEC", "SMOKE", "CH2O", "SCC", "FAF", "TUE",
            "CALC", "MTRANS", "NObeyesdad",
        ],
        "Anlamı": [
            "Cinsiyet", "Yaş", "Boy (metre)", "Kilo (kg)", "Ailede fazla kilo öyküsü",
            "Yüksek kalorili yiyecekleri sık tüketme", "Sebze tüketme sıklığı",
            "Günlük ana öğün sayısı", "Öğün arası atıştırma", "Sigara kullanımı",
            "Günlük su tüketimi", "Kalori takibi yapma", "Fiziksel aktivite sıklığı",
            "Teknoloji cihazı kullanma süresi", "Alkol tüketimi", "Ulaşım türü",
            "Hedef: obezite düzeyi (7 sınıf)",
        ],
        "Tür": [
            "Kategorik", "Sayısal", "Sayısal", "Sayısal", "Kategorik",
            "Kategorik", "Sayısal", "Sayısal", "Kategorik", "Kategorik",
            "Sayısal", "Kategorik", "Sayısal", "Sayısal",
            "Kategorik", "Kategorik", "Kategorik (hedef)",
        ],
    }
    st.dataframe(sutun_tablosu, use_container_width=True, hide_index=True)

    st.markdown("### Veri kalitesi bulguları")
    k1, k2, k3 = st.columns(3)
    k1.metric("Eksik değer", "0")
    k2.metric("Tekrar eden kayıt", "24")
    k3.metric("Kayıt sayısı", "2.111")

    st.markdown("### Obezite sınıflarının dağılımı")
    st.image("analysis/figures/01_sinif_dagilimi.png", use_container_width=True)
    st.write(
        "Sınıflar 272 ile 351 kayıt arasında değişir ve dengelidir. "
        "Gerçek toplumda sınıfların bu kadar eşit olması beklenmez; "
        "bu durum verinin büyük kısmının sentetik üretilmesinden kaynaklanır."
    )

    st.warning(
        "Anket sütunlarının (FCVC, NCP, CH2O, FAF, TUE) %30 ile %61'i tam sayı değildir. "
        "Bu, sentetik veri üretiminin izidir."
    )



# ---------- VERİ ANALİZİ VE GRAFİKLER ----------
elif sayfa == "Veri Analizi ve Grafikler":
    st.title("Veri Analizi ve Grafikler")
    st.write(
        "Aşağıdaki grafikler UCI veri setinden doğrudan hesaplanmıştır. "
        "Hiçbir değer uydurulmamıştır."
    )

    st.markdown("### 1. Obezite sınıflarının dağılımı")
    st.image("analysis/figures/01_sinif_dagilimi.png", use_container_width=True)
    st.write(
        "Sınıflar 272 ile 351 kayıt arasındadır ve dengelidir. "
        "Gerçek toplumda böyle eşit dağılım beklenmez; bu verinin sentetik üretiminden kaynaklanır."
    )

    st.markdown("### 2. Yaş dağılımı")
    st.image("analysis/figures/02_yas_dagilimi.png", use_container_width=True)
    st.write(
        "Dağılım sağa çarpıktır. Kayıtların çoğu 18-26 yaş arasındadır, ortanca yaş 22,8'dir. "
        "Veri genç yetişkinleri temsil ettiği için sonuçlar tüm topluma genellenmemelidir."
    )

    st.markdown("### 3. Fiziksel aktivite (FAF) ve obezite sınıfı")
    st.image("analysis/figures/03_faf_obezite.png", use_container_width=True)
    st.write(
        "Obezite düzeyi arttıkça fiziksel aktivite azalma eğilimindedir; en düşük değer "
        "Obesity_Type_III sınıfındadır. Ancak sınıflar arasında büyük örtüşme vardır ve "
        "ilişki neden-sonuç olarak yorumlanamaz."
    )

    st.markdown("### 4. Sebze tüketimi (FCVC) ve obezite sınıfı")
    st.image("analysis/figures/04_fcvc_obezite.png", use_container_width=True)
    st.write(
        "Sebze tüketimi ile obezite arasında düzenli bir ilişki görülmemiştir. "
        "Obesity_Type_III sınıfında neredeyse tüm kayıtlar FCVC = 3 değerindedir; "
        "bu durum verinin sentetik yapısının izi olabilir."
    )

    st.markdown("### 5. Su tüketimi (CH2O) ve obezite sınıfı")
    st.image("analysis/figures/05_ch2o_obezite.png", use_container_width=True)
    st.write(
        "Sınıflar arasındaki farklar küçüktür ve kutular büyük oranda örtüşür; "
        "su tüketimi ile obezite düzeyi arasında tutarlı bir ilişki görülmemiştir."
    )

    st.warning(
        "Bu grafikler ilişki gösterir, neden-sonuç göstermez. "
        "Veri büyük oranda sentetiktir."
    )




# ---------- MODEL KARŞILAŞTIRMA ----------
elif sayfa == "Model Karşılaştırma":
    st.title("Model Karşılaştırma")
    st.info(
        "Model sonuçları henüz hazır değildir. Modeller eğitilip sonuçlar "
        "GitHub'a eklendiğinde bu sayfada gösterilecektir."
    )

    st.markdown("### Bu sayfada gösterilecekler")
    st.write(
        "- Karşılaştırılacak modeller: Logistic Regression, Decision Tree, Random Forest\n"
        "- Ölçütler: doğruluk (accuracy), macro F1 ve confusion matrix\n"
        "- İki deney: boy ve kilo kullanılarak, boy ve kilo kullanılmadan"
    )

    st.warning(
        "Obezite sınıfları boy ve kilodan hesaplanan BKİ ile yakından ilişkili olduğu için, "
        "boy ve kilo kullanılan modelin yüksek doğruluğu tek başına başarı sayılmamalıdır."
    )

# ---------- OBEZİTE DÜZEYİ TAHMİNİ ----------
elif sayfa == "Obezite Düzeyi Tahmini":
    st.title("Obezite Düzeyi Tahmini")
    st.warning(
        "Bu ekran bir tıbbi teşhis aracı değildir. Sonuçlar yalnızca ders projesi "
        "kapsamındaki makine öğrenmesi çalışmasını göstermek içindir."
    )
    
    st.caption(
        "Kullanılan model, uygulama entegrasyonu için hazırlanmış bir adaydır; "
        "nihai bilimsel model değildir. Model boy ve kiloyu da kullanır."
    )


    # Ekranda Türkçe görünür, arka planda modelin beklediği İngilizce değer saklanır
    CINSIYET = {"Female": "Kadın", "Male": "Erkek"}
    EVET_HAYIR = {"yes": "Evet", "no": "Hayır"}
    SIKLIK = {"no": "Hiç", "Sometimes": "Bazen", "Frequently": "Sık sık", "Always": "Her zaman"}
    ULASIM = {
        "Public_Transportation": "Toplu taşıma",
        "Walking": "Yürüyerek",
        "Automobile": "Otomobil",
        "Motorbike": "Motosiklet",
        "Bike": "Bisiklet",
    }

    with st.form("tahmin_formu"):
        st.markdown("### Kişisel bilgiler")
        k1, k2, k3, k4 = st.columns(4)
        cinsiyet = k1.selectbox("Cinsiyet", list(CINSIYET), format_func=CINSIYET.get)
        yas = k2.number_input("Yaş", min_value=14, max_value=61, value=22)
        boy = k3.number_input("Boy (metre)", min_value=1.40, max_value=2.00, value=1.70, step=0.01)
        kilo = k4.number_input("Kilo (kg)", min_value=39.0, max_value=173.0, value=70.0, step=0.5)

        st.markdown("### Beslenme alışkanlıkları")
        b1, b2, b3 = st.columns(3)
        aile = b1.selectbox("Ailede fazla kilo öyküsü", list(EVET_HAYIR), format_func=EVET_HAYIR.get)
        favc = b2.selectbox("Yüksek kalorili yiyecekleri sık tüketme", list(EVET_HAYIR), format_func=EVET_HAYIR.get)
        caec = b3.selectbox("Öğün arası atıştırma", list(SIKLIK), format_func=SIKLIK.get)
        b4, b5, b6 = st.columns(3)
        fcvc = b4.slider("Sebze tüketme sıklığı (1 = hiç, 3 = her öğünde)", 1.0, 3.0, 2.0, 0.5)
        ncp = b5.slider("Günlük ana öğün sayısı", 1.0, 4.0, 3.0, 0.5)
        ch2o = b6.slider("Günlük su tüketimi (1 = az, 3 = çok)", 1.0, 3.0, 2.0, 0.5)

        st.markdown("### Yaşam tarzı")
        y1, y2, y3 = st.columns(3)
        faf = y1.slider("Fiziksel aktivite (0 = hiç, 3 = çok sık)", 0.0, 3.0, 1.0, 0.5)
        tue = y2.slider("Teknoloji cihazı kullanımı (0 = az, 2 = çok)", 0.0, 2.0, 1.0, 0.5)
        mtrans = y3.selectbox("Ulaşım türü", list(ULASIM), format_func=ULASIM.get)
        y4, y5, y6 = st.columns(3)
        smoke = y4.selectbox("Sigara kullanımı", list(EVET_HAYIR), index=1, format_func=EVET_HAYIR.get)
        scc = y5.selectbox("Kalori takibi yapma", list(EVET_HAYIR), index=1, format_func=EVET_HAYIR.get)
        calc = y6.selectbox("Alkol tüketimi", list(SIKLIK), format_func=SIKLIK.get)

        gonder = st.form_submit_button("Tahmin Et")

        

    SINIF_TR = {
        "Insufficient_Weight": "Yetersiz kilo",
        "Normal_Weight": "Normal kilo",
        "Overweight_Level_I": "Fazla kilolu (Seviye I)",
        "Overweight_Level_II": "Fazla kilolu (Seviye II)",
        "Obesity_Type_I": "Obezite Tip I",
        "Obesity_Type_II": "Obezite Tip II",
        "Obesity_Type_III": "Obezite Tip III",
    }

    if gonder:
        girdi = {
            "Gender": cinsiyet,
            "Age": yas,
            "Height": boy,
            "Weight": kilo,
            "family_history_with_overweight": aile,
            "FAVC": favc,
            "FCVC": fcvc,
            "NCP": ncp,
            "CAEC": caec,
            "SMOKE": smoke,
            "CH2O": ch2o,
            "SCC": scc,
            "FAF": faf,
            "TUE": tue,
            "CALC": calc,
            "MTRANS": mtrans,
        }
        try:
            from model.predict import predict_obesity

            sonuc = predict_obesity(girdi)
            st.success(f"Modelin tahmini: **{SINIF_TR.get(sonuc, sonuc)}**")
            st.caption(
                "Bu sonuç bir tıbbi teşhis değildir. Veri büyük oranda sentetiktir ve "
                "sınıflar boy ile kilodan hesaplanan BKİ ile yakından ilişkilidir."
            )
        except Exception as hata:
            st.error("Tahmin üretilemedi.")
            st.code(str(hata))

 
# ---------- DİĞER SAYFALAR (şimdilik boş) ----------

else:
    st.title(sayfa)
    st.write("Bu sayfa henüz hazırlanmadı.")




