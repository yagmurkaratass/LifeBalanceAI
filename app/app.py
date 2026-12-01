# Streamlit arayüzü bu dosyada geliştirilecektir.
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Proje ana klasörünü ekle, böylece "model" klasörü bulunabilir
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from model.predict import get_model_metadata, predict_obesity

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
    st.dataframe(sutun_tablosu, width="stretch", hide_index=True)

    st.markdown("### Veri kalitesi bulguları")
    k1, k2, k3 = st.columns(3)
    k1.metric("Eksik değer", "0")
    k2.metric("Tekrar eden kayıt", "24")
    k3.metric("Kayıt sayısı", "2.111")

    st.markdown("### Obezite sınıflarının dağılımı")
    st.image("analysis/figures/01_sinif_dagilimi.png", width="stretch")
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
    st.image("analysis/figures/01_sinif_dagilimi.png", width="stretch")
    st.write(
        "Sınıflar 272 ile 351 kayıt arasındadır ve dengelidir. "
        "Gerçek toplumda böyle eşit dağılım beklenmez; bu verinin sentetik üretiminden kaynaklanır."
    )

    st.markdown("### 2. Yaş dağılımı")
    st.image("analysis/figures/02_yas_dagilimi.png", width="stretch")
    st.write(
        "Dağılım sağa çarpıktır. Kayıtların çoğu 18-26 yaş arasındadır, ortanca yaş 22,8'dir. "
        "Veri genç yetişkinleri temsil ettiği için sonuçlar tüm topluma genellenmemelidir."
    )

    st.markdown("### 3. Fiziksel aktivite (FAF) ve obezite sınıfı")
    st.image("analysis/figures/03_faf_obezite.png", width="stretch")
    st.write(
        "Obezite düzeyi arttıkça fiziksel aktivite azalma eğilimindedir; en düşük değer "
        "Obesity_Type_III sınıfındadır. Ancak sınıflar arasında büyük örtüşme vardır ve "
        "ilişki neden-sonuç olarak yorumlanamaz."
    )

    st.markdown("### 4. Sebze tüketimi (FCVC) ve obezite sınıfı")
    st.image("analysis/figures/04_fcvc_obezite.png", width="stretch")
    st.write(
        "Sebze tüketimi ile obezite arasında düzenli bir ilişki görülmemiştir. "
        "Obesity_Type_III sınıfında neredeyse tüm kayıtlar FCVC = 3 değerindedir; "
        "bu durum verinin sentetik yapısının izi olabilir."
    )

    st.markdown("### 5. Su tüketimi (CH2O) ve obezite sınıfı")
    st.image("analysis/figures/05_ch2o_obezite.png", width="stretch")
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
    st.write(
        "Aşağıdaki sonuçlar, tamamen aynı kayıtlar temizlendikten sonra grup duyarlı "
        "nested çapraz doğrulama ile elde edilen gerçek sonuçlardır."
    )

    sonuc_yolu = PROJECT_ROOT / "model" / "final_results" / "robust_nested_summary.csv"
    try:
        sonuclar = pd.read_csv(sonuc_yolu)
        deney_adlari = {
            "Duplicate-aware - all 16 features": "Boy/kilo dahil (16 özellik)",
            "Duplicate-aware - no Height/Weight": "Boy/kilo hariç (14 özellik)",
        }
        gorunum = sonuclar[
            [
                "Experiment", "Model", "Mean Accuracy", "Accuracy Std",
                "Mean Macro Precision", "Mean Macro Recall", "Mean Macro F1", "Macro F1 Std",
            ]
        ].copy()
        gorunum["Experiment"] = gorunum["Experiment"].map(deney_adlari)
        gorunum = gorunum.rename(
            columns={
                "Experiment": "Deney",
                "Model": "Model",
                "Mean Accuracy": "Accuracy (ortalama)",
                "Accuracy Std": "Accuracy (std)",
                "Mean Macro Precision": "Macro Precision",
                "Mean Macro Recall": "Macro Recall",
                "Mean Macro F1": "Macro F1 (ortalama)",
                "Macro F1 Std": "Macro F1 (std)",
            }
        )
        metrik_sutunlari = [sutun for sutun in gorunum.columns if sutun not in {"Deney", "Model"}]
        gorunum[metrik_sutunlari] = gorunum[metrik_sutunlari].round(4)

        st.markdown("### Duplicate-aware nested CV sonuçları")
        st.dataframe(gorunum, width="stretch", hide_index=True)

        grafik_verisi = sonuclar.copy()
        grafik_verisi["Deney"] = grafik_verisi["Experiment"].map(deney_adlari)
        g1, g2 = st.columns(2)
        with g1:
            st.markdown("#### Ortalama Accuracy")
            accuracy_grafik = grafik_verisi.pivot(
                index="Model", columns="Deney", values="Mean Accuracy"
            )
            st.bar_chart(accuracy_grafik, y_label="Accuracy", x_label="Model")
        with g2:
            st.markdown("#### Ortalama Macro F1")
            f1_grafik = grafik_verisi.pivot(
                index="Model", columns="Deney", values="Mean Macro F1"
            )
            st.bar_chart(f1_grafik, y_label="Macro F1", x_label="Model")

        en_iyi = sonuclar.loc[
            sonuclar["Experiment"].eq("Duplicate-aware - all 16 features"),
        ].sort_values("Mean Macro F1", ascending=False).iloc[0]
        st.success(
            f"16 özellikli deneyde en yüksek ortalama Macro F1: "
            f"{en_iyi['Model']} (%{en_iyi['Mean Macro F1'] * 100:.2f})."
        )
    except (FileNotFoundError, KeyError, pd.errors.ParserError) as hata:
        st.error("Model karşılaştırma sonuçları okunamadı.")
        st.code(str(hata))

    st.warning(
        "Obezite sınıfları boy ve kilodan hesaplanan BKİ ile yakından ilişkili olduğu için, "
        "boy ve kilo kullanılan modelin yüksek doğruluğu tek başına başarı sayılmamalıdır. "
        "Bu değerler iç doğrulama sonucudur; harici klinik doğrulama değildir. Veri setinin "
        "büyük bölümü sentetiktir."
    )

# ---------- OBEZİTE DÜZEYİ TAHMİNİ ----------
elif sayfa == "Obezite Düzeyi Tahmini":
    st.title("Obezite Düzeyi Tahmini")
    st.warning(
        "Bu ekran bir tıbbi teşhis aracı değildir. Sonuçlar yalnızca ders projesi "
        "kapsamındaki makine öğrenmesi çalışmasını göstermek içindir."
    )
    
    try:
        metadata = get_model_metadata()
    except Exception as hata:
        st.error("Nihai model bilgileri yüklenemedi. Tahmin ekranı kullanılamıyor.")
        st.code(str(hata))
        st.stop()

    st.caption(
        f"Kullanılan nihai uygulama modeli: **{metadata['model_name']}**. "
        "Model boy ve kilo dahil 16 giriş özelliğini kullanır."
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

    secenekler = metadata["categorical_options"]
    sinirlar = metadata["numeric_bounds"]

    st.markdown("### Kişisel bilgiler")
    k1, k2, k3, k4 = st.columns(4)
    cinsiyet = k1.selectbox(
        "Cinsiyet", secenekler["Gender"], format_func=lambda x: CINSIYET.get(x, x), key="gender"
    )
    yas = k2.number_input(
        "Yaş", value=22, step=1, key="age",
        help=f"Temiz eğitim aralığı: {sinirlar['Age']['min']:g}–{sinirlar['Age']['max']:g}",
    )
    boy = k3.number_input(
        "Boy (metre)", value=1.70, step=0.01, key="height",
        help=f"Temiz eğitim aralığı: {sinirlar['Height']['min']:g}–{sinirlar['Height']['max']:g}",
    )
    kilo = k4.number_input(
        "Kilo (kg)", value=70.0, step=0.5, key="weight",
        help=f"Temiz eğitim aralığı: {sinirlar['Weight']['min']:g}–{sinirlar['Weight']['max']:g}",
    )

    st.markdown("### Beslenme alışkanlıkları")
    b1, b2, b3 = st.columns(3)
    aile = b1.selectbox(
        "Ailede fazla kilo öyküsü", secenekler["family_history_with_overweight"],
        format_func=lambda x: EVET_HAYIR.get(x, x), key="family_history"
    )
    favc = b2.selectbox(
        "Yüksek kalorili yiyecekleri sık tüketme", secenekler["FAVC"],
        format_func=lambda x: EVET_HAYIR.get(x, x), key="favc"
    )
    caec = b3.selectbox(
        "Öğün arası atıştırma", secenekler["CAEC"],
        format_func=lambda x: SIKLIK.get(x, x), key="caec"
    )
    b4, b5, b6 = st.columns(3)
    fcvc = b4.slider(
        "Sebze tüketme sıklığı (1 = hiç, 3 = her öğünde)",
        float(sinirlar["FCVC"]["min"]), float(sinirlar["FCVC"]["max"]), 2.0, 0.5, key="fcvc"
    )
    ncp = b5.slider(
        "Günlük ana öğün sayısı", float(sinirlar["NCP"]["min"]),
        float(sinirlar["NCP"]["max"]), 3.0, 0.5, key="ncp"
    )
    ch2o = b6.slider(
        "Günlük su tüketimi (1 = az, 3 = çok)", float(sinirlar["CH2O"]["min"]),
        float(sinirlar["CH2O"]["max"]), 2.0, 0.5, key="ch2o"
    )

    st.markdown("### Yaşam tarzı")
    y1, y2, y3 = st.columns(3)
    faf = y1.slider(
        "Fiziksel aktivite (0 = hiç, 3 = çok sık)", float(sinirlar["FAF"]["min"]),
        float(sinirlar["FAF"]["max"]), 1.0, 0.5, key="faf"
    )
    tue = y2.slider(
        "Teknoloji cihazı kullanımı (0 = az, 2 = çok)", float(sinirlar["TUE"]["min"]),
        float(sinirlar["TUE"]["max"]), 1.0, 0.5, key="tue"
    )
    mtrans = y3.selectbox(
        "Ulaşım türü", secenekler["MTRANS"],
        format_func=lambda x: ULASIM.get(x, x), key="mtrans"
    )
    y4, y5, y6 = st.columns(3)
    smoke = y4.selectbox(
        "Sigara kullanımı", secenekler["SMOKE"],
        format_func=lambda x: EVET_HAYIR.get(x, x), key="smoke"
    )
    scc = y5.selectbox(
        "Kalori takibi yapma", secenekler["SCC"],
        format_func=lambda x: EVET_HAYIR.get(x, x), key="scc"
    )
    calc = y6.selectbox(
        "Alkol tüketimi", secenekler["CALC"],
        format_func=lambda x: SIKLIK.get(x, x), key="calc"
    )

    SINIF_TR = {
        "Insufficient_Weight": "Yetersiz kilo",
        "Normal_Weight": "Normal kilo",
        "Overweight_Level_I": "Fazla kilolu (Seviye I)",
        "Overweight_Level_II": "Fazla kilolu (Seviye II)",
        "Obesity_Type_I": "Obezite Tip I",
        "Obesity_Type_II": "Obezite Tip II",
        "Obesity_Type_III": "Obezite Tip III",
    }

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
    girdi_imzasi = tuple(girdi[alan] for alan in metadata["feature_names"])

    alan_etiketleri = {
        "Age": "Yaş", "Height": "Boy", "Weight": "Kilo", "FCVC": "Sebze tüketimi",
        "NCP": "Ana öğün sayısı", "CH2O": "Su tüketimi",
        "FAF": "Fiziksel aktivite", "TUE": "Teknoloji kullanımı",
    }
    sinir_hatalari = []
    for alan, limit in sinirlar.items():
        deger = float(girdi[alan])
        if deger < float(limit["min"]) or deger > float(limit["max"]):
            sinir_hatalari.append(
                f"{alan_etiketleri[alan]} {limit['min']:g} ile {limit['max']:g} arasında olmalıdır "
                f"(girilen: {deger:g})."
            )

    if sinir_hatalari:
        st.error("Geçersiz giriş: " + " ".join(sinir_hatalari))

    if not sinir_hatalari:
        bki = kilo / (boy ** 2)
        st.metric("Hesaplanan BKİ (referans)", f"{bki:.1f}")
        if yas >= 18:
            if bki < 18.5:
                bki_aciklamasi = "düşük kilolu"
            elif bki < 25:
                bki_aciklamasi = "normal aralık"
            elif bki < 30:
                bki_aciklamasi = "fazla kilolu"
            else:
                bki_aciklamasi = "obezite aralığı"
            st.caption(
                f"Yetişkin BKİ referansına göre: {bki_aciklamasi}. Bu bilgi model tahmininden "
                "ayrıdır ve model sonucunu değiştirmez."
            )
        else:
            st.caption(
                "18 yaş altında yetişkin BKİ sınıflandırması uygulanmaz. "
                "BKİ yalnızca sayısal referans olarak gösterilir."
            )

    if st.session_state.get("prediction_signature") != girdi_imzasi:
        st.session_state.pop("prediction_result", None)
        st.session_state.pop("prediction_signature", None)

    if st.button("Tahmin Et", type="primary", disabled=bool(sinir_hatalari)):
        st.session_state.pop("prediction_result", None)
        st.session_state.pop("prediction_signature", None)
        try:
            sonuc = predict_obesity(girdi)
            st.session_state["prediction_result"] = sonuc
            st.session_state["prediction_signature"] = girdi_imzasi
        except (TypeError, ValueError) as hata:
            st.error(f"Girdi doğrulanamadı: {hata}")
        except (FileNotFoundError, OSError) as hata:
            st.error(f"Model dosyası yüklenemedi: {hata}")
        except Exception as hata:
            st.error(f"Beklenmeyen bir tahmin hatası oluştu: {hata}")

    if st.session_state.get("prediction_signature") == girdi_imzasi:
        sonuc = st.session_state.get("prediction_result")
        if sonuc is not None:
            st.success(f"Modelin tahmini: **{SINIF_TR.get(sonuc, sonuc)}**")
            st.caption(
                "Bu sonuç bir tıbbi teşhis değildir. Veri büyük oranda sentetiktir ve "
                "sınıflar boy ile kilodan hesaplanan BKİ ile yakından ilişkilidir."
            )

 
# ---------- DİĞER SAYFALAR (şimdilik boş) ----------

else:
    st.title(sayfa)
    st.write("Bu sayfa henüz hazırlanmadı.")




