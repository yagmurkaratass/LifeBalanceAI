# Streamlit arayüzü bu dosyada geliştirilecektir.
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Proje ana klasörünü ekle, böylece "model" klasörü bulunabilir
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from model.predict import assess_profile_support, get_model_metadata, predict_obesity

st.set_page_config(
    page_title="LifeBalance AI | Sağlık Analizi",
    page_icon="⚕",
    layout="wide",
    initial_sidebar_state="expanded",
)


def load_styles() -> None:
    """Yerel tasarım dosyasını çevrimdışı olarak uygula."""
    css_path = Path(__file__).with_name("styles.css")
    st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def brand_logo() -> str:
    """Sağlık ve veri temasını birleştiren bağımsız SVG logo."""
    return """
    <div class="lb-brand" aria-label="LifeBalance AI">
      <svg viewBox="0 0 48 48" role="img" aria-label="LifeBalance AI logosu">
        <rect x="1" y="1" width="46" height="46" rx="14" fill="#287D68"/>
        <path d="M24 37C15.2 31.8 10 25.8 10 19.5 10 14.8 13.2 12 17.2 12c3 0 5.3 1.7 6.8 4 1.5-2.3 3.8-4 6.8-4 4 0 7.2 2.8 7.2 7.5 0 6.3-5.2 12.3-14 17.5Z" fill="#F3F8F5"/>
        <path d="M14.5 24h5l2-5 4.2 10 2.4-5H34" fill="none" stroke="#287D68" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
        <circle cx="34.5" cy="14" r="3.3" fill="#A8D5BA" stroke="#287D68" stroke-width="1.2"/>
      </svg>
      <div><div class="lb-brand-name">LifeBalance AI</div><div class="lb-brand-note">Sağlık verisi · Makine öğrenmesi</div></div>
    </div>
    """


def page_intro(kicker: str, title: str, description: str) -> None:
    st.markdown(
        f'<div class="lb-kicker">{kicker}</div><h1>{title}</h1>'
        f'<p class="lb-muted">{description}</p>',
        unsafe_allow_html=True,
    )


load_styles()


# ---------- SOL MENÜ ----------
st.sidebar.markdown(brand_logo(), unsafe_allow_html=True)
SAYFA_SIMGELERI = {
    "Ana Sayfa": "⌂",
    "Veri Seti Bilgileri": "▤",
    "Veri Analizi ve Grafikler": "⌁",
    "Model Karşılaştırma": "◫",
    "Obezite Düzeyi Tahmini": "◎",
}
sayfa = st.sidebar.radio(
    "Gezinme",
    [
        "Ana Sayfa",
        "Veri Seti Bilgileri",
        "Veri Analizi ve Grafikler",
        "Model Karşılaştırma",
        "Obezite Düzeyi Tahmini",
    ],
    format_func=lambda secim: f"{SAYFA_SIMGELERI[secim]}  {secim}",
)
st.sidebar.markdown(
    '<div class="lb-sidebar-foot">Bilimsel değerlendirme paneli<br>Çevrimdışı çalışmaya uygundur.</div>',
    unsafe_allow_html=True,
)

# ---------- ANA SAYFA ----------
if sayfa == "Ana Sayfa":
    st.markdown(
        """
        <section class="lb-hero">
          <div class="lb-eyebrow">Sağlık verisi · Makine öğrenmesi</div>
          <h1>LifeBalance AI</h1>
          <p>Beslenme ve yaşam alışkanlıklarının makine öğrenmesiyle analizi.</p>
        </section>
        <div class="lb-stat-grid">
          <div class="lb-stat"><div class="lb-stat-value">2.111</div><div class="lb-stat-label">Orijinal kayıt</div></div>
          <div class="lb-stat"><div class="lb-stat-value">16</div><div class="lb-stat-label">Giriş özelliği</div></div>
          <div class="lb-stat"><div class="lb-stat-value">7</div><div class="lb-stat-label">Hedef sınıf</div></div>
          <div class="lb-stat"><div class="lb-stat-value">%97,80</div><div class="lb-stat-label">BKİ dahil nested CV doğruluğu</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="lb-section-card">
          <div class="lb-kicker">Projenin amacı</div>
          <h3>Yaşam alışkanlıklarını veriye dayalı incelemek</h3>
          <p>Bu uygulama; beslenme alışkanlıkları, fiziksel aktivite ve kişisel özelliklerin
          obezite düzeyleriyle ilişkisini inceler. UCI Machine Learning Repository'deki açık
          veri seti üzerinde sınıflandırma modelleri karşılaştırılmıştır.</p>
          <div class="lb-clean-note"><strong>2.087 temiz kayıt</strong> · Yinelenen 24 kayıt,
          veri sızıntısını azaltmak amacıyla bilimsel değerlendirmeden önce kaldırılmıştır.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    amac, algoritmalar, sinirlar = st.columns(3)
    with amac:
        st.markdown("### Yaklaşım")
        st.write("Kişisel bilgiler, beslenme ve yaşam tarzı değişkenleri birlikte değerlendirilir.")
    with algoritmalar:
        st.markdown("### Algoritmalar")
        st.write("Logistic Regression, Decision Tree ve Random Forest aynı nested CV düzeninde karşılaştırılır.")
    with sinirlar:
        st.markdown("### Bilimsel sınırlar")
        st.write("Verinin yaklaşık %77'si sentetiktir; sonuçlar harici klinik doğrulama içermez.")

    st.info(
        "Önemli uyarı: Bu uygulama bir tıbbi teşhis aracı değildir. "
        "Yalnızca ders projesi kapsamında hazırlanmış bir makine öğrenmesi çalışmasıdır."
    )

    st.caption(
        "Obezite sınıfları boy ve kilodan hesaplanan BKİ ile yakından ilişkilidir. "
        "Bu nedenle başarı yalnızca doğruluk oranıyla yorumlanmamalıdır."
    )



# ---------- VERİ SETİ BİLGİLERİ ----------
elif sayfa == "Veri Seti Bilgileri":
    page_intro(
        "Veri kaynağı",
        "Veri Seti Bilgileri",
        "Modelin kullandığı değişkenler, veri kalitesi ve lisans bilgileri.",
    )
    st.markdown(
        "Kaynak: [UCI Machine Learning Repository — Estimation of Obesity Levels Based on "
        "Eating Habits and Physical Condition](https://archive.ics.uci.edu/dataset/544/"
        "estimation+of+obesity+levels+based+on+eating+habits+and+physical+condition) (id=544).  "
        "Lisans: **Creative Commons Attribution 4.0 International (CC BY 4.0)**."
    )

    ozellikler = {
        "Kişisel bilgiler": {
            "Gender": ("Cinsiyet", "Kategorik"),
            "Age": ("Yaş", "Sayısal"),
            "Height": ("Boy (metre)", "Sayısal"),
            "Weight": ("Kilo (kg)", "Sayısal"),
            "family_history_with_overweight": ("Ailede fazla kilo öyküsü", "Kategorik"),
        },
        "Beslenme alışkanlıkları": {
            "FAVC": ("Yüksek kalorili yiyecekleri sık tüketme", "Kategorik"),
            "FCVC": ("Sebze tüketme sıklığı", "Sayısal"),
            "NCP": ("Günlük ana öğün sayısı", "Sayısal"),
            "CAEC": ("Öğün arası atıştırma", "Kategorik"),
            "CH2O": ("Günlük su tüketimi", "Sayısal"),
            "CALC": ("Alkol tüketimi", "Kategorik"),
        },
        "Yaşam tarzı": {
            "SMOKE": ("Sigara kullanımı", "Kategorik"),
            "SCC": ("Kalori takibi yapma", "Kategorik"),
            "FAF": ("Fiziksel aktivite sıklığı", "Sayısal"),
            "TUE": ("Teknoloji cihazı kullanma süresi", "Sayısal"),
            "MTRANS": ("Ulaşım türü", "Kategorik"),
        },
    }
    st.markdown("### 16 giriş özelliği")
    for kategori, alanlar in ozellikler.items():
        with st.expander(kategori, expanded=True):
            st.dataframe(
                [
                    {"Sütun": sutun, "Anlamı": bilgi[0], "Tür": bilgi[1]}
                    for sutun, bilgi in alanlar.items()
                ],
                width="stretch",
                hide_index=True,
            )

    st.markdown("### Veri kalitesi bulguları")
    k1, k2, k3 = st.columns(3)
    k1.metric("Eksik değer", "0")
    k2.metric("Tekrar eden kayıt", "24")
    k3.metric("Kayıt sayısı", "2.111")

    with st.container(border=True):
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
    page_intro(
        "Keşifsel veri analizi",
        "Veri Analizi ve Grafikler",
        "Grafikler UCI veri setinden doğrudan hesaplanmıştır; sayısal içerikleri korunmuştur.",
    )

    analizler = [
        ("1. Obezite sınıflarının dağılımı", "analysis/figures/01_sinif_dagilimi.png",
         "Sınıflar 272 ile 351 kayıt arasındadır ve dengelidir. Gerçek toplumda böyle eşit "
         "dağılım beklenmez; bu verinin sentetik üretiminden kaynaklanır."),
        ("2. Yaş dağılımı", "analysis/figures/02_yas_dagilimi.png",
         "Dağılım sağa çarpıktır. Kayıtların çoğu 18-26 yaş arasındadır, ortanca yaş 22,8'dir. "
         "Veri genç yetişkinleri temsil ettiği için sonuçlar tüm topluma genellenmemelidir."),
        ("3. Fiziksel aktivite (FAF) ve obezite sınıfı", "analysis/figures/03_faf_obezite.png",
         "Obezite düzeyi arttıkça fiziksel aktivite azalma eğilimindedir; en düşük değer "
         "Obesity_Type_III sınıfındadır. Sınıflar arasında büyük örtüşme vardır ve ilişki "
         "neden-sonuç olarak yorumlanamaz."),
        ("4. Sebze tüketimi (FCVC) ve obezite sınıfı", "analysis/figures/04_fcvc_obezite.png",
         "Sebze tüketimi ile obezite arasında düzenli bir ilişki görülmemiştir. Obesity_Type_III "
         "sınıfında neredeyse tüm kayıtlar FCVC = 3 değerindedir; bu sentetik yapının izi olabilir."),
        ("5. Su tüketimi (CH2O) ve obezite sınıfı", "analysis/figures/05_ch2o_obezite.png",
         "Sınıflar arasındaki farklar küçüktür ve kutular büyük oranda örtüşür; su tüketimi ile "
         "obezite düzeyi arasında tutarlı bir ilişki görülmemiştir."),
    ]
    for baslik, gorsel, aciklama in analizler:
        with st.container(border=True):
            st.markdown(f"### {baslik}")
            st.image(gorsel, width="stretch")
            st.write(aciklama)

    st.warning(
        "Bu grafikler ilişki gösterir, neden-sonuç göstermez. "
        "Veri büyük oranda sentetiktir."
    )




# ---------- MODEL KARŞILAŞTIRMA ----------
elif sayfa == "Model Karşılaştırma":
    page_intro(
        "Bilimsel değerlendirme",
        "Model Karşılaştırma",
        "Aynı kayıtlar temizlendikten sonra grup duyarlı nested çapraz doğrulamayla elde edilen gerçek sonuçlar.",
    )

    sonuc_yolu = PROJECT_ROOT / "model" / "final_results" / "robust_nested_summary.csv"
    bki_sonuc_yolu = PROJECT_ROOT / "model" / "bmi_experiment_results" / "bmi_nested_summary.csv"
    try:
        temel_sonuclar = pd.read_csv(sonuc_yolu)
        bki_sonuclari = pd.read_csv(bki_sonuc_yolu)
        sonuclar = pd.concat([temel_sonuclar, bki_sonuclari], ignore_index=True, sort=False)
        deney_adlari = {
            "Duplicate-aware - all 16 features": "Boy/kilo dahil (16 özellik)",
            "Duplicate-aware - no Height/Weight": "Boy/kilo hariç (14 özellik)",
            "Duplicate-aware - all 16 features + BMI": "BKİ dahil (16 giriş, 17 iç özellik)",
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
        st.caption(
            "Accuracy genel doğruluğu; Macro Precision, Macro Recall ve Macro F1 ise yedi sınıfa "
            "eşit ağırlık vererek model dengesini gösterir."
        )
        st.dataframe(
            gorunum,
            width="stretch",
            hide_index=True,
            column_config={sutun: st.column_config.NumberColumn(format="%.4f") for sutun in metrik_sutunlari},
        )

        grafik_verisi = sonuclar.copy()
        grafik_verisi["Deney"] = grafik_verisi["Experiment"].map(deney_adlari)
        g1, g2 = st.columns(2)
        with g1:
            st.markdown("#### Üç deney · Accuracy")
            accuracy_grafik = grafik_verisi.pivot(
                index="Model", columns="Deney", values="Mean Accuracy"
            )
            st.bar_chart(accuracy_grafik, y_label="Accuracy", x_label="Model")
        with g2:
            st.markdown("#### Üç deney · Macro F1")
            f1_grafik = grafik_verisi.pivot(
                index="Model", columns="Deney", values="Mean Macro F1"
            )
            st.bar_chart(f1_grafik, y_label="Macro F1", x_label="Model")

        en_iyi = sonuclar.loc[
            sonuclar["Experiment"].eq("Duplicate-aware - all 16 features + BMI"),
        ].sort_values("Mean Macro F1", ascending=False).iloc[0]
        st.markdown("### Nihai model")
        m1, m2, m3 = st.columns(3)
        m1.metric("Model", "Random Forest")
        m2.metric("BKİ dahil Nested CV Accuracy", "%97,80")
        m3.metric("BKİ dahil Nested CV Macro F1", "%97,71")
        st.success(
            f"BKİ dahil deneyde en yüksek ortalama Macro F1: "
            f"{en_iyi['Model']} (%{en_iyi['Mean Macro F1'] * 100:.2f})."
        )
    except (FileNotFoundError, KeyError, pd.errors.ParserError) as hata:
        st.error("Model karşılaştırma sonuçları okunamadı.")
        st.code(str(hata))

    st.warning(
        "Obezite sınıfları boy ve kilodan hesaplanan BKİ ile yakından ilişkili olduğu için, "
        "BKİ özelliğini kullanan modelin yüksek doğruluğu tek başına klinik başarı sayılmamalıdır. "
        "Bu değerler iç doğrulama sonucudur; harici klinik doğrulama değildir. Veri setinin "
        "büyük bölümü sentetiktir."
    )

# ---------- OBEZİTE DÜZEYİ TAHMİNİ ----------
elif sayfa == "Obezite Düzeyi Tahmini":
    page_intro(
        "Model uygulaması",
        "Obezite Düzeyi Tahmini",
        "16 kullanıcı girdisinden BKİ'yi Pipeline içinde hesaplayan nihai Random Forest modelini inceleyin.",
    )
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
        "Kullanıcı 16 alan girer; BKİ model Pipeline'ı içinde 17. özellik olarak otomatik hesaplanır."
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
        "Cinsiyet", secenekler["Gender"], format_func=lambda x: CINSIYET.get(x, x), key="gender",
        help="Veri setindeki demografik değişkenlerden biridir."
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
        format_func=lambda x: EVET_HAYIR.get(x, x), key="family_history",
        help="Aile öyküsü, veri setindeki olası kalıtsal ve ortak yaşam etkilerini temsil eder."
    )
    favc = b2.selectbox(
        "Yüksek kalorili yiyecekleri sık tüketme", secenekler["FAVC"],
        format_func=lambda x: EVET_HAYIR.get(x, x), key="favc",
        help="Enerji yoğun yiyecek tüketim alışkanlığını temsil eder."
    )
    caec = b3.selectbox(
        "Öğün arası atıştırma", secenekler["CAEC"],
        format_func=lambda x: SIKLIK.get(x, x), key="caec",
        help="Ana öğünler dışındaki yeme sıklığını belirtir."
    )
    b4, b5, b6 = st.columns(3)
    fcvc = b4.slider(
        "Sebze tüketme sıklığı (1 = hiç, 3 = her öğünde)",
        float(sinirlar["FCVC"]["min"]), float(sinirlar["FCVC"]["max"]), 2.0, 0.5, key="fcvc",
        help="Sebze tüketiminin veri setindeki kodlanmış sıklık ölçüsüdür."
    )
    ncp = b5.slider(
        "Günlük ana öğün sayısı", float(sinirlar["NCP"]["min"]),
        float(sinirlar["NCP"]["max"]), 3.0, 0.5, key="ncp",
        help="Bir günde tüketilen ana öğün sayısını temsil eder."
    )
    ch2o = b6.slider(
        "Günlük su tüketimi (1 = az, 3 = çok)", float(sinirlar["CH2O"]["min"]),
        float(sinirlar["CH2O"]["max"]), 2.0, 0.5, key="ch2o",
        help="Günlük su tüketiminin veri setindeki göreli ölçeğidir."
    )

    st.markdown("### Yaşam tarzı")
    y1, y2, y3 = st.columns(3)
    faf = y1.slider(
        "Fiziksel aktivite (0 = hiç, 3 = çok sık)", float(sinirlar["FAF"]["min"]),
        float(sinirlar["FAF"]["max"]), 1.0, 0.5, key="faf",
        help="Haftalık fiziksel aktivite sıklığını temsil eden kodlanmış ölçüdür."
    )
    tue = y2.slider(
        "Teknoloji cihazı kullanımı (0 = az, 2 = çok)", float(sinirlar["TUE"]["min"]),
        float(sinirlar["TUE"]["max"]), 1.0, 0.5, key="tue",
        help="Ekran başında geçirilen sürenin hareketsiz yaşamla ilişkisini temsil eden göreli ölçüdür."
    )
    mtrans = y3.selectbox(
        "Ulaşım türü", secenekler["MTRANS"],
        format_func=lambda x: ULASIM.get(x, x), key="mtrans",
        help="Günlük ulaşım biçimi, hareketlilik düzeyi hakkında dolaylı bilgi sağlar."
    )
    y4, y5, y6 = st.columns(3)
    smoke = y4.selectbox(
        "Sigara kullanımı", secenekler["SMOKE"],
        format_func=lambda x: EVET_HAYIR.get(x, x), key="smoke",
        help="Veri setinde yer alan yaşam tarzı değişkenidir."
    )
    scc = y5.selectbox(
        "Kalori takibi yapma", secenekler["SCC"],
        format_func=lambda x: EVET_HAYIR.get(x, x), key="scc",
        help="Günlük kalori tüketimini izleme alışkanlığını belirtir."
    )
    calc = y6.selectbox(
        "Alkol tüketimi", secenekler["CALC"],
        format_func=lambda x: SIKLIK.get(x, x), key="calc",
        help="Alkol tüketiminin sıklığını temsil eder."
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
        st.markdown("#### BKİ referansı")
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

        try:
            destek = assess_profile_support(girdi)
            if destek["status"] == "far":
                st.warning(
                    "Bu giriş kombinasyonu temiz eğitim verisinin ortak dağılımından uzaktır. "
                    "Model sonucu daha temkinli yorumlanmalıdır. Bu bilgi tahmini değiştirmez."
                )
            elif destek["status"] == "unusual":
                st.info(
                    "Bu giriş kombinasyonu eğitim verisinde görece az temsil edilmektedir. "
                    "Bu bilgi yalnızca dağılım desteği açıklamasıdır ve tahmini değiştirmez."
                )
        except (TypeError, ValueError, KeyError):
            st.caption("Dağılım desteği bilgisi bu profil için hesaplanamadı; tahmin etkilenmez.")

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
            st.markdown('<div class="lb-result"></div>', unsafe_allow_html=True)
            st.success(f"Modelin tahmini: **{SINIF_TR.get(sonuc, sonuc)}**")
            st.caption(
                "Bu tarafsız model çıktısı bir tıbbi teşhis değildir. BKİ referansı model "
                "tahmininden ayrıdır; yöntemleri farklı olduğu için iki sonuç birbirinden farklı olabilir. "
                "Veri büyük oranda sentetiktir."
            )

 
# ---------- DİĞER SAYFALAR (şimdilik boş) ----------

else:
    st.title(sayfa)
    st.write("Bu sayfa henüz hazırlanmadı.")




