import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Sistem Prediksi Harga Rumah - UAS", page_icon="🏠", layout="wide")

@st.cache_resource
def load_model():
    return joblib.load("model_house_price.pkl")

data_model = load_model()
pipeline = data_model["pipeline"]
default_vals = data_model["default_values"]
daftar_lokasi = data_model["neighborhoods"]
metrics = data_model["metrics"]

st.markdown(
    """
    <div style="background-color:#161b33; padding:20px; border-radius:12px; border:1px solid #2e365c; margin-bottom:20px;">
        <p style="color:#8da2fb; font-size:12px; font-weight:bold; margin:0;">CRISP-DM FASE 6: DEPLOYMENT STREAMLIT</p>
        <h2 style="color:white; margin:6px 0;">🏠 Sistem Cerdas Estimasi Harga Properti (Ames Housing)</h2>
        <p style="color:#cbd5e1; font-size:14px; margin:0;">Model dilatih di Google Colab menggunakan dataset Kaggle <code>train.csv</code> (Random Forest Pipeline)</p>
    </div>
    """,
    unsafe_allow_html=True
)

tab1, tab2, tab3 = st.tabs([
    "1. Testing Prediksi Individu (Real-Time)",
    "2. Batch Testing via Upload CSV",
    "3. Ringkasan Evaluasi Model"
])

with tab1:
    col1, col2 = st.columns([1.3, 1])
    with col1:
        st.subheader("Input Spesifikasi Rumah")
        c1, c2 = st.columns(2)
        with c1:
            in_qual = st.slider("Kualitas Bangunan (OverallQual 1-10)", 1, 10, 7)
            in_area = st.number_input("Luas Ruang Tinggal (GrLivArea - sq.ft)", 300, 5000, 1750, step=50)
            in_bsmt = st.number_input("Luas Basement (TotalBsmtSF - sq.ft)", 0, 3500, 1050, step=50)
            in_lot = st.number_input("Luas Tanah (LotArea - sq.ft)", 1000, 100000, 9500, step=250)
        with c2:
            in_neigh = st.selectbox("Lokasi Komplek (Neighborhood)", daftar_lokasi, index=daftar_lokasi.index("CollgCr") if "CollgCr" in daftar_lokasi else 0)
            in_year = st.number_input("Tahun Dibangun (YearBuilt)", 1880, 2025, 2005)
            in_garage = st.slider("Kapasitas Garasi (Mobil)", 0, 4, 2)
            in_bath = st.slider("Jumlah Kamar Mandi (FullBath)", 1, 4, 2)

    with col2:
        st.subheader("Hasil Prediksi Harga")
        payload = default_vals.copy()
        payload.update({
            "OverallQual": in_qual, "GrLivArea": in_area, "TotalBsmtSF": in_bsmt,
            "LotArea": in_lot, "Neighborhood": in_neigh, "YearBuilt": in_year,
            "GarageCars": in_garage, "FullBath": in_bath
        })
        pred_usd = np.expm1(pipeline.predict(pd.DataFrame([payload]))[0])
        batas_bawah = max(0, pred_usd - metrics["mae"])
        batas_atas = pred_usd + metrics["mae"]

        st.success(f"### 💰 Estimasi Harga: ${pred_usd:,.2f}")
        st.info(f"**Rentang Harga Wajar (± MAE):** `${batas_bawah:,.2f}` s/d `${batas_atas:,.2f}`")
        st.write(f"Properti di **{in_neigh}** (kualitas **{in_qual}/10**, luas **{in_area:,} sq.ft**) direkomendasikan dipasarkan pada rentang harga tersebut.")

with tab2:
    st.subheader("Pengujian Massal via Upload CSV")
    uploaded = st.file_uploader("Unggah file CSV properti (misal: test.csv atau sampel train.csv)", type=["csv"])
    if uploaded is not None:
        df_batch = pd.read_csv(uploaded)
        df_proc = df_batch.drop(columns=["Id", "SalePrice"], errors="ignore")
        df_batch["Estimasi_Harga_USD"] = np.round(np.expm1(pipeline.predict(df_proc)), 2)
        st.dataframe(df_batch.head(20), use_container_width=True)
        st.download_button("📥 Unduh Hasil Prediksi (.CSV)", df_batch.to_csv(index=False).encode("utf-8"), "hasil_prediksi.csv", "text/csv")
    else:
        st.info("Silakan unggah file CSV dataset properti untuk melihat hasil prediksi massal.")

with tab3:
    st.subheader("Metrik Evaluasi Model (Hasil Pengujian di Google Colab)")
    k1, k2, k3 = st.columns(3)
    k1.metric("R² Score (Testing)", f"{metrics['r2']:.4f}")
    k2.metric("RMSE (USD)", f"${metrics['rmse']:,.2f}")
    k3.metric("MAE (USD)", f"${metrics['mae']:,.2f}")
