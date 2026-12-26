import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

st.set_page_config(
    page_title="Telco Churn Risk Predictor (MLP)",
    page_icon="📉",
    layout="wide",
)

ARTIFACTS_DIR = Path(__file__).parent / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "mlp_churn_model.keras"
PREPROCESSOR_PATH = ARTIFACTS_DIR / "preprocessor.joblib"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"


@st.cache_resource
def load_assets():
    if not (MODEL_PATH.exists() and PREPROCESSOR_PATH.exists() and METADATA_PATH.exists()):
        return None, None, None
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return model, preprocessor, metadata


def clean_features(dataframe: pd.DataFrame, numeric_features: list[str]) -> pd.DataFrame:
    data = dataframe.copy()
    for col in ["customerID", "Churn"]:
        if col in data.columns:
            data = data.drop(columns=[col])
    for col in numeric_features:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")
    return data


def safe_index(options: list[str], default_value: str) -> int:
    return options.index(default_value) if default_value in options else 0


def get_risk_tier(prob: float) -> str:
    if prob >= 0.65:
        return "Tinggi"
    if prob >= 0.35:
        return "Sedang"
    return "Rendah"


def generate_recommendations(row: dict, prob: float) -> list[str]:
    tips = []
    if row.get("Contract") == "Month-to-month":
        tips.append("Tawarkan diskon konversi ke kontrak 1-2 tahun untuk meningkatkan retensi.")
    if row.get("TechSupport") == "No" and row.get("InternetService") != "No":
        tips.append("Berikan uji coba atau paket bundel Tech Support agar kendala teknis cepat tertangani.")
    if row.get("PaymentMethod") == "Electronic check":
        tips.append("Dorong pelanggan beralih ke pembayaran otomatis (auto-pay) dengan insentif kecil.")
    if row.get("InternetService") == "Fiber optic" and row.get("MonthlyCharges", 0) >= 80:
        tips.append("Evaluasi kesesuaian harga dan kualitas layanan Fiber Optic karena tagihan bulanan tinggi.")
    if row.get("tenure", 0) < 12:
        tips.append("Lakukan onboarding dan follow-up khusus pelanggan baru (< 12 bulan) untuk menekan churn dini.")
    if not tips:
        if prob >= 0.5:
            tips.append("Hubungi pelanggan melalui survei singkat untuk menggali keluhan di luar profil tagihan.")
        else:
            tips.append("Profil pelanggan relatif stabil; pertahankan layanan dan program loyalitas berkala.")
    return tips


def plot_confusion_matrix(cm_list: list[list[int]], title: str):
    cm = np.array(cm_list)
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["No (0)", "Yes (1)"])
    ax.set_yticklabels(["No (0)", "Yes (1)"])
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    ax.set_title(title)
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > thresh else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=12, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def main():
    st.title("Prediksi Risiko Churn Pelanggan Telekomunikasi")
    st.caption("Implementasi Multi-Layer Perceptron (MLP) dengan pembanding baseline Logistic Regression.")

    model, preprocessor, metadata = load_assets()
    if model is None:
        st.error(
            "File artefak model tidak ditemukan di folder `artifacts/`. "
            "Pastikan `mlp_churn_model.keras`, `preprocessor.joblib`, dan `metadata.json` sudah diekstrak dari Colab."
        )
        st.stop()

    feature_cols = metadata["feature_columns"]
    numeric_cols = metadata["numeric_features"]
    cat_opts = metadata["categorical_options"]
    dataset_info = metadata["dataset_info"]

    with st.sidebar:
        st.header("Pengaturan Prediksi")
        threshold = st.slider(
            "Ambang Batas (Threshold) Churn",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
            help="Pelanggan dengan probabilitas >= threshold ditandai 'Berisiko Churn'.",
        )
        st.markdown("---")
        st.markdown("**Pita Tingkat Risiko:**\n- **Rendah:** < 35%\n- **Sedang:** 35% - 64%\n- **Tinggi:** >= 65%")
        st.markdown("---")
        st.markdown(
            f"**Ringkasan Dataset Training**\n"
            f"- Total baris: `{dataset_info['total_rows']}`\n"
            f"- Train / Val / Test: `{dataset_info['train_rows']}` / `{dataset_info['val_rows']}` / `{dataset_info['test_rows']}`\n"
            f"- Rasio Churn asli: `{dataset_info['churn_rate']*100:.2f}%`"
        )
        versions = metadata.get("versions", {})
        if versions:
            st.caption(f"TF {versions.get('tensorflow', '-')} | sklearn {versions.get('scikit_learn', '-')}")

    tab_single, tab_batch, tab_eval = st.tabs([
        "Prediksi Satuan",
        "Prediksi Massal (CSV)",
        "Evaluasi & Perbandingan Model",
    ])

    with tab_single:
        st.subheader("Simulasi Profil Pelanggan")
        with st.form("single_prediction_form"):
            col1, col2, col3 = st.columns(3)
            with col1:
                st.markdown("**Profil Demografis**")
                gender = st.selectbox("Gender", cat_opts["gender"], index=safe_index(cat_opts["gender"], "Male"))
                senior_label = st.selectbox("Senior Citizen", ["Tidak (0)", "Ya (1)"])
                senior_citizen = 1 if "1" in senior_label else 0
                partner = st.selectbox("Partner", cat_opts["Partner"], index=safe_index(cat_opts["Partner"], "No"))
                dependents = st.selectbox("Dependents", cat_opts["Dependents"], index=safe_index(cat_opts["Dependents"], "No"))
                tenure = st.number_input("Lama Berlangganan (bulan)", min_value=0, max_value=120, value=6, step=1)
            with col2:
                st.markdown("**Layanan yang Dipakai**")
                phone_service = st.selectbox("Phone Service", cat_opts["PhoneService"], index=safe_index(cat_opts["PhoneService"], "Yes"))
                multiple_lines = st.selectbox("Multiple Lines", cat_opts["MultipleLines"], index=safe_index(cat_opts["MultipleLines"], "No"))
                internet_service = st.selectbox("Internet Service", cat_opts["InternetService"], index=safe_index(cat_opts["InternetService"], "Fiber optic"))
                online_security = st.selectbox("Online Security", cat_opts["OnlineSecurity"], index=safe_index(cat_opts["OnlineSecurity"], "No"))
                online_backup = st.selectbox("Online Backup", cat_opts["OnlineBackup"], index=safe_index(cat_opts["OnlineBackup"], "No"))
                device_protection = st.selectbox("Device Protection", cat_opts["DeviceProtection"], index=safe_index(cat_opts["DeviceProtection"], "No"))
                tech_support = st.selectbox("Tech Support", cat_opts["TechSupport"], index=safe_index(cat_opts["TechSupport"], "No"))
                streaming_tv = st.selectbox("Streaming TV", cat_opts["StreamingTV"], index=safe_index(cat_opts["StreamingTV"], "No"))
                streaming_movies = st.selectbox("Streaming Movies", cat_opts["StreamingMovies"], index=safe_index(cat_opts["StreamingMovies"], "No"))
            with col3:
                st.markdown("**Kontrak & Tagihan**")
                contract = st.selectbox("Contract", cat_opts["Contract"], index=safe_index(cat_opts["Contract"], "Month-to-month"))
                paperless_billing = st.selectbox("Paperless Billing", cat_opts["PaperlessBilling"], index=safe_index(cat_opts["PaperlessBilling"], "Yes"))
                payment_method = st.selectbox("Payment Method", cat_opts["PaymentMethod"], index=safe_index(cat_opts["PaymentMethod"], "Electronic check"))
                monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=500.0, value=85.0, step=1.0)
                total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=20000.0, value=510.0, step=10.0)
                st.caption("Jika pelanggan baru (`tenure = 0`), isi Total Charges = 0.")

            submitted = st.form_submit_button("Prediksi Risiko Churn")

        if submitted:
            sample = {
                "gender": gender,
                "SeniorCitizen": senior_citizen,
                "Partner": partner,
                "Dependents": dependents,
                "tenure": tenure,
                "PhoneService": phone_service,
                "MultipleLines": multiple_lines,
                "InternetService": internet_service,
                "OnlineSecurity": online_security,
                "OnlineBackup": online_backup,
                "DeviceProtection": device_protection,
                "TechSupport": tech_support,
                "StreamingTV": streaming_tv,
                "StreamingMovies": streaming_movies,
                "Contract": contract,
                "PaperlessBilling": paperless_billing,
                "PaymentMethod": payment_method,
                "MonthlyCharges": monthly_charges,
                "TotalCharges": total_charges,
            }
            input_df = pd.DataFrame([sample])[feature_cols]
            input_clean = clean_features(input_df, numeric_cols)
            input_proc = preprocessor.transform(input_clean).astype("float32")
            prob = float(model.predict(input_proc, verbose=0).ravel()[0])
            tier = get_risk_tier(prob)
            is_churn = prob >= threshold

            st.markdown("---")
            m1, m2, m3 = st.columns(3)
            m1.metric("Probabilitas Churn", f"{prob * 100:.2f}%")
            m2.metric("Status (sesuai threshold)", "Berisiko Churn" if is_churn else "Cenderung Bertahan")
            m3.metric("Tingkat Risiko", tier)
            st.progress(min(max(prob, 0.0), 1.0))

            if is_churn:
                st.warning(f"Pelanggan berada di atas ambang batas ({threshold*100:.0f}%). Perlu tindakan retensi.")
            else:
                st.success(f"Pelanggan berada di bawah ambang batas ({threshold*100:.0f}%).")

            st.markdown("**Rekomendasi Tindak Lanjut:**")
            for tip in generate_recommendations(sample, prob):
                st.markdown(f"- {tip}")

    with tab_batch:
        st.subheader("Batch Scoring dari File CSV")
        st.write(
            "Unggah file CSV dengan kolom yang sama seperti `Telco-Customer-Churn.csv` "
            "(kolom `customerID` dan `Churn` boleh disertakan)."
        )
        sample_template = pd.DataFrame([
            {
                "customerID": "CUST-001", "gender": "Female", "SeniorCitizen": 0, "Partner": "No",
                "Dependents": "No", "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
                "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
                "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
                "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check", "MonthlyCharges": 82.5, "TotalCharges": 165.0,
            },
            {
                "customerID": "CUST-002", "gender": "Male", "SeniorCitizen": 0, "Partner": "Yes",
                "Dependents": "Yes", "tenure": 60, "PhoneService": "Yes", "MultipleLines": "Yes",
                "InternetService": "DSL", "OnlineSecurity": "Yes", "OnlineBackup": "Yes",
                "DeviceProtection": "Yes", "TechSupport": "Yes", "StreamingTV": "No",
                "StreamingMovies": "No", "Contract": "Two year", "PaperlessBilling": "No",
                "PaymentMethod": "Bank transfer (automatic)", "MonthlyCharges": 58.0, "TotalCharges": 3480.0,
            },
        ])
        st.download_button(
            label="Unduh Contoh Template CSV",
            data=sample_template.to_csv(index=False).encode("utf-8"),
            file_name="template_telco_churn.csv",
            mime="text/csv",
        )

        uploaded_file = st.file_uploader("Upload file CSV", type=["csv"])
        if uploaded_file is not None:
            df_raw = pd.read_csv(uploaded_file)
            missing_cols = [c for c in feature_cols if c not in df_raw.columns]
            if missing_cols:
                st.error(f"Kolom berikut tidak ditemukan di CSV: {', '.join(missing_cols)}")
            else:
                df_clean = clean_features(df_raw, numeric_cols)[feature_cols]
                X_batch = preprocessor.transform(df_clean).astype("float32")
                probs = model.predict(X_batch, verbose=0).ravel()

                result_df = pd.DataFrame()
                if "customerID" in df_raw.columns:
                    result_df["customerID"] = df_raw["customerID"]
                result_df["Probabilitas_Churn (%)"] = np.round(probs * 100, 2)
                result_df["Prediksi"] = np.where(probs >= threshold, "Berisiko Churn", "Cenderung Bertahan")
                result_df["Tingkat_Risiko"] = [get_risk_tier(float(p)) for p in probs]
                for extra_col in ["Contract", "tenure", "MonthlyCharges"]:
                    if extra_col in df_raw.columns:
                        result_df[extra_col] = df_raw[extra_col]
                if "Churn" in df_raw.columns:
                    result_df["Label_Aktual"] = df_raw["Churn"]

                result_df = result_df.sort_values("Probabilitas_Churn (%)", ascending=False).reset_index(drop=True)

                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Total Pelanggan", len(result_df))
                flagged = int((probs >= threshold).sum())
                k2.metric("Terdeteksi Berisiko", flagged)
                k3.metric("Persentase Berisiko", f"{(flagged / len(result_df)) * 100:.1f}%")
                k4.metric("Rata-rata Probabilitas", f"{probs.mean() * 100:.1f}%")

                st.markdown("**Distribusi Tingkat Risiko:**")
                tier_counts = (
                    result_df["Tingkat_Risiko"]
                    .value_counts()
                    .reindex(["Rendah", "Sedang", "Tinggi"], fill_value=0)
                )
                st.bar_chart(tier_counts)

                st.markdown("**Hasil Prediksi (diurutkan dari risiko tertinggi):**")
                st.dataframe(result_df)

                st.download_button(
                    label="Unduh Hasil Prediksi (.csv)",
                    data=result_df.to_csv(index=False).encode("utf-8"),
                    file_name="hasil_prediksi_churn.csv",
                    mime="text/csv",
                )

    with tab_eval:
        st.subheader("Perbandingan Model pada Test Set (Threshold = 0.50)")
        metrics_data = metadata["metrics"]

        rows = []
        for model_name, vals in metrics_data.items():
            rows.append({
                "Model": model_name,
                "Accuracy": round(vals["accuracy"], 4),
                "Precision": round(vals["precision"], 4),
                "Recall": round(vals["recall"], 4),
                "F1-Score": round(vals["f1"], 4),
                "ROC-AUC": round(vals["roc_auc"], 4),
                "PR-AUC": round(vals["pr_auc"], 4),
            })
        st.dataframe(pd.DataFrame(rows).set_index("Model"))

        c1, c2 = st.columns(2)
        with c1:
            fig_mlp = plot_confusion_matrix(metrics_data["MLP"]["confusion_matrix"], "Confusion Matrix - MLP")
            st.pyplot(fig_mlp)
            plt.close(fig_mlp)
        with c2:
            fig_lr = plot_confusion_matrix(
                metrics_data["Logistic Regression"]["confusion_matrix"],
                "Confusion Matrix - Logistic Regression",
            )
            st.pyplot(fig_lr)
            plt.close(fig_lr)

        st.markdown("---")
        st.subheader("Kurva Training Model MLP")
        history = metadata["history"]
        h1, h2 = st.columns(2)
        with h1:
            fig_loss, ax = plt.subplots(figsize=(5, 3.6))
            ax.plot(history["loss"], label="Train Loss")
            ax.plot(history["val_loss"], label="Val Loss")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Binary Crossentropy")
            ax.set_title("Learning Curve - Loss")
            ax.legend()
            fig_loss.tight_layout()
            st.pyplot(fig_loss)
            plt.close(fig_loss)
        with h2:
            fig_auc, ax = plt.subplots(figsize=(5, 3.6))
            ax.plot(history["roc_auc"], label="Train ROC-AUC")
            ax.plot(history["val_roc_auc"], label="Val ROC-AUC")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("ROC-AUC")
            ax.set_title("Learning Curve - ROC-AUC")
            ax.legend()
            fig_auc.tight_layout()
            st.pyplot(fig_auc)
            plt.close(fig_auc)


if __name__ == "__main__":
    main()