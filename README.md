# Prediksi Risiko Churn Pelanggan Telekomunikasi (MLP)

Proyek Artificial Intelligence (AI) & Software Development untuk penilaian UAS dan kompetisi IGNITION 2026.

## Ringkasan Dataset & Metode
- **Dataset:** `Telco-Customer-Churn.csv` (7.043 baris, 21 kolom; 19 fitur aktif setelah membuang `customerID`, 45 dimensi input pasca One-Hot Encoding).
- **Model Utama:** Multi-Layer Perceptron (MLP) dengan TensorFlow/Keras (5.953 parameter).
- **Baseline:** Logistic Regression (`class_weight="balanced"`).
- **Fitur Web App (Streamlit):** Prediksi satuan + rekomendasi retensi, batch scoring CSV, dan perbandingan evaluasi model.

## Cara Menjalankan di Lokal
```bash
python -m venv venv
# Windows: venv\Scripts\Activate.ps1 | macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
