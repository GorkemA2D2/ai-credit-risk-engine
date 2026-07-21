import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

# --- 1. PAGE CONFIGURATION ---
st.set_page_config(page_title="AI Credit Risk Engine", page_icon="🏦", layout="wide")

# --- 2. LOAD MODEL ---
@st.cache_resource
def load_model():
    return joblib.load('kredi_risk_modeli.pkl')

model = load_model()

# --- DUAL INPUT HELPER FUNCTION (SENKRONİZE ÇUBUK VE KUTU) ---
def dual_input(label, min_val, max_val, default_val, key_prefix, step=1):
    # Eğer değerler hafızada yoksa varsayılanı ata
    if f"{key_prefix}_slider" not in st.session_state:
        st.session_state[f"{key_prefix}_slider"] = default_val
    if f"{key_prefix}_num" not in st.session_state:
        st.session_state[f"{key_prefix}_num"] = default_val

    # Slider değiştiğinde kutuyu güncelle
    def sync_slider(): 
        st.session_state[f"{key_prefix}_num"] = st.session_state[f"{key_prefix}_slider"]
    # Kutu değiştiğinde slider'ı güncelle
    def sync_num(): 
        st.session_state[f"{key_prefix}_slider"] = st.session_state[f"{key_prefix}_num"]

    st.markdown(f"**{label}**")
    col1, col2 = st.columns([2, 1]) # Çubuk %66, Kutu %33 yer kaplar
    
    with col1:
        st.slider(label, min_value=min_val, max_value=max_val, step=step, 
                  key=f"{key_prefix}_slider", on_change=sync_slider, label_visibility="collapsed")
    with col2:
        st.number_input(label, min_value=min_val, max_value=max_val, step=step, 
                        key=f"{key_prefix}_num", on_change=sync_num, label_visibility="collapsed")
        
    return st.session_state[f"{key_prefix}_num"]

# --- 3. SIDEBAR (USER INPUTS) ---
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/2830/2830284.png", width=60) # Küçük şık bir banka ikonu
st.sidebar.header("Applicant Profile")
st.sidebar.markdown("Enter financial details manually or use the sliders.")
st.sidebar.divider()

# --- app.py içindeki ilgili satırları bul ve bunlarla değiştir ---

# Yaş ve Skor aynı kalıyor
age = dual_input("Applicant Age", 18, 70, 30, "age")
credit_score = dual_input("Credit Score (FICO)", 300, 850, 650, "score", step=10)

# GELİR VE KREDİ LİMİTLERİNİ USD STANDARTLARINA (1000$'dan başlayacak şekilde) ÇEKTİK
income = dual_input("Monthly Income ($)", 1000, 30000, 5000, "inc", step=100)
loan_amount = dual_input("Requested Loan ($)", 2500, 500000, 20000, "loan", step=1000)
st.sidebar.markdown("**Past Late Payments**")
late_payments = st.sidebar.selectbox("Past Late Payments", options=[0, 1, 2, 3, 4], index=0, label_visibility="collapsed")

# --- 4. MAIN DASHBOARD ---
st.title("🏦 AI Credit Risk Assessment Engine")
st.markdown("Enterprise-grade machine learning model for credit default prediction and explainability.")
st.divider()

# Summary Metrics
st.subheader("Applicant Summary")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Credit Score", credit_score)
col2.metric("Monthly Income", f"${income:,}")
col3.metric("Requested Loan", f"${loan_amount:,}")
col4.metric("Late Payments", late_payments)

st.markdown("<br>", unsafe_allow_html=True)

# --- 5. EVALUATION MECHANISM ---
if st.button("Evaluate Credit Application", type="primary", use_container_width=True):
    
    customer_data = pd.DataFrame({
        'Yas': [age],
        'Aylik_Gelir': [income],
        'Kredi_Miktari': [loan_amount],
        'Kredi_Skoru': [credit_score],
        'Gecikmis_Odeme_Sayisi': [late_payments]
    })
    
    prediction = model.predict(customer_data)[0]
    
    st.divider()
    
    # PROFESYONEL KARAR ÇIKTISI (Balonlar kaldırıldı)
    if prediction == 1:
        st.error("❌ **STATUS: REJECTED** | The AI model detected a high risk of default based on the applicant's financial profile.")
    else:
        st.success("✅ **STATUS: APPROVED** | The applicant meets the required risk threshold for this loan amount.")
        
    # --- 6. SHAP EXPLAINABILITY REPORT ---
    st.subheader("📊 Explainable AI (XAI) Decision Analysis")
    st.markdown("The waterfall chart below illustrates the mathematical factors driving the model's decision.")
    
    with st.spinner("Generating XAI report..."):
        explainer = shap.TreeExplainer(model)
        shap_values = explainer(customer_data)
        
        fig, ax = plt.subplots(figsize=(8, 4))
        shap.plots.waterfall(shap_values[0], show=False)
        st.pyplot(fig)
        plt.clf()