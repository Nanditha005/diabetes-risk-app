import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px

# ---------------------------
# PAGE CONFIG
# ---------------------------
st.set_page_config(page_title="Early Diabetes Detection", layout="wide")

# ---------------------------
# LOAD DATASET
# ---------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("diabetes.csv")
    df.fillna(df.mean(), inplace=True)
    return df

data = load_data()

# ---------------------------
# LOAD SAVED MODEL
# ---------------------------
model = joblib.load("diabetes_model.pkl")

# ---------------------------
# TITLE
# ---------------------------
st.title("🩺 Early Diabetes Risk Detection & Pattern Monitoring System")

st.markdown("""
This system predicts early diabetes risk using a pre-trained Machine Learning model.
It also analyzes glucose trend patterns for early intervention.
""")

st.divider()

# ---------------------------
# DATASET PREVIEW
# ---------------------------
st.subheader("📊 Dataset Preview")
st.dataframe(data.head())

st.divider()

# ---------------------------
# SIDEBAR INPUT
# ---------------------------
st.sidebar.header("🧾 Enter Patient Details")

preg = st.sidebar.number_input("Pregnancies", 0, 15, 1)
glucose = st.sidebar.number_input("Glucose Level", 50, 200, 120)
bp = st.sidebar.number_input("Blood Pressure", 40, 120, 70)
skin = st.sidebar.number_input("Skin Thickness", 0, 100, 20)
insulin = st.sidebar.number_input("Insulin", 0, 900, 80)
bmi = st.sidebar.number_input("BMI", 10.0, 50.0, 25.0)
dpf = st.sidebar.number_input("Diabetes Pedigree Function", 0.0, 2.5, 0.5)
age = st.sidebar.number_input("Age", 10, 100, 30)

# ---------------------------
# PREDICTION BLOCK
# ---------------------------
if st.sidebar.button("🔍 Predict Diabetes Risk"):

    input_data = np.array([[preg, glucose, bp, skin, insulin, bmi, dpf, age]])

    prediction = model.predict(input_data)
    probability = model.predict_proba(input_data)

    risk_percent = probability[0][1] * 100

    st.subheader("🧠 Prediction Result")

    if prediction[0] == 1:
        st.error("⚠ High Risk of Diabetes")
    else:
        st.success("✅ Low Risk of Diabetes")

    st.write(f"Risk Probability: {risk_percent:.2f}%")

    # ---------------------------
    # RISK GAUGE
    # ---------------------------
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=risk_percent,
        title={'text': "Diabetes Risk Level"},
        gauge={
            'axis': {'range': [0, 100]},
            'bar': {'color': "red"},
            'steps': [
                {'range': [0, 30], 'color': "green"},
                {'range': [30, 60], 'color': "yellow"},
                {'range': [60, 100], 'color': "red"}
            ]
        }
    ))

    st.plotly_chart(fig, use_container_width=True)

    # ---------------------------
    # RISK CATEGORY
    # ---------------------------
    if risk_percent > 70:
        st.error("🚨 High Risk Category")
    elif risk_percent > 40:
        st.warning("⚠ Moderate Risk Category")
    else:
        st.success("✅ Low Risk Category")

    st.divider()

    # ---------------------------
    # FEATURE IMPORTANCE
    # ---------------------------
    st.subheader("🔎 Feature Importance")

    importance = pd.DataFrame({
        "Feature": data.drop("Outcome", axis=1).columns,
        "Importance": model.coef_[0]
    })

    importance = importance.sort_values(by="Importance", ascending=False)

    fig2 = px.bar(
        importance,
        x="Importance",
        y="Feature",
        orientation="h",
        title="Impact of Health Factors"
    )

    st.plotly_chart(fig2, use_container_width=True)

    st.divider()

    # ---------------------------
    # GLUCOSE TREND SIMULATION
    # ---------------------------
    st.subheader("📈 30-Day Glucose Trend Simulation")

    days = np.arange(1, 31)
    trend = glucose + np.random.normal(0, 5, 30)

    df_trend = pd.DataFrame({
        "Day": days,
        "Glucose Level": trend
    })

    fig3 = px.line(
        df_trend,
        x="Day",
        y="Glucose Level",
        title="Projected Glucose Trend"
    )

    st.plotly_chart(fig3, use_container_width=True)

    slope = np.polyfit(days, trend, 1)[0]

    if slope > 0:
        st.warning("⚠ Glucose trend is increasing – Early intervention recommended.")
    else:
        st.success("Glucose trend stable.")

    st.divider()

    # ---------------------------
    # PREVENTION SUGGESTIONS
    # ---------------------------
    st.subheader("💡 Early Prevention Recommendations")

    if prediction[0] == 1:
        st.write("• Maintain healthy body weight")
        st.write("• Reduce sugar and refined carbohydrates")
        st.write("• Exercise at least 30 minutes daily")
        st.write("• Monitor blood glucose regularly")
        st.write("• Consult a healthcare professional")
    else:
        st.write("• Maintain balanced diet")
        st.write("• Continue regular physical activity")
        st.write("• Annual health checkups recommended")

st.divider()
st.caption("Early Diabetes Risk Detection System – Model deployed using joblib serialization.")