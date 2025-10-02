import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

# Load trained model
model = joblib.load("burnout_model.pkl")

st.title("Burnout-Aware Assistant")

# --- User Input ---
hours = st.slider("Weekly Hours Worked", 20, 80, 40)
support = st.selectbox("Do you feel supported by leadership?", ["Yes", "No"])
ai_fear = st.selectbox("Are you anxious about AI replacing your role?", ["Yes", "No"])

data = pd.DataFrame({
    "hours": [hours],
    "support": [0 if support == "Yes" else 1],
    "ai_fear": [1 if ai_fear == "Yes" else 0]
})

# --- Prediction ---
prob = model.predict_proba(data)[0][1]
risk = round(prob*100, 2)

st.subheader(f"Your Burnout Risk: {risk}%")

# --- SHAP Explanation ---
explainer = shap.Explainer(model, pd.DataFrame({
    "hours": [40, 50, 60],
    "support": [0, 1, 1],
    "ai_fear": [0, 0, 1]
}))
shap_values = explainer(data)

st.subheader("Top Contributors to Your Risk")
fig, ax = plt.subplots()
shap.plots.bar(shap_values, show=False)
st.pyplot(fig)

# --- Nudge ---
if risk > 50:
    st.warning("⚠️ High Risk: Take a short break or discuss workload with your manager.")
elif risk > 30:
    st.info("🟡 Medium Risk: Reflect on work hours and clarify expectations.")
else:
    st.success("🟢 Low Risk: Keep balanced. Continue self-care routines.")