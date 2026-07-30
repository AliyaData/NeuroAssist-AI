import streamlit as st
import joblib
import pandas as pd 
import pandas as pd
import plotly.graph_objects as go
from reportlab.platypus import SimpleDocTemplate, Paragraph
from reportlab.lib.styles import getSampleStyleSheet

# ---------------- PAGE SETTINGS ----------------
st.set_page_config(
    page_title="NeuroAssist AI",
    page_icon="🩺",
    layout="wide"
)

st.markdown("---")
model = joblib.load("model.pkl")
features = joblib.load("features.pkl")

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>

.stApp{
    background-color:#0f172a;
}

/* Main Title */
.title{
    text-align:center;
    font-size:65px;
    font-weight:900;
    background:linear-gradient(90deg,#9b5cff,#ff4fd8,#5ecbff);
    -webkit-background-clip:text;
    -webkit-text-fill-color:transparent;
    margin-bottom:5px;
}

/* Subtitle */
.subtitle{
    text-align:center;
    font-size:25px;
    color:#d8b4fe;
    font-weight:600;
    margin-bottom:35px;
}

/* Welcome Card */
.card{
    background:linear-gradient(90deg,#1e3a8a,#312e81);
    padding:25px;
    border-radius:18px;
    color:white;
    font-size:19px;
    box-shadow:0px 0px 15px rgba(0,0,0,0.3);
}

/* Feature Cards */
.feature{
    background:#1f2937;
    padding:25px;
    border-radius:18px;
    border:2px solid #8b5cf6;
    color:white;
}

</style>
""", unsafe_allow_html=True)

# ---------------- TITLE ----------------
st.markdown("""
<div class="title">🩺 NeuroAssist AI</div>
<div class="subtitle">
AI-Assisted Stroke Risk Prediction System
</div>
""", unsafe_allow_html=True)

# ---------------- WELCOME ----------------
st.markdown("""
<div class="card">

# 👋 Welcome!

NeuroAssist AI is an intelligent healthcare application that predicts the risk of stroke using Machine Learning.

Simply enter the patient's clinical details and the system will estimate the stroke risk instantly.

</div>
""", unsafe_allow_html=True)

st.write("")

# ---------------- TWO COLUMNS ----------------
col1, col2 = st.columns(2)

with col1:
    st.markdown("""
<div class="feature">

# 😊 Features

✅ AI-based Stroke Prediction

✅ Fast & Accurate

✅ User Friendly Interface

✅ Machine Learning Powered

✅ Clinical Decision Support

</div>
""", unsafe_allow_html=True)

with col2:
    st.markdown("""
<div class="feature">

# 📋 Project Information

**Machine Learning Model:** Random Forest Classifier

**Dataset:** Healthcare Stroke Dataset

**Language:** Python

**Framework:** Streamlit

**Developed By:** Aliya Yasmeen

</div>
""", unsafe_allow_html=True)

st.write("")
st.divider()

st.divider()

st.header("🩺 Patient Details")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox(
        "Gender",
        ["Male", "Female", "Other"]
    )

    age = st.number_input(
        "Age",
        min_value=1,
        max_value=120,
        value=40
    )

    hypertension = st.selectbox(
        "Hypertension",
        [0, 1]
    )

    heart_disease = st.selectbox(
        "Heart Disease",
        [0, 1]
    )

    ever_married = st.selectbox(
        "Ever Married",
        ["Yes", "No"]
    )

with col2:

    work_type = st.selectbox(
        "Work Type",
        ["Private", "Self-employed", "Govt_job", "children", "Never_worked"]
    )

    residence = st.selectbox(
        "Residence Type",
        ["Urban", "Rural"]
    )

    glucose = st.number_input(
        "Average Glucose Level",
        min_value=40.0,
        max_value=300.0,
        value=100.0
    )

    bmi = st.number_input(
        "BMI",
        min_value=10.0,
        max_value=70.0,
        value=25.0
    )

    smoking = st.selectbox(
        "Smoking Status",
        ["never smoked",
         "formerly smoked",
         "smokes",
         "Unknown"]
    )
    st.write("")

if st.button("🔍 Predict Stroke Risk", use_container_width=True):

    st.success("✅ AI Model loaded successfully!")

    patient_data = {
        "age": age,
        "hypertension": hypertension,
        "heart_disease": heart_disease,
        "avg_glucose_level": glucose,
        "bmi": bmi,

        "gender_Male": 1 if gender == "Male" else 0,
        "gender_Other": 1 if gender == "Other" else 0,

        "ever_married_Yes": 1 if ever_married == "Yes" else 0,

        "work_type_Never_worked": 1 if work_type == "Never_worked" else 0,
        "work_type_Private": 1 if work_type == "Private" else 0,
        "work_type_Self-employed": 1 if work_type == "Self-employed" else 0,
        "work_type_children": 1 if work_type == "children" else 0,

        "Residence_type_Urban": 1 if residence == "Urban" else 0,

        "smoking_status_formerly smoked": 1 if smoking == "formerly smoked" else 0,
        "smoking_status_never smoked": 1 if smoking == "never smoked" else 0,
        "smoking_status_smokes": 1 if smoking == "smokes" else 0
    }

    #st.write(patient_data)

    input_df = pd.DataFrame([patient_data])
    st.markdown("## 👤 Patient Summary")

    col1, col2 = st.columns(2)

    with col1:
       
     st.write("**Gender:**", gender)
     st.write("**Age:**", age)
     st.write("**BMI:**", bmi)
     st.write("**Glucose:**", glucose)

    with col2:
     st.write("**Smoking:**", smoking)
     st.write("**Work Type:**", work_type)
     st.write("**Residence:**", residence)
     st.write("**Married:**", ever_married)

    #sst.write(input_df)
    prediction = model.predict(input_df)
    probability = model.predict_proba(input_df)
    if prediction[0] == 1:

        risk = probability[0][1] * 100

        st.error("🔴 High Stroke Risk")

        st.metric(
        "Stroke Risk",
        f"{risk:.2f}%"
    )
        st.progress(risk / 100)

        st.warning(
        "The patient may have a high risk of stroke. Please consult a healthcare professional."
    )

    else:
      risk = probability[0][0] * 100

      st.success("🟢 Low Stroke Risk")

      st.metric(
        "Confidence",
        f"{risk:.2f}%"
    )
      st.progress(risk / 100)


      st.info(
        "The patient appears to have a low risk of stroke based on the model."
    )
      fig = go.Figure(go.Indicator(
    mode="gauge+number",
    value=risk,
    title={'text': "Stroke Risk (%)"},
    gauge={
        'axis': {'range': [0, 100]},
        'bar': {'color': "red"},
        'steps': [
            {'range': [0, 30], 'color': "lightgreen"},
            {'range': [30, 70], 'color': "yellow"},
            {'range': [70, 100], 'color': "tomato"}
        ]
    }
))

    st.plotly_chart(fig, use_container_width=True)
    st.markdown("## 💡 Health Recommendations")
    if prediction[0] == 1:

     st.write("• Maintain healthy blood pressure")
     st.write("• Reduce sugar intake")
     st.write("• Exercise at least 30 minutes daily")
     st.write("• Avoid smoking and alcohol")
     st.write("• Consult a neurologist")

else:

    st.write("• Continue healthy lifestyle")
    st.write("• Exercise regularly")
    st.write("• Eat fruits and vegetables")
    st.write("• Get annual health checkups")

if age > 50:
      st.write("• Maintain regular health check-ups.")

if glucose > 140:
      st.write("• Monitor blood glucose regularly.")

if bmi > 30:
      st.write("• Maintain a healthy weight through diet and exercise.")

if hypertension == 1:
      st.write("• Keep your blood pressure under control.")

if smoking == "smokes":
      st.write("• Consider quitting smoking to reduce stroke risk.")

      st.write("• Follow your physician's advice and maintain a healthy lifestyle.")

      st.caption(
    "⚠️ This application is for educational purposes only and should not replace professional medical advice."
)
      st.markdown("## 📋 Risk Factors")
      if age > 60:
        st.warning("Age above 60")

if bmi > 30:
    st.warning("High BMI")

if glucose > 180:
    st.warning("High Blood Glucose")

if hypertension == 1:
    st.warning("Hypertension")

if heart_disease == 1:
    st.warning("Heart Disease")
    
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate("Stroke_Report.pdf")

    story = []

    story.append(Paragraph("<b>NeuroAssist AI</b>", styles["Title"]))
    story.append(Paragraph(f"Gender: {gender}", styles["Normal"]))
    story.append(Paragraph(f"Age: {age}", styles["Normal"]))
    story.append(Paragraph(f"BMI: {bmi}", styles["Normal"]))
    story.append(Paragraph(f"Glucose: {glucose}", styles["Normal"]))
    story.append(Paragraph(f"Prediction: {'High Risk' if prediction[0]==1 else 'Low Risk'}", styles["Normal"]))
    story.append(Paragraph(f"Confidence: {risk:.2f}%", styles["Normal"]))

    st.success("PDF created successfully")
    doc.build(story)
    with open("Stroke_Report.pdf", "rb") as pdf_file:
       st.download_button(
           label="📄 Download PDF Report",
           data=pdf_file,
           file_name="Stroke_Report.pdf",
           mime="application/pdf"
    )
       st.markdown("---")
st.caption(
    "⚠️ This application is developed for educational purposes only. "
    "It should not be used as a substitute for professional medical advice."
)

st.markdown("---")
st.caption("© 2026 NeuroAssist AI | Developed using Python, Streamlit & Scikit-learn")