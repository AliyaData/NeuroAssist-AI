# ==========================================================
# NEUROASSIST AI 2.0
# Stroke Risk Assessment & Clinical Decision Support System
# ==========================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go

if "assessment_history" not in st.session_state:
    st.session_state.assessment_history = []
# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="NeuroAssist AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================================
# LOAD MACHINE LEARNING MODEL
# ==========================================================

@st.cache_resource
def load_model():

    model = joblib.load("model.pkl")
    features = joblib.load("features.pkl")

    return model, features


model, features = load_model()


# ==========================================================
# CUSTOM STYLING
# ==========================================================

st.markdown(
    """
    <style>

    /* Main background */
    .stApp {
        background: linear-gradient(
            135deg,
            #0f172a 0%,
            #1e1b4b 50%,
            #312e81 100%
        );
    }

    /* Main content */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1200px;
    }

    /* Header */
    .main-title {
        text-align: center;
        font-size: 3rem;
        font-weight: 800;
        margin-bottom: 0.2rem;
    }

    .main-subtitle {
        text-align: center;
        font-size: 1.15rem;
        margin-bottom: 2rem;
        opacity: 0.85;
    }

    /* Cards */
    .info-card {
        padding: 1.5rem;
        border-radius: 18px;
        background: rgba(255, 255, 255, 0.08);
        border: 1px solid rgba(255, 255, 255, 0.12);
        margin-bottom: 1rem;
    }

    /* Section headings */
    .section-title {
        font-size: 1.6rem;
        font-weight: 700;
        margin-top: 1rem;
        margin-bottom: 1rem;
    }

    /* Footer */
    .footer {
        text-align: center;
        padding: 2rem 0 1rem 0;
        opacity: 0.7;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ==========================================================
# SIDEBAR NAVIGATION
# ==========================================================

st.sidebar.markdown("## 🧠 NeuroAssist AI")

st.sidebar.markdown(
    "### Stroke Risk Assessment"
)

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Dashboard",
        "👤 Patient Assessment",
        "📊 Assessment History",
        "ℹ️ About"
    ]
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "AI-assisted clinical decision support prototype"
)


# ==========================================================
# APPLICATION HEADER
# ==========================================================

st.markdown(
    """
    <div class="main-title">
        🧠 NeuroAssist AI
    </div>

    <div class="main-subtitle">
        Stroke Risk Assessment & Clinical Decision Support System
    </div>
    """,
    unsafe_allow_html=True
)


# ==========================================================
# DASHBOARD
# ==========================================================

if page == "🏠 Dashboard":

    st.markdown(
        """
        <div class="info-card">

        ### 🩺 Welcome to NeuroAssist AI

        NeuroAssist AI is a machine-learning-based clinical
        decision-support prototype designed to estimate stroke
        risk using patient demographic and clinical information.

        The system uses a trained Random Forest model to generate
        a risk prediction and provide supporting risk-factor
        information.

        </div>
        """,
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "🤖 ML Model",
            "Random Forest"
        )

    with col2:
        st.metric(
            "📋 Assessment",
            "Stroke Risk"
        )

    with col3:
        st.metric(
            "📊 Stored Assessments",
            len(st.session_state.assessment_history)
        )

    st.markdown("---")

    st.markdown("### 🚀 How NeuroAssist Works")

    step1, step2, step3, step4 = st.columns(4)

    with step1:
        st.markdown(
            """
            **1️⃣ Patient Data**

            Enter demographic and clinical information.
            """
        )

    with step2:
        st.markdown(
            """
            **2️⃣ AI Prediction**

            The Random Forest model evaluates the information.
            """
        )

    with step3:
        st.markdown(
            """
            **3️⃣ Risk Analysis**

            Review probability and contributing risk factors.
            """
        )

    with step4:
        st.markdown(
            """
            **4️⃣ Decision Support**

            Review suggested follow-up considerations.
            """
        )

    st.markdown("---")

    st.info(
        "💡 Select **Patient Assessment** from the sidebar "
        "to begin a new assessment."
    )

# ==========================================================
# PATIENT ASSESSMENT
# ==========================================================

elif page == "👤 Patient Assessment":

    st.markdown(
        """
        <div class="info-card">

        ## 👤 Patient Assessment

        Enter the patient's demographic and clinical information
        to generate an AI-assisted stroke risk assessment.

        </div>
        """,
        unsafe_allow_html=True
    )

    # ------------------------------------------------------
    # PATIENT IDENTIFICATION
    # ------------------------------------------------------

    st.markdown(
        '<div class="section-title">🪪 Patient Information</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        patient_id = st.text_input(
            "Patient ID",
            placeholder="Example: NA001"
        )

    with col2:
        age = st.number_input(
            "Age",
            min_value=1,
            max_value=120,
            value=45,
            step=1
        )

    with col3:
        gender = st.selectbox(
            "Gender",
            ["Male", "Female", "Other"]
        )


    # ------------------------------------------------------
    # DEMOGRAPHIC INFORMATION
    # ------------------------------------------------------

    st.markdown("---")

    st.markdown(
        '<div class="section-title">🏠 Demographic Information</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        residence_type = st.selectbox(
            "Residence Type",
            ["Urban", "Rural"]
        )

    with col2:
        ever_married = st.selectbox(
            "Ever Married",
            ["Yes", "No"]
        )

    with col3:
        work_type = st.selectbox(
            "Work Type",
            [
                "Private",
                "Self-employed",
                "Govt_job",
                "children",
                "Never_worked"
            ]
        )


    # ------------------------------------------------------
    # MEDICAL INFORMATION
    # ------------------------------------------------------

    st.markdown("---")

    st.markdown(
        '<div class="section-title">🩺 Clinical Information</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        hypertension = st.selectbox(
            "Hypertension",
            ["No", "Yes"]
        )

    with col2:
        heart_disease = st.selectbox(
            "Heart Disease",
            ["No", "Yes"]
        )

    with col3:
        avg_glucose_level = st.number_input(
            "Average Glucose Level",
            min_value=40.0,
            max_value=400.0,
            value=100.0,
            step=0.1
        )


    col1, col2 = st.columns(2)

    with col1:
        bmi = st.number_input(
            "BMI",
            min_value=10.0,
            max_value=70.0,
            value=25.0,
            step=0.1
        )

    with col2:
        smoking_status = st.selectbox(
            "Smoking Status",
            [
                "never smoked",
                "formerly smoked",
                "smokes",
                "Unknown"
            ]
        )


    # ------------------------------------------------------
    # ADDITIONAL INFORMATION
    # ------------------------------------------------------

    st.markdown("---")

    st.markdown(
        '<div class="section-title">📋 Additional Information</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:
        gender_display = gender

        st.info(
            f"**Patient:** {patient_id if patient_id else 'Not entered'}"
        )

    with col2:
        st.info(
            f"**Age:** {age} years"
        )


    # ------------------------------------------------------
    # PREPARE DATA FOR MODEL
    # ------------------------------------------------------

    st.markdown("---")

    st.markdown(
        '<div class="section-title">🤖 AI Assessment</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Review the entered information before running the "
        "stroke risk prediction."
    )


    # ------------------------------------------------------
    # PREDICTION BUTTON
    # ------------------------------------------------------

    predict_button = st.button(
        "🔍 Predict Stroke Risk",
        use_container_width=True,
        type="primary"
    )


    if predict_button:

        # Basic validation
        if not patient_id.strip():

            st.warning(
                "⚠️ Please enter a Patient ID before running "
                "the assessment."
            )

        else:

            # --------------------------------------------------
            # ENCODE CATEGORICAL VARIABLES
            # --------------------------------------------------

            gender_encoded = {
                "Male": 1,
                "Female": 0,
                "Other": 2
            }[gender]

            married_encoded = {
                "Yes": 1,
                "No": 0
            }[ever_married]

            hypertension_encoded = {
                "Yes": 1,
                "No": 0
            }[hypertension]

            heart_disease_encoded = {
                "Yes": 1,
                "No": 0
            }[heart_disease]

            residence_encoded = {
                "Urban": 1,
                "Rural": 0
            }[residence_type]

            work_encoded = {
                "Private": 2,
                "Self-employed": 3,
                "Govt_job": 0,
                "children": 1,
                "Never_worked": 4
            }[work_type]

            smoking_encoded = {
                "never smoked": 1,
                "formerly smoked": 0,
                "smokes": 2,
                "Unknown": 3
            }[smoking_status]


            # --------------------------------------------------
            # CREATE INPUT DATAFRAME
            # --------------------------------------------------

            input_data = pd.DataFrame(
                [[
                    gender_encoded,
                    age,
                    hypertension_encoded,
                    heart_disease_encoded,
                    married_encoded,
                    work_encoded,
                    residence_encoded,
                    avg_glucose_level,
                    bmi,
                    smoking_encoded
                ]],
                columns=[
                    "gender",
                    "age",
                    "hypertension",
                    "heart_disease",
                    "ever_married",
                    "work_type",
                    "Residence_type",
                    "avg_glucose_level",
                    "bmi",
                    "smoking_status"
                ]
            )


            # --------------------------------------------------
            # ALIGN FEATURES WITH TRAINED MODEL
            # --------------------------------------------------

            try:

                input_data = input_data.reindex(
                    columns=features,
                    fill_value=0
                )

                prediction = model.predict(input_data)

                if hasattr(model, "predict_proba"):

                    probability = model.predict_proba(
                        input_data
                    )[0][1]

                    risk = probability * 100

                else:

                    risk = float(prediction[0]) * 100


                # --------------------------------------------------
                # STORE ASSESSMENT
                # --------------------------------------------------

                assessment = {
                    "Patient ID": patient_id,
                    "Age": age,
                    "Gender": gender,
                    "Hypertension": hypertension,
                    "Heart Disease": heart_disease,
                    "BMI": bmi,
                    "Glucose": avg_glucose_level,
                    "Smoking": smoking_status,
                    "Risk": round(risk, 2),
                    "Prediction": int(prediction[0])
                }

                st.session_state.assessment_history.append(
                    assessment
                )


                # --------------------------------------------------
                # RESULT
                # --------------------------------------------------

                st.markdown("---")

                st.markdown(
                    "## 📊 Assessment Result"
                )

                result_col1, result_col2 = st.columns(2)

                with result_col1:

                    st.metric(
                        "Stroke Risk",
                        f"{risk:.2f}%"
                    )

                with result_col2:

                    if prediction[0] == 1:

                        st.error(
                            "⚠️ Higher Stroke Risk"
                        )

                    else:

                        st.success(
                            "✅ Lower Stroke Risk"
                        )


                # --------------------------------------------------
                # RISK MESSAGE
                # --------------------------------------------------

                if risk < 30:

                    st.success(
                        "🟢 The estimated risk is relatively low."
                    )

                elif risk < 70:

                    st.warning(
                        "🟡 The estimated risk is moderate."
                    )

                else:

                    st.error(
                        "🔴 The estimated risk is high."
                    )

                # --------------------------------------------------
                # RISK FACTORS
                # --------------------------------------------------

                st.markdown("---")
                st.markdown("## 📋 Risk Factors")

                risk_factor_found = False

                if age > 60:
                    st.warning("Age above 60")
                    risk_factor_found = True

                if bmi > 30:
                    st.warning("High BMI")
                    risk_factor_found = True

                if avg_glucose_level > 180:
                    st.warning("High Blood Glucose")
                    risk_factor_found = True

                if hypertension == "Yes":
                    st.warning("Hypertension")
                    risk_factor_found = True

                if heart_disease == "Yes":
                    st.warning("Heart Disease")
                    risk_factor_found = True

                if smoking_status == "smokes":
                    st.warning("Current smoking")
                    risk_factor_found = True

                if not risk_factor_found:
                    st.success("No major rule-based risk factors were identified from the entered values.")

                st.markdown("## 💡 Health Recommendations")

                if prediction[0] == 1:
                    st.write("• Maintain healthy blood pressure")
                    st.write("• Reduce sugar intake")
                    st.write("• Exercise regularly")
                    st.write("• Avoid smoking and alcohol")
                    st.write("• Consult a qualified healthcare professional")
                else:
                    st.write("• Continue a healthy lifestyle")
                    st.write("• Exercise regularly")
                    st.write("• Eat fruits and vegetables")
                    st.write("• Get regular health check-ups")

                if age > 50:
                    st.write("• Maintain regular health check-ups.")

                if avg_glucose_level > 140:
                    st.write("• Monitor blood glucose regularly.")

                if bmi > 30:
                    st.write("• Work toward a healthy weight through diet and exercise.")

                if hypertension == "Yes":
                    st.write("• Keep blood pressure under control.")

                if smoking_status == "smokes":
                    st.write("• Consider quitting smoking to reduce stroke risk.")

                st.info(
                    "⚠️ This application is for educational purposes only and should not replace professional medical advice."
                )


            except Exception as e:

                st.error(
                    "⚠️ Unable to generate the prediction."
                )

                st.exception(e)

# ==========================================================
# ASSESSMENT HISTORY
# ==========================================================

elif page == "📊 Assessment History":

    st.markdown(
        """
        <div class="info-card">

        ## 📊 Assessment History

        Review stroke-risk assessments completed during this session.

        </div>
        """,
        unsafe_allow_html=True
    )

    history = st.session_state.assessment_history

    if history:
        history_df = pd.DataFrame(history)

        st.metric(
            "Total Assessments",
            len(history_df)
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        st.markdown("### 📥 Export History")

        csv_data = history_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Assessment History (CSV)",
            data=csv_data,
            file_name="neuroassist_assessment_history.csv",
            mime="text/csv",
            use_container_width=True
        )

        st.markdown("---")

        if st.button(
            "🗑️ Clear Assessment History",
            use_container_width=True
        ):
            st.session_state.assessment_history = []
            st.rerun()

    else:
        st.info(
            "No assessments have been stored yet. "
            "Complete a Patient Assessment to see it here."
        )


# ==========================================================
# ABOUT
# ==========================================================

elif page == "ℹ️ About":

    st.markdown(
        """
        <div class="info-card">

        ## ℹ️ About NeuroAssist AI

        **NeuroAssist AI** is an M.Sc. Health Informatics project
        developed as an AI-assisted stroke risk assessment and
        clinical decision-support prototype.

        The application uses a trained **Random Forest machine-learning
        model** to estimate stroke risk from demographic and clinical
        information entered by the user.

        ### 🔬 Machine Learning

        - Model: Random Forest
        - Model file: `model.pkl`
        - Feature configuration: `features.pkl`
        - Prediction type: Stroke-risk classification
        - Risk score: Model probability when available

        ### ⚠️ Important

        This application is an educational prototype. It is not a
        diagnostic system and should not be used as a substitute for
        professional medical assessment or treatment.

        </div>
        """,
        unsafe_allow_html=True
    )


# ==========================================================
# FOOTER
# ==========================================================

st.markdown(
    """
    <div class="footer">

    🧠 <b>NeuroAssist AI</b><br>

    AI-Assisted Stroke Risk Assessment & Clinical Decision Support<br>

    M.Sc. Health Informatics Project

    </div>
    """,
    unsafe_allow_html=True
)
