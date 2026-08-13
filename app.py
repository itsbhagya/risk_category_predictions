import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st

# Page Configuration
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling
st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-title {
        font-size: 1.1rem;
        text-align: center;
        color: #555555;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        text-align: center;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# Load Model with caching
@st.cache_resource
def load_model(file_path="risk_category.pkl"):
    if not os.path.exists(file_path):
        st.error(
            f"⚠️ Model file `{file_path}` not found in the current directory."
        )
        st.stop()
    with open(file_path, "rb") as f:
        model = pickle.load(f)
    return model


model = load_model()

# Header Section
st.markdown(
    "<div class='main-title'>🎓 Student Performance Predictor</div>",
    unsafe_allow_html=True,
)
st.markdown(
    "<div class='sub-title'>Predict student classification outcomes using machine learning based on academic and background features.</div>",
    unsafe_allow_html=True,
)

st.divider()

# Input Form
with st.form("prediction_form"):
    st.subheader("📋 Enter Student Information")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 📚 Academic Metrics")

        attendance = st.slider(
            "Attendance Rate (%)",
            min_value=0.0,
            max_value=100.0,
            value=85.0,
            step=1.0,
            help="Overall class attendance percentage",
        )

        study_hours = st.number_input(
            "Weekly Study Hours",
            min_value=0.0,
            max_value=100.0,
            value=15.0,
            step=0.5,
            help="Average hours spent studying per week",
        )

        assignments_pct = st.slider(
            "Assignments Completed (%)",
            min_value=0.0,
            max_value=100.0,
            value=80.0,
            step=1.0,
        )

        previous_grade = st.number_input(
            "Previous Grade",
            min_value=0.0,
            max_value=100.0,
            value=75.0,
            step=1.0,
        )

        final_score = st.number_input(
            "Final Score / Test Score",
            min_value=0.0,
            max_value=100.0,
            value=78.0,
            step=1.0,
        )

        past_failures = st.selectbox(
            "Number of Past Failures",
            options=[0, 1, 2, 3, 4],
            index=0,
        )

    with col2:
        st.markdown("### 🏡 Personal & Background Factors")

        parental_edu = st.selectbox(
            "Parental Education Level",
            options=[
                ("0 - None/Primary", 0),
                ("1 - High School", 1),
                ("2 - Some College", 2),
                ("3 - Bachelor's", 3),
                ("4 - Master's/Higher", 4),
            ],
            format_func=lambda x: x[0],
            index=2,
        )[1]

        family_income = st.selectbox(
            "Family Income Level",
            options=[("Low", 0), ("Medium", 1), ("High", 2)],
            format_func=lambda x: x[0],
            index=1,
        )[1]

        extracurricular = st.radio(
            "Extracurricular Activities",
            options=[("Yes", 1), ("No", 0)],
            format_func=lambda x: x[0],
            horizontal=True,
        )[1]

        internet_access = st.radio(
            "Internet Access at Home",
            options=[("Yes", 1), ("No", 0)],
            format_func=lambda x: x[0],
            horizontal=True,
        )[1]

    st.write("")
    submit_btn = st.form_submit_button(
        "⚡ Predict Performance Class", use_container_width=True
    )

# Prediction Result Section
if submit_btn:
    st.balloons()
    # Organize input array matching feature order:
    # ['attendance', 'study_hours', 'past_failures', 'assignments_completed_pct',
    #  'parental_education', 'family_income', 'extracurricular', 'internet_access',
    #  'previous_grade', 'final_score']

    features = pd.DataFrame(
        [
            {
                "attendance": attendance,
                "study_hours": study_hours,
                "past_failures": past_failures,
                "assignments_completed_pct": assignments_pct,
                "parental_education": parental_edu,
                "family_income": family_income,
                "extracurricular": extracurricular,
                "internet_access": internet_access,
                "previous_grade": previous_grade,
                "final_score": final_score,
            }
        ]
    )

    # Perform Prediction
    prediction = model.predict(features)[0]

    st.divider()
    st.subheader("🎉 Prediction Results")
    if prediction == 0:
        st.warning("⚠️ **Warning:** Student is in High-Risk category! Extra attention needed in attendance and study hours.")
    elif prediction == 1:
        st.info("ℹ️ **Notice:** Average performance. Encourage more assignment submissions.")
    else:
        st.success("🎉 **Great Job:** Excellent standing! Keep up the good work.")

    res_col1, res_col2 = st.columns([1, 2])

    with res_col1:
        st.metric(label="Predicted Class", value=f"Class {prediction}")
        st.write(f"**Final Score Progress:** {final_score}%")
        st.progress(int(final_score))

    with res_col2:
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(features)[0]
            classes = model.classes_

            prob_df = pd.DataFrame(
                {"Class": [f"Class {c}" for c in classes], "Probability": probabilities}
            ).set_index("Class")

            st.write("**Prediction Probabilities:**")
            st.bar_chart(prob_df)

    st.success("Prediction generated successfully!")
