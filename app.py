import streamlit as st
import pandas as pd
import numpy as np
import pickle

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Student Burnout Risk Predictor",
    page_icon="🎓",
    layout="wide"
)

# ── Load models ────────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    with open("DecisionTree_pipeline.pkl", "rb") as f:
        dt_model = pickle.load(f)
    with open("LogisticRegression_pipeline.pkl", "rb") as f:
        lr_model = pickle.load(f)
    return dt_model, lr_model

dt_model, lr_model = load_models()

# ── Header ─────────────────────────────────────────────────────────────────
st.title("🎓 Student Burnout Risk Predictor")
st.markdown(
    "Predict a student's **burnout risk level** (Low / Medium / High) "
    "based on their AI usage habits, academic performance, and behavioral indicators."
)
st.divider()

# ── Model selector ─────────────────────────────────────────────────────────
st.subheader("⚙️ Select Prediction Model")
model_choice = st.radio(
    label="Choose which trained model to use:",
    options=["Logistic Regression ⭐ (Recommended)", "Decision Tree"],
    horizontal=True,
    help="Logistic Regression achieved higher accuracy (53.59%) vs Decision Tree (52.54%) on the test set."
)

selected_model = lr_model if "Logistic" in model_choice else dt_model

st.divider()

# ── Input form ─────────────────────────────────────────────────────────────
st.subheader("📋 Student Information")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("**🎓 Academic Profile**")
    major = st.selectbox(
        "Major Category",
        ["Humanities", "Medical", "Business", "STEM", "Arts"]
    )
    year = st.selectbox(
        "Year of Study",
        ["Freshman", "Sophomore", "Junior", "Senior", "Graduate"]
    )
    pre_gpa = st.slider(
        "Pre-Semester GPA",
        min_value=1.0, max_value=4.0, value=3.15, step=0.01,
        help="GPA recorded before the semester started"
    )
    post_gpa = st.slider(
        "Post-Semester GPA",
        min_value=1.0, max_value=4.0, value=3.35, step=0.01,
        help="GPA recorded after the semester ended"
    )
    skill_retention = st.slider(
        "Skill Retention Score",
        min_value=10, max_value=100, value=76,
        help="Score measuring how well academic skills are retained (10–100)"
    )

with col2:
    st.markdown("**🤖 AI Usage**")
    weekly_ai_hours = st.slider(
        "Weekly GenAI Hours",
        min_value=0.0, max_value=40.0, value=8.0, step=0.5,
        help="Hours per week spent using Generative AI tools"
    )
    use_case = st.selectbox(
        "Primary Use Case",
        ["Copywriting/Drafting", "Ideation", "Summarizing_Reading",
         "Debugging/Troubleshooting", "Direct_Answer_Generation"]
    )
    prompt_skill = st.selectbox(
        "Prompt Engineering Skill",
        ["Beginner", "Intermediate", "Advanced"]
    )
    tool_diversity = st.slider(
        "Tool Diversity",
        min_value=1, max_value=5, value=3,
        help="Number of different AI tools used (1–5)"
    )
    paid_sub = st.selectbox(
        "Paid AI Subscription",
        options=[0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No",
        help="Whether the student has a paid AI subscription"
    )

with col3:
    st.markdown("**📊 Study & Well-being**")
    trad_hours = st.slider(
        "Traditional Study Hours / Week",
        min_value=1.0, max_value=36.0, value=11.0, step=0.5,
        help="Hours per week studying without AI"
    )
    ai_dependency = st.slider(
        "Perceived AI Dependency",
        min_value=1, max_value=10, value=4,
        help="Self-reported dependency on AI tools (1 = low, 10 = high)"
    )
    anxiety = st.slider(
        "Anxiety Level During Exams",
        min_value=1, max_value=10, value=4,
        help="Self-reported exam anxiety (1 = low, 10 = high)"
    )
    policy = st.selectbox(
        "Institutional Policy on AI",
        ["Allowed_With_Citation", "Actively_Encouraged", "Strict_Ban"]
    )

st.divider()

# ── Predict ────────────────────────────────────────────────────────────────
predict_btn = st.button("🔍 Predict Burnout Risk", use_container_width=True, type="primary")

if predict_btn:
    input_data = pd.DataFrame([{
        "Major_Category":            major,
        "Year_of_Study":             year,
        "Pre_Semester_GPA":          pre_gpa,
        "Weekly_GenAI_Hours":        weekly_ai_hours,
        "Primary_Use_Case":          use_case,
        "Prompt_Engineering_Skill":  prompt_skill,
        "Tool_Diversity":            tool_diversity,
        "Paid_Subscription":         paid_sub,
        "Traditional_Study_Hours":   trad_hours,
        "Perceived_AI_Dependency":   ai_dependency,
        "Institutional_Policy":      policy,
        "Anxiety_Level_During_Exams": anxiety,
        "Post_Semester_GPA":         post_gpa,
        "Skill_Retention_Score":     skill_retention
    }])

    prediction = selected_model.predict(input_data)[0]
    probabilities = selected_model.predict_proba(input_data)[0]
    classes = selected_model.named_steps["model"].classes_

    # ── Result card ────────────────────────────────────────────────────────
    st.subheader("🎯 Prediction Result")

    color_map = {"Low": "🟢", "Medium": "🟡", "High": "🔴"}
    label_map = {
        "Low":    "Low Risk — The student shows minimal signs of burnout.",
        "Medium": "Medium Risk — The student may be experiencing moderate stress. Monitor closely.",
        "High":   "High Risk — The student shows strong indicators of burnout. Intervention recommended."
    }

    icon = color_map.get(prediction, "⚪")
    st.markdown(
        f"<div style='padding:20px; border-radius:10px; background-color:#f0f2f6;'>"
        f"<h2 style='text-align:center'>{icon} {prediction} Burnout Risk</h2>"
        f"<p style='text-align:center; font-size:16px'>{label_map.get(prediction, '')}</p>"
        f"</div>",
        unsafe_allow_html=True
    )

    # ── Probability breakdown ──────────────────────────────────────────────
    st.markdown("#### 📊 Prediction Confidence")
    prob_df = pd.DataFrame({
        "Risk Level": classes,
        "Probability": [f"{p*100:.1f}%" for p in probabilities]
    }).set_index("Risk Level")

    col_a, col_b, col_c = st.columns(3)
    for col, cls, prob in zip([col_a, col_b, col_c], classes, probabilities):
        with col:
            st.metric(
                label=f"{color_map.get(cls, '')} {cls} Risk",
                value=f"{prob*100:.1f}%"
            )

    # ── Model used ─────────────────────────────────────────────────────────
    st.caption(f"Prediction made using: **{model_choice}**")

# ── Footer ─────────────────────────────────────────────────────────────────
st.divider()
st.markdown(
    "<p style='text-align:center; color:gray; font-size:13px'>"
    "Student Burnout Risk Predictor · AI & Data Science Project · Noureldeen Bassem"
    "</p>",
    unsafe_allow_html=True
)
