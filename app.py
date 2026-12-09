# -*- coding: utf-8 -*-
"""肌少症患者抑郁风险预测 —— Streamlit 网页应用

本地运行：
    streamlit run app.py
部署：把本文件、ann_model.pkl、requirements.txt 一起推到 GitHub，
     在 https://share.streamlit.io 选择该仓库即可。
"""
import numpy as np
import pandas as pd
import pickle
import streamlit as st

st.set_page_config(page_title="Depression risk in sarcopenia", page_icon="🩺",
                   layout="centered")

# ---------- 模型里使用的 8 个变量（顺序必须与训练时一致）----------
FEATURES = [
    "self_perceived_health_3level_3",
    "life_satisfaction_3level_3",
    "pain_yes_1",
    "fall_yes_1",
    "sleep",
    "sex_raw_1",
    "digestive_1",
    "adl_difficulty_count",
]

@st.cache_resource
def load_model():
    with open("ann_model.pkl", "rb") as f:
        return pickle.load(f)

model = load_model()

st.title("Prediction of depression risk in patients with sarcopenia")
st.caption("CHARLS 2015 derivation cohort · ANN model (8 predictors) · "
           "For research use only, not a substitute for clinical judgement.")

with st.form("patient"):
    st.subheader("Patient characteristics")

    c1, c2 = st.columns(2)
    with c1:
        sex = st.radio("Gender", ["Female", "Male"], horizontal=True)
        srh = st.selectbox("Self-rated health", ["Good", "Fair", "Poor"], index=1)
        ls = st.selectbox("Life satisfaction", ["Good", "Fair", "Poor"], index=1)
    with c2:
        pain = st.radio("Pain", ["No", "Yes"], horizontal=True)
        fall = st.radio("History of falls", ["No", "Yes"], horizontal=True)
        digestive = st.radio("Digestive disease", ["No", "Yes"], horizontal=True)
        sleep = st.number_input("Sleep duration (hours)", 1.0, 14.5, 6.0, step=0.5)
        adl = st.slider("Number of ADL difficulties (0–6)", 0, 6, 0)

    submitted = st.form_submit_button("Estimate risk")

if submitted:
    x = pd.DataFrame([{
        "self_perceived_health_3level_3": int(srh == "Poor"),
        "life_satisfaction_3level_3": int(ls == "Poor"),
        "pain_yes_1": int(pain == "Yes"),
        "fall_yes_1": int(fall == "Yes"),
        "sleep": float(sleep),
        "sex_raw_1": int(sex == "Male"),
        "digestive_1": int(digestive == "Yes"),
        "adl_difficulty_count": int(adl),
    }])[FEATURES]

    p = float(model.predict_proba(x)[:, 1][0])

    if p < 0.30:
        band, colour = "Low risk", "green"
    elif p < 0.60:
        band, colour = "Intermediate risk", "orange"
    else:
        band, colour = "High risk", "red"

    st.subheader("Predicted probability")
    st.metric("Probability of depressive symptoms", f"{p*100:.1f}%")
    st.markdown(f"Risk category: :{colour}[**{band}**]")
    st.progress(min(p, 1.0))

    st.subheader("Input summary")
    st.dataframe(
        pd.DataFrame({
            "Variable": ["Gender", "Self-rated health", "Life satisfaction",
                         "Pain", "Falls", "Digestive disease", "Sleep (h)",
                         "ADL difficulties"],
            "Value": [sex, srh, ls, pain, fall, digestive, f"{sleep:g}", adl],
        }),
        hide_index=True, use_container_width=True,
    )
    st.info("This score is intended to support, not replace, clinical assessment.")

with st.expander("About the model"):
    st.write(
        "The model was developed in 1,382 patients with sarcopenia from the 2015 "
        "wave of the China Health and Retirement Longitudinal Study and externally "
        "validated in 983 patients from the 2013 wave. Eight predictors were "
        "selected by LASSO regression and an artificial neural network was used to "
        "estimate the probability of depressive symptoms (CESD-10 ≥ 10)."
    )
