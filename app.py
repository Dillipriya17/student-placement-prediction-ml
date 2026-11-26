
import streamlit as st
import pandas as pd
import joblib

# Load the trained pipeline
model = joblib.load("placement_model.pkl")

st.set_page_config(
    page_title="Student Placement Prediction",
    page_icon="🎓",
    layout="centered"
)

st.title("🎓 Student Placement Prediction")
st.write("Predict student placement status using Machine Learning.")

st.divider()

st.subheader("Enter Student Details")

# Student inputs
gender = st.selectbox("Gender", ["M", "F"])

ssc_p = st.number_input(
    "SSC Percentage",
    min_value=0.0,
    max_value=100.0,
    value=75.0
)

ssc_b = st.selectbox("SSC Board", ["Central", "Others"])

hsc_p = st.number_input(
    "HSC Percentage",
    min_value=0.0,
    max_value=100.0,
    value=75.0
)

hsc_b = st.selectbox("HSC Board", ["Central", "Others"])

hsc_s = st.selectbox(
    "HSC Stream",
    ["Commerce", "Science", "Arts"]
)

degree_p = st.number_input(
    "Degree Percentage",
    min_value=0.0,
    max_value=100.0,
    value=75.0
)

degree_t = st.selectbox(
    "Degree Type",
    ["Sci&Tech", "Comm&Mgmt", "Others"]
)

workex = st.selectbox("Work Experience", ["Yes", "No"])

etest_p = st.number_input(
    "Employability Test Percentage",
    min_value=0.0,
    max_value=100.0,
    value=70.0
)

specialisation = st.selectbox(
    "MBA Specialization",
    ["Mkt&Fin", "Mkt&HR"]
)

mba_p = st.number_input(
    "MBA Percentage",
    min_value=0.0,
    max_value=100.0,
    value=70.0
)

# Prediction
if st.button("Predict Placement", type="primary"):

    input_data = pd.DataFrame([{
        "gender": gender,
        "ssc_p": ssc_p,
        "ssc_b": ssc_b,
        "hsc_p": hsc_p,
        "hsc_b": hsc_b,
        "hsc_s": hsc_s,
        "degree_p": degree_p,
        "degree_t": degree_t,
        "workex": workex,
        "etest_p": etest_p,
        "specialisation": specialisation,
        "mba_p": mba_p
    }])

    prediction = model.predict(input_data)[0]

    st.divider()
    st.subheader("Prediction Result")

    if prediction == "Placed":
        st.success("🎉 Prediction: Student is likely to be PLACED")
    else:
        st.warning("Prediction: Student may NOT be placed")

    # Display probability
    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(input_data)[0]

        classes = model.classes_

        probability_df = pd.DataFrame({
            "Status": classes,
            "Probability (%)": probabilities * 100
        })

        st.write("Prediction Probability")

        st.dataframe(
            probability_df.round(2),
            use_container_width=True
        )

        st.bar_chart(
            probability_df.set_index("Status")["Probability (%)"]
        )

st.divider()

st.caption(
    "Student Placement Prediction | Machine Learning Classification Project"
)
