import streamlit as st
import pickle
import numpy as np

st.set_page_config(
    page_title="Freelance Cost Estimator",
    page_icon="💼",
    layout="centered"
)

model = pickle.load(
    open("models/stacking_regressor.pkl", "rb")
)

scaler = pickle.load(
    open("models/scaler.pkl", "rb")
)

st.markdown("""
<style>

.stApp{
background:linear-gradient(
135deg,
#0f172a,
#1e293b,
#334155
);
}

.title{
text-align:center;
font-size:42px;
font-weight:bold;
color:#38bdf8;
}

.subtitle{
text-align:center;
font-size:18px;
color:white;
margin-bottom:20px;
}

.result{
background:linear-gradient(
135deg,
#10b981,
#22c55e
);
padding:20px;
border-radius:15px;
text-align:center;
font-size:28px;
font-weight:bold;
color:white;
margin-top:20px;
}

</style>
""", unsafe_allow_html=True)

st.markdown(
'<div class="title">AI Freelance Project Cost Estimator</div>',
unsafe_allow_html=True
)

st.markdown(
'<div class="subtitle">Predict project budget using Stacking Regression</div>',
unsafe_allow_html=True
)

complexity = st.slider(
"Project Complexity",
1,
10,
5
)

hours = st.slider(
"Development Hours",
20,
1000,
200
)

features = st.slider(
"Number of Features",
1,
100,
15
)

team = st.slider(
"Team Members",
1,
20,
3
)

client = st.slider(
"Client Experience Level",
1,
5,
3
)

duration = st.slider(
"Duration (Months)",
1,
12,
3
)

if st.button("Estimate Budget"):

    data = np.array([
        [
            complexity,
            hours,
            features,
            team,
            client,
            duration
        ]
    ])

    scaled = scaler.transform(data)

    prediction = model.predict(scaled)

    st.markdown(
        f"""
        <div class='result'>
        Estimated Budget<br>
        $ {prediction[0]:,.2f}
        </div>
        """,
        unsafe_allow_html=True
    )