import streamlit as st
import json
import os
from dotenv import load_dotenv

# Load environment variables BEFORE importing src.graph
load_dotenv()

from src.graph import app

st.set_page_config(page_title="Clinical Agent Sentinel", layout="wide")
st.title("🩺 Clinical Agent Sentinel")

with open("data/eval_cases.json", "r", encoding="utf-8") as f:
    eval_cases = json.load(f)

case_id = st.selectbox("Select a Clinical Case:", [c["case_id"] for c in eval_cases])
selected_case = next(c for c in eval_cases if c["case_id"] == case_id)

col1, col2 = st.columns(2)
with col1:
    st.write("### Demographics & Clinical History")
    st.json(selected_case["demographics"])

with col2:
    st.write("### Laboratory Values (Immunology)")
    st.json(selected_case["immunology"])

if st.button("Run LangGraph Pipeline"):
    initial_state = {
        "clinical_case": selected_case,
        "iteration_count": 0,
        "warning_flag": False,
        "retrieved_guidelines": []
    }
    
    with st.spinner("Processing LangGraph nodes..."):
        result = app.invoke(initial_state)
    
    col3, col4 = st.columns(2)
    with col3:
        st.write("### 🤖 Proposed Diagnosis (Generator)")
        st.json(result.get("diagnostic_output", {}))
    
    with col4:
        st.write("### ⚖️ Auditor Verdict (Critic)")
        st.json(result.get("audit_result", {}))
    
    if result.get("warning_flag"):
        st.warning("⚠️ Maximum iterations reached without passing validation.")
    
    st.write("### 👤 Human Review")
    btn1, btn2 = st.columns(2)
    with btn1:
        if st.button("✅ Approve Diagnosis"):
            st.success("Diagnosis officially approved by the specialist.")
    with btn2:
        if st.button("❌ Reject Diagnosis"):
            st.error("Diagnosis rejected.")