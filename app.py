import streamlit as st

st.set_page_config(
    page_title="AI Application Hub",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 AI APPLICATION HUB")
st.subheader("One Platform | Multiple AI Projects")

st.write("Welcome! Explore our Artificial Intelligence projects.")

st.divider()

col1, col2 = st.columns(2)

with col1:
    st.header("🧠 Brain MRI Tumor Detection")
    st.write("AI-powered brain MRI image classification.")

with col2:
    st.header("🛡️ Network Intrusion Detection")
    st.write("Machine Learning-based network intrusion detection.")

st.divider()
st.success("Welcome to AI Application Hub!")
