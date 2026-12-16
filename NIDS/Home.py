import streamlit as st

st.set_page_config(
    page_title="AI Application Hub",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 AI APPLICATION HUB")

st.subheader("One Platform | Multiple AI Projects")

st.write(
    "Welcome to AI Application Hub! "
    "Explore our Artificial Intelligence applications."
)

st.divider()

col1, col2 = st.columns(2)

with col1:
    st.header("🧠 Brain MRI Tumor Detection")
    st.write(
        "AI-powered brain MRI image classification "
        "using a trained deep learning model."
    )

with col2:
    st.header("🛡️ Network Intrusion Detection")
    st.write(
        "Machine learning-based network traffic "
        "analysis and anomaly detection."
    )

st.divider()

st.success("Select a project from the navigation menu.")
