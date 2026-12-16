import streamlit as st

home = st.Page(
    "Home.py",
    title="Home",
    icon="🏠",
    default=True
)

brain_mri = st.Page(
    "Brain_MRI/app.py",
    title="Brain MRI Tumor Detection",
    icon="🧠"
)

nids = st.Page(
    "NIDS/app.py",
    title="Network Intrusion Detection",
    icon="🛡️"
)

navigation = st.navigation([
    home,
    brain_mri,
    nids
])

navigation.run()
