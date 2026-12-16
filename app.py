import streamlit as st

home = st.Page(
    "Home.py",
    title="Home",
    icon="🏠",
    default=True
)

```python
brain_mri = st.Page(
    "Brain_MRI/app.py",
    title="Brain MRI Tumor Detection",
    icon="🧠",
    url_path="brain-mri"
)

nids = st.Page(
    "NIDS/app.py",
    title="Network Intrusion Detection",
    icon="🛡️",
    url_path="nids"
)
```

navigation = st.navigation([
    home,
    brain_mri,
    nids
])

navigation.run()
