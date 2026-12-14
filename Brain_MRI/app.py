import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, UnidentifiedImageError

# Keep these files in the same folder as app.py.
MODEL_PATH = Path("BrainScan_99_Best.keras")
CLASS_NAMES_PATH = Path("class_names.json")
IMAGE_SIZE = (224, 224)

st.set_page_config(page_title="Brain MRI AI Demo", page_icon="🧠", layout="centered")

st.title("🧠 Brain MRI Image Classifier")
st.warning(
    "EDUCATIONAL RESEARCH DEMO ONLY — This app is not a medical device and "
    "cannot diagnose, exclude, or rule out a brain tumour. Do not use it to "
    "make treatment or emergency-care decisions."
)

st.write(
    "Upload a brain MRI image. The model will return one of the four image "
    "classes it was trained on: glioma, meningioma, notumor, or pituitary."
)

@st.cache_resource
def load_artifacts():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    if not CLASS_NAMES_PATH.exists():
        raise FileNotFoundError(f"Class names file not found: {CLASS_NAMES_PATH}")

    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    with CLASS_NAMES_PATH.open("r", encoding="utf-8") as f:
        class_names = json.load(f)

    if not isinstance(class_names, list) or len(class_names) != 4:
        raise ValueError("class_names.json must contain the four model classes.")
    return model, class_names

uploaded_file = st.file_uploader(
    "Choose an MRI image",
    type=["jpg", "jpeg", "png", "bmp", "webp"],
    accept_multiple_files=False,
    help="Only image files are accepted."
)

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded image", use_container_width=True)

        if st.button("Analyse image", type="primary"):
            with st.spinner("Running the model..."):
                model, class_names = load_artifacts()

                # The notebook's EfficientNetB0 model was trained with 224x224
                # RGB images in the 0–255 range. Do not add extra rescaling here.
                resized = image.resize(IMAGE_SIZE)
                image_array = np.asarray(resized, dtype=np.float32)
                batch = np.expand_dims(image_array, axis=0)

                probabilities = model.predict(batch, verbose=0)[0]

                if len(probabilities) != len(class_names):
                    st.error(
                        "The model output count does not match class_names.json. "
                        "Check that both files came from the same training run."
                    )
                    st.stop()

                predicted_index = int(np.argmax(probabilities))
                predicted_class = str(class_names[predicted_index]).lower()
                score = float(probabilities[predicted_index])

            st.subheader("Model output")
            st.write(f"**Predicted class:** `{predicted_class}`")
            st.write(f"**Model score for this class:** {score:.1%}")
            st.caption(
                "This score is not a probability that the person has or does "
                "not have a tumour. It is the model's score among its four classes."
            )

            tumour_classes = {"glioma", "meningioma", "pituitary"}

            if predicted_class in tumour_classes:
                st.error(
                    f"AI screening flag: a tumour-labelled class "
                    f"({predicted_class}) was predicted."
                )
                st.info(
                    "Please arrange prompt review by a qualified doctor, such "
                    "as a radiologist or neurologist. Only a clinician reviewing "
                    "the full scan and clinical history can determine what it means."
                )
            elif predicted_class == "notumor":
                st.success("AI screening flag: the model predicted the `notumor` class.")
                st.info(
                    "This does NOT rule out a tumour or mean that the scan is normal. "
                    "Please have the MRI report and scan reviewed by your doctor, "
                    "especially if symptoms are present."
                )
            else:
                st.warning(
                    "The model returned an unexpected class label. Do not interpret "
                    "this result; check the model and class_names.json files."
                )

            st.subheader("Scores for all model classes")
            for label, value in sorted(
                zip(class_names, probabilities), key=lambda item: item[1], reverse=True
            ):
                st.write(f"{label}: {float(value):.1%}")
                st.progress(float(np.clip(value, 0.0, 1.0)))

            st.caption(
                "Important: this prototype has not been established as safe or "
                "accurate for clinical use. A model can miss disease or produce "
                "incorrect predictions. Never delay medical care based on this app."
            )

    except (UnidentifiedImageError, OSError):
        st.error("The uploaded file could not be read as a valid image.")
    except Exception as exc:
        st.error(f"Could not run prediction: {exc}")
else:
    st.info("Upload a JPG, JPEG, PNG, BMP, or WEBP image to begin.")
