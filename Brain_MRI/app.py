import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, UnidentifiedImageError
from huggingface_hub import hf_hub_download


# --------------------------------------------------
# 1. APP CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Brain MRI AI Demo",
    page_icon="🧠",
    layout="centered"
)

st.title("🧠 Brain MRI Image Classifier")

st.warning(
    "EDUCATIONAL RESEARCH DEMO ONLY — This app is not a medical device "
    "and cannot diagnose, exclude, or rule out a brain tumour. Do not use "
    "it to make treatment or emergency-care decisions."
)

st.write(
    "Upload a brain MRI image. The model will return one of the four "
    "classes it was trained on: glioma, meningioma, notumor, or pituitary."
)


# --------------------------------------------------
# 2. FILE PATHS AND MODEL SETTINGS
# --------------------------------------------------

CLASS_NAMES_PATH = Path(__file__).parent / "class_names.json"

IMAGE_SIZE = (224, 224)

HF_REPO_ID = "Varun1129/Brain-MRI-Tumor-Detection"
MODEL_FILENAME = "BrainScan_99_Best.keras"


# --------------------------------------------------
# 3. LOAD MODEL AND CLASS NAMES
# --------------------------------------------------

@st.cache_resource
def load_artifacts():

    # Download the model from Hugging Face
    model_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=MODEL_FILENAME
    )

    # Check class names file
    if not CLASS_NAMES_PATH.exists():
        raise FileNotFoundError(
            f"class_names.json not found: {CLASS_NAMES_PATH}"
        )

    # Load trained model
    model = tf.keras.models.load_model(
        model_path,
        compile=False
    )

    # Load class names
    with CLASS_NAMES_PATH.open("r", encoding="utf-8") as file:
        class_names = json.load(file)

    if not isinstance(class_names, list) or len(class_names) != 4:
        raise ValueError(
            "class_names.json must contain exactly four classes."
        )

    return model, class_names


# --------------------------------------------------
# 4. IMAGE UPLOAD
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Choose a brain MRI image",
    type=["jpg", "jpeg", "png", "bmp", "webp"],
    accept_multiple_files=False,
    help="Only image files are accepted."
)


# --------------------------------------------------
# 5. IMAGE PREDICTION
# --------------------------------------------------

if uploaded_file is not None:

    try:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Brain MRI Image",
            use_container_width=True
        )

        if st.button("Analyse Image", type="primary"):

            with st.spinner(
                "Loading AI model and analysing the MRI image..."
            ):

                model, class_names = load_artifacts()

                # Resize image to model input dimensions
                resized = image.resize(IMAGE_SIZE)

                # Convert image into NumPy array
                image_array = np.asarray(
                    resized,
                    dtype=np.float32
                )

                # Add batch dimension
                batch = np.expand_dims(image_array, axis=0)

                # Generate prediction
                probabilities = model.predict(
                    batch,
                    verbose=0
                )[0]

                if len(probabilities) != len(class_names):
                    st.error(
                        "Model output count does not match "
                        "class_names.json."
                    )
                    st.stop()

                # Get predicted class
                predicted_index = int(np.argmax(probabilities))

                predicted_class = str(
                    class_names[predicted_index]
                ).lower()

                score = float(probabilities[predicted_index])

            # --------------------------------------------------
            # 6. DISPLAY PREDICTION
            # --------------------------------------------------

            st.subheader("Model Output")

            st.write(
                f"**Predicted Class:** `{predicted_class}`"
            )

            st.write(
                f"**Model Score:** {score:.1%}"
            )

            st.caption(
                "This score is not the probability that a person "
                "has or does not have a tumour. It is the model's "
                "score among its four classes."
            )

            # --------------------------------------------------
            # 7. SCREENING FLAG
            # --------------------------------------------------

            tumour_classes = {
                "glioma",
                "meningioma",
                "pituitary"
            }

            if predicted_class in tumour_classes:

                st.error(
                    f"AI screening flag: a tumour-labelled class "
                    f"({predicted_class}) was predicted."
                )

                st.info(
                    "Please arrange prompt review by a qualified "
                    "doctor, such as a radiologist or neurologist. "
                    "Only a clinician reviewing the full scan and "
                    "clinical history can determine what it means."
                )

            elif predicted_class == "notumor":

                st.success(
                    "AI screening flag: the model predicted "
                    "the notumor class."
                )

                st.info(
                    "This does NOT rule out a tumour or mean that "
                    "the scan is normal. Please have the MRI report "
                    "and scan reviewed by your doctor, especially "
                    "if symptoms are present."
                )

            else:

                st.warning(
                    "Unexpected class label returned. "
                    "Check the model and class_names.json files."
                )

            # --------------------------------------------------
            # 8. DISPLAY ALL CLASS SCORES
            # --------------------------------------------------

            st.subheader("Scores for All Model Classes")

            for label, value in sorted(
                zip(class_names, probabilities),
                key=lambda item: item[1],
                reverse=True
            ):

                st.write(
                    f"{label}: {float(value):.1%}"
                )

                st.progress(
                    float(np.clip(value, 0.0, 1.0))
                )

            # --------------------------------------------------
            # 9. MEDICAL DISCLAIMER
            # --------------------------------------------------

            st.caption(
                "IMPORTANT: This prototype has not been established "
                "as safe or accurate for clinical use. A model can "
                "miss disease or produce incorrect predictions. "
                "Never delay medical care based on this app."
            )

    except (UnidentifiedImageError, OSError):

        st.error(
            "The uploaded file could not be read as a valid image."
        )

    except Exception as exc:

        st.error(
            f"Could not run prediction: {exc}"
        )

else:

    st.info(
        "Upload a JPG, JPEG, PNG, BMP, or WEBP image to begin."
    )MP, or WEBP image to begin.")
