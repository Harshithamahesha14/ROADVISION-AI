

import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os
import io

st.set_page_config(
    page_title="ROADVISION AI",
    page_icon="🛰️",
    layout="wide"
)

PROJECT_PATH = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

UNET_PATH = os.path.join(
    PROJECT_PATH, "unet_road_extraction.keras"
)

DEEPLAB_PATH = os.path.join(
    PROJECT_PATH, "deeplabv3_road_extraction.keras"
)

# ---------- CUSTOM DESIGN ----------

st.markdown("""
<style>
.stApp {
    background: #0B1220;
    color: #F1F5F9;
}
.block-container {
    padding-top: 2rem;
    max-width: 1250px;
}
h1, h2, h3 {
    color: #F1F5F9 !important;
}
p, label, span {
    color: #CBD5E1;
}
div[data-testid="stMetric"] {
    background: #17263A;
    padding: 18px;
    border-radius: 14px;
    border: 1px solid #29415C;
}
.stButton > button {
    background: linear-gradient(90deg, #06B6D4, #2563EB);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.65rem 1.2rem;
    font-weight: bold;
    width: 100%;
}
.stButton > button:hover {
    border: 1px solid #67E8F9;
    color: white;
}
div[data-testid="stFileUploader"] {
    background: #17263A;
    border-radius: 12px;
    padding: 12px;
}
hr {
    border-color: #29415C;
}
</style>
""", unsafe_allow_html=True)

# ---------- MODEL LOADING ----------

@st.cache_resource
def load_model(path):
    return tf.keras.models.load_model(
        path, compile=False
    )

# ---------- HEADER ----------

st.markdown("""
# 🛰️ ROADVISION AI
### Intelligent Geospatial Road Extraction Platform

AI-powered road network extraction from satellite imagery
using deep learning.
""")

st.caption(
    "RESEARCH PROJECT | ARTIFICIAL INTELLIGENCE & MACHINE LEARNING"
)

st.divider()

# ---------- NAVIGATION ----------

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "🏠 Overview",
        "🔬 AI Analysis",
        "📊 Model Comparison",
        "💡 Research & Innovation",
        "ℹ️ About Project"
    ]
)

# ---------- OVERVIEW ----------

if page == "🏠 Overview":

    st.title("Mapping the invisible. Connecting the world.")

    st.write(
        "Transform satellite imagery into meaningful road "
        "network information using deep learning."
    )

    st.markdown("### Platform Capabilities")

    c1, c2, c3 = st.columns(3)

    c1.metric("AI Architectures", "02")
    c2.metric("Input Resolution", "256 × 256")
    c3.metric("Dataset", "DeepGlobe Roads")

    st.divider()

    st.subheader("How the system works")

    a, b, c = st.columns(3)

    a.markdown("### 01 📡")
    a.write("Upload satellite imagery.")

    b.markdown("### 02 🧠")
    b.write("Choose a deep learning model.")

    c.markdown("### 03 🗺️")
    c.write("Extract and visualize road masks.")

    st.info(
        "Explore AI Analysis to test your trained road "
        "extraction models."
    )

# ---------- AI ANALYSIS ----------

elif page == "🔬 AI Analysis":

    st.title("AI Road Extraction Workspace")

    model_choice = st.selectbox(
        "Select AI Architecture",
        ["U-Net", "DeepLabV3+"]
    )

    uploaded_file = st.file_uploader(
        "Upload Satellite Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        st.subheader("Input Satellite Image")

        st.image(
            image,
            use_container_width=True
        )

        if st.button("🚀 Extract Road Network"):

            model_path = (
                UNET_PATH if model_choice == "U-Net"
                else DEEPLAB_PATH
            )

            if not os.path.exists(model_path):

                st.error("Model file not found in project folder.")

            else:

                try:
                    with st.spinner(
                        "AI is analysing satellite imagery..."
                    ):

                        model = load_model(model_path)

                        resized = image.resize(
                            (256, 256),
                            Image.Resampling.BILINEAR
                        )

                        array = np.array(
                            resized, dtype=np.float32
                        ) / 255.0

                        prediction = model.predict(
                            np.expand_dims(array, axis=0),
                            verbose=0
                        )[0, :, :, 0]

                        mask = (
                            prediction > 0.5
                        ).astype(np.uint8) * 255

                    st.success("Road extraction completed!")

                    st.subheader("Prediction Results")

                    col1, col2 = st.columns(2)

                    with col1:
                        st.image(
                            resized,
                            caption="Original Image",
                            use_container_width=True
                        )

                    with col2:
                        st.image(
                            mask,
                            caption="Predicted Road Mask",
                            use_container_width=True
                        )

                    st.subheader("Prediction Confidence")

                    st.image(
                        prediction,
                        caption="Model Probability Map",
                        clamp=True,
                        use_container_width=True
                    )

                    buffer = io.BytesIO()

                    Image.fromarray(mask).save(
                        buffer, format="PNG"
                    )

                    st.download_button(
                        "⬇️ Download Road Mask",
                        data=buffer.getvalue(),
                        file_name="road_mask.png",
                        mime="image/png"
                    )

                except Exception as error:
                    st.error("Prediction failed.")
                    st.exception(error)

# ---------- MODEL COMPARISON ----------

elif page == "📊 Model Comparison":

    st.title("Model Performance Dashboard")

    st.write(
        "Evaluation results measured on the 1,226-image "
        "evaluation dataset."
    )

    st.caption(
        "Metrics are pooled pixel-level measurements."
    )

    metrics = {
        "IoU": [41.13, 31.62],
        "Precision": [76.01, 65.78],
        "Recall": [47.26, 37.84],
        "F1-score": [58.28, 48.04]
    }

    for metric, values in metrics.items():

        st.subheader(metric)

        col1, col2 = st.columns(2)

        col1.metric("U-Net", f"{values[0]:.2f}%")
        col2.metric("DeepLabV3+", f"{values[1]:.2f}%")

        st.progress(values[0] / 100)

        st.caption(
            f"U-Net: {values[0]:.2f}% | "
            f"DeepLabV3+: {values[1]:.2f}%"
        )

    st.info(
        "On this evaluation dataset, U-Net achieved higher "
        "scores than DeepLabV3+. This does not establish "
        "universal superiority."
    )

# ---------- RESEARCH & INNOVATION ----------

elif page == "💡 Research & Innovation":

    st.title("Research & Innovation")

    st.subheader("Problem Statement")

    st.write(
        "Road extraction from satellite images is challenging "
        "because of geographical differences, complex "
        "backgrounds and unclear road boundaries."
    )

    st.subheader("Proposed Research Direction")

    st.markdown("""
    **1. Uncertainty Awareness**

    Identify predictions where the model has low confidence.

    **2. Connectivity Preservation**

    Study whether extracted road segments form connected
    and meaningful road networks.

    **3. Geographical Contradiction Detection**

    Proposed module to investigate suspicious road
    connections that conflict with geographical evidence.
    """)

    st.warning(
        "These are research directions. The additional "
        "uncertainty and contradiction modules are not yet "
        "implemented in the current trained models."
    )

# ---------- ABOUT PROJECT ----------

elif page == "ℹ️ About Project":

    st.title("About ROADVISION AI")

    st.write(
        "ROADVISION AI is a deep learning research project "
        "focused on extracting road networks from satellite "
        "imagery."
    )

    st.subheader("Technologies Used")

    st.markdown("""
    - Python
    - TensorFlow and Keras
    - U-Net
    - DeepLabV3+
    - MobileNetV2
    - NumPy
    - OpenCV
    - Streamlit
    """)

    st.subheader("Dataset")

    st.write(
        "DeepGlobe Road Extraction Dataset"
    )

    st.subheader("Research Objective")

    st.write(
        "To investigate robust and reliable road extraction "
        "under geographical domain shift."
    )

# ---------- FOOTER ----------

st.divider()

st.caption(
    "ROADVISION AI | Deep Learning Research Project | 2026"
)

