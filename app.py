import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image
import os

st.set_page_config(
    page_title="AI Waste Classifier",
    page_icon="♻️",
    layout="centered"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.keras")
LABELS_PATH = os.path.join(BASE_DIR, "models", "labels.json")

st.title("♻️ AI Waste Classifier")
st.write("AI-powered waste classification system")
st.caption("Classify waste into Plastic, Paper and Metal")

@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(MODEL_PATH)

    with open(LABELS_PATH, "r") as f:
        labels = json.load(f)

    return model, labels

try:
    model, labels = load_model()
except Exception as e:
    st.error("Unable to load AI model.")
    st.exception(e)
    st.stop()

uploaded_file = st.file_uploader(
    "Upload a waste image",
    type=["jpg", "jpeg", "png", "webp"]
)

guidance = {
    "Plastic": "Place plastic waste in the appropriate recycling bin.",
    "Paper": "Keep paper dry and place it in the paper recycling bin.",
    "Metal": "Separate metal cans and containers for metal recycling."
}

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded image",
        use_container_width=True
    )

    if st.button("Classify Waste", type="primary"):

        with st.spinner("AI is analyzing the image..."):

            resized = image.resize((224, 224))
            array = np.array(resized, dtype=np.float32)
            array = np.expand_dims(array, axis=0)

            predictions = model.predict(array, verbose=0)[0]

            index = int(np.argmax(predictions))
            category = labels[index]
            confidence = float(predictions[index]) * 100

        st.success("Classification completed!")
        st.subheader("Prediction: " + category)
        st.metric("Confidence", f"{confidence:.2f}%")
        st.progress(float(predictions[index]))

        st.info(guidance.get(category, "Please check the waste category."))

        st.caption(
            "AI prediction is an assistance tool. "
            "Please verify uncertain classifications manually."
        )

st.divider()
st.caption("AI Waste Classifier | Academic Project")
