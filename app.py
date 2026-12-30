import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os

st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿",
    layout="centered"
)

MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "Models",
    "plant_disease_cnn.keras"
)

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()

classes = ["Healthy", "Multiple Diseases", "Rust", "Scab"]

st.title("🌿 Plant Disease Detection")
st.write("Upload a plant leaf image to detect its condition.")

uploaded_file = st.file_uploader(
    "Upload Leaf Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Leaf", width=300)

    if st.button("Predict Disease"):
        image = image.resize((128, 128))
        image_array = np.array(image) / 255.0
        image_array = np.expand_dims(image_array, axis=0)

        prediction = model.predict(image_array, verbose=0)[0]

        index = np.argmax(prediction)
        confidence = float(prediction[index]) * 100

        st.success(f"Prediction: {classes[index]}")
        st.metric("Confidence", f"{confidence:.2f}%")

        st.subheader("Prediction Probabilities")

        for name, score in zip(classes, prediction):
            st.write(f"{name}: {score * 100:.2f}%")
            st.progress(float(score))