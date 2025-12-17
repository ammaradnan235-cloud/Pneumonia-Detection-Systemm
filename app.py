import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from tensorflow.keras.applications import MobileNetV3Large
from tensorflow.keras.applications.mobilenet_v3 import preprocess_input

# -------------------------------
# Page Config
# -------------------------------
st.set_page_config(
    page_title="Pneumonia Detection System",
    page_icon="🫁",
    layout="centered"
)

# -------------------------------
# Title
# -------------------------------
st.title("🫁 Pneumonia Detection System (AI Powered)")
st.write("Upload a chest X-ray image to detect **Pneumonia** or **Normal lungs**.")

# -------------------------------
# Load Model
# -------------------------------
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("pneumonia_model.keras")
    return model

model = load_model()

# -------------------------------
# Image Preprocessing
# -------------------------------
def preprocess_image(image):
    image = image.convert("RGB")
    image = image.resize((224, 224))
    img_array = np.array(image)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)
    return img_array

# -------------------------------
# File Upload
# -------------------------------
uploaded_file = st.file_uploader(
    "📤 Upload Chest X-ray Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)

    st.image(image, caption="Uploaded X-ray Image", use_column_width=True)

    if st.button("🔍 Detect Pneumonia"):
        with st.spinner("Analyzing image..."):
            processed_image = preprocess_image(image)
            prediction = model.predict(processed_image)

            confidence = float(prediction[0][0])

            if confidence > 0.5:
                result = "🟥 Pneumonia Detected"
                confidence_score = confidence * 100
            else:
                result = "🟩 Normal Lungs"
                confidence_score = (1 - confidence) * 100

        st.success("Prediction Complete ✅")

        st.subheader("🧪 Result")
        st.write(f"**Prediction:** {result}")
        st.write(f"**Confidence:** {confidence_score:.2f}%")


