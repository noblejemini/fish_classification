# fish_app.py
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Set page title
st.set_page_config(page_title="Fish Classifier", page_icon="🐟")

# Class names (same order as during training)
CLASS_NAMES = [
    'animal fish', 'animal fish bass', 'fish sea_food black_sea_sprat',
    'fish sea_food gilt_head_bream', 'fish sea_food hourse_mackerel',
    'fish sea_food red_mullet', 'fish sea_food red_sea_bream',
    'fish sea_food sea_bass', 'fish sea_food shrimp',
    'fish sea_food striped_red_mullet', 'fish sea_food trout'
]

# Load model once
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("fish_best_model.h5")
    return model

model = load_model()

# Title
st.title("🐟 Fish Classification App")
st.write("Upload an image of a fish to classify it into one of 11 categories.")

# File uploader
uploaded_file = st.file_uploader("Choose a fish image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display uploaded image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Preprocess image (assuming training used 224x224 and normalization)
    img_resized = image.resize((224, 224))
    img_array = np.array(img_resized) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    predictions = model.predict(img_array)
    predicted_index = np.argmax(predictions[0])
    confidence = float(np.max(predictions[0]))

    # Display result
    st.subheader("Prediction")
    st.write(f"**Class:** {CLASS_NAMES[predicted_index]}")
    st.write(f"**Confidence:** {confidence:.2%}")
