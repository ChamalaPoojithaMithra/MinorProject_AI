import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Load trained model
model = tf.keras.models.load_model("mnist_cnn.keras")

st.title("Handwritten Digit Recognition")
st.write("Upload an image of a handwritten digit (0-9).")

uploaded_file = st.file_uploader(
    "Choose an image...",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("L")

    st.image(image, caption="Uploaded Image", width=200)

    image = image.resize((28, 28))

    img_array = np.array(image)

    # Normalize
    img_array = img_array.astype("float32") / 255.0

    # Invert colors if needed
    img_array = 1 - img_array

    img_array = img_array.reshape(1, 28, 28, 1)

    prediction = model.predict(img_array)

    predicted_class = np.argmax(prediction)
    confidence = np.max(prediction) * 100

    st.success(f"Predicted Digit: {predicted_class}")
    st.write(f"Confidence: {confidence:.2f}%")