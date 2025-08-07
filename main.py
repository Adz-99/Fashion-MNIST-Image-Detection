import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
import os

working_dir = os.path.dirname(os.path.abspath(__file__))
model_path = f"{working_dir}/trained_model/trained_fashion_mnist_model.keras"
# Load the pre-trained model
model = tf.keras.models.load_model(model_path)

# Define class labels for fashion mnist dataset
class_names = ["T-shirt/top", "Trousers", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle Boot"]

# Function to preprocess image
def preprocess_image(image_file):
    image = Image.open(image_file)
    image = image.resize((28,28))
    image = image.convert('L')
    image = np.array(image) / 255.0
    image = np.reshape(image, (1,28,28,1))
    return image

# Set page config
st.set_page_config(page_title="Fashion MNIST prediction",
                   page_icon=":dress:",
                   layout="centered")

st.title("Fashion Item Classifier")

file = st.file_uploader("Upload an image...", type=["jpg", "jpeg", "png"])
if file:
    image = Image.open(file)
    col1, col2 = st.columns(2)

    with col1:
        resized_img = image.resize((100,100))
        st.image(resized_img)

    with col2:
        if st.button("Predict"):
            image = preprocess_image(file)
            prediction = model.predict(image)
            pred_class = np.argmax(prediction)
            pred_label = class_names[pred_class]
            st.success(f"Prediction: {pred_label}")