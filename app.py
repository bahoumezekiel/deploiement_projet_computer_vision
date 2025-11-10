import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Charger le modèle
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("mon_classificateur.h5")
    return model

model = load_model()

# Configuration de l’interface
st.title("🩺 Détection de Pneumonie à partir d'une Image Pulmonaire")
st.write("Téléversez une image de radiographie thoracique pour prédire la présence de pneumonie.")

# Upload de l’image
uploaded_file = st.file_uploader("Choisissez une image (format JPG ou PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Image importée", use_column_width=True)

    # Prétraitement
    img = image.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)  # forme (1, 224, 224, 3)

    # Prédiction
    prediction = model.predict(img_array)
    score = prediction[0][0]

    # Affichage du résultat
    if score > 0.5:
        st.error(f"Pneumonie détectée (score: {score:.2f})")
    else:
        st.success(f"Poumons normaux (score: {1 - score:.2f})")
