import streamlit as st
from PIL import Image
import io
import json
import numpy as np
import tensorflow as tf

from disease_info import get_info

st.title("🌱 Agricultural AI - Plant Disease Detection")

st.write("Upload a plant image or take a photo directly.")


@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("models/plant_model.keras")
    with open("models/class_names.json") as f:
        class_names = json.load(f)
    return model, class_names


def pretty(name):
    return name.replace("___", " - ").replace("_", " ")


# Option 1: Upload from Gallery
st.subheader("📁 Upload Plant Image")

uploaded_file = st.file_uploader(
    "Choose a plant image",
    type=["jpg", "jpeg", "png"],
    key="gallery"
)

# Option 2: Take photo using Camera
st.subheader("📸 Take Photo Directly")

camera_image = st.camera_input(
    "Open Camera and capture plant image",
    key="camera"
)

# Select uploaded or captured image
image_source = uploaded_file if uploaded_file is not None else camera_image

if image_source is not None:

    try:
        image_bytes = image_source.getvalue()

        img = Image.open(
            io.BytesIO(image_bytes)
        ).convert("RGB")

        st.success("Image received successfully!")
        st.image(img, caption="Your Plant Image")

        # Load model
        model, class_names = load_model()

        # Prepare image for the model
        x = img.resize((224, 224))
        x = np.array(x, dtype=np.float32)
        x = np.expand_dims(x, axis=0)

        # Predict
        with st.spinner("Analyzing..."):
            preds = model.predict(x, verbose=0)[0]

        top3 = np.argsort(preds)[::-1][:3]
        best = class_names[top3[0]]
        confidence = float(preds[top3[0]]) * 100

        st.subheader("🔍 Result")
        st.success(pretty(best))
        st.write(f"Confidence: {confidence:.1f}%")

        # Bangla disease information
        info = get_info(best)
        if info:
            st.markdown(f"### {info['name']}")
            st.markdown(f"**🔎 লক্ষণ:** {info['symptoms']}")
            st.markdown(f"**💊 করণীয়:** {info['treatment']}")
        else:
            st.info("এই ফসলের বাংলা তথ্য এখনো যোগ করা হয়নি।")

        st.caption(
            "⚠️ এটি শুধু সহায়ক অনুমান, চূড়ান্ত রোগ নির্ণয় নয়। "
            "কীটনাশক বা ছত্রাকনাশক ব্যবহারের আগে স্থানীয় উপজেলা কৃষি অফিসের পরামর্শ নিন।"
        )

        st.write("Other possibilities:")
        for i in top3[1:]:
            st.write(f"- {pretty(class_names[i])}: {preds[i] * 100:.1f}%")

        if confidence < 80:
            st.warning("মডেল নিশ্চিত নয়। আরেকটা পরিষ্কার ছবি দিন।")

    except Exception as e:
        st.error(f"Error: {e}")