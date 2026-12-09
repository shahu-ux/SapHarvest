
import json
import io
import numpy as np
import tensorflow as tf

from PIL import Image
from functools import lru_cache

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from disease_info import get_info


# --------------------------------
# FastAPI Application
# --------------------------------

app = FastAPI(
    title="SapHarvest AI Plant Disease Detection API",
    version="1.0.0"
)


# WordPress Local Website Connection
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://sapharvest.local",
        "https://sapharvest.local",
        "http://localhost",
        "http://127.0.0.1"
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------
# Load TensorFlow Model
# --------------------------------

@lru_cache(maxsize=1)
def load_model():

    model = tf.keras.models.load_model(
        "models/plant_model.keras"
    )

    with open(
        "models/class_names.json",
        "r",
        encoding="utf-8"
    ) as f:

        class_names = json.load(f)

    if model.output_shape[-1] != len(class_names):
        raise ValueError(
            "Model output and class names do not match!"
        )

    return model, class_names


# --------------------------------
# Helper Function
# --------------------------------

def pretty(name):

    return name.replace(
        "___", " - "
    ).replace("_", " ")


# --------------------------------
# Home Route
# --------------------------------

@app.get("/")
def home():

    return {
        "message": "Welcome to SapHarvest AI API",
        "status": "Running"
    }


# --------------------------------
# Health Check
# --------------------------------

@app.get("/health")
def health():

    try:
        model, class_names = load_model()

        return {
            "status": "healthy",
            "model_loaded": True,
            "total_classes": len(class_names)
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# --------------------------------
# Plant Disease Prediction
# --------------------------------

@app.post("/predict")
async def predict(
    file: UploadFile = File(...)
):

    # Check Image Format
    if file.content_type not in [
        "image/jpeg",
        "image/png"
    ]:

        raise HTTPException(
            status_code=400,
            detail="Please upload JPG or PNG image."
        )

    try:

        # Read Uploaded Image
        image_bytes = await file.read()

        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail="Uploaded image is empty."
            )

        if len(image_bytes) > 10 * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail="Image size must be under 10 MB."
            )

        img = Image.open(
            io.BytesIO(image_bytes)
        ).convert("RGB")

        # Resize Image
        img = img.resize((224, 224))

        x = np.array(
            img,
            dtype=np.float32
        )

        x = np.expand_dims(x, axis=0)

        # Load Model
        model, class_names = load_model()

        # Prediction
        predictions = model.predict(
            x,
            verbose=0
        )[0]

        top3 = np.argsort(predictions)[::-1][:3]

        best_index = int(top3[0])

        best_class = class_names[best_index]

        confidence = float(
            predictions[best_index]
        ) * 100

        # Bangla Disease Information
        info = get_info(best_class)

        if info is None:

            info = {
                "name": pretty(best_class),
                "symptoms": "এই রোগের বাংলা তথ্য এখনো যোগ করা হয়নি।",
                "treatment": "স্থানীয় কৃষি কর্মকর্তার পরামর্শ নিন।"
            }

        # Other Possibilities
        other_possibilities = []

        for index in top3[1:]:

            index = int(index)

            other_possibilities.append({

                "disease": pretty(
                    class_names[index]
                ),

                "confidence": round(
                    float(predictions[index]) * 100,
                    2
                )

            })

        return {

            "success": True,

            "predicted_class": best_class,

            "disease_name": info["name"],

            "confidence": round(
                confidence, 2
            ),

            "symptoms": info["symptoms"],

            "treatment": info["treatment"],

            "other_possibilities": other_possibilities,

            "warning": (
                "This is an AI-based prediction, "
                "not a final medical or agricultural diagnosis."
            ),

            "low_confidence": confidence < 80

        }

    except HTTPException:
        raise

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )
