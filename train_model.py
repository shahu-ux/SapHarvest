import tensorflow as tf
import json
import os

train_dir = r"D:\PlantVillage\train"
val_dir = r"D:\PlantVillage\val"

IMG_SIZE = (224, 224)
BATCH = 32
EPOCHS = 3  # প্রথমে ছোট রাখুন

train_ds = tf.keras.utils.image_dataset_from_directory(
    train_dir, image_size=IMG_SIZE, batch_size=BATCH
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    val_dir, image_size=IMG_SIZE, batch_size=BATCH
)

class_names = train_ds.class_names
print("Classes:", len(class_names))

# ক্লাসের নাম সেভ করুন (app.py-তে লাগবে)
os.makedirs("models", exist_ok=True)
with open("models/class_names.json", "w") as f:
    json.dump(class_names, f)

# দ্রুত লোডের জন্য
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)

# MobileNetV2 (আগে থেকে শেখা মডেল)
base_model = tf.keras.applications.MobileNetV2(
    input_shape=IMG_SIZE + (3,), include_top=False, weights="imagenet"
)
base_model.trainable = False

model = tf.keras.Sequential([
    tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1),
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(len(class_names), activation="softmax"),
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS)

model.save("models/plant_model.keras")
print("Model saved to models/plant_model.keras")