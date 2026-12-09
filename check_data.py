import tensorflow as tf

train_dir = r"D:\PlantVillage\train"
val_dir = r"D:\PlantVillage\val"

train_ds = tf.keras.utils.image_dataset_from_directory(
    train_dir,
    image_size=(224, 224),
    batch_size=32,
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    val_dir,
    image_size=(224, 224),
    batch_size=32,
)

print("Classes:", len(train_ds.class_names))
print(train_ds.class_names)