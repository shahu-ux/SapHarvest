
import tensorflow_datasets as tfds

print("Downloading PlantVillage Dataset...")

dataset, info = tfds.load(
    "plant_village",
    split="train",
    with_info=True,
    as_supervised=True
)

print("\nDataset downloaded successfully!")

print("Total Classes:", info.features["label"].num_classes)
print("Class Names:", info.features["label"].names)
print("Total Images:", info.splits["train"].num_examples)
