import tensorflow as tf
import numpy as np

from pathlib import Path


# Load trained model
model = tf.keras.models.load_model("tomato_disease_model.keras")

# Get class names
train_dir = Path("dataset/split_data/train")

class_names = sorted([
    folder.name for folder in train_dir.iterdir()
    if folder.is_dir()
])


# Get image path from user
image_path = input("Enter image path: ").strip().strip('"')

image_path = Path(image_path)

# Check if image exists
if not image_path.exists():
    print("Error: Image not found!")
    exit()

# Load and resize image
image = tf.keras.utils.load_img(
    image_path,
    target_size=(224, 224)
)

# Convert image to array
image_array = tf.keras.utils.img_to_array(image)

# Add batch dimension
image_array = np.expand_dims(image_array, axis=0)

# Predict image
predictions = model.predict(image_array)[0]

# Get top 3 predictions
top_indices = np.argsort(predictions)[-3:][::-1]

# Display results
print("\n========== Top 3 Prediction Results ==========")

for rank, index in enumerate(top_indices, start=1):

    disease = class_names[index]
    confidence = predictions[index] * 100

    disease = disease.replace("Tomato___", "").replace("_", " ")

    print(f"{rank}. {disease}")
    print(f"   Confidence: {confidence:.2f}%")

print("==============================================")