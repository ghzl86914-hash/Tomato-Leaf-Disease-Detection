import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix


# Load trained model
model = tf.keras.models.load_model("tomato_disease_model.keras")

# Test dataset directory
test_dir = Path("dataset/split_data/test")

# Load test dataset
test_ds = tf.keras.utils.image_dataset_from_directory(
    test_dir,
    image_size=(224, 224),
    batch_size=32,
    shuffle=False
)

# Get class names
class_names = test_ds.class_names

# Evaluate model
test_loss, test_accuracy = model.evaluate(test_ds)

print("\n========== Model Evaluation ==========")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")
print(f"Test Loss: {test_loss:.4f}")

# Get true labels
y_true = np.concatenate([
    labels.numpy() for images, labels in test_ds
])

# Predict test images
predictions = model.predict(test_ds)

# Get predicted labels
y_pred = np.argmax(predictions, axis=1)

# Classification Report
print("\n========== Classification Report ==========")

print(
    classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        digits=4
    )
)

# Create Confusion Matrix
cm = confusion_matrix(y_true, y_pred)

print("\n========== Confusion Matrix ==========")
print(cm)


# Plot Confusion Matrix using Matplotlib

plt.figure(figsize=(15, 12))

plt.imshow(cm, interpolation="nearest", cmap="Blues")
plt.title("Tomato Disease Classification - Confusion Matrix", fontsize=14)

plt.colorbar()

tick_marks = np.arange(len(class_names))

plt.xticks(tick_marks, class_names, rotation=90)
plt.yticks(tick_marks, class_names)

plt.xlabel("Predicted Label")
plt.ylabel("True Label")

# Display numbers inside the matrix
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center",
            fontsize=9
        )

plt.tight_layout()

# Save confusion matrix image
plt.savefig("confusion_matrix.png", dpi=300)

plt.show()

print("\nConfusion Matrix saved successfully!")