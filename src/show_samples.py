from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image

# مسیر پوشه‌ی تصاویر برگ سالم گوجه‌فرنگی
data_dir = Path("dataset/PlantVillage-Dataset/raw/color/Tomato___healthy")

# پیدا کردن ۴ تصویر نمونه
image_paths = list(data_dir.glob("*"))[:4]

# نمایش تصاویر
plt.figure(figsize=(10, 8))

for i, image_path in enumerate(image_paths):
    image = Image.open(image_path)

    plt.subplot(2, 2, i + 1)
    plt.imshow(image)
    plt.title("Healthy Tomato Leaf")
    plt.axis("off")

plt.tight_layout()
plt.show()