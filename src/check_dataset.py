from pathlib import Path
import tensorflow as tf

# مسیرهای دیتاست
data_dir = Path("dataset/split_data")

# بارگذاری تصاویر آموزش، اعتبارسنجی و آزمون
datasets = {}

for split_name in ["train", "validation", "test"]:
    split_dir = data_dir / split_name

    datasets[split_name] = tf.keras.utils.image_dataset_from_directory(
        split_dir,
        image_size=(224, 224),
        batch_size=32,
        shuffle=False,
    )

    print(f"\n{split_name.upper()}:")
    print("Images:", len(list(split_dir.glob("*/*"))))
    print("Classes:", datasets[split_name].class_names)

# بررسی اولین دسته از تصاویر هر بخش
for split_name, dataset in datasets.items():
    images, labels = next(iter(dataset))

    print(f"\n{split_name.upper()} batch:")
    print("Images shape:", images.shape)
    print("Labels shape:", labels.shape)

# بررسی یکسان بودن ترتیب کلاس‌ها
train_classes = datasets["train"].class_names

same_classes = (
    train_classes == datasets["validation"].class_names
    == datasets["test"].class_names
)

print("\nClass order matches:", same_classes)