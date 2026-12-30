from pathlib import Path
import shutil

from sklearn.model_selection import train_test_split


# مسیر پوشه‌ی اصلی تصاویر
source_dir = Path("dataset/PlantVillage-Dataset/raw/color")

# محل ذخیره‌ی نسخه‌های تقسیم‌شده
output_dir = Path("dataset/split_data")

# نسبت تقسیم: 70٪ آموزش، 15٪ اعتبارسنجی، 15٪ آزمون
train_ratio = 0.70
val_ratio = 0.15
test_ratio = 0.15

# اگر خروجی قبلاً وجود داشته باشد، برای جلوگیری از کپی تکراری متوقف شو
if output_dir.exists():
    raise FileExistsError(
        f"پوشه‌ی خروجی از قبل وجود دارد: {output_dir}\n"
        "اگر اجرای قبلی کامل نشده، قبل از اجرای دوباره پوشه را بررسی کن."
    )

class_dirs = sorted(
    path for path in source_dir.iterdir()
    if path.is_dir() and path.name.startswith("Tomato___")
)

if not class_dirs:
    raise FileNotFoundError(f"هیچ پوشه‌ی کلاسی در این مسیر پیدا نشد: {source_dir}")

total_images = 0

for class_dir in class_dirs:
    # پیدا کردن فایل‌های تصویری هر کلاس
    images = sorted(
        path for path in class_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    # ابتدا 70٪ آموزش و 30٪ باقی‌مانده
    train_images, remaining_images = train_test_split(
        images,
        train_size=train_ratio,
        random_state=42,
        shuffle=True,
    )

    # تقسیم باقی‌مانده به دو بخش مساوی: اعتبارسنجی و آزمون
    val_images, test_images = train_test_split(
        remaining_images,
        test_size=test_ratio / (val_ratio + test_ratio),
        random_state=42,
        shuffle=True,
    )

    split_groups = {
        "train": train_images,
        "validation": val_images,
        "test": test_images,
    }

    # کپی تصاویر در پوشه‌ی مربوط به هر بخش و کلاس
    for split_name, image_paths in split_groups.items():
        target_dir = output_dir / split_name / class_dir.name
        target_dir.mkdir(parents=True, exist_ok=True)

        for image_path in image_paths:
            shutil.copy2(image_path, target_dir / image_path.name)

    class_total = len(images)
    total_images += class_total

    print(
        f"{class_dir.name}: "
        f"train={len(train_images)}, "
        f"validation={len(val_images)}, "
        f"test={len(test_images)}"
    )

print(f"\nتقسیم دیتاست کامل شد. مجموع تصاویر: {total_images}")
print(f"مسیر خروجی: {output_dir}")