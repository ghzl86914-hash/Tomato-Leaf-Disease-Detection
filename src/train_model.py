from pathlib import Path
import tensorflow as tf


# ------------------------------
# 1. بارگذاری دیتاست آموزش
# ------------------------------

train_dir = Path("dataset/split_data/train")

train_ds = tf.keras.utils.image_dataset_from_directory(
    train_dir,
    image_size=(224, 224),
    batch_size=32,
    shuffle=True,
    seed=42,
)

# نام کلاس‌ها و تعداد آن‌ها
class_names = train_ds.class_names
num_classes = len(class_names)

print("Classes:", class_names)
print("Number of classes:", num_classes)


# ------------------------------
# 2. بارگذاری دیتاست اعتبارسنجی
# ------------------------------

validation_dir = Path("dataset/split_data/validation")

validation_ds = tf.keras.utils.image_dataset_from_directory(
    validation_dir,
    image_size=(224, 224),
    batch_size=32,
    shuffle=True,
    seed=42,
)


# ------------------------------
# 3. ساخت مدل CNN سبک
# ------------------------------

inputs = tf.keras.Input(shape=(224, 224, 3))

# تبدیل مقدار پیکسل‌ها از بازه‌ی 0 تا 255 به بازه‌ی 0 تا 1
x = tf.keras.layers.Rescaling(1.0 / 255)(inputs)

# بلوک اول
x = tf.keras.layers.Conv2D(
    32, 3, activation="relu", padding="same"
)(x)
x = tf.keras.layers.MaxPooling2D()(x)

# بلوک دوم
x = tf.keras.layers.Conv2D(
    64, 3, activation="relu", padding="same"
)(x)
x = tf.keras.layers.MaxPooling2D()(x)

# بلوک سوم
x = tf.keras.layers.Conv2D(
    128, 3, activation="relu", padding="same"
)(x)
x = tf.keras.layers.MaxPooling2D()(x)

# لایه‌های پایانی برای دسته‌بندی
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.2)(x)

outputs = tf.keras.layers.Dense(
    num_classes,
    activation="softmax",
)(x)

model = tf.keras.Model(inputs, outputs)


# ------------------------------
# 4. آماده‌سازی مدل برای آموزش
# ------------------------------

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)


# ------------------------------
# 5. نمایش خلاصه‌ی مدل
# ------------------------------

model.summary()


# ------------------------------
# 6. آموزش آزمایشی کوتاه
# ------------------------------

# آموزش آزمایشی محدود: ۲۰ batch در هر epoch، به مدت ۳ epoch
model.fit(
    train_ds,
    epochs=3,
    validation_data=validation_ds,
    shuffle=False,
)

# Save the trained model
model.save("tomato_disease_model.keras")

print("Model saved successfully!")