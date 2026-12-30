
import tkinter as tk
from tkinter import filedialog, messagebox

import tensorflow as tf
import numpy as np

from pathlib import Path
from PIL import Image, ImageTk


# ==========================================
# Load trained model
# ==========================================

model = tf.keras.models.load_model("tomato_disease_model.keras")

train_dir = Path("dataset/split_data/train")

class_names = sorted([
    folder.name for folder in train_dir.iterdir()
    if folder.is_dir()
])


# ==========================================
# Main Window
# ==========================================

root = tk.Tk()

root.title("Tomato Disease Detection System")
root.geometry("800x850")
root.resizable(False, False)
root.configure(bg="#eaf2ed")


# ==========================================
# Variables
# ==========================================

selected_image_path = None
preview_image = None


# ==========================================
# Select Image Function
# ==========================================

def select_image():

    global selected_image_path
    global preview_image

    file_path = filedialog.askopenfilename(
        title="Select Tomato Leaf Image",
        filetypes=[
            ("Image Files", "*.jpg *.jpeg *.png")
        ]
    )

    if not file_path:
        return

    try:
        selected_image_path = file_path

        image = Image.open(file_path)
        image.thumbnail((320, 250))

        preview_image = ImageTk.PhotoImage(image)

        image_label.config(
            image=preview_image,
            text=""
        )

        result_label.config(
            text="Image selected successfully.",
            fg="#247a50"
        )

        prediction_label.config(text="")
        top3_label.config(text="")

    except Exception as error:

        messagebox.showerror(
            "Error",
            f"Could not open image:\n{error}"
        )


# ==========================================
# Predict Disease Function
# ==========================================

def predict_disease():

    if selected_image_path is None:

        messagebox.showwarning(
            "Warning",
            "Please select an image first!"
        )

        return

    try:

        image = tf.keras.utils.load_img(
            selected_image_path,
            target_size=(224, 224)
        )

        image_array = tf.keras.utils.img_to_array(image)

        image_array = np.expand_dims(image_array, axis=0)

        predictions = model.predict(image_array, verbose=0)[0]

        top_indices = np.argsort(predictions)[-3:][::-1]

        best_index = top_indices[0]

        best_disease = class_names[best_index]

        best_disease = best_disease.replace(
            "Tomato___", ""
        ).replace("_", " ")

        confidence = predictions[best_index] * 100

        result_label.config(
            text=f"Detected Disease: {best_disease}",
            fg="#176b45"
        )

        prediction_label.config(
            text=f"Confidence: {confidence:.2f}%"
        )

        top3_text = ""

        for rank, index in enumerate(top_indices, start=1):

            disease = class_names[index]

            disease = disease.replace(
                "Tomato___", ""
            ).replace("_", " ")

            score = predictions[index] * 100

            top3_text += (
                f"{rank}. {disease}  -  {score:.2f}%\n"
            )

        top3_label.config(text=top3_text)

    except Exception as error:

        messagebox.showerror(
            "Prediction Error",
            str(error)
        )


# ==========================================
# Clear Image Function
# ==========================================

def clear_image():

    global selected_image_path
    global preview_image

    selected_image_path = None
    preview_image = None

    image_label.config(
        image="",
        text="No Image Selected"
    )

    result_label.config(text="")
    prediction_label.config(text="")
    top3_label.config(text="")


# ==========================================
# Title
# ==========================================

title_label = tk.Label(
    root,
    text="Tomato Disease Detection System",
    font=("Segoe UI", 21, "bold"),
    bg="#eaf2ed",
    fg="#176b45"
)

title_label.pack(pady=(20, 5))


subtitle_label = tk.Label(
    root,
    text="AI-Based Tomato Leaf Disease Classification",
    font=("Segoe UI", 11),
    bg="#eaf2ed",
    fg="#52665a"
)

subtitle_label.pack(pady=5)


# ==========================================
# Image Preview Area
# ==========================================

image_frame = tk.Frame(
    root,
    bg="white",
    width=370,
    height=280,
    highlightbackground="#b7cfc0",
    highlightthickness=1
)

image_frame.pack(pady=18)

image_frame.pack_propagate(False)


image_label = tk.Label(
    image_frame,
    text="No Image Selected",
    font=("Segoe UI", 12),
    bg="white",
    fg="#777777"
)

image_label.pack(expand=True)


# ==========================================
# Buttons
# ==========================================

button_frame = tk.Frame(
    root,
    bg="#eaf2ed"
)

button_frame.pack(pady=10)


select_button = tk.Button(
    button_frame,
    text="Select Image",
    command=select_image,
    font=("Segoe UI", 10, "bold"),
    bg="#247a50",
    fg="white",
    width=17,
    relief="flat",
    cursor="hand2"
)

select_button.grid(row=0, column=0, padx=7)


predict_button = tk.Button(
    button_frame,
    text="Predict Disease",
    command=predict_disease,
    font=("Segoe UI", 10, "bold"),
    bg="#d6a43b",
    fg="white",
    width=17,
    relief="flat",
    cursor="hand2"
)

predict_button.grid(row=0, column=1, padx=7)


clear_button = tk.Button(
    button_frame,
    text="Clear Image",
    command=clear_image,
    font=("Segoe UI", 10, "bold"),
    bg="#a94b4b",
    fg="white",
    width=17,
    relief="flat",
    cursor="hand2"
)

clear_button.grid(row=0, column=2, padx=7)


# ==========================================
# Main Prediction Result
# ==========================================

result_frame = tk.Frame(
    root,
    bg="#eaf2ed"
)

result_frame.pack(pady=12)


result_label = tk.Label(
    result_frame,
    text="",
    font=("Segoe UI", 15, "bold"),
    bg="#eaf2ed",
    fg="#176b45"
)

result_label.pack(pady=5)


prediction_label = tk.Label(
    result_frame,
    text="",
    font=("Segoe UI", 12),
    bg="#eaf2ed",
    fg="#34495e"
)

prediction_label.pack(pady=5)


# ==========================================
# Top 3 Predictions Area
# ==========================================

top3_frame = tk.LabelFrame(
    root,
    text="Top 3 Predictions",
    font=("Segoe UI", 11, "bold"),
    bg="white",
    fg="#176b45",
    padx=20,
    pady=10,
    width=450,
    height=145
)

top3_frame.pack(pady=12)

top3_frame.pack_propagate(False)


top3_label = tk.Label(
    top3_frame,
    text="",
    font=("Segoe UI", 11),
    bg="white",
    fg="#34495e",
    justify="left"
)

top3_label.pack(expand=True)


# ==========================================
# Footer
# ==========================================

footer_label = tk.Label(
    root,
    text="Tomato Disease Detection Project",
    font=("Segoe UI", 9),
    bg="#eaf2ed",
    fg="#82958a"
)

footer_label.pack(side="bottom", pady=12)


# ==========================================
# Run Application
# ==========================================

root.mainloop()