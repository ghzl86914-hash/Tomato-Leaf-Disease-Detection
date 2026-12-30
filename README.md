# Tomato Leaf Disease Classification Using Deep Learning

## Project Overview

This project is a deep learning-based application developed to detect and classify tomato leaf diseases using Convolutional Neural Networks (CNN).

The system analyzes tomato leaf images and predicts their corresponding disease categories using image classification techniques.

## Project Objectives

- Develop an image classification system for tomato leaf diseases.
- Apply CNN for image recognition.
- Preprocess and organize the image dataset.
- Train and evaluate a deep learning model.
- Predict diseases from new leaf images.

## Technologies Used

- Python
- TensorFlow
- Keras
- OpenCV
- NumPy
- Matplotlib
- Scikit-learn

## Dataset

The project uses an image dataset based on PlantVillage.

Dataset Statistics:

- Training Images: 12,707
- Testing Images: 2,728
- Number of Classes: 10
- Image Size: 224 × 224 pixels

The dataset is not included in this repository due to its size.

## Model Architecture

A Convolutional Neural Network (CNN) was developed for image classification.

The architecture includes:

- Convolutional Layers
- Global Average Pooling
- Dropout Layer
- Fully Connected Dense Layer
- Softmax Activation Function

## Model Performance

The model achieved the following evaluation results:

- Test Accuracy: 72.32%
- Test Loss: 0.7990

## Project Structure

```text
TomatoDiseaseDetection/
│
├── src/
│   ├── app.py
│   ├── prepare_dataset.py
│   ├── check_dataset.py
│   ├── show_samples.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   ├── predict_image.py
│   └── test_libraries.py
│
├── documentation/
│   └── screenshots/
│
├── confusion_matrix.png
├── requirements.txt
└── .gitignore
```

## Installation and Setup

1. Clone the repository:

```bash
git clone https://github.com/ghzl86914-hash/Tomato-Leaf-Disease-Detection.git
```

2. Navigate to the project directory:

```bash
cd Tomato-Leaf-Disease-Detection
```

3. Create a virtual environment:

```bash
python -m venv .venv
```

4. Activate the virtual environment:

```bash
.venv\Scripts\activate
```

5. Install dependencies:

```bash
pip install -r requirements.txt
```

## Evaluation

The model was evaluated using test images and a confusion matrix.

Application screenshots and evaluation results are available in the `documentation/screenshots` directory.

## Author

Developed as an academic project in Information Technology, focusing on Deep Learning and Computer Vision.

## License

This project is intended for educational and academic purposes.