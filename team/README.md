# 🧠 Parkinson's Disease Detection using Spiral Drawings & CNN

A deep learning project that detects Parkinson's Disease from hand-drawn spiral images using a Convolutional Neural Network (CNN) built with TensorFlow/Keras.

![Python](https://img.shields.io/badge/Python-3.10-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

---

## 📌 Overview

Parkinson's Disease affects fine motor control, which shows up as tremors and irregularities when patients draw spirals. This project trains a CNN to classify spiral drawings as **Healthy** or **Parkinson's**, offering a low-cost, non-invasive screening aid.

- **Input:** Spiral drawing images (128x128 grayscale)
- **Model:** Custom CNN (Conv2D + MaxPool + Dropout + Dense layers, L2 regularization)
- **Output:** Binary classification — Healthy vs Parkinson's
- **Dataset:** [Parkinsons Spiral Drawing dataset](https://github.com/Yuvnish017/Parkinsons_Disease_Detection_using_Parkinsons_Spiral_Drawing)

---

## 🗂️ Repository Structure

```
parkinsons-detection/
├── notebooks/
│   ├── parkinsons_detection_main.ipynb      # Full pipeline: data prep, model, training, evaluation
│   └── parkinsons_detection_kaggle.ipynb    # Kaggle-run version with EDA
├── docs/
│   └── Parkinson_Screening.pptx             # Project presentation
├── assets/                                  # Images/plots for README (accuracy curves, architecture diagram)
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## 🧬 Model Architecture

A CNN built from scratch:
- Conv2D(128) → MaxPool → Conv2D(64) → MaxPool → Conv2D(32) → MaxPool
- Flatten → Dense layers with Dropout and L2 regularization
- Trained for 70 epochs, batch size 128, Adam optimizer

See `notebooks/parkinsons_detection_main.ipynb` for full architecture and training curves.

---

## 🚀 Getting Started

### 1. Clone this repo
```bash
git clone https://github.com/Rahul-2-specs/parkinsons-detection.git
cd parkinsons-detection
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the notebook
```bash
jupyter notebook notebooks/parkinsons_detection_main.ipynb
```

The notebook clones the dataset repo automatically via `git clone` in the first cell.

---

## 🔄 Pipeline

![Pipeline](assets/pipeline.jpg)

---

## 🖊️ Sample Spiral Drawings

![Sample Images](assets/sample_images.png)

**Training set class distribution:**

![Train Class Distribution](assets/train_class_distribution.png)

---

## 📊 Results

Training and validation accuracy/loss over 70 epochs:

![Training Accuracy and Loss](assets/training_accuracy_loss.png)

**Confusion Matrix**

![Confusion Matrix](assets/confusion_matrix.png)

**Sample Predictions**

![Prediction Examples](assets/prediction_examples.png)

| Metric | Train | Validation |
|---|---|---|
| Accuracy | 0.9117 | 0.3043 |
| Loss | 0.8714 | 0.4035 |

---

## 🖼️ Project Presentation

See [`docs/Parkinson_Screening.pptx`](docs/Parkinson_Screening.pptx) for the full project walkthrough and slides.

---

## 🛠️ Tech Stack

- Python, NumPy, Pandas, OpenCV
- TensorFlow / Keras
- Matplotlib, Seaborn
- Jupyter Notebook

---

## 📄 License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

## 🙏 Acknowledgements

Dataset and base architecture inspired by [Yuvnish017/Parkinsons_Disease_Detection_using_Parkinsons_Spiral_Drawing](https://github.com/Yuvnish017/Parkinsons_Disease_Detection_using_Parkinsons_Spiral_Drawing).
