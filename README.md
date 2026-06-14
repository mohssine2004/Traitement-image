# 🎭 Emotion Recognition from Facial Expressions

> Projet académique réalisé dans le cadre du cours **Traitement d'image & Machine Learning**
> 🏫 **École Nationale des Sciences Appliquées de Tanger (ENSA Tanger)** — Université Abdelmalek Essaadi
> 👨‍🏫 Encadré par : **M. LACHKAR Abdelmonaime**

---

## 📌 Description

This project implements an end-to-end **Facial Expression Recognition (FER)** system using a custom residual Convolutional Neural Network (CNN) trained on the **FER-2013** dataset. The model classifies facial expressions into 7 emotion categories and can run in real-time via webcam.

---

## 👥 Réalisé par

- **EL ADDAOUI Mohssine**
- **KADDOURA Hamza**

---

## 🧠 Emotions Detected

| Emotion   | Emoji |
|-----------|-------|
| Angry     | 😠    |
| Disgust   | 🤢    |
| Fear      | 😨    |
| Happy     | 😄    |
| Neutral   | 😐    |
| Sad       | 😢    |
| Surprise  | 😲    |

---

## 📊 Results

| Metric        | Value      |
|---------------|------------|
| Test Accuracy | **66.36%** |
| Test Loss     | 0.9682     |
| Parameters    | ~1.36M     |

> This result is on par with the human-level benchmark (~65%) reported on FER-2013.

---

## 🗂️ Project Structure

```
TRAITEMENT-IMAGE/
├── data/                # FER-2013 dataset (train/test per class)
├── src/
│   ├── preprocess.py    # Image loading, normalization, augmentation
│   ├── model.py         # Residual CNN architecture
│   ├── train.py         # Training loop and callbacks
│   ├── evaluate.py      # Metrics, confusion matrix
│   └── realtime_demo.py # OpenCV webcam demo
├── models/              # Saved model & figures
├── logs/                # Training logs
├── report/              # LaTeX report sources
├── main.py              # CLI entry point (train / evaluate / demo)
└── requirements.txt     # Python dependencies
```

---

## ⚙️ Installation

```bash
# Clone the repository
git clone https://github.com/mohssine2004/Traitement-image
cd Traitement-image

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

## 🚀 Usage

```bash
# Train the model
python main.py train

# Evaluate on test set
python main.py evaluate

# Run real-time webcam demo
python main.py demo
```

---

## 🏗️ Model Architecture

- **Input:** 48×48 grayscale images
- **Stem:** 2× Conv-BN-ReLU + MaxPool
- **3 Residual Stages** with increasing filters (64 → 128 → 256)
- **Head:** Global Average Pooling → Dense(512) → Softmax(7)
- **Total parameters:** 1,354,151 (~5.17 MB)

---

## 🛠️ Tech Stack

- Python 3.13
- TensorFlow / Keras 2.21
- OpenCV 4.x
- scikit-learn
- NumPy, Matplotlib, Seaborn

---

## ⚠️ Citation / Utilisation

Toute utilisation ou réutilisation de ce projet doit mentionner :
- 👨‍🏫 Encadrant : **M. LACHKAR Abdelmonaime**
- 🏫 Établissement : **ENSA Tanger — Université Abdelmalek Essaadi**
- 📚 Cadre : Projet académique — Traitement d'image & Machine Learning

---

## 📄 License

This project is for academic purposes only.
