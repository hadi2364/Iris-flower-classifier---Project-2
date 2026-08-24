# Iris Flower Classifier

> A supervised machine learning app that classifies iris flowers into 3 species using K-Nearest Neighbors — with a dark-themed, animated Tkinter desktop UI — Project 2 of the AI Training Program.

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-KNN-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![Tkinter](https://img.shields.io/badge/UI-Tkinter-informational?style=flat-square)
![Accuracy](https://img.shields.io/badge/Accuracy-96.7%25-22c55e?style=flat-square)

---

## What is this?

A complete supervised learning pipeline that trains a K-Nearest Neighbors (KNN) classifier on the classic Iris dataset and wraps it in a professional dark-themed desktop GUI. Users can adjust flower measurements with sliders and get real-time species predictions with probability bars, nearest neighbor votes, and full model metrics.

---

## How it works

```
Iris Dataset (150 samples, 4 features, 3 species)
    │
    ▼
Train/Test Split       ← 80% train / 20% test, stratified
    │
    ▼
StandardScaler         ← normalize features to mean=0, variance=1
    │
    ▼
KNN Classifier (k=5)   ← majority vote among 5 nearest neighbors
    │
    ▼
Predict + Evaluate     ← accuracy, confusion matrix, precision/recall/F1
    │
    ▼
Live UI Prediction     ← sliders → real-time species + confidence
```

### Why StandardScaler?
KNN uses Euclidean distance. Without scaling, a feature measured in larger units (e.g. petal length in cm) would dominate the distance calculation over smaller-unit features. StandardScaler puts all features on equal footing.

### Why k=5?
k=5 balances bias and variance — small enough to capture local patterns, large enough to avoid overfitting to noise.

---

## Features

- Full ML pipeline: load → split → scale → train → evaluate
- **96.7% accuracy** on the held-out test set
- Real-time prediction as sliders are moved
- Color-coded probability bars per species
- Nearest neighbor vote breakdown (X/5 votes)
- 3-tab desktop UI:
  - **Predict** — interactive sliders + live result
  - **Model Metrics** — confusion matrix + per-class performance bars + classification report
  - **About** — pipeline steps + species guide

---

## Project Structure

```
Project 2/
├── iris_classifier.py   # Core ML pipeline (terminal output)
└── app.py               # Full Tkinter GUI with all 3 tabs
```

---

## Setup & Running

```bash
pip install scikit-learn numpy
```

```bash
# Terminal pipeline output
python iris_classifier.py

# Full desktop GUI
python app.py
```

---

## Model Performance

| Metric | Score |
|--------|-------|
| Overall Accuracy | **96.7%** |
| Setosa F1 | 1.00 |
| Versicolor F1 | 0.91 |
| Virginica F1 | 0.89 |

---

## Species

| Species | Description |
|---------|-------------|
| Setosa | Small petals — always classified correctly |
| Versicolor | Medium size — occasionally confused with Virginica |
| Virginica | Largest petals — sometimes confused with Versicolor |

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.9+ |
| ML | scikit-learn (KNeighborsClassifier, StandardScaler) |
| Data | sklearn.datasets (Iris) |
| UI | Tkinter (ttk Notebook, Canvas, Scale) |
| Numerics | NumPy |

---

## Future Improvements

- Compare multiple classifiers (SVM, Decision Tree, Random Forest)
- Add cross-validation for more robust accuracy estimates
- Allow uploading a custom CSV dataset
- Export predictions to CSV
- Add a learning curve plot to visualize bias/variance tradeoff
