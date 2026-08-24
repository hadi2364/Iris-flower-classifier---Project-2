"""
Project 2: Data Classification Using AI
A basic supervised learning pipeline that classifies iris flowers into
3 species using the K-Nearest Neighbors (KNN) algorithm.
"""

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

# 1. LOAD AND UNDERSTAND THE DATASET
# The Iris dataset: 150 samples, 3 species, 4 features per sample
# (sepal length, sepal width, petal length, petal width).
iris = load_iris()
X = iris.data          # features (measurements)
y = iris.target        # labels (species: 0, 1, 2)

print("Dataset shape:", X.shape)
print("Classes:", iris.target_names)

# 2. SPLIT INTO TRAINING AND TESTING SETS
# 80% of the data trains the model, 20% is held back to test it.
# random_state makes the split reproducible; stratify keeps class balance.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. SCALE THE FEATURES
# StandardScaler transforms features to mean=0, variance=1, so no single
# measurement (e.g. petal length) unfairly dominates the distance calculation
# that KNN relies on.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   # fit + transform on training data
X_test_scaled = scaler.transform(X_test)         # transform only (no re-fitting) on test data

# 4. APPLY A SIMPLE CLASSIFICATION ALGORITHM (KNN)
# KNN classifies a new point by majority vote among its "k" closest neighbors.
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train_scaled, y_train)   # train: the model memorizes the training data

# 5. PREDICT ON THE TEST SET
predictions = model.predict(X_test_scaled)

# 6. EVALUATE THE MODEL
# Accuracy alone can be misleading, so we also check the confusion matrix
# and precision/recall/F1 score for a fuller picture.
print("\nAccuracy:", accuracy_score(y_test, predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nClassification Report:")
print(classification_report(y_test, predictions, target_names=iris.target_names))
