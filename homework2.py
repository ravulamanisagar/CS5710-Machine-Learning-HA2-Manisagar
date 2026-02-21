# Your first line of Python code
# Student Name: Mani Sagar
# Course: CS5710 Machine Learning
# Assignment: Home Assignment 2 - Part B

import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from sklearn.preprocessing import label_binarize
from matplotlib.colors import ListedColormap

# Load the Iris Dataset
iris = datasets.load_iris()
X = iris.data
y = iris.target

# Split data into 70% training and 30% testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# --- Q7. Build a Decision Tree (sklearn) ---
print("--- Q7: Decision Tree Analysis ---")
for depth in [1, 2, 3]:
    tree = DecisionTreeClassifier(max_depth=depth, random_state=42)
    tree.fit(X_train, y_train)
    # Report training and test accuracy for each depth
    print(f"Depth {depth} - Train Acc: {tree.score(X_train, y_train):.2f}, Test Acc: {tree.score(X_test, y_test):.2f}")

# --- Q8. kNN Classification (Decision Boundaries) ---
# Using only 2 features: sepal length, sepal width
X_2d = iris.data[:, :2] 
y_2d = iris.target

def plot_boundaries(ks):
    h = .02
    cmap_light = ListedColormap(['#FFAAAA', '#AAFFAA', '#AAAAFF'])
    cmap_bold = ListedColormap(['#FF0000', '#00FF00', '#0000FF'])
    
    plt.figure(figsize=(10, 8))
    for i, k in enumerate(ks):
        # Train models with k=1, 3, 5, 10
        knn = KNeighborsClassifier(n_neighbors=k).fit(X_2d, y_2d)
        x_min, x_max = X_2d[:, 0].min() - 1, X_2d[:, 0].max() + 1
        y_min, y_max = X_2d[:, 1].min() - 1, X_2d[:, 1].max() + 1
        xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
        Z = knn.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
        
        plt.subplot(2, 2, i+1)
        plt.pcolormesh(xx, yy, Z, cmap=cmap_light)
        plt.scatter(X_2d[:, 0], X_2d[:, 1], c=y_2d, cmap=cmap_bold, edgecolor='k', s=20)
        plt.title(f"k={k}")
    plt.tight_layout()
    plt.savefig('knn_boundaries.png')
    plt.show()

plot_boundaries([1, 3, 5, 10])

# --- Q9. Performance Evaluation Programming ---
print("\n--- Q9: Performance Metrics (k=5) ---")
final_knn = KNeighborsClassifier(n_neighbors=5).fit(X_train, y_train)
y_pred = final_knn.predict(X_test)

# Compute confusion matrix and display it
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Compute accuracy, precision, recall, F1 using classification_report
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=iris.target_names))

# Plot the ROC curve and compute AUC
y_test_bin = label_binarize(y_test, classes=[0, 1, 2])
y_score = final_knn.predict_proba(X_test)
plt.figure()
for i in range(3):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score[:, i])
    plt.plot(fpr, tpr, label=f'Class {iris.target_names[i]} (AUC = {auc(fpr, tpr):.2f})')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title("ROC Curve")
plt.legend()
plt.savefig('roc_curve.png')
plt.show()
