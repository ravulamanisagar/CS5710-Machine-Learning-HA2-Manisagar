# CS5710-Machine-Learning-HA2-Manisagar
Build a Decision tree, KNN Classifications&amp; Performance Evaulation
# Student Name: Mani Sagar
# Course: CS5710 Machine Learning
# University: University of Central Missouri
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

# Split into Training (70%) and Test (30%) sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# ---------------------------------------------------------
# Q7. Build a Decision Tree (sklearn)
# ---------------------------------------------------------
print("--- Q7: Decision Tree Accuracy Analysis ---")
for depth in [1, 2, 3]:
    tree = DecisionTreeClassifier(max_depth=depth, random_state=42)
    tree.fit(X_train, y_train)
    train_acc = tree.score(X_train, y_train)
    test_acc = tree.score(X_test, y_test)
    print(f"Max Depth {depth}: Training Acc = {train_acc:.4f}, Test Acc = {test_acc:.4f}")

# ---------------------------------------------------------
# Q8. kNN Classification (Decision Boundaries)
# ---------------------------------------------------------
# We use only 2 features (Sepal Length, Sepal Width) for visualization
X_2d = iris.data[:, :2]
y_2d = iris.target

def plot_knn_boundaries(k_list):
    h = .02  # Step size in the mesh
    cmap_light = ListedColormap(['#FFAAAA', '#AAFFAA', '#AAAAFF'])
    cmap_bold = ListedColormap(['#FF0000', '#00FF00', '#0000FF'])

    plt.figure(figsize=(12, 10))
    for i, k in enumerate(k_list):
        clf = KNeighborsClassifier(n_neighbors=k)
        clf.fit(X_2d, y_2d)

        # Plot the decision boundary
        x_min, x_max = X_2d[:, 0].min() - 1, X_2d[:, 0].max() + 1
        y_min, y_max = X_2d[:, 1].min() - 1, X_2d[:, 1].max() + 1
        xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
        Z = clf.predict(np.c_[xx.ravel(), yy.ravel()])

        # Put the result into a color plot
        Z = Z.reshape(xx.shape)
        plt.subplot(2, 2, i + 1)
        plt.pcolormesh(xx, yy, Z, cmap=cmap_light)

        # Plot the training points
        plt.scatter(X_2d[:, 0], X_2d[:, 1], c=y_2d, cmap=cmap_bold, edgecolor='k', s=20)
        plt.title(f"kNN Decision Boundary (k={k})")
    
    plt.tight_layout()
    plt.show()

print("\nVisualizing kNN decision boundaries...")
plot_knn_boundaries([1, 3, 5, 10])

# ---------------------------------------------------------
# Q9. Performance Evaluation (k=5)
# ---------------------------------------------------------
print("\n--- Q9: Performance Metrics for k=5 ---")
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
y_pred = knn.predict(X_test)

# Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Classification Report (Precision, Recall, F1)
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

# ROC Curve and AUC
# Binarize labels for multi-class ROC calculation
y_test_bin = label_binarize(y_test, classes=[0, 1, 2])
y_score = knn.predict_proba(X_test)

plt.figure(figsize=(8, 6))
for i in range(len(iris.target_names)):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f'Class {iris.target_names[i]} (AUC = {roc_auc:.2f})')

plt.plot([0, 1], [0, 1], 'k--', lw=2)
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc="lower right")
plt.show()
