# Home Assignment 2 - Machine Learning

## Student Information
* **Name:** Mani Sagar
* **Course:** CS5710 Machine Learning
* **University:** University of Central Missouri

## Part A: Writing Calculations
* **Q1. Decision Stump Error:** The training error rate for the Sneezing stump is 0.25 (25%).
* **Q2. Best Root Split:** Based on training error rate, Age, Exercise, and Diet all result in a 1/6 error rate, making them equally viable root splits.
* **Q3. Entropy & Information Gain:** Initial label entropy is 1.0 bit. Splitting on Exercise (x2) yields an Information Gain of approximately 0.667 bits.
* **Q4. Confusion Matrix Metrics:** Accuracy is 0.80, Precision is 0.625, and Recall is 0.833. F1-score is more informative for imbalanced datasets.
* **Q5. kNN Distance (kNN):** Euclidean distance from P(5,4) to B(4,4) is 1.0. 1-NN predicts Blue; 3-NN predicts Red.
* **Q6. K-fold Cross-Validation:** k=5 generalizes best with the lowest mean CV error of 0.1375.

## Part B: Programming Implementation
### Decision Tree Depth (Q7)
* **Underfitting vs Overfitting:** A depth of 1 shows signs of underfitting as the model is too simple to capture patterns. A depth of 3 provides a better balance of accuracy and generalization.

### kNN Decision Boundaries (Q8)
* **Boundary Changes:** At k=1, boundaries are jagged and sensitive to noise (overfitting). As k increases to 10, the boundaries become smoother and more generalized.

### Performance Evaluation (Q9)
* **Metrics:** Successfully generated confusion matrix, precision, recall, and F1-score for the Iris dataset.
* **ROC/AUC:** The ROC curve confirms excellent performance with AUC values near 1.0 for each Iris species.

![Decision Boundaries](knn_boundaries.png)
![ROC Curve](roc_curve.png)
