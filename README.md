# Credit Fraud Detector

## Project Overview

This project builds a machine learning workflow for detecting fraudulent credit card transactions. The main challenge is that the dataset is highly imbalanced, meaning that almost all transactions are normal and only a very small fraction are fraudulent.

The notebook demonstrates why imbalance is a problem, how to rebalance the data, how to train different classifiers, and how to evaluate the models using metrics that are more meaningful than accuracy alone.

The project compares:

- Random undersampling
- SMOTE oversampling
- Logistic Regression
- K-Nearest Neighbors
- Support Vector Classifier
- Decision Tree Classifier
- Neural Network models

---

## Dataset Description

The dataset contains credit card transaction records. Due to privacy reasons, most features are anonymized and represented as principal components:

- `V1` to `V28`: PCA-transformed transaction features
- `Time`: Time elapsed between transactions
- `Amount`: Transaction amount
- `Class`: Target label

The target column is:

| Class | Meaning |
|---|---|
| 0 | No Fraud |
| 1 | Fraud |

The dataset contains:

| Class | Percentage |
|---|---:|
| No Fraud | 99.83% |
| Fraud | 0.17% |

This shows that the dataset is extremely imbalanced.

---

## Problem Statement

The main problem is that a normal classifier can appear to perform well by simply predicting almost every transaction as non-fraud.

For example, since 99.83% of transactions are non-fraud, a model could get very high accuracy while still failing to detect most fraud cases.

Therefore, this project focuses on improving fraud detection by using resampling methods and evaluating the model with better metrics such as:

- Precision
- Recall
- F1-score
- ROC AUC
- Precision-recall score
- Confusion matrix

---

## Project Goals

The goals of this notebook are:

1. Explore the credit card fraud dataset.
2. Understand the effect of class imbalance.
3. Scale the `Time` and `Amount` columns.
4. Create a balanced dataset using random undersampling.
5. Study correlations between features and fraud.
6. Remove outliers from important fraud-related features.
7. Train multiple classifiers.
8. Compare undersampling and SMOTE oversampling.
9. Test neural networks on undersampled and oversampled data.
10. Evaluate the models using suitable fraud-detection metrics.

---

## Data Preprocessing

The notebook first scales the `Time` and `Amount` columns using `RobustScaler`.

This is done because the other features are already scaled, while `Time` and `Amount` are not.

The original columns are replaced with:

- `scaled_amount`
- `scaled_time`

The notebook also confirms that the dataset has no missing values.

---

## Handling Class Imbalance

Since fraud cases are rare, the notebook applies two main imbalance-handling methods:

1. Random undersampling
2. SMOTE oversampling

---

## Random Undersampling

Random undersampling creates a balanced dataset by reducing the number of majority-class samples.

The dataset contains 492 fraud cases, so the notebook selects:

- 492 fraud transactions
- 492 non-fraud transactions

This creates a balanced dataset with:

| Class | Proportion |
|---|---:|
| No Fraud | 50% |
| Fraud | 50% |

This makes it easier for the models to learn patterns associated with fraud.

However, undersampling also removes many normal transactions, which means useful information may be lost.

---

## Correlation Analysis

After creating the balanced dataset, the notebook studies feature correlations with the target variable.

### Features Negatively Correlated with Fraud

These features tend to have lower values for fraud cases:

- `V17`
- `V14`
- `V12`
- `V10`

### Features Positively Correlated with Fraud

These features tend to have higher values for fraud cases:

- `V2`
- `V4`
- `V11`
- `V19`

This analysis helps identify which features are most important for distinguishing fraud from non-fraud transactions.

---

## Outlier Removal

The notebook removes extreme outliers from important fraud-related features using the interquartile range method.

Outlier removal is applied mainly to:

- `V14`
- `V12`
- `V10`

This step helps reduce noise in the balanced dataset and improves the quality of the training data.

---

## Dimensionality Reduction

The notebook also uses dimensionality reduction techniques to visualize the data in lower dimensions.

The main method discussed is:

- t-SNE

This helps show whether fraud and non-fraud transactions form separable clusters after resampling.

---

## Models Used

The notebook trains and compares the following classifiers:

| Model |
|---|
| Logistic Regression |
| K-Nearest Neighbors |
| Support Vector Classifier |
| Decision Tree Classifier |

The models are trained on the balanced undersampled dataset and evaluated using cross-validation.

---

## Classifier Cross-Validation Results

The first cross-validation results are:

| Classifier | Training Accuracy |
|---|---:|
| Logistic Regression | 95% |
| K-Nearest Neighbors | 93% |
| Support Vector Classifier | 92% |
| Decision Tree Classifier | 88% |

After further cross-validation, the reported scores are:

| Classifier | Cross-Validation Score |
|---|---:|
| Logistic Regression | 94.05% |
| K-Nearest Neighbors | 92.73% |
| Support Vector Classifier | 93.79% |
| Decision Tree Classifier | 91.41% |

Logistic Regression performs very well and is investigated further in the notebook.

---

## ROC AUC Results

The ROC AUC scores for the models are:

| Classifier | ROC AUC |
|---|---:|
| Logistic Regression | 0.980 |
| K-Nearest Neighbors | 0.925 |
| Support Vector Classifier | 0.975 |
| Decision Tree Classifier | 0.917 |

Logistic Regression gives the strongest ROC AUC score among the tested models.

---

## Logistic Regression Results

The notebook gives a deeper look into the Logistic Regression model.

On the undersampled training data, the model gives:

| Metric | Score |
|---|---:|
| Recall | 0.90 |
| Precision | 0.76 |
| F1-score | 0.82 |
| Accuracy | 0.81 |

However, the notebook notes that overfitting can be a problem when the model is evaluated only on the undersampled data.

---

## Undersampling Precision-Recall Result

When the undersampled model is evaluated using the original imbalanced test set, the average precision-recall score is:

| Method | Average Precision-Recall Score |
|---|---:|
| Random Undersampling | 0.03 |

This shows that although undersampling may look good on a balanced test set, it does not perform as well on the original imbalanced distribution.

---

## SMOTE Oversampling

SMOTE stands for Synthetic Minority Oversampling Technique.

Instead of deleting many non-fraud examples, SMOTE creates synthetic fraud examples to balance the training dataset.

This allows the model to learn from more of the original majority-class data while also having enough minority-class examples.

---

## SMOTE Logistic Regression Results

The Logistic Regression model trained using SMOTE gives the following result:

| Metric | Score |
|---|---:|
| Accuracy | 0.969 |
| Precision | 0.065 |
| Recall | 0.911 |
| F1-score | 0.121 |

The classification report on the original test set gives:

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| No Fraud | 1.00 | 0.99 | 0.99 | 56863 |
| Fraud | 0.10 | 0.86 | 0.19 | 98 |

The SMOTE model detects most fraud cases, but the fraud precision is still low. This means that some normal transactions are incorrectly classified as fraud.

---

## SMOTE Precision-Recall Result

The average precision-recall score using SMOTE is:

| Method | Average Precision-Recall Score |
|---|---:|
| SMOTE Oversampling | 0.75 |

This is much better than the undersampling precision-recall score of 0.03.

---

## Final Logistic Regression Comparison

The notebook compares Logistic Regression using undersampling and SMOTE.

| Technique | Score |
|---|---:|
| Random Undersampling | 0.942105 |
| Oversampling with SMOTE | 0.987079 |

SMOTE gives the higher final score.

However, the notebook also makes it clear that accuracy alone should not be trusted for imbalanced classification problems.

---

## Classification Reports on the Balanced Test Set

The notebook also evaluates the models on the balanced undersampled test set.

### Logistic Regression

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| No Fraud | 0.90 | 0.99 | 0.94 |
| Fraud | 0.99 | 0.90 | 0.94 |

Accuracy: **0.94**

### K-Nearest Neighbors

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| No Fraud | 0.87 | 1.00 | 0.93 |
| Fraud | 1.00 | 0.86 | 0.92 |

Accuracy: **0.93**

### Support Vector Classifier

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| No Fraud | 0.88 | 0.99 | 0.93 |
| Fraud | 0.99 | 0.88 | 0.93 |

Accuracy: **0.93**

### Decision Tree Classifier

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| No Fraud | 0.87 | 0.99 | 0.93 |
| Fraud | 0.99 | 0.87 | 0.92 |

Accuracy: **0.93**

---

## Neural Network Models

The notebook also tests neural networks using:

1. Random undersampled data
2. SMOTE oversampled data

A simple neural network is used with:

- Input layer
- One hidden layer
- Output layer
- Softmax classification

---

## Neural Network with Random Undersampling

The confusion matrix for the neural network trained on undersampled data is:

| Actual / Predicted | No Fraud | Fraud |
|---|---:|---:|
| No Fraud | 55,148 | 1,715 |
| Fraud | 8 | 90 |

This model detects most fraud cases, but it produces many false positives.

That means many normal transactions are incorrectly classified as fraud.

---

## Neural Network with SMOTE

The confusion matrix for the neural network trained on SMOTE data is:

| Actual / Predicted | No Fraud | Fraud |
|---|---:|---:|
| No Fraud | 56,851 | 12 |
| Fraud | 33 | 65 |

This model produces far fewer false positives than the undersampled neural network.

However, it misses more fraud cases.

---

## Main Findings

The main findings from the notebook are:

1. The credit card fraud dataset is extremely imbalanced.
2. Fraud represents only 0.17% of the dataset.
3. Accuracy is not a reliable metric for this problem.
4. Random undersampling creates a balanced dataset but removes many useful majority-class examples.
5. SMOTE balances the dataset by creating synthetic fraud examples.
6. Logistic Regression performs strongly compared with the other classical classifiers.
7. Logistic Regression achieved a ROC AUC score of about 0.980 on the undersampled training setup.
8. The average precision-recall score improved from 0.03 with undersampling to 0.75 with SMOTE.
9. SMOTE gave a better final score than random undersampling.
10. Neural networks show a trade-off between fraud recall and false positives.
11. The best method depends on whether the priority is catching more fraud cases or reducing false fraud alerts.

---

## Conclusion

This notebook shows that class imbalance is one of the biggest challenges in credit card fraud detection.

Random undersampling helps the model learn fraud patterns, but it removes many normal transactions. SMOTE is more effective because it creates synthetic fraud examples while keeping more information from the original dataset.

The best overall result in the notebook comes from Logistic Regression with SMOTE oversampling, which gives a final score of approximately:

```text
0.987
