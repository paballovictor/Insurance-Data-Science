````markdown
# Insurance Data Science Project

## Project Overview

This project applies a complete data science workflow to an insurance claims dataset. The aim is to predict the total claim amount for motor insurance policyholders using a combination of statistical, machine learning, and actuarial modelling approaches.

The project uses the `freMTPL` motor third-party liability insurance dataset. The workflow includes data loading, merging, cleaning, feature engineering, exploratory data analysis, preprocessing, feature selection, model training, hyperparameter tuning, prediction, and model evaluation.

The main target variable is:

```text
ClaimAmount
````

This represents the total amount of claims paid for each policyholder.

---

## Project Objective

The main objective of this project is to build regression models that can predict insurance claim amounts from policyholder and vehicle risk characteristics.

The project compares several regression models and selects the best model based on validation performance.

The models considered are:

* Random Forest Regression
* Poisson Generalised Linear Model
* Tweedie Generalised Linear Model
* XGBoost Regression

The final model comparison is based on Mean Absolute Error.

---

## Dataset Description

The project uses two insurance datasets:

* `MTPLfreq`
* `MTPLsev`

These datasets are merged together using the policyholder identifier.

The final merged dataset contains the following columns:

| Column        | Description                                   |
| ------------- | --------------------------------------------- |
| `ClaimNb`     | Number of claims made by the policyholder     |
| `Exposure`    | Policy exposure period                        |
| `Power`       | Vehicle power category                        |
| `CarAge`      | Age of the insured vehicle                    |
| `DriverAge`   | Age of the policyholder                       |
| `Brand`       | Brand category of the vehicle                 |
| `Gas`         | Fuel type of the vehicle                      |
| `Region`      | Region of the policyholder                    |
| `Density`     | Population density of the policyholder's area |
| `ClaimAmount` | Total claim amount paid                       |

The dataset contains both numerical and categorical variables.

---

## Key Dataset Observation

A major feature of the dataset is that most policyholders did not make a claim.

The notebook shows that:

```text
96.28% of policyholders have not made any claims.
```

This means that the `ClaimAmount` distribution has:

* A large spike at zero
* A long right tail for positive claim amounts
* Strong skewness caused by a small number of large claims

This is important because the model needs to handle both zero claim amounts and positive claim severities.

---

## Project Workflow

The notebook follows these main steps:

1. Import and merge the insurance datasets.
2. Understand the columns and data types.
3. Create additional insurance features.
4. Check for possible data leakage.
5. Split the dataset into training and validation sets.
6. Encode categorical variables.
7. Scale numerical variables.
8. Explore the dataset using descriptive statistics and visualisations.
9. Perform feature selection using L1 regularisation.
10. Define regression models.
11. Tune model hyperparameters using cross-validation.
12. Train the optimised models.
13. Generate predictions.
14. Evaluate model performance using Mean Absolute Error.
15. Identify areas for future improvement.

---

## Feature Engineering

Two additional features are created:

| Feature     | Meaning                                                                |
| ----------- | ---------------------------------------------------------------------- |
| `ClaimFreq` | Claim frequency, calculated as `ClaimNb / Exposure`                    |
| `ClaimSev`  | Claim severity, calculated using claim amount and exposure information |

The notebook discusses that `ClaimSev` should not be used as a predictor because it depends on the target variable, `ClaimAmount`.

Using it would introduce target leakage.

---

## Data Leakage Considerations

The project carefully considers possible sources of data leakage.

The main issue discussed is target leakage.

Since `ClaimSev` is derived from `ClaimAmount`, it would not be available at prediction time. Therefore, it is removed from the model features.

The notebook also discusses train-test contamination and avoids this by splitting the data before model evaluation.

---

## Data Preprocessing

The preprocessing steps include categorical encoding and feature scaling.

### Categorical Encoding

The dataset contains categorical variables such as:

* `Power`
* `Brand`
* `Gas`
* `Region`

These are converted into numerical form using:

* Label encoding
* One-hot encoding

### Scaling

The numerical features are normalised using Min-Max scaling.

This ensures that all features are placed on a similar numerical scale before modelling.

---

## Exploratory Data Analysis

The notebook explores relationships between the target variables and the input features.

Some important observations include:

* Most policyholders have zero claims.
* Claim frequency tends to decrease as car age increases.
* Claim frequency also tends to decrease as driver age increases.
* Claim amount tends to be higher among younger drivers.
* Claim amount and claim severity show strong right-skewness.
* Population density shows a negative relationship with claim frequency and claim amount.
* Vehicle brand and fuel type do not show a clear direct relationship with claim amount.

The exploratory analysis confirms that insurance claim modelling is difficult because the target distribution is heavily skewed and contains many zero values.

---

## Feature Selection

The notebook applies L1 regularisation using Lasso regression.

L1 regularisation helps reduce the number of features by shrinking less useful feature coefficients to zero.

This is used to select a smaller set of useful predictors before fitting the final models.

The selected features include numerical risk factors and encoded categorical variables.

---

## Models Used

The project compares four regression models.

### 1. Random Forest Regressor

Random Forest Regression uses multiple decision trees and averages their predictions.

This helps reduce overfitting compared with a single decision tree.

### 2. Poisson Regressor

Poisson Regression is a Generalised Linear Model.

It is used because insurance claims often involve count-like behaviour and non-normal target distributions.

### 3. Tweedie Regressor

Tweedie Regression is especially useful for insurance claim modelling because it can represent a compound Poisson-Gamma distribution.

This is useful because the claim amount distribution contains:

* Many zero values
* Positive continuous claim amounts
* A long right tail

### 4. XGBoost Regressor

XGBoost is a gradient boosting model based on decision trees.

It is powerful for tabular data and can capture complex non-linear relationships between risk features and claim amounts.

---

## Hyperparameter Tuning

The notebook uses 5-fold cross-validation to tune one important hyperparameter for each model.

| Model                   | Tuned Hyperparameter |
| ----------------------- | -------------------- |
| Random Forest Regressor | `n_estimators`       |
| Poisson Regressor       | `alpha`              |
| Tweedie Regressor       | `alpha`              |
| XGBoost Regressor       | `n_estimators`       |

The best hyperparameters found were:

| Model                   | Best Hyperparameter Value |
| ----------------------- | ------------------------: |
| Random Forest Regressor |      `n_estimators = 700` |
| Poisson Regressor       |             `alpha = 0.8` |
| Tweedie Regressor       |            `alpha = 0.04` |
| XGBoost Regressor       |       `n_estimators = 40` |

---

## Model Evaluation Metric

The models are evaluated using Mean Absolute Error.

Mean Absolute Error is defined as:

```text
MAE = average absolute difference between true and predicted claim amounts
```

MAE is used because the claim amount distribution contains large outliers. Compared with RMSE, MAE is less sensitive to very large errors.

This makes it a suitable metric for this insurance dataset, where most policyholders have zero claims but a small number have large claim amounts.

---

## Model Results

The final validation MAE scores are:

| Model                   | Mean Absolute Error |
| ----------------------- | ------------------: |
| Random Forest Regressor |               95.02 |
| Poisson GLM             |              119.48 |
| Tweedie GLM             |               78.00 |
| XGBoost Regressor       |               57.40 |

The best-performing model is:

```text
XGBoost Regressor
```

with the lowest MAE:

```text
57.40
```

---

## Main Findings

The main findings from the project are:

1. The insurance dataset is strongly zero-inflated, with 96.28% of policyholders having no claims.
2. Claim amount is highly right-skewed because only a small number of policyholders make large claims.
3. Data leakage must be handled carefully, especially for variables derived from the target.
4. L1 regularisation helps reduce the number of features used in modelling.
5. Tweedie Regression is suitable for insurance loss modelling because it can handle zero values and positive continuous claim amounts.
6. XGBoost gave the best prediction performance among the tested models.
7. The final XGBoost model achieved the lowest MAE of approximately 57.40.
8. Tree-based machine learning methods performed better than the tested GLM approaches on this validation set.

---

## Conclusion

This project demonstrates how data science and machine learning can be applied to insurance claim prediction.

The notebook shows a full workflow from raw insurance data to final model evaluation. It also highlights important actuarial modelling challenges, such as zero-inflated claim distributions, skewed claim amounts, data leakage, and the need for suitable evaluation metrics.

Among the tested models, XGBoost performed best, achieving the lowest validation Mean Absolute Error.

The final selected model was:

```text
XGBoost Regressor
```

with a validation MAE of:

```text
57.40
```

---

## Areas for Improvement

Future improvements could include:

* Modelling claim frequency and claim severity separately.
* Training the severity model only on policyholders with non-zero claims.
* Testing a Gamma GLM for positive claim severity.
* Performing a wider grid search over multiple hyperparameters.
* Tuning the Tweedie power parameter.
* Applying more advanced feature engineering.
* Testing additional models such as LightGBM or CatBoost.
* Evaluating models using business-based insurance pricing metrics.
* Comparing predicted pure premiums against actual claim costs.
* Performing model interpretation using feature importance or SHAP values.

---

## Technologies Used

The notebook uses the following Python libraries:

```python
numpy
pandas
matplotlib
seaborn
scikit-learn
xgboost
```

The main machine learning tools include:

```python
RandomForestRegressor
PoissonRegressor
TweedieRegressor
XGBRegressor
Lasso
SelectFromModel
MinMaxScaler
LabelEncoder
OneHotEncoder
train_test_split
cross_val_score
mean_absolute_error
```

---

## How to Run the Notebook

1. Install the required Python packages.
2. Open the notebook in Jupyter Notebook or JupyterLab.
3. Load the `MTPLfreq` and `MTPLsev` datasets.
4. Run the cells from top to bottom.
5. Review the exploratory analysis, feature selection, model training, and final MAE results.

Required packages:

```python
numpy
pandas
matplotlib
seaborn
scikit-learn
xgboost
```

---

## Project Summary

This notebook provides a complete insurance data science workflow for predicting claim amounts using motor insurance data.

It compares actuarial-style Generalised Linear Models with machine learning models and finds that XGBoost gives the best validation performance.

The strongest model in the notebook was:

```text
XGBoost Regressor
```

with a Mean Absolute Error of:

```text
57.40
```

```
```

