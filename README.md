# Credit Default Risk Prediction

A machine learning project that predicts whether a credit card customer is likely to default on their payment next month using historical customer, repayment, and financial data.

This project demonstrates an end-to-end machine learning workflow, including data collection, data quality assessment, exploratory data analysis, data cleaning, preprocessing, model training, hyperparameter tuning, model evaluation, and cross-validation.

## Project Overview

Credit default prediction is an important application of machine learning in financial risk management. Identifying customers who may default can help financial institutions better understand credit risk and make informed decisions.

The objective of this project is to build and evaluate classification models that predict the likelihood of credit card payment default in the following month.

### Project Objectives

- Explore and understand customer financial and repayment data.
- Identify patterns and factors associated with credit default.
- Clean and prepare data for machine learning.
- Train and compare multiple classification algorithms.
- Optimize the Random Forest model through hyperparameter tuning.
- Evaluate model performance using appropriate classification metrics.
- Assess model stability using stratified 5-fold cross-validation.

## Dataset

This project uses the **Default of Credit Card Clients** dataset from the UCI Machine Learning Repository.

**Dataset details:**
- Original records: 30,000
- Features: 23
- Target variable: `default_payment_next_month`
- Records after removing exact duplicates: 29,965

The dataset includes:
- Customer demographic information
- Credit limits
- Monthly repayment statuses
- Monthly bill amounts
- Previous payment amounts

**Target variable:**
- `0` – No default
- `1` – Default

**Dataset source:** [UCI Machine Learning Repository – Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)

## Technologies Used

- **Programming Language:** Python
- **Data Manipulation:** Pandas, NumPy
- **Data Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **Model Persistence:** Joblib
- **Version Control:** Git and GitHub

## Project Workflow

### 1. Data Collection
- Retrieved the dataset from the UCI Machine Learning Repository using `ucimlrepo`.
- Assigned meaningful column names.
- Saved the original dataset as a CSV file.

### 2. Data Understanding and Quality Assessment
- Inspected dataset dimensions, data types, and statistical summaries.
- Checked for missing values and duplicate records.
- Examined unusual values and potential data quality issues.
- Identified duplicate feature profiles with conflicting target labels.

### 3. Data Cleaning
- Removed 35 exact duplicate records.
- Grouped uncommon or unspecified education categories into an "Other" category.
- Grouped unspecified marriage categories into an "Other" category.
- Validated target values and checked for missing values and invalid ages.

### 4. Exploratory Data Analysis
Explored customer demographics, credit limits, repayment behavior, and financial information.

Visualizations included:
- Target class distribution
- Customer demographic distributions
- Credit limit and age distributions
- Repayment behavior and default rates
- Feature correlation heatmap

### 5. Data Preprocessing
- Separated independent features and the target variable.
- Applied one-hot encoding to categorical features for Logistic Regression.
- Applied feature scaling for Logistic Regression.
- Used stratified train-test splitting to preserve class distribution.

### 6. Model Training and Comparison

The following classification algorithms were explored:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

Models were evaluated using accuracy, precision, recall, F1-score, and ROC-AUC.

### 7. Hyperparameter Tuning

Used `RandomizedSearchCV` with stratified 3-fold cross-validation to identify suitable Random Forest hyperparameters.

Average Precision was used as the hyperparameter search scoring metric.

**Selected Random Forest parameters:**
- `n_estimators`: 200
- `max_depth`: None
- `min_samples_split`: 30
- `min_samples_leaf`: 10
- `class_weight`: balanced_subsample

### 8. Final Model Evaluation

The tuned Random Forest model was evaluated using:
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion matrix
- Classification report
- ROC curve
- Precision-recall curve
- Feature importance

### 9. Cross-Validation

Performed stratified 5-fold cross-validation on the training portion of the dataset to assess model stability and consistency.

## Model Performance

The final tuned Random Forest model achieved the following results on the previously examined test split:

| Metric | Score |
|---|---:|
| Accuracy | 78.51% |
| Precision | 51.33% |
| Recall | 55.13% |
| F1-score | 53.16% |
| ROC-AUC | 77.42% |

### Stratified 5-Fold Cross-Validation

| Metric | Mean Score | Standard Deviation |
|---|---:|---:|
| Accuracy | 79.12% | 0.54% |
| Precision | 52.58% | 1.18% |
| Recall | 57.64% | 0.53% |
| F1-score | 54.99% | 0.80% |
| ROC-AUC | 78.43% | 0.83% |
| Average Precision | 55.86% | 0.98% |

The relatively small standard deviations across folds indicate consistent performance across different training and validation splits.

**Evaluation note:** The test split was examined during earlier model comparisons and experimentation. Therefore, these final test metrics should be interpreted as results on a previously explored holdout split, not as a fully untouched independent test estimate. Cross-validation provides an additional assessment of model stability but does not eliminate potential model-selection bias.

## Key Findings

- Repayment status variables showed the strongest associations with the default target.
- September repayment status was particularly informative for predicting default.
- The dataset has an imbalanced target distribution, with approximately 22% default cases.
- Accuracy alone is insufficient for evaluating this classification problem.
- Precision, recall, F1-score, and ROC-AUC provide additional insight into model performance.
- The Random Forest model provides a useful balance between identifying potential defaulters and limiting false positive predictions.

## Visualizations

The project includes visualizations covering both exploratory data analysis and model evaluation.

**Exploratory Data Analysis**
- Target distribution
- Sex distribution
- Education distribution
- Marriage distribution
- Credit limit distribution
- Age distribution
- Repayment default rate
- Correlation heatmap

**Model Evaluation**
- Confusion matrix
- ROC curve
- Precision-recall curve
- Feature importance

All generated figures are available in the `reports/figures/` directory.

## Project Structure

```text
credit-default-risk-prediction/
│
├── data/
│   ├── credit_default.csv
│   └── credit_default_cleaned.csv
│
├── models/
│   └── random_forest_model.pkl
│
├── reports/
│   ├── figures/
│   │   ├── age_distribution.png
│   │   ├── confusion_matrix.png
│   │   ├── correlation_heatmap.png
│   │   ├── credit_limit_distribution.png
│   │   ├── education_distribution.png
│   │   ├── feature_importance.png
│   │   ├── marriage_distribution.png
│   │   ├── precision_recall_curve.png
│   │   ├── repayment_default_rate.png
│   │   ├── roc_curve.png
│   │   ├── sex_distribution.png
│   │   └── target_distribution.png
│   │
│   └── cross_validation_results.csv
│
├── src/
│   ├── clean.py
│   ├── cross_validation.py
│   ├── data_loader.py
│   ├── data_quality.py
│   ├── data_understanding.py
│   ├── decision_tree.py
│   ├── evaluation_visualizations.py
│   ├── exploratory_analysis.py
│   ├── final_evaluation.py
│   ├── model_training.py
│   ├── model_tuning.py
│   ├── preprocessing.py
│   ├── random_forest.py
│   ├── save_model.py
│   └── __init__.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/aviishek08/credit-default-risk-prediction.git
cd credit-default-risk-prediction
```

### 2. Create and activate a virtual environment

**Windows:**

```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the project

Run the scripts from the project root directory.

**Data collection and exploration:**

```bash
python -m src.data_loader
python -m src.data_understanding
python -m src.data_quality
python -m src.exploratory_analysis
```

**Data cleaning and preprocessing:**

```bash
python -m src.clean
python -m src.preprocessing
```

**Model training and tuning:**

```bash
python -m src.model_training
python -m src.decision_tree
python -m src.random_forest
python -m src.model_tuning
```

**Final model and evaluation:**

```bash
python -m src.save_model
python -m src.final_evaluation
python -m src.evaluation_visualizations
python -m src.cross_validation
```

The original dataset is retrieved during data collection. Subsequent steps use the generated CSV files.

## Future Improvements

- Evaluate additional classification algorithms such as XGBoost and Gradient Boosting.
- Explore feature engineering techniques to improve predictive performance.
- Investigate class imbalance handling methods.
- Perform model calibration and more comprehensive threshold optimization.
- Evaluate the final model using a completely untouched test set after model selection.
- Develop a simple interface to demonstrate credit default predictions.
