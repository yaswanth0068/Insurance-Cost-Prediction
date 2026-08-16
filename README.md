# 📝 Insurance Cost Prediction — PRCP-1021-InsCostPred

A machine learning project for predicting individual medical insurance charges using demographic and lifestyle information. The project covers data analysis, exploratory data analysis (EDA), statistical hypothesis testing, feature engineering, regression modeling, hyperparameter tuning, model comparison, and production model selection.

## 📌 Problem Statement

The objective is to analyze historical medical insurance data and build a regression model that can predict the insurance charges for an individual based on relevant demographic and lifestyle characteristics.

The dataset contains information such as:

* **Age** — Age of the primary beneficiary
* **Sex** — Gender of the insurance contractor
* **BMI** — Body Mass Index
* **Children** — Number of dependents covered by the policy
* **Smoker** — Smoking status
* **Region** — Residential region in the United States
* **Charges** — Individual medical insurance cost (target variable)

## 🎯 Project Objectives

### Task 1 — Data Analysis

Perform a complete analysis of the insurance dataset to understand its structure, distributions, relationships, and important patterns.

### Task 2 — Data Preparation & Model Building

Prepare the data, identify important input and output variables, perform necessary preprocessing and feature engineering, and evaluate multiple machine learning algorithms.

### Task 3 — Insurance Cost Prediction

Build a regression model capable of predicting the medical insurance charge for a new individual based on their demographic and lifestyle characteristics.

## 📊 Dataset

**Dataset:** `Insurance_Datasets.csv`

* **Records:** 1,338
* **Original Features:** 7
* **Target Variable:** `charges`
* **Missing Values:** None

### Dataset Features

| Feature    | Type        | Description                                                             |
| ---------- | ----------- | ----------------------------------------------------------------------- |
| `age`      | Numeric     | Age of the primary beneficiary                                          |
| `sex`      | Categorical | Gender of the insurance contractor                                      |
| `bmi`      | Numeric     | Body Mass Index                                                         |
| `children` | Numeric     | Number of dependents covered                                            |
| `smoker`   | Categorical | Smoking status (`yes` / `no`)                                           |
| `region`   | Categorical | Residential region (`northeast`, `northwest`, `southeast`, `southwest`) |
| `charges`  | Numeric     | Individual medical insurance cost                                       |

## 🔎 Exploratory Data Analysis

The analysis examined:

* Distribution of numerical variables
* Insurance charges by smoking status
* Age vs. insurance charges
* BMI vs. insurance charges
* Correlation between numerical features
* Average charges by sex and smoker status
* Charges across different regions
* Relationships and interactions between important variables

### Key Findings

* **Smoking status is the strongest predictor of insurance charges.**
* Age has a positive relationship with insurance charges.
* BMI has a statistically significant positive relationship with charges.
* Children has relatively weak predictive power.
* Region shows comparatively little difference in insurance charges.
* The `charges` target is strongly right-skewed, with a small number of very high-cost cases.

## 🧪 Statistical Hypothesis Testing

Statistical tests were performed to validate important patterns identified during EDA.

### Smoking Status vs. Charges

An independent-samples t-test showed a highly significant difference between smokers and non-smokers:

* **t-statistic:** 46.665
* **p-value:** 4.14 × 10⁻²⁸³
* **Conclusion:** Smokers have significantly higher insurance charges.

### BMI vs. Charges

BMI was tested using both an independent t-test and Pearson correlation:

* **High vs. low BMI t-test:** t = 4.320, p < 0.001
* **Pearson correlation:** r = 0.198, p < 0.001
* **Conclusion:** BMI has a statistically significant positive relationship with insurance charges.

## ⚙️ Data Preprocessing & Feature Engineering

Several data challenges were addressed before modeling.

### Target Transformation

The `charges` variable was strongly right-skewed. Instead of deleting or capping high-cost records, a natural logarithm transformation was applied:

`charges_log = ln(charges)`

This reduced the skewness and helped stabilize the target distribution while preserving all observations.

### Categorical Encoding

Categorical variables were converted into numerical form using label encoding.

* `sex`
* `smoker`
* `region`

### Feature Selection

EDA showed that `children` and `region` contributed relatively little predictive signal compared with age, BMI, and smoking status.

Therefore, the final model inputs were:

* `age`
* `sex`
* `bmi`
* `smoker`

The original dataset and other variables were still retained for analysis and documentation.

## 🤖 Machine Learning Models

Four regression algorithms were trained and compared:

1. **Linear Regression** — Interpretable baseline model
2. **Random Forest Regressor** — Bagging-based ensemble model
3. **Gradient Boosting Regressor** — Sequential boosting ensemble
4. **XGBoost Regressor** — Regularized gradient boosting model

Hyperparameter tuning was performed using cross-validation to evaluate whether model performance could be improved beyond default settings.

## 📈 Model Performance

### Before Hyperparameter Tuning

| Model                 |       RMSE |        MAE |         R² | Adjusted R² |
| --------------------- | ---------: | ---------: | ---------: | ----------: |
| Linear Regression     |     0.4526 |     0.2991 |     0.7722 |      0.7687 |
| Random Forest         |     0.4174 |     0.2358 |     0.8062 |      0.8033 |
| **Gradient Boosting** | **0.3858** | **0.2177** | **0.8344** |  **0.8319** |
| XGBoost               |     0.3970 |     0.2245 |     0.8247 |      0.8221 |

### After Hyperparameter Tuning

| Model             | R² Before | R² After |    Change |
| ----------------- | --------: | -------: | --------: |
| Linear Regression |    0.7722 |   0.7722 | No change |
| Random Forest     |    0.8062 |   0.8117 |   +0.0055 |
| Gradient Boosting |    0.8344 |   0.8313 |   -0.0031 |
| XGBoost           |    0.8247 |   0.8318 |   +0.0071 |

## 🏆 Production Model

### Recommended Model: Gradient Boosting Regressor

Gradient Boosting was selected as the production model because it delivered the strongest overall performance before tuning and remained highly competitive after tuning.

**Test performance:**

* **R²:** 0.8344
* **RMSE:** 0.3858
* **MAE:** 0.2177

The trained model is saved as:

`GradientBoosting_model.pkl`

A prediction sanity check produced an estimated charge of approximately **$21,025** for a 35-year-old male with a BMI of 28.5 and smoker status set to yes.

### Strong Alternative: XGBoost

XGBoost achieved an R² of **0.8318 after tuning**, making it a very close alternative to Gradient Boosting. It may become a stronger choice if the dataset grows or additional features are introduced.

## 💡 Key Business Insights

* Smoking status has an exceptionally strong effect on medical insurance costs.
* Age and BMI provide additional meaningful predictive information.
* High-cost customers are not necessarily data errors and should not simply be removed from the dataset.
* Tree-based ensemble models perform better than the linear baseline because insurance costs contain non-linear relationships and feature interactions.
* A small set of strong predictors can provide useful predictive performance on this dataset.

## 📁 Repository Contents

* [`Insurance_Datasets.csv`](./Insurance_Datasets.csv) — Medical insurance dataset
* [`PRCP_1021_Insurance_Cost_Prediction.ipynb`](./PRCP_1021_Insurance_Cost_Prediction.ipynb) — Complete analysis and machine learning notebook
* [`GradientBoosting_model.pkl`](./GradientBoosting_model.pkl) — Saved Gradient Boosting production model
* [`Insurance_Cost_Data_Analysis_Report.docx`](./Insurance_Cost_Data_Analysis_Report.docx) — Complete data analysis, EDA, hypothesis testing, and modeling report
* [`Data_Challenges_Faced_and_Techniques_Report.docx`](./Data_Challenges_Faced_and_Techniques_Report.docx) — Data challenges, techniques used, and reasoning behind preprocessing decisions
* [`Model_Comparison_and_Production_Recommendation.docx`](./Model_Comparison_and_Production_Recommendation.docx) — Model comparison and production recommendation
* [`LICENSE`](./LICENSE) — Project license
* [`.gitignore`](./.gitignore) — Git ignored files and directories

## 🛠️ Tech Stack

**Programming Language:** Python

**Libraries & Tools:**

* Pandas
* NumPy
* Scikit-learn
* XGBoost
* Matplotlib
* Seaborn
* SciPy
* Jupyter Notebook

## 🚀 Project Workflow

```text
Raw Dataset
    ↓
Data Understanding & Validation
    ↓
Exploratory Data Analysis
    ↓
Statistical Hypothesis Testing
    ↓
Identify Data Challenges
    ↓
Feature Selection & Encoding
    ↓
Log Transformation of Target
    ↓
Train-Test Split
    ↓
Train 4 Regression Models
    ↓
Hyperparameter Tuning
    ↓
Model Evaluation & Comparison
    ↓
Gradient Boosting Selection
    ↓
Model Serialization (.pkl)
    ↓
Insurance Cost Prediction
```

## 📌 Future Improvements

* Add more detailed health-related features where available
* Explore explicit interaction features such as `BMI × smoker`
* Test additional ensemble and stacking approaches
* Evaluate model performance on a larger and more diverse dataset
* Develop a simple web application or API for real-time predictions
* Add model monitoring and periodic retraining for production use

---

**Project:** Medical Insurance Cost Prediction
**Project ID:** PRCP-1021-InsCostPred
**Type:** Predictive Analytics / Regression
