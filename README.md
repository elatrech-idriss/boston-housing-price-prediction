# 🏠 Boston Housing Price Prediction (R)

This project analyzes and predicts **Boston housing prices** using statistical learning techniques in **R**.  
It explores the relationships between socioeconomic variables and the median home value (`medv`) in the classic **Boston dataset** from the `MASS` package.

---

## 📊 Project Overview

The goal is to model `log(medv)` (logarithm of median home value) based on various predictors, and to compare different modeling approaches:

- **Multiple Linear Regression (OLS)**
- **Feature Selection** using AIC and BIC criteria
- **Regularization Techniques:** Ridge and Lasso Regression
- **Model Evaluation:** MSE on test data

---

## ⚙️ Methods and Workflow

1. **Data Exploration**
   - Histograms, ECDFs, correlation heatmaps, and `corrplot` visualizations  
   - Detection of multicollinearity and redundant variables

2. **Linear Modeling**
   - Fit baseline (`null`) and full (`full`) regression models  
   - Assess model significance using ANOVA and R² metrics

3. **Model Diagnostics**
   - Residual analysis (normality, homoscedasticity, independence)  
   - Variance Inflation Factor (VIF) to detect multicollinearity

4. **Feature Selection**
   - Stepwise selection with AIC and BIC

5. **Regularization**
   - Ridge and Lasso models via `glmnet`  
   - Cross-validation (10-fold and LOOCV)  
   - Criteria comparison: AIC, BIC, eBIC, mBIC

6. **Model Evaluation**
   - Comparison of predictive performance (MSE) on test data  
   - Visualization of MSE vs λ (regularization strength)

---

## 🧠 Key Results

| Model | Test MSE |
|--------|-----------|
| Ridge (CV min) | **0.036** |
| Full model | 0.037 |
| Lasso (CV min) | 0.037 |
| Stepwise (BIC) | 0.039 |

> 📈 The Ridge Regression with cross-validated lambda achieved the **lowest test MSE**, indicating optimal generalization performance.

---

## 💻 How to Run

Clone the repository and run the script in R:

```r
source("boston_regression.R")
