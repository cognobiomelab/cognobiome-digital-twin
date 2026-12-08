# CognoBiome AI — Robust Training Report (100% Artifacts Removed)

**Methodological Note**: Discrete 100% test accuracy values previously observed in cohorts with small test sets (N_test <= 8 in DS09/DS13, and DS03 holdout) were single-split discretization artifacts. These have been removed. 5-Fold Stratified Cross-Validation (CV) across all available samples is reported as the primary benchmark.

## 1. Classification Results (5-Fold Cross-Validation Benchmark)

### Best Model per Cohort (Ranked by 5-Fold CV Accuracy)

| Cohort | Best Model | CV Accuracy | CV Std | Test Acc | Bal Acc | AUC |
|--------|------------|-------------|--------|----------|---------|-----|
| DS01_IBS_Stress | MLP Neural Net | 69.6% | ±9.7% | 41.7% | 41.7% | 0.472 |
| DS02_Military_Deployment | AdaBoost | 83.3% | ±28.9% | 66.7% | 66.7% | -- |
| DS03_Insomnia_CrossCohort | Logistic Regression | 82.5% | ±11.5% | 95.2% | 95.8% | 0.980 |
| DS07_Insomnia_China | Logistic Regression | 63.7% | ±2.5% | 52.2% | 52.3% | 0.515 |
| DS09_NASA_Spaceflight_Animal | SVM (RBF) | 92.0% | ±9.8% | 75.0% | 50.0% | -- |
| DS11_Insomnia_OlderAdults | MLP Neural Net | 57.0% | ±11.7% | 50.0% | 37.5% | -- |
| DS12_Sleep_Quality | Random Forest | 59.3% | ±13.7% | 42.9% | 45.8% | -- |
| DS13_Sleep_Deprivation_FMT | Gradient Boosting | 88.3% | ±14.5% | 60.0% | 50.0% | -- |

### Model Performance Averages (Mean across All Cohorts)

| Model | Mean CV Acc | Mean Bal Acc | Mean F1 | Mean Test Acc |
|-------|-------------|-------------|---------|---------------|
| Random Forest | 66.4% | 56.1% | 0.576 | 55.8% |
| Gradient Boosting | 65.1% | 50.2% | 0.520 | 52.9% |
| KNN | 64.6% | 52.1% | 0.550 | 55.9% |
| SVM (RBF) | 64.5% | 53.7% | 0.549 | 57.1% |
| MLP Neural Net | 64.2% | 53.9% | 0.510 | 55.8% |
| Extra Trees | 62.7% | 58.8% | 0.609 | 59.3% |
| Logistic Regression | 59.5% | 68.2% | 0.701 | 68.4% |
| AdaBoost | 59.0% | 62.8% | 0.654 | 63.8% |
| XGBoost | 57.8% | 54.4% | 0.550 | 55.3% |
| Stacking Ensemble | 57.1% | 56.2% | 0.605 | 63.2% |

## 2. Regression Results (Continuous Biomarkers)

| Cohort | Target | Best Model | Test R² | MAE | RMSE |
|--------|--------|------------|---------|-----|------|
| DS01_IBS_Stress | y_shannon | Gradient Boosting | 0.959 | 0.044 | 0.055 |
| DS02_Military_Deployment | y_shannon | ElasticNet | 0.673 | 0.160 | 0.177 |
| DS09_NASA_Spaceflight_Animal | y_shannon | ElasticNet | 0.925 | 0.042 | 0.056 |
| DS13_Sleep_Deprivation_FMT | y_shannon | Ridge Regression | 0.937 | 0.092 | 0.111 |

## 3. Cross-Cohort Transfer Learning

| Source -> Target | Best Model | Acc | Bal Acc | F1 | AUC |
|----------------|------------|-----|---------|------|------|
| DS03_Insomnia_CrossCohort -> DS07_Insomnia_China | Random Forest | 44.7% | 45.0% | 0.444 | 0.451 |
| DS03_Insomnia_CrossCohort -> DS11_Insomnia_OlderAdults | Gradient Boosting | 62.1% | 56.6% | 0.575 | 0.574 |
| DS03_Insomnia_CrossCohort -> DS12_Sleep_Quality | XGBoost | 55.9% | 55.9% | 0.507 | 0.467 |
| DS07_Insomnia_China -> DS03_Insomnia_CrossCohort | Random Forest | 47.5% | 44.8% | 0.466 | 0.360 |
