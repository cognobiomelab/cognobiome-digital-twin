# Microbiome Regression Dataset

### Overview
Predicts quantitative biological and longitudinal metrics:
1. `timepoint`: Longitudinal sampling day/week during deployment.
2. `shannon_index`: Continuous alpha diversity index.

### Files
- `X_train.csv`, `X_test.csv`: Feature matrices.
- `y_timepoint_train.csv`, `y_timepoint_test.csv`: Timepoint target.
- `y_shannon_train.csv`, `y_shannon_test.csv`: Shannon diversity target.
- `X_all.csv`, `y_timepoint_all.csv`, `y_shannon_all.csv`: Full matrices for CV.

### Recommended Models
- Ridge / Lasso / ElasticNet Regression
- Random Forest Regressor
- Support Vector Regressor (SVR)
- Multi-Layer Perceptron (MLP)
