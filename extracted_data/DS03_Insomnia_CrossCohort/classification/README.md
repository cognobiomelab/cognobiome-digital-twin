# DS03 Cross-Cohort Insomnia Classification Dataset

### Overview
Predicts insomnia vs healthy control status from gut microbiome composition,
harmonized across 3 independent clinical cohorts for robust cross-study generalization.

### Cohorts
1. **PRJNA527914**: Gut Microbiota in Insomnia Disorder (20 samples: 10 insomnia, 10 normal)
2. **Chronic Insomnia Cohort**: Gut microbiota in chronic insomnia patients (47 samples: A/B = insomnia, C = control)
3. **Post-Menopausal Insomnia**: Paradoxical vs objective insomnia in post-menopausal women (54 samples: INSO = insomnia, PT = control)

### Files
- `X_train.csv`, `X_test.csv`: Feature matrix (Top CLR ASVs + Alpha Diversity + 256 K-mer frequencies).
- `y_train.csv`, `y_test.csv`: Binary target (1 = Insomnia, 0 = Control).
- `y_cohort_train.csv`, `y_cohort_test.csv`: Cohort membership labels for domain adaptation.
- `X_all.csv`, `y_all.csv`, `y_cohort_all.csv`: Full dataset for cross-validation.

### Recommended Models
- Random Forest / Gradient Boosting with cross-cohort stratification
- Domain-Adaptive Neural Networks (cohort as domain)
- Regularized Logistic Regression (ElasticNet / L1)
