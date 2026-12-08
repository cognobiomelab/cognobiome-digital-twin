# DS12 Sleep Quality Classification Dataset

### Overview
Predicts poor sleep quality / insomnia status from gut microbiome composition.
PRJNA788172: Component and functional pathways of gut microbiota in poor sleep quality.

### Files
- `X_train.csv`, `X_test.csv`: Feature matrix (Top CLR ASVs + Alpha Diversity + 256 K-mer frequencies).
- `y_train.csv`, `y_test.csv`: Binary target (1 = Sleep Disorder, 0 = Healthy Control).
- `X_all.csv`, `y_all.csv`: Full dataset for cross-validation.

### Sample Groups
- HC (Healthy Control): 17 samples
- SD (Sleep Disorder): 17 samples
