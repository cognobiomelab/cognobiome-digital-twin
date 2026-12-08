# DS11 Insomnia Older Adults Classification Dataset

### Overview
Predicts chronic insomnia status in older adults from gut microbiome composition.
PRJNA843882 (Haimov et al.): Gut microbiota composition in older adults with insomnia disorder.

### Phenotypes
- Chronic Insomnia, PSQI sleep quality, MoCA cognitive scores

### Files
- `X_train.csv`, `X_test.csv`: Feature matrix (Top CLR ASVs + Alpha Diversity + 256 K-mer frequencies).
- `y_train.csv`, `y_test.csv`: Binary target (1 = Chronic Insomnia, 0 = Control).
- `X_all.csv`, `y_all.csv`: Full dataset for cross-validation.

### Notes
- 29 of 72 total samples had downloadable FASTQs.
- Group labels derived from library naming conventions in the original study.
