# DS13 Sleep Deprivation Classification Dataset

### Overview
Predicts sleep deprivation status from gut microbiome composition in a mouse FMT model.
PRJNA826223: Sleep deprivation-induced gut dysbiosis & cognitive impairment via human donor FMT.

### Experimental Design
Human fecal donors -> Mouse recipients (Fecal Microbiota Transplant):
- **CON-FMT** (7 samples): Control donor (healthy) -> mice
- **SD-FMT** (7 samples): Sleep-deprived donor -> mice
- **SD+Mel-FMT** (7 samples): Sleep-deprived + Melatonin donor -> mice

### Files
- `X_train.csv`, `X_test.csv`: Feature matrix (Top CLR ASVs + Alpha Diversity + 256 K-mer frequencies).
- `y_binary_train.csv`, `y_binary_test.csv`: Binary target (0 = Control, 1 = Sleep-Deprived).
- `y_multiclass_train.csv`, `y_multiclass_test.csv`: 3-class target (0=CON, 1=SD, 2=SD+Mel).
- `y_group_all.csv`: Group name labels for all samples.
- `X_all.csv`, `y_binary_all.csv`, `y_multiclass_all.csv`: Full dataset for cross-validation.

### Sequencing Note
PacBio Sequel long-read 16S amplicon (~1000-1500bp subreads), truncated to 800bp for ASV analysis.

### Recommended Models
- Random Forest / Gradient Boosting / Extra Trees
- SVM with RBF kernel (scaled)
- Regularized Logistic Regression
- MLP Neural Network
