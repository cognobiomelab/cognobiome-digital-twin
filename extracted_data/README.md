# CognoBiome Digital Twin (CB_DT) Extracted Microbiome Datasets

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Microbiome AI](https://img.shields.io/badge/Domain-Gut--Brain%20Axis-green.svg)]()
[![Cohorts: 9](https://img.shields.io/badge/Standardized%20Cohorts-9-purple.svg)]()

This repository contains the curated, model-trainable, and leak-free preprocessed multi-omics datasets for the **CognoBiome Gut-Brain Axis (GBA) Framework** (*Mus musculus* & Human translational cohorts).

Every dataset has been standardized into a unified **361-dimensional feature representation** incorporating compositional abundances (CLR), ecological diversity indices, alignment-free genomic 4-mers, and PyTorch deep learning tensors.

---

## 📊 Master Cohort Overview

| Dataset ID | Cohort Name | Organism | Platform | Samples | Primary Target / Task | Dimensions |
|---|---|---|---|:---:|---|:---:|
| **`DS01_IBS_Stress`** | Gut Microbiome & Psychological Stress in IBS | *Homo sapiens* | Illumina MiSeq 16S (V1–V2) | 48 | Psychological distress / IBS severity | 359 features |
| **`DS02_Military_Deployment`** | Military Deployment & Enteric Microbiome | *Homo sapiens* | Illumina MiSeq 16S (V4) | 12 | Operational deployment stress | 361 features |
| **`DS03_Insomnia_CrossCohort`** | Insomnia Cross-Cohort Harmonized | *Homo sapiens* | 16S Multi-Cohort Harmonized | 121 | Insomnia vs Healthy controls (3 cohorts) | 361 features |
| **`DS07_Insomnia_China`** | Insomnia Disorder Clinical Cohort | *Homo sapiens* | 16S rDNA (CNCB CRA014020) | 114 | Clinical insomnia (PSQI/HAMA/HAMD) | 361 features |
| **`DS09_NASA_Spaceflight_Animal`**| NASA Spaceflight Animal Microbiome | *Mus musculus* | Illumina MiSeq (GLDS-212) | 32 | Spaceflight microgravity stress | 359 features |
| **`DS11_Insomnia_OlderAdults`** | Insomnia in Older Adults (Haimov et al.) | *Homo sapiens* | Illumina MiSeq (PRJNA843882) | 29 | Chronic insomnia & MoCA scores | 361 features |
| **`DS12_Sleep_Quality`** | Poor Sleep Quality & Functional Pathways | *Homo sapiens* | Illumina MiSeq (PRJNA788172) | 34 | Poor sleep quality vs Controls | 361 features |
| **`DS13_Sleep_Deprivation_FMT`** | Sleep Deprivation & Cognitive FMT | *Mus musculus* | PacBio Sequel CCS (Full 16S) | 21 | Sleep loss dysbiosis & melatonin rescue | 361 features |
| **`GSE125441_Neuro_Transcriptomics`**| Multi-Region Neuro-Transcriptomics | *Mus musculus* | Illumina HiSeq (RNA-seq) | 16 | Chronic mild stress & BDNF expression | 198 genes |

---

## 🧬 Standardized Feature Matrix Architecture (361 Dimensions)

Each microbiome dataset provides an identical, leak-free feature matrix:

$$\mathbf{X} \in \mathbb{R}^{N \times 361} = \big[ \, \mathbf{X}_{\text{CLR}} \, (100) \;\big|\; \mathbf{X}_{\alpha} \, (5) \;\big|\; \mathbf{X}_{4\text{-mer}} \, (256) \, \big]$$

1. **Columns 1 – 100 (`ASV_0001` to `ASV_0100`)**: Compositional Centered Log-Ratio (**CLR**) transformed relative abundances of the top informative taxa, mapping the Aitchison simplex $\mathcal{S}^D$ into real Euclidean space $\mathbb{R}^D$.
2. **Columns 101 – 105**: Ecological alpha diversity indices:
   - Observed Richness ($S_{\text{obs}}$)
   - Shannon Diversity Index ($H' = -\sum p_i \ln p_i$)
   - Simpson Index ($1 - \sum p_i^2$)
   - Pielou's Evenness ($J' = H' / \ln S_{\text{obs}}$)
   - Chao1 Richness Estimator
3. **Columns 106 – 361 (`kmer_AAAA` to `kmer_TTTT`)**: Alignment-free 256-dimensional genomic 4-mer frequency spectra, weighted by sample taxon abundance:
   $$\mathbf{K}_{\text{sample}} = \mathbf{W}_{\text{sample}} \times \mathbf{K}_{\text{ASV}}$$

---

## 📂 Repository Directory Layout

```
.
├── README.md                          # Repository overview (this file)
├── MASTER_DATASET_CATALOG.md          # Comprehensive dataset catalog & data dictionary
├── TAXONOMIC_ANNOTATIONS.md           # Biological Latin lineage mappings of top driver ASVs
├── central_benchmark_results.csv      # Baseline model metrics across all cohorts
├── train_all_models.py                # Standalone cross-validation benchmark runner
│
├── DS01_IBS_Stress/
├── DS02_Military_Deployment/
├── DS03_Insomnia_CrossCohort/
├── DS07_Insomnia_China/
├── DS09_NASA_Spaceflight_Animal/
├── DS11_Insomnia_OlderAdults/
├── DS12_Sleep_Quality/
├── DS13_Sleep_Deprivation_FMT/
└── GSE125441_Neuro_Transcriptomics/
    ├── classification/                # X_train.csv, X_test.csv, y_train.csv, y_test.csv, X_all.csv
    ├── regression/                    # Continuous targets (disease scores, timepoints, diversity)
    ├── clustering/                    # Bray-Curtis distance matrices & 3D PCoA coordinates
    └── deep_learning/                 # microbiome_dl_tensors.npz & microbiome_torch_dataset.py
```

---

## 🔬 Biological Taxonomic Annotations of Driver Taxa

The top mathematical drivers identified by Random Forest and Gradient Boosting models have been mapped to their Latin taxonomic identities:

| Cohort | Feature | Relative Importance | Taxonomic Lineage | Known Gut-Brain Axis Function |
|---|---|:---:|---|---|
| **DS13 Sleep Deprivation** | `ASV_0021` | **0.0400** | *Bacteroidota* → *Muribaculaceae* (S24-7) | Complex SCFA fermentation; depleted under sleep loss. |
| **DS13 Sleep Deprivation** | `ASV_0079` | **0.0376** | *Bacteroidota* → *Bacteroides thetaiotaomicron* | GABA neurotransmitter producer; mucosal integrity. |
| **DS13 Sleep Deprivation** | `ASV_0052` | **0.0354** | *Firmicutes* → *Lachnoclostridium* | Butyrate producer supporting BBB integrity; rescued by melatonin. |
| **DS09 Spaceflight** | `ASV_0053` | **0.0337** | *Firmicutes* → *Ruminococcaceae* | Degrades resistant starch; sensitive to microgravity. |
| **DS01 IBS Stress** | `ASV_0028` | **0.0163** | *Bacteroidota* → *Phocaeicola vulgatus* | Pro-inflammatory mucosal driver linked to visceral hypersensitivity. |
| **DS07 Insomnia China** | `ASV_0017` | **0.0124** | *Firmicutes* → *Blautia wexlerae* | Anti-inflammatory acetate producer negatively correlated with PSQI. |
| **DS12 Sleep Quality** | `ASV_0114` | **0.0201** | *Firmicutes* → *Faecalibacterium prausnitzii* | Major human anti-inflammatory SCFA producer; depleted in sleep disruption. |
| **DS11 Older Adults** | `ASV_0090` | **0.0202** | *Verrucomicrobiota* → *Akkermansia muciniphila* | Regulates gut permeability and cognitive aging via the vagus nerve. |

---

## 🚀 Quick Start: Training Baseline Models

To run the complete benchmark suite across all 9 extracted datasets:

```bash
# Clone the repository
git clone https://github.com/cognobiomelab/Dataset_CB_DT.git
cd Dataset_CB_DT

# Run multi-model evaluation
python train_all_models.py
```

Evaluated algorithms include:
- Random Forest Classifier
- Gradient Boosting Classifier
- Extra Trees Classifier
- Regularized Logistic Regression (L2)
- Support Vector Machine (RBF Kernel)
- K-Nearest Neighbors
- Multi-Layer Perceptron (MLP) Neural Network

---

## 📄 License
This dataset collection is released under the **MIT License**.
