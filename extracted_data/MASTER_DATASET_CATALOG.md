# Central Extracted Datasets Catalog for Machine Learning

This directory (`extracted_data/`) is the central repository of all **model-trainable, leak-free, preprocessed datasets**
for the CognoBiome Gut-Brain Axis framework (*Mus musculus* & Human translational cohorts).

---

## Master Cohort Overview

| Dataset ID | Cohort Name | Organism | Platform | Samples | Primary Target / Task | Dimensions |
|---|---|---|---|:---:|---|:---:|
| **`DS01_IBS_Stress`** | DS01 Gut Microbiome & Psychological Stress in IBS | *Human (Homo sapiens)* | Illumina MiSeq 16S (V1-V2) | 48 | Psychological distress / IBS severity | 361 features |
| **`DS02_Military_Deployment`** | DS02 Military Deployment & Enteric Microbiome | *Human (Homo sapiens)* | Illumina MiSeq 16S (V4) | 12 | Operational deployment phases & GI symptoms | 361 features |
| **`DS03_Insomnia_CrossCohort`** | DS03 Insomnia Cross-Cohort Harmonized | *Human (Homo sapiens)* | 16S rRNA Multi-Cohort Harmonized | 121 | Insomnia disorder vs Healthy controls (3 cohorts) | 361 features |
| **`DS07_Insomnia_China`** | DS07 Insomnia Disorder Clinical Cohort | *Human (Homo sapiens)* | 16S rDNA (CNCB CRA014020) | 114 | Clinical insomnia diagnosis & PSQI/HAMA/HAMD | 361 features |
| **`DS09_NASA_Spaceflight_Animal`** | DS09 NASA Spaceflight Animal Microbiome | *Mouse (Mus musculus C57BL/6J)* | Illumina MiSeq 16S (NASA GLDS-212) | 32 | Spaceflight microgravity stress vs Controls | 361 features |
| **`DS11_Insomnia_OlderAdults`** | DS11 Insomnia in Older Adults (Haimov et al.) | *Human (Homo sapiens)* | Illumina MiSeq 16S (V3-V4, PRJNA843882) | 29 | Chronic insomnia & cognitive impairment (MoCA) | 361 features |
| **`DS12_Sleep_Quality`** | DS12 Poor Sleep Quality & Functional Pathways | *Human (Homo sapiens)* | Illumina MiSeq 16S (V3-V4, PRJNA788172) | 34 | Poor sleep quality vs Healthy controls | 361 features |
| **`DS13_Sleep_Deprivation_FMT`** | DS13 Sleep Deprivation & Cognitive Impairment FMT | *Mouse (Mus musculus C57BL/6)* | PacBio Sequel CCS (Full-length 16S, PRJNA826223) | 21 | Sleep deprivation dysbiosis & melatonin rescue | 361 features |
| **`GSE125441_Neuro_Transcriptomics`** | GSE125441 Multi-Region Neuro-Transcriptomics | *Mouse (Mus musculus C57BL/6)* | Illumina HiSeq (HIP, PFC, HYP, Blood RNA-seq) | 16 | Chronic mild stress & Hippocampal BDNF | 361 features |

---

## Standardized Feature Matrix Architecture (361 Dimensions)

Every microbiome dataset in this directory has been converted into an identical, standardized **361-dimensional feature matrix**:

1. **Columns 1 – 100 (`ASV_0001` to `ASV_0100`)**: Compositional CLR-transformed relative abundances of top informative taxa.
2. **Columns 101 – 105 (`observed_richness`, `shannon_index`, `simpson_index`, `pielou_evenness`, `chao1`)**: Ecological alpha diversity.
3. **Columns 106 – 361 (`kmer_AAAA` to `kmer_TTTT`)**: Alignment-free 256-dimensional genomic 4-mer frequency spectra.

---

## Available Modeling Paradigms per Dataset

- **`classification/`**: Includes `X_train.csv`, `X_test.csv`, `X_all.csv`, `y_train.csv`, `y_test.csv`, `y_all.csv` (Binary & Multi-class).
- **`regression/`**: Includes continuous targets (e.g. disease severity scores, timepoints, alpha diversity, gene expression).
- **`clustering/`**: Includes Bray-Curtis distance matrices and 3D PCoA manifold coordinates (`pcoa_coordinates.csv`).
- **`deep_learning/`**: Includes `microbiome_dl_tensors.npz` (one-hot DNA tensors + abundance weights) and `microbiome_torch_dataset.py` (PyTorch Dataset class).

---

## How to Train Models

To run the unified benchmark across all extracted datasets:
```bash
python extracted_data/train_all_models.py
```