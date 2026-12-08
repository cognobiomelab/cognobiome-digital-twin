# PRJEB31759 (JTFB Deployment) - Model-Trainable Dataset Inventory Report

## 1. Study & Raw Data Summary
- **Study Accession**: PRJEB31759 (European Nucleotide Archive / SRA)
- **Context**: Joint Task Force Bravo (JTFB) Military Deployment Study (Honduras)
- **Sequencing Platform**: Illumina MiSeq (16S rRNA V4 amplicon)
- **Raw FASTQ Files**: 13 `.fastq.gz` files processed
- **Unique Samples**: 12 biological samples (covering 9 military subjects)
- **Extracted ASVs**: 14,915 high-confidence Amplicon Sequence Variants

---

## 2. Model-Ready Datasets Summary Table

| Modeling Paradigm | Target Variable / Task | Feature Representation | Sample Dimensions (Train / Test) | Files Available |
|---|---|---|---|---|
| **Classification (Multi-class)** | `deployment_phase` (Pre / During / Post) | CLR Abundance (Top 100) + Alpha Diversity + 4-mers (256 dims) | 9 Train / 3 Test (361 features) | `X_train.csv`, `X_test.csv`, `y_multiclass_*.csv` |
| **Classification (Binary)** | `binary_deployment_class` (Early vs Late) | CLR Abundance + Diversity + 4-mers | 9 Train / 3 Test (361 features) | `X_train.csv`, `X_test.csv`, `y_binary_*.csv` |
| **Regression (Longitudinal)** | `timepoint` (Day / Sampling occasion) | CLR Abundance + Diversity + 4-mers | 9 Train / 3 Test (361 features) | `y_timepoint_train.csv`, `y_timepoint_test.csv` |
| **Regression (Diversity)** | `shannon_index` (Ecological alpha diversity) | K-mer profiles + Compositional features | 9 Train / 3 Test (361 features) | `y_shannon_train.csv`, `y_shannon_test.csv` |
| **Clustering / Unsupervised** | Community Typing / Enterotyping | Bray-Curtis distance matrix, PCoA coordinates (3D) | 12 samples x 12 samples distance matrix | `braycurtis_distance_matrix.csv`, `pcoa_coordinates.csv` |
| **Deep Learning (Sequences)** | Deployment classification from DNA | One-hot encoded ASVs `(200, 220, 4)` x Abundance weights | 12 samples x 200 top ASVs x 220 bp | `microbiome_dl_tensors.npz`, `microbiome_torch_dataset.py` |
| **Deep Learning (Embeddings)** | Neural net on K-mers | 256 continuous 4-mer frequency channels | 12 samples x 256 dimensions | In `microbiome_dl_tensors.npz` |

---

## 3. Directory Layout
```
DS02_Military_Deployment/
├── fastqs/                    # Original raw FASTQ files
├── metadata/
│   ├── metadata.csv           # Clean sample metadata with subjects, timepoints & labels
│   └── ena_full_study_metadata.csv # Complete PRJEB31759 ENA run table (214 runs)
├── intermediate/
│   ├── asv_table.csv          # Raw ASV count matrix (12 x 14,915)
│   ├── asv_sequences.fasta    # FASTA sequences of all 14,915 ASVs
│   ├── sample_qc_summary.csv  # Read counts, pass rates, GC %, mean Phred scores
│   └── asv_summary.csv        # ASV abundances and sample prevalence
├── features/
│   ├── features_abundance_relative.csv
│   ├── features_abundance_clr.csv
│   ├── features_abundance_clr_top100.csv
│   ├── features_abundance_clr_top500.csv
│   ├── features_alpha_diversity.csv
│   ├── features_beta_diversity_braycurtis.csv
│   ├── features_beta_diversity_aitchison.csv
│   ├── features_beta_diversity_pcoa.csv
│   ├── features_kmer_profiles.csv
│   └── sequence_data_dl.npz
└── ml_ready/
    ├── classification/        # X_train, X_test, y_multiclass, y_binary, README.md
    ├── regression/            # X_train, X_test, y_timepoint, y_shannon, README.md
    ├── clustering/            # PCoA coords, Bray-Curtis distance matrix, README.md
    └── deep_learning/         # microbiome_dl_tensors.npz, microbiome_torch_dataset.py
```
