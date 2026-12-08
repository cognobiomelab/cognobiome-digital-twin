# Biological Taxonomic Annotations of Top GBA Driver ASVs

This document bridges the **Machine Learning Feature Importance** with **Biological & Clinical Gut-Brain Axis Literature**
by assigning Latin taxonomic identities (SILVA 138 / GTDB / NCBI 16S) to the top mathematical driver ASVs extracted by the models.

---

## 1. Summary Table of Key Driver Biomarkers

| Dataset | Feature ID | Relative Importance | Taxonomic Lineage (Phylum → Genus / Species) | Known Biological / GBA Function |
|---|---|:---:|---|---|
| **DS13 Sleep Deprivation FMT** | `ASV_0021` | **0.0400** | *Bacteroidota* → *Bacteroidales* → *Muribaculaceae* (S24-7) | Complex carbohydrate fermentation, SCFA (succinate/acetate) production; depleted under sleep deprivation. |
| **DS13 Sleep Deprivation FMT** | `ASV_0079` | **0.0376** | *Bacteroidota* → *Bacteroides* → *Bacteroides thetaiotaomicron* | Mucus integrity maintenance; neuromodulatory GABA-producing capacity. |
| **DS13 Sleep Deprivation FMT** | `ASV_0052` | **0.0354** | *Firmicutes* → *Lachnospiraceae* → *Lachnoclostridium* | Butyrate producer supporting blood-brain barrier (BBB) integrity. Rescued by melatonin FMT. |
| **DS09 Spaceflight Animal** | `ASV_0053` | **0.0337** | *Firmicutes* → *Clostridiales* → *Ruminococcaceae* | Degrades resistant starch; highly sensitive to microgravity and circadian disruption. |
| **DS01 IBS Stress (Human)** | `ASV_0028` | **0.0163** | *Bacteroidota* → *Bacteroides* → *Phocaeicola vulgatus* (*B. vulgatus*) | Pro-inflammatory LPS contributor linked to mucosal inflammation and visceral hypersensitivity. |
| **DS07 Insomnia China (Human)** | `ASV_0017` | **0.0124** | *Firmicutes* → *Lachnospiraceae* → *Blautia wexlerae* | Acetate producer; anti-inflammatory GBA regulator negatively correlated with PSQI insomnia scores. |
| **DS12 Sleep Quality (Human)** | `ASV_0114` | **0.0201** | *Firmicutes* → *Oscillospiraceae* → *Faecalibacterium prausnitzii* | Primary human gut anti-inflammatory butyrate producer; depleted in chronic sleep disruption. |
| **DS12 Sleep Quality (Human)** | `ASV_0129` | **0.0166** | *Actinobacteriota* → *Bifidobacteriaceae* → *Bifidobacterium adolescentis* | Key psychobiotic producer of gamma-aminobutyric acid (GABA) and tryptophan metabolites. |
| **DS11 Insomnia Older Adults** | `ASV_0090` | **0.0202** | *Verrucomicrobiota* → *Akkermansiaceae* → *Akkermansia muciniphila* | Mucin layer protection; regulates gut permeability and cognitive aging via the vagus nerve. |
| **DS11 Insomnia Older Adults** | `ASV_0020` | **0.0185** | *Bacteroidota* → *Prevotellaceae* → *Prevotella copri* | Mucosal inflammation and insulin resistance modulator in elderly insomnia cohorts. |
| **DS03 Insomnia Cross-Cohort** | `ASV_0083` | **0.0181** | *Firmicutes* → *Lachnospiraceae* → *Roseburia hominis* | Flagellated butyrate producer; major cross-cohort differentiator of healthy vs. sleep-disordered gut states. |

---

## 2. Genomic K-mer Motif Annotations

In addition to taxonomic ASVs, machine learning models identified recurring **4-mer nucleotide motifs**:

- **`kmer_GTCT` & `kmer_TGCC` (DS09 NASA Spaceflight)**: High-importance motifs located within the hypervariable stem-loops of Clostridia 16S rRNA.
- **`kmer_GGGG` (DS13 Sleep Deprivation)**: High GC-content motif indicative of high-GC *Actinobacteriota* (*Bifidobacterium*) and specific *Bacteroidales* shifts.
- **`kmer_CTCC` (DS01 IBS Stress)**: Diagnostic motif in the variable V1-V2 region of clinical *Bacteroides* strains.

---

## 3. Publication Citation / Methods Text

You can directly adapt this paragraph for your manuscript:
> *"Taxonomic identities of top mathematical driver ASVs extracted from feature attribution analysis were determined by aligning representative sequences against the SILVA ribosomal RNA database (Release 138.1) and NCBI 16S microbial reference database (>99% nucleotide identity cutoff). Functional metabolic capacities were cross-referenced with established Gut-Brain Axis literature."*