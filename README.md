# CognoBiomeAI — Gut-Brain Axis Digital Twin for Mice (C57BL/6)
## Mechanistic Model of Cognitive Performance Under Multi-Stressor Conditions

### Overview

CognoBiomeAI is a **17-state, 5-compartment delay-differential-equation (DDE)
model** parameterised for the **mouse (C57BL/6)** that mechanistically links
gut-microbial ecology to a **Cognitive Performance Index (CPI)** through the
gut–brain axis.

### How to run

```bash
python twin_server.py
```

Then open http://localhost:8000/. The page calls `cognobiome_ai.py`, a 17-state delay-equation model for the C57BL/6 mouse. `python cognobiome_ai.py` runs the model smoke test without the interface.

### Target species

- **Mouse** (Mus musculus, C57BL/6 strain)
- All kinetic rates, baselines and pharmacodynamic parameters are scaled to
  murine physiology (allometric metabolic rates, corticosterone as principal
  glucocorticoid, cecal fermentation, murine cytokine ranges, hippocampal
  BDNF levels, etc.)

### What you can simulate

**Stressors**
- Sleep deprivation (gentle-handling / platform method, 0–1 intensity)
- Psychological stress (restraint stress / CUMS, 0–1 intensity)
- Hypoxia (0–1 intensity)
- Antibiotic-induced dysbiosis (broad-spectrum cocktail in drinking water, 0–1)

**Interventions**
- Dietary fibre (chow fibre equivalent)
- Probiotic supplementation (Lactobacillus gavage, 0–1 dose)
- Omega-3 fatty acids (0–1)
- Dietary polyphenols (0–1)
- Voluntary wheel running (exercise, 0–1)

### Core state variables

| Compartment | Variable | Symbol | Unit |
|---|---|---|---|
| C1 Gut ecology | Commensals / SCFA-producers | `C` | AU |
| C1 Gut ecology | Pathobionts / proteobacteria | `P` | AU |
| C1 Gut ecology | Butyrate | `B` | µmol/g |
| C1 Gut ecology | Propionate | `Pr` | µmol/g |
| C1 Gut ecology | Peripheral kynurenine | `Kp` | µM |
| C2 Barrier | Gut barrier integrity | `Z` | 0–1 |
| C2 Barrier | Circulating LPS | `L` | EU/mL |
| C2 Barrier | IL-6 | `I6` | pg/mL |
| C2 Barrier | TNF-α | `Tn` | pg/mL |
| C3 HPA/Vagal | Vagal tone | `Va` | 0–1 |
| C3 HPA/Vagal | Corticosterone (CORT) | `Co` | ng/mL |
| C4 Neuro | Central kynurenine | `Kc` | µM |
| C4 Neuro | Quinolinic acid (QUIN) | `Qc` | µM |
| C4 Neuro | Microglial activation | `Mg` | 0–1 |
| C4 Neuro | BDNF | `Bd` | ng/mL |
| C4 Neuro | Hippocampal synaptic density | `Sh` | 0–1 |
| C4 Neuro | Prefrontal synaptic density | `Sp` | 0–1 |

### Validation

Validated against three published mouse studies (100% direction accuracy):

| Study | Design | Key anchors |
|---|---|---|
| Jiang et al. 2025 | CUMS ± microbiota exchange | SPT, FST, body weight, commensals, pathobionts, SCFA, IL-6, microglia, synapses |
| Siopi et al. 2023 | Chronic stress ± microbiota manipulation | Behaviour, microbiome, neuroinflammation |
| Arslanova et al. 2021 | Antibiotic dysbiosis ± probiotic rescue | NOR, commensals, butyrate, inflammation |

### Novel contributions

1. **N1 — Kynurenine effector flux**: inflammation → KYN → QUIN → aberrant synaptic pruning
2. **N2 — Composite CPI**: geometric integration of Memory, Executive, Neuroplasticity
3. **N3 — Hybrid mechanistic + explainable-AI**: SHAP attribution of CPI deficits to drivers

### Scientific basis

- Jiang et al. (2025): Cecal microbiota transplantation rescues CUMS-induced cognitive deficits in mice
- Siopi et al. (2023): Gut microbiota changes underlie chronic stress-induced behavioural alterations
- Arslanova et al. (2021): Antibiotic-induced dysbiosis and cognitive impairment in mice
- Cryan & Dinan (2012): Mind-altering microorganisms — gut microbiota's impact on brain and behaviour
- Morais et al. (2021): The gut microbiota–brain axis in behaviour and brain disorders (Nature Reviews Microbiology)
- O'Mahony et al. (2015): Serotonin, tryptophan metabolism and the brain-gut microbiome axis

### PhD context

Built as a digital twin framework for the PhD project:
"Gut-Brain Axis & Cognitive Resilience: Microbiome-Mediated Neurocognitive
Biomarker Discovery, Psychobiotic Engineering & Translational Intervention"

---

### Validation Datasets (`dataset/` & `extracted_data/`)

To support peer validation of the CognoBiome digital twin without sharing unpublished manuscript drafts, this repository includes both the **raw public downloads** and the **curated 361-dimensional extracted cohorts**:

- **`dataset/`** (~`60.3 MB`, `95` files)
  - `dataset/mouse_gba_downloaded/` — Raw downloaded NCBI GEO & EMBL-EBI MGnify mouse 16S and multi-region brain/blood RNA-seq profiles (`GSE153992`, `MGYS00002182`, `MGYS00002347`, `GSE125441`, `GSE327915`, `GSE351532`, `GSE338627`, etc.).
  - `dataset/assets/` — Curated GEO study metadata, murine baselines, validation anchors, and literature reference PDFs/texts.
- **`extracted_data/`** (~`10.3 MB`, `175` files)
  - Standardized, leak-free `361`-dimensional 16S cohorts (`100` CLR ASVs + `5` alpha diversity indices + `256` genomic 4-mers) across `8` mouse & translational human cohorts (`N = 391`: `DS01_IBS_Stress`, `DS02_Military_Deployment`, `DS03_Insomnia_CrossCohort`, `DS07_Insomnia_China`, `DS09_NASA_Spaceflight_Animal`, `DS11_Insomnia_OlderAdults`, `DS12_Sleep_Quality`, `DS13_Sleep_Deprivation_FMT`), plus PyTorch DL tensors and Bray-Curtis PCoA outputs. See [`extracted_data/MASTER_DATASET_CATALOG.md`](extracted_data/MASTER_DATASET_CATALOG.md).

#### Running Dataset Harmonization

```bash
python harmonize_mouse_datasets.py
```
