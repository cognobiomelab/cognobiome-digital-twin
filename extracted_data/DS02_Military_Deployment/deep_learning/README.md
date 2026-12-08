# Microbiome Deep Learning Dataset

### Overview
Contains structured tensor archives and PyTorch Dataset classes for training neural networks on 16S amplicon sequence data.

### Files
- `microbiome_dl_tensors.npz`: Compressed NumPy archive containing:
  - `one_hot_asvs`: `(200, 220, 4)` tensor of Top-200 ASV sequences one-hot encoded (A, C, G, T).
  - `sample_abundance_weights`: `(N_samples, 200)` relative abundance matrix.
  - `kmer_features`: `(N_samples, 256)` 4-mer continuous frequency profiles.
  - `y_binary`: Binary deployment labels (0/1).
  - `y_multiclass`: Multi-class deployment phase (0, 1, 2).
  - `sample_ids`: Unique sample IDs.
- `microbiome_torch_dataset.py`: PyTorch `MicrobiomeKmerDataset` and `MicrobiomeSequenceTensorDataset` implementations.

### Supported Architectures
- **1D-CNN (Conv1d):** Convolutional filters scanning across DNA positions (220 bp window).
- **MLP / Dense Network:** Fully-connected network trained on 256-dim k-mer or CLR abundance vectors.
- **Transformer / Self-Attention:** Sequence attention models over amplicon embeddings.
