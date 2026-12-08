"""
microbiome_torch_dataset.py
---------------------------
PyTorch Dataset for DS13 Sleep Deprivation Microbiome (PacBio).
Supports binary (Control vs Sleep-Deprived) and multiclass (CON/SD/SD+Mel) tasks.
"""

import numpy as np
try:
    import torch
    from torch.utils.data import Dataset, DataLoader
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    Dataset = object

class SleepDeprivationMicrobiomeDataset(Dataset):
    """Dataset for k-mer and abundance vectors."""
    def __init__(self, npz_path, target="binary"):
        data = np.load(npz_path)
        self.X = data["kmer_features"]
        self.y = data["y_binary"] if target == "binary" else data["y_multiclass"]
        self.sample_ids = data["sample_ids"]

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        if not TORCH_AVAILABLE:
            return self.X[idx], self.y[idx]
        return (
            torch.tensor(self.X[idx], dtype=torch.float32),
            torch.tensor(self.y[idx], dtype=torch.long)
        )

class SleepDeprivationSequenceDataset(Dataset):
    """
    PacBio sequence tensor dataset (800bp window, 4-channel one-hot).
    Weighted sum of top ASV one-hot tensors -> per-sample representation.
    """
    def __init__(self, npz_path, target="binary"):
        data = np.load(npz_path)
        self.one_hot_asvs = data["one_hot_asvs"]
        self.sample_weights = data["sample_abundance_weights"]
        self.y = data["y_binary"] if target == "binary" else data["y_multiclass"]
        self.sample_ids = data["sample_ids"]

    def __len__(self):
        return len(self.sample_weights)

    def __getitem__(self, idx):
        weights = self.sample_weights[idx][:, np.newaxis, np.newaxis]
        sample_tensor = np.sum(self.one_hot_asvs * weights, axis=0)  # (800, 4)

        if not TORCH_AVAILABLE:
            return sample_tensor, self.y[idx]

        sample_tensor_t = np.transpose(sample_tensor, (1, 0))  # (4, 800) for Conv1d
        return (
            torch.tensor(sample_tensor_t, dtype=torch.float32),
            torch.tensor(self.y[idx], dtype=torch.long)
        )
