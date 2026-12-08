"""
microbiome_torch_dataset.py
---------------------------
PyTorch Dataset and DataLoader definitions for Microbiome Deep Learning.
"""

import numpy as np
try:
    import torch
    from torch.utils.data import Dataset, DataLoader
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    Dataset = object

class MicrobiomeKmerDataset(Dataset):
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

class MicrobiomeSequenceTensorDataset(Dataset):
    """
    Dataset combining one-hot encoded ASV sequences (200, 220, 4)
    weighted by sample abundance profiles for 1D-CNN or Transformer models.
    """
    def __init__(self, npz_path, target="binary"):
        data = np.load(npz_path)
        self.one_hot_asvs = data["one_hot_asvs"]          # (top_n, 220, 4)
        self.sample_weights = data["sample_abundance_weights"] # (samples, top_n)
        self.y = data["y_binary"] if target == "binary" else data["y_multiclass"]
        self.sample_ids = data["sample_ids"]

    def __len__(self):
        return len(self.sample_weights)

    def __getitem__(self, idx):
        # Sample sequence representation = weighted sum of ASV one-hot tensors
        # Result shape: (220, 4) or (4, 220) for 1D-CNN
        weights = self.sample_weights[idx][:, np.newaxis, np.newaxis]
        sample_tensor = np.sum(self.one_hot_asvs * weights, axis=0) # (220, 4)
        
        if not TORCH_AVAILABLE:
            return sample_tensor, self.y[idx]
            
        # Transpose to (channels=4, length=220) for PyTorch Conv1d
        sample_tensor_t = np.transpose(sample_tensor, (1, 0))
        return (
            torch.tensor(sample_tensor_t, dtype=torch.float32),
            torch.tensor(self.y[idx], dtype=torch.long)
        )
