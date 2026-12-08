import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np

class SpaceflightMicrobiomeDataset(Dataset):
    """PyTorch Dataset for DS09 Murine Spaceflight Microbiome multi-modal learning."""
    def __init__(self, npz_path, task="binary"):
        data = np.load(npz_path)
        self.kmer = torch.tensor(data["kmer_features"], dtype=torch.float32)
        self.weights = torch.tensor(data["sample_abundance_weights"], dtype=torch.float32)
        self.asv_seqs = torch.tensor(data["one_hot_asvs"], dtype=torch.float32)
        if task == "binary":
            self.y = torch.tensor(data["y_binary"], dtype=torch.long)
        elif task == "multiclass":
            self.y = torch.tensor(data["y_multiclass"], dtype=torch.long)
        elif task == "duration":
            self.y = torch.tensor(data["y_duration"], dtype=torch.float32)
            
    def __len__(self):
        return len(self.kmer)
        
    def __getitem__(self, idx):
        return {
            "kmer": self.kmer[idx],
            "weights": self.weights[idx],
            "label": self.y[idx]
        }
