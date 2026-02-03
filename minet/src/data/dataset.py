"""
Dataset classes for MINet1.0
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import Dict, List, Optional, Tuple, Union


class MicrobialDataset(Dataset):
    """
    Dataset for microbial community data
    """
    def __init__(
        self,
        features: np.ndarray,
        abundance_data: Optional[np.ndarray] = None,
        metadata: Optional[Dict] = None,
        labels: Optional[np.ndarray] = None,
        transform: Optional = None
    ):
        self.features = torch.FloatTensor(features)
        self.abundance_data = torch.FloatTensor(abundance_data) if abundance_data is not None else None
        self.metadata = metadata or {}
        self.labels = torch.FloatTensor(labels) if labels is not None else None
        self.transform = transform
        
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        sample = {
            'features': self.features[idx],
            'metadata': self.metadata
        }
        
        if self.abundance_data is not None:
            sample['abundance_data'] = self.abundance_data[idx]
        
        if self.labels is not None:
            sample['labels'] = self.labels[idx]
        
        if self.transform:
            sample = self.transform(sample)
        
        return sample


class Collator:
    """
    Collate function for batching microbial data
    """
    def __call__(self, batch):
        features = torch.stack([item['features'] for item in batch])
        
        result = {
            'features': features,
            'metadata': [item['metadata'] for item in batch]
        }
        
        if 'abundance_data' in batch[0]:
            result['abundance_data'] = torch.stack([item['abundance_data'] for item in batch])
        
        if 'labels' in batch[0]:
            result['labels'] = torch.stack([item['labels'] for item in batch])
        
        return result


def create_paired_data_loaders(
    features: np.ndarray,
    abundance_data: Optional[np.ndarray] = None,
    labels: Optional[np.ndarray] = None,
    batch_size: int = 32,
    train_split: float = 0.8,
    val_split: float = 0.1,
    test_split: float = 0.1,
    random_seed: int = 42,
    shuffle: bool = True
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create paired data loaders for features and abundance data
    """
    # Check splits
    assert abs(train_split + val_split + test_split - 1.0) < 1e-6, "Splits must sum to 1.0"
    
    # Create dataset
    dataset = MicrobialDataset(
        features=features,
        abundance_data=abundance_data,
        labels=labels
    )
    
    # Split dataset
    total_size = len(dataset)
    train_size = int(train_split * total_size)
    val_size = int(val_split * total_size)
    test_size = total_size - train_size - val_size
    
    train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
        dataset,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(random_seed)
    )
    
    # Create collator
    collator = Collator()
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collator,
        num_workers=4,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=4,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=4,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader
