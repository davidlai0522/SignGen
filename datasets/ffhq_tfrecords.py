"""
FFHQ TFRecords DataLoader module
This is a stub implementation since the main project focuses on sign language datasets.
"""

import torch
from torch.utils.data import Dataset, DataLoader


class FFHQ_TFRecordsDataLoader:
    """
    Stub implementation of FFHQ TFRecords DataLoader.
    This is mainly used for FFHQ dataset which is not the primary focus of SignGen.
    """
    
    def __init__(self, tfrecord_paths, batch_size, image_size, buffer_size=10000, 
                 num_workers=0, shuffle=True, drop_last=True):
        """
        Initialize FFHQ TFRecords DataLoader.
        
        Args:
            tfrecord_paths (list): List of paths to TFRecord files
            batch_size (int): Batch size
            image_size (int): Image size
            buffer_size (int): Buffer size for shuffling
            num_workers (int): Number of worker processes
            shuffle (bool): Whether to shuffle data
            drop_last (bool): Whether to drop last incomplete batch
        """
        self.tfrecord_paths = tfrecord_paths
        self.batch_size = batch_size
        self.image_size = image_size
        self.buffer_size = buffer_size
        self.num_workers = num_workers
        self.shuffle = shuffle
        self.drop_last = drop_last
        
        # Create dummy dataset for compatibility
        self.dataset = DummyFFHQDataset(image_size)
        self.dataloader = DataLoader(
            self.dataset, 
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            drop_last=drop_last
        )
    
    def __iter__(self):
        """Return iterator over the dataloader."""
        return iter(self.dataloader)
    
    def __len__(self):
        """Return length of the dataloader."""
        return len(self.dataloader)


class DummyFFHQDataset(Dataset):
    """
    Dummy FFHQ dataset for compatibility.
    Returns random tensors with the correct shape.
    """
    
    def __init__(self, image_size, length=1000):
        """
        Initialize dummy dataset.
        
        Args:
            image_size (int): Size of images
            length (int): Number of samples in dataset
        """
        self.image_size = image_size
        self.length = length
    
    def __len__(self):
        return self.length
    
    def __getitem__(self, idx):
        """
        Return a dummy sample.
        
        Returns:
            torch.Tensor: Random tensor with shape (3, image_size, image_size)
        """
        # Return random image tensor
        image = torch.randn(3, self.image_size, self.image_size)
        return image, 0  # Return image and dummy label
