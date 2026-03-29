"""
Dataset utilities for Hematology Image Analysis
"""
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Callable
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
from torchvision import transforms


class HematologyDataset(Dataset):
    """
    Dataset for hematology/leukemia images.
    Supports C-NMC-19, ALL-IDB, and similar datasets.
    """
    
    def __init__(self,
                 root_dir: str,
                 split: str = 'train',
                 transform: Optional[Callable] = None,
                 return_stain_label: bool = True,
                 return_morphology: bool = False):
        """
        Args:
            root_dir: Root directory of the dataset
            split: 'train', 'val', or 'test'
            transform: Optional transform to apply
            return_stain_label: Whether to return stain domain labels
            return_morphology: Whether to return morphology annotations
        """
        self.root_dir = Path(root_dir)
        self.split = split
        self.transform = transform
        self.return_stain_label = return_stain_label
        self.return_morphology = return_morphology
        
        self.samples = self._load_samples()
        
    def _load_samples(self) -> List[Dict]:
        """Load sample paths and labels."""
        samples = []
        
        # Try different dataset structures
        split_dir = self.root_dir / self.split
        
        if split_dir.exists():
            # Structure: root/split/class/images
            for class_dir in split_dir.iterdir():
                if class_dir.is_dir():
                    label = 1 if 'abnormal' in class_dir.name.lower() or 'all' in class_dir.name.lower() else 0
                    for img_path in class_dir.glob('*'):
                        if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp', '.tif']:
                            samples.append({
                                'path': str(img_path),
                                'label': label,
                                'stain_label': self._infer_stain_label(img_path),
                            })
        else:
            # Structure: root/class/images (use all as training)
            for class_dir in self.root_dir.iterdir():
                if class_dir.is_dir() and class_dir.name not in ['train', 'val', 'test']:
                    label = 1 if 'abnormal' in class_dir.name.lower() or 'all' in class_dir.name.lower() else 0
                    for img_path in class_dir.glob('**/*'):
                        if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp', '.tif']:
                            samples.append({
                                'path': str(img_path),
                                'label': label,
                                'stain_label': self._infer_stain_label(img_path),
                            })
        
        return samples
    
    def _infer_stain_label(self, path: Path) -> int:
        """Infer stain domain from path or filename."""
        # This is a placeholder - in real use, you'd have actual stain labels
        # For now, use hash of parent folder as proxy for different stain domains
        parent = path.parent.name
        return hash(parent) % 5  # 5 stain domains
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        
        # Load image
        image = Image.open(sample['path']).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        output = {
            'image': image,
            'label': torch.tensor(sample['label'], dtype=torch.long),
        }
        
        if self.return_stain_label:
            output['stain_label'] = torch.tensor(sample['stain_label'], dtype=torch.long)
        
        return output


def get_transforms(img_size: int = 224) -> Tuple[transforms.Compose, transforms.Compose]:
    """
    Get training and validation transforms.
    
    Returns:
        Tuple of (train_transform, val_transform)
    """
    # ImageNet normalization
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
    
    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(90),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        normalize,
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        normalize,
    ])
    
    return train_transform, val_transform


class CNMCDataset(HematologyDataset):
    """
    C-NMC-19 Challenge Dataset for Leukemia Classification.
    """
    
    def _load_samples(self) -> List[Dict]:
        """Load C-NMC specific structure."""
        samples = []
        
        # C-NMC structure: training_data/fold_X/all or hem
        training_dir = self.root_dir / 'training_data'
        
        if not training_dir.exists():
            training_dir = self.root_dir
        
        for fold_dir in training_dir.iterdir():
            if fold_dir.is_dir() and 'fold' in fold_dir.name.lower():
                for class_dir in fold_dir.iterdir():
                    if class_dir.is_dir():
                        label = 1 if class_dir.name.lower() == 'all' else 0
                        for img_path in class_dir.glob('*.bmp'):
                            samples.append({
                                'path': str(img_path),
                                'label': label,
                                'stain_label': hash(fold_dir.name) % 5,
                            })
        
        # Split samples
        np.random.seed(42)
        indices = np.random.permutation(len(samples))
        
        train_end = int(0.7 * len(samples))
        val_end = int(0.85 * len(samples))
        
        if self.split == 'train':
            indices = indices[:train_end]
        elif self.split == 'val':
            indices = indices[train_end:val_end]
        else:  # test
            indices = indices[val_end:]
        
        return [samples[i] for i in indices]


def create_dataloaders(
    data_dir: str,
    batch_size: int = 32,
    num_workers: int = 4,
    dataset_type: str = 'generic'
) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    """
    Create train, val, test dataloaders.
    
    Args:
        data_dir: Path to dataset
        batch_size: Batch size
        num_workers: Number of data loading workers
        dataset_type: 'generic' or 'cnmc'
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    train_transform, val_transform = get_transforms()
    
    DatasetClass = CNMCDataset if dataset_type == 'cnmc' else HematologyDataset
    
    train_dataset = DatasetClass(data_dir, split='train', transform=train_transform)
    val_dataset = DatasetClass(data_dir, split='val', transform=val_transform)
    test_dataset = DatasetClass(data_dir, split='test', transform=val_transform)
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    
    return train_loader, val_loader, test_loader
