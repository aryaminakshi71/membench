"""
Unified Data Loader for All Blood Cell Datasets
Supports: C-NMC-2019, ALL-IDB, BMC, Blood_Cancer, Multi Cancer, AML, Lymphoma

This shared module provides consistent data loading across all 5 papers.
"""
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from torchvision import transforms
from PIL import Image
from pathlib import Path
from typing import Dict, List, Optional
import random


# =============================================================================
# Dataset Configurations
# =============================================================================

DATASET_CONFIGS = {
    'cnmc': {
        'name': 'C-NMC-2019',
        'path': 'CNMC',
        'type': 'cnmc_special',
        'classes': ['hem', 'all'],
        'citation': 'Mourya et al., TCIA 2019',
        'source': 'The Cancer Imaging Archive (TCIA)',
        'organization': 'ISBI 2019 Challenge',
        'leukemia_type': 'ALL',
        'samples': '10,661 images'
    },
    'blood_cancer': {
        'name': 'Blood_Cancer',
        'path': 'Blood_Cancer',
        'type': 'flat_tiff',
        'classes': ['normal', 'cancer'],
        'citation': 'Kaggle Blood Cancer Dataset',
        'source': 'Kaggle',
        'organization': 'Community Dataset',
        'leukemia_type': 'General Blood Cancer',
        'samples': '6,609 images'
    },
    'bmc': {
        'name': 'Bone Marrow Cells',
        'path': 'BMC',
        'type': 'folder_classes',
        'classes': None,
        'citation': 'Munich Leukemia Laboratory, Kaggle',
        'source': 'Kaggle',
        'organization': 'Munich Leukemia Laboratory',
        'leukemia_type': 'Bone Marrow Cell Types',
        'samples': '4,808 images'
    },
    'all_idb': {
        'name': 'ALL-IDB',
        'path': 'ALL_IDB Dataset',
        'type': 'folder_classes',
        'classes': ['L1', 'L2', 'L3'],
        'citation': 'Labati et al., IEEE BIOIMAGING 2011',
        'source': 'IEEE BIOIMAGING',
        'organization': 'University of Milan',
        'leukemia_type': 'ALL (L1, L2, L3 subtypes)',
        'samples': '108+ images'
    },
    'idb': {
        'name': 'IDB Dataset',
        'path': 'idb',
        'type': 'folder_classes',
        'classes': None,
        'citation': 'IDB Dataset',
        'source': 'Research Dataset',
        'organization': 'Multiple Institutions',
        'leukemia_type': 'Disease vs Healthy',
        'samples': 'Variable'
    },
    'aml': {
        'name': 'AML Data',
        'path': 'aml_data',
        'type': 'folder_classes',
        'classes': None,
        'citation': 'AML Blood Cell Dataset, Kaggle',
        'source': 'Kaggle',
        'organization': 'Community Dataset',
        'leukemia_type': 'AML (Acute Myeloid Leukemia)',
        'samples': '78,687 images'
    },
    'multi_cancer': {
        'name': 'Multi Cancer',
        'path': 'Multi Cancer',
        'type': 'folder_classes',
        'classes': None,
        'citation': 'Multi Cancer Image Dataset, Kaggle',
        'source': 'Kaggle',
        'organization': 'Community Dataset',
        'leukemia_type': 'Multi-Cancer (includes ALL subset)',
        'samples': '130,003 images'
    },
    'blood_cell_all': {
        'name': 'Blood cell Cancer [ALL]',
        'path': 'Blood cell Cancer [ALL]',
        'type': 'folder_classes',
        'classes': None,
        'citation': 'Blood cell Cancer [ALL] Dataset',
        'source': 'Research Dataset',
        'organization': 'Multiple Institutions',
        'leukemia_type': 'ALL (early Pre-B, Pre-B, Pro-B subtypes)',
        'samples': '3,242 images'
    },
}

# =============================================================================
# Base Dataset Class
# =============================================================================

class BaseBloodCellDataset(Dataset):
    """Base dataset class for blood cell images."""
    
    def __init__(self,
                 root_dir: str,
                 transform: Optional[transforms.Compose] = None,
                 split: str = 'train',
                 split_ratio: float = 0.8,
                 seed: int = 42):
        self.root_dir = Path(root_dir)
        self.transform = transform or self.default_transform()
        self.split = split
        self.split_ratio = split_ratio
        self.seed = seed
        
        self.samples = []  # List of (path, label)
        self.classes = []
        self.class_to_idx = {}
        
    def default_transform(self):
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            # Return a black image as fallback
            image = Image.new('RGB', (224, 224), (0, 0, 0))
        
        if self.transform:
            image = self.transform(image)
        
        return {
            'image': image,
            'label': label,
            'path': str(img_path)
        }
    
    def _train_test_split(self, samples: List):
        """Split samples into train/test with stratified sampling for multi-class."""
        if not samples:
            return samples
            
        # Group samples by label for stratified splitting
        from collections import defaultdict
        label_groups = defaultdict(list)
        for path, label in samples:
            label_groups[label].append((path, label))
        
        # Check if we have multiple classes
        has_multiple_classes = len(label_groups) > 1
        
        if has_multiple_classes:
            # Use stratified splitting
            random.seed(self.seed)
            train_samples = []
            test_samples = []
            
            for label, label_samples in label_groups.items():
                shuffled = label_samples.copy()
                random.shuffle(shuffled)
                
                split_idx = int(len(shuffled) * self.split_ratio)
                train_samples.extend(shuffled[:split_idx])
                test_samples.extend(shuffled[split_idx:])
            
            random.shuffle(train_samples)
            random.shuffle(test_samples)
            
            if self.split == 'train':
                return train_samples
            else:
                return test_samples
        else:
            # Fallback to random split for single class
            random.seed(self.seed)
            shuffled = samples.copy()
            random.shuffle(shuffled)
            
            split_idx = int(len(shuffled) * self.split_ratio)
            
            if self.split == 'train':
                return shuffled[:split_idx]
            else:
                return shuffled[split_idx:]


# =============================================================================
# Specific Dataset Implementations
# =============================================================================

class FolderClassDataset(BaseBloodCellDataset):
    """Dataset where subfolders represent classes. Recursively searches nested folders."""
    
    def __init__(self, root_dir: str, **kwargs):
        super().__init__(root_dir, **kwargs)
        self._load_samples()
    
    def _load_samples(self):
        all_samples = []
        
        # Find class folders (first level subdirectories)
        class_dirs = [d for d in self.root_dir.iterdir() 
                     if d.is_dir() and not d.name.startswith('.')]
        
        # If no direct subfolders, check for nested structure (e.g., BMC/bone_marrow_cell_dataset/)
        if len(class_dirs) == 0:
            # Check for nested structure - look one level deeper
            for subdir in self.root_dir.iterdir():
                if subdir.is_dir() and not subdir.name.startswith('.'):
                    nested_dirs = [d for d in subdir.iterdir() 
                                  if d.is_dir() and not d.name.startswith('.')]
                    if len(nested_dirs) > 0:
                        # Found nested structure (e.g., Multi Cancer/Multi Cancer/classes)
                        class_dirs = nested_dirs
                        break
        
        # If still no class folders, treat root as single class or search recursively
        if len(class_dirs) == 0:
            # Search for any images recursively and treat as single class
            for ext in ['*.jpg', '*.jpeg', '*.png', '*.tiff', '*.tif', '*.bmp']:
                for img_path in self.root_dir.rglob(ext):
                    # Skip macOS metadata files
                    if not img_path.name.startswith('._'):
                        all_samples.append((img_path, 0))
            self.classes = ['class_0']
            self.class_to_idx = {'class_0': 0}
        else:
            self.classes = sorted([d.name for d in class_dirs])
            self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
            
            # Collect samples recursively from each class folder
            for class_dir in class_dirs:
                class_idx = self.class_to_idx[class_dir.name]
                
                # Use rglob to search recursively in nested subfolders
                for ext in ['*.jpg', '*.jpeg', '*.png', '*.tiff', '*.tif', '*.bmp']:
                    for img_path in class_dir.rglob(ext):
                        # Skip macOS metadata files
                        if not img_path.name.startswith('._'):
                            all_samples.append((img_path, class_idx))
        
        # Validate we found samples
        if len(all_samples) == 0:
            print(f"⚠️  WARNING: No images found in {self.root_dir}")
            print("   Searched recursively for: *.jpg, *.jpeg, *.png, *.tiff, *.tif, *.bmp")
        
        # Apply train/test split
        self.samples = self._train_test_split(all_samples)
        print(f"Loaded {len(self.samples)} samples from {self.root_dir.name} ({self.split})")


class FlatTiffDataset(BaseBloodCellDataset):
    """Dataset with flat TIFF files (needs external labels)."""
    
    def __init__(self, root_dir: str, labels_file: Optional[str] = None, **kwargs):
        super().__init__(root_dir, **kwargs)
        self.labels_file = labels_file
        self._load_samples()
    
    def _load_samples(self):
        all_samples = []
        
        # Try to extract labels from folder structure or filename patterns
        # Common patterns: normal vs cancer, healthy vs disease
        
        # First, let's check if there's a folder structure indicating classes
        class_dirs = [d for d in self.root_dir.iterdir() 
                     if d.is_dir() and not d.name.startswith('.')]
        
        if len(class_dirs) > 1:
            # Multiple class folders - use them
            self.classes = sorted([d.name for d in class_dirs])
            self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
            
            for class_dir in class_dirs:
                class_idx = self.class_to_idx[class_dir.name]
                for ext in ['*.tiff', '*.tif', '*.jpg', '*.png']:
                    for img_path in class_dir.rglob(ext):
                        if not img_path.name.startswith('._'):
                            all_samples.append((img_path, class_idx))
        else:
            # Single folder or flat structure - infer from filename patterns
            # Common patterns: look for indicators like 'normal', 'cancer', 'healthy', 'disease'
            normal_indicators = ['normal', 'healthy', 'neg', 'negative', 'control']
            cancer_indicators = ['cancer', 'tumor', 'disease', 'pos', 'positive', 'malignant']
            
            for ext in ['*.tiff', '*.tif', '*.jpg', '*.png']:
                for img_path in self.root_dir.rglob(ext):
                    if not img_path.name.startswith('._'):
                        # Try to infer label from path
                        path_str = str(img_path).lower()
                        label = 0  # default
                        
                        for indicator in cancer_indicators:
                            if indicator in path_str:
                                label = 1
                                break
                        
                        all_samples.append((img_path, label))
            
            # Determine classes based on what we found
            labels_found = set(label for _, label in all_samples)
            if len(labels_found) > 1:
                self.classes = ['negative', 'positive']
                self.class_to_idx = {'negative': 0, 'positive': 1}
            else:
                self.classes = ['class_0']
                self.class_to_idx = {'class_0': 0}
        
        self.samples = self._train_test_split(all_samples)
        
        print(f"Loaded {len(self.samples)} flat samples from {self.root_dir.name} ({self.split})")
        print(f"  Classes: {self.classes}")


class CNMCDataset(BaseBloodCellDataset):
    """
    C-NMC-2019 Dataset with proper folder structure.
    Structure: fold_X/all or hem subfolders
    """
    
    def __init__(self, root_dir: str, **kwargs):
        super().__init__(root_dir, **kwargs)
        self._load_samples()
    
    def _load_samples(self):
        all_samples = []
        root = Path(self.root_dir)
        
        # C-NMC has fold structure or train/test structure
        self.classes = ['hem', 'all']  # Normal (hem) vs ALL
        self.class_to_idx = {'hem': 0, 'all': 1}
        
        # Search for images in the nested structure
        for class_name, class_idx in self.class_to_idx.items():
            for ext in ['bmp', 'tiff', 'tif', 'jpg', 'png']:
                # Use rglob with proper pattern (no ** in middle)
                # Search for files with class_name in filename
                for img_path in root.rglob(f'*{class_name}*.{ext}'):
                    # Skip macOS metadata files
                    if not img_path.name.startswith('._'):
                        all_samples.append((img_path, class_idx))
                # Also search for class_name in directory path
                for img_path in root.rglob(f'*{class_name}*/*.{ext}'):
                    # Skip macOS metadata files
                    if not img_path.name.startswith('._'):
                        all_samples.append((img_path, class_idx))
        
        # If no structured samples found, fall back to flat loading
        if len(all_samples) == 0:
            for ext in ['*.bmp', '*.tiff', '*.tif', '*.jpg', '*.png']:
                for img_path in root.rglob(ext):
                    # Skip macOS metadata files
                    if not img_path.name.startswith('._'):
                        all_samples.append((img_path, 0))
        
        # Remove duplicates
        all_samples = list(set(all_samples))
        
        self.samples = self._train_test_split(all_samples)
        print(f"Loaded {len(self.samples)} C-NMC samples ({self.split})")


# =============================================================================
# Unified Data Loader Factory
# =============================================================================

class UnifiedDataLoader:
    """
    Factory for creating data loaders for any dataset.
    """
    
    def __init__(self, base_path: str = '.'):
        self.base_path = Path(base_path)
    
    def get_dataset(self,
                   dataset_name: str,
                   split: str = 'train',
                   transform: Optional[transforms.Compose] = None) -> Dataset:
        """
        Get a dataset by name.
        
        Args:
            dataset_name: Key from DATASET_CONFIGS (e.g., 'cnmc', 'bmc')
            split: 'train' or 'test'
            transform: Optional custom transforms
        """
        if dataset_name not in DATASET_CONFIGS:
            raise ValueError(f"Unknown dataset: {dataset_name}. "
                           f"Available: {list(DATASET_CONFIGS.keys())}")
        
        config = DATASET_CONFIGS[dataset_name]
        full_path = self.base_path / config['path']
        
        # Handle accidental trailing/leading whitespace in directory names
        # (for example, "aml_data " instead of "aml_data").
        if not full_path.exists() and full_path.parent.exists():
            requested_name = full_path.name.strip()
            for candidate in full_path.parent.iterdir():
                if candidate.is_dir() and candidate.name.strip() == requested_name:
                    full_path = candidate
                    print(f"   ℹ️  Using dataset path variant: {full_path}")
                    break
        
        # Check for test_minimal version ONLY if main path doesn't exist AND we're in local testing mode
        # This prevents accidentally using test data in production
        if not full_path.exists():
            # Only check test_minimal if explicitly in test mode (local development)
            import os
            if os.environ.get('USE_TEST_MINIMAL', 'false').lower() == 'true':
                original_path = Path(config['path'])
                relative_path = original_path.relative_to('dataset') if 'dataset/' in str(original_path) else original_path
                test_minimal_path = self.base_path / 'dataset' / 'test_minimal' / relative_path
                if test_minimal_path.exists():
                    full_path = test_minimal_path
                    print(f"   ℹ️  Using test_minimal dataset: {full_path}")
        
        if not full_path.exists():
            print(f"DEBUG: Directory contents of {self.base_path}:")
            try:
                for p in self.base_path.iterdir():
                    print(f" - {p}")
            except Exception as e:
                print(f" - Error listing dir: {e}")
            
            raise FileNotFoundError(
                f"Dataset path not found: {full_path}\n"
                f"Expected path: {self.base_path / config['path']}\n"
                f"Base path: {self.base_path}\n"
                f"Please ensure the dataset is available at the expected location."
            )
        
        # Select appropriate dataset class
        if dataset_name == 'cnmc':
            # CNMC has training_data/fold_X/hem and fold_X/all structure
            # Use CNMCDataset which knows how to handle this structure
            return CNMCDataset(str(full_path), split=split, transform=transform)
        elif config['type'] == 'folder_classes':
            return FolderClassDataset(str(full_path), split=split, transform=transform)
        else:
            return FlatTiffDataset(str(full_path), split=split, transform=transform)
    
    def get_dataloader(self,
                      dataset_name: str,
                      split: str = 'train',
                      batch_size: int = 32,
                      num_workers: int = 4,
                      **kwargs) -> DataLoader:
        """Get a DataLoader for a dataset."""
        dataset = self.get_dataset(dataset_name, split, **kwargs)
        
        # Validate dataset is not empty
        if len(dataset) == 0:
            raise ValueError(
                f"Dataset '{dataset_name}' ({split}) is empty (0 samples). "
                f"Check dataset path and structure."
            )
        
        shuffle = (split == 'train')
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=True
        )
    
    def get_combined_loader(self,
                           dataset_names: List[str],
                           split: str = 'train',
                           batch_size: int = 32,
                           **kwargs) -> DataLoader:
        """Get a DataLoader combining multiple datasets."""
        datasets = [self.get_dataset(name, split, **kwargs) 
                   for name in dataset_names]
        
        combined = ConcatDataset(datasets)
        shuffle = (split == 'train')
        
        return DataLoader(
            combined,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=4,
            pin_memory=True
        )
    
    def list_available_datasets(self) -> Dict[str, dict]:
        """List all available datasets and their status."""
        available = {}
        for name, config in DATASET_CONFIGS.items():
            path = self.base_path / config['path']
            available[name] = {
                'name': config['name'],
                'exists': path.exists(),
                'path': str(path),
                'citation': config['citation']
            }
        return available
    
    def get_merged_leukemia_loader(
        self,
        split: str = 'train',
        batch_size: int = 32,
        transform: Optional[transforms.Compose] = None
    ) -> DataLoader:
        """
        Get DataLoader combining ALL leukemia datasets for maximum training data.
        
        Merges: C-NMC, ALL-IDB, Blood_Cancer, AML, Blood cell Cancer [ALL]
        
        This provides ~100,000+ samples for training!
        """
        datasets_to_merge = []
        total_samples = 0
        
        # Try to load each leukemia dataset
        leukemia_datasets = ['cnmc', 'blood_cancer', 'all_idb', 'aml', 'blood_cell_all']
        
        for name in leukemia_datasets:
            try:
                config = DATASET_CONFIGS[name]
                path = self.base_path / config['path']
                
                if path.exists():
                    dataset = self.get_dataset(name, split, transform)
                    datasets_to_merge.append(dataset)
                    total_samples += len(dataset)
                    print(f"  ✅ Added {name}: {len(dataset)} samples")
                else:
                    print(f"  ⚠️ Skipping {name}: path not found")
            except Exception as e:
                print(f"  ❌ Error loading {name}: {e}")
        
        if not datasets_to_merge:
            raise ValueError("No leukemia datasets found!")
        
        # Combine all datasets
        merged = ConcatDataset(datasets_to_merge)
        print(f"\n📊 Total merged samples: {total_samples}")
        
        return DataLoader(
            merged,
            batch_size=batch_size,
            shuffle=(split == 'train'),
            num_workers=4,
            pin_memory=True
        )


# =============================================================================
# Augmentation Presets
# =============================================================================

def get_advanced_train_transforms(size=224, use_autoaugment=False, use_randaugment=False):
    """
    Advanced training transforms with optional AutoAugment/RandAugment.
    
    Args:
        size: Target image size
        use_autoaugment: Use AutoAugment (learned policies)
        use_randaugment: Use RandAugment (random augmentation selection)
    
    Note: AutoAugment and RandAugment are mutually exclusive.
    """
    from torchvision.transforms import AutoAugment, RandAugment
    
    transform_list = [
        transforms.Resize((size, size)),
    ]
    
    # Add AutoAugment or RandAugment if requested
    if use_autoaugment:
        # Try enum format first (torchvision >=0.15.0), fallback to string
        try:
            from torchvision.transforms import AutoAugmentPolicy
            transform_list.append(AutoAugment(policy=AutoAugmentPolicy.IMAGENET))
        except (ImportError, AttributeError):
            # Fallback for older versions or if enum doesn't work
            try:
                transform_list.append(AutoAugment(policy='imagenet'))
            except ValueError:
                # If 'imagenet' doesn't work, try 'ImageNet' (capitalized)
                try:
                    transform_list.append(AutoAugment(policy='ImageNet'))
                except ValueError:
                    # Last resort: use RandAugment instead
                    print("Warning: AutoAugment with 'imagenet' policy not supported, using RandAugment instead")
                    transform_list.append(RandAugment(num_ops=2, magnitude=9))
    elif use_randaugment:
        transform_list.append(RandAugment(num_ops=2, magnitude=9))
    else:
        # Standard augmentations
        transform_list.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        ])
    
    transform_list.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    return transforms.Compose(transform_list)

def get_train_transforms(size: int = 224) -> transforms.Compose:
    """Standard training transforms with augmentation."""
    return transforms.Compose([
        transforms.Resize((size + 32, size + 32)),
        transforms.RandomCrop(size),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])


def get_test_transforms(size: int = 224) -> transforms.Compose:
    """Standard test transforms (no augmentation)."""
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])


# =============================================================================
# Quick Test
# =============================================================================

if __name__ == '__main__':
    # Test the unified loader
    loader = UnifiedDataLoader(base_path='.')
    
    print("Available datasets:")
    for name, info in loader.list_available_datasets().items():
        status = "✓" if info['exists'] else "✗"
        print(f"  [{status}] {name}: {info['name']}")
    
    # Try loading BMC if available
    try:
        train_loader = loader.get_dataloader('bmc', split='train', batch_size=8)
        print(f"\nBMC train loader: {len(train_loader)} batches")
        
        # Get one batch
        batch = next(iter(train_loader))
        print(f"Batch shape: {batch['image'].shape}")
        print(f"Labels: {batch['label']}")
    except Exception as e:
        print(f"Could not load BMC: {e}")
