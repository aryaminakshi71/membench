"""
Dataset utilities for Cell Graph Analysis
"""
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms


class CellGraphDataset(Dataset):
    """
    Dataset for cell graph analysis - provides cell patches and positions.
    """
    
    def __init__(self,
                 root_dir: str,
                 split: str = 'train',
                 patch_size: int = 64,
                 transform: Optional[transforms.Compose] = None):
        self.root_dir = Path(root_dir)
        self.split = split
        self.patch_size = patch_size
        
        self.transform = transform or transforms.Compose([
            transforms.Resize((patch_size, patch_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        self.samples = self._load_samples()
        
    def _load_samples(self) -> List[Dict]:
        """Load samples - each sample is a group of cells from one image."""
        samples = []
        
        # Look for images and their cell annotations
        split_dir = self.root_dir / self.split
        if not split_dir.exists():
            split_dir = self.root_dir
        
        for class_dir in split_dir.iterdir():
            if class_dir.is_dir():
                label = 1 if 'abnormal' in class_dir.name.lower() or 'all' in class_dir.name.lower() else 0
                
                for img_path in class_dir.glob('*'):
                    if img_path.suffix.lower() in ['.jpg', '.png', '.bmp']:
                        samples.append({
                            'path': str(img_path),
                            'label': label
                        })
        
        return samples
    
    def _extract_cell_patches(self, image: Image.Image) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """
        Extract cell patches and their positions from image.
        For simplicity, uses grid-based extraction. In practice, use cell detection.
        """
        w, h = image.size
        patches = []
        positions = []
        
        # Grid-based extraction
        step = self.patch_size // 2
        for y in range(0, h - self.patch_size, step):
            for x in range(0, w - self.patch_size, step):
                patch = image.crop((x, y, x + self.patch_size, y + self.patch_size))
                patches.append(self.transform(patch))
                positions.append([x + self.patch_size // 2, y + self.patch_size // 2])
        
        if not patches:
            # Fallback
            patches = [self.transform(image.resize((self.patch_size, self.patch_size)))]
            positions = [[w // 2, h // 2]]
        
        return patches, torch.tensor(positions, dtype=torch.float32)
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict:
        sample = self.samples[idx]
        image = Image.open(sample['path']).convert('RGB')
        
        patches, positions = self._extract_cell_patches(image)
        
        return {
            'cell_images': torch.stack(patches),
            'positions': positions,
            'label': torch.tensor(sample['label'], dtype=torch.long)
        }
    
    @staticmethod
    def collate_fn(batch: List[Dict]) -> Dict:
        """Custom collate for variable number of cells per image."""
        all_images = []
        all_positions = []
        all_batch_idx = []
        labels = []
        
        for i, sample in enumerate(batch):
            n_cells = sample['cell_images'].size(0)
            all_images.append(sample['cell_images'])
            all_positions.append(sample['positions'])
            all_batch_idx.extend([i] * n_cells)
            labels.append(sample['label'])
        
        return {
            'cell_images': torch.cat(all_images, dim=0),
            'positions': torch.cat(all_positions, dim=0),
            'batch_idx': torch.tensor(all_batch_idx, dtype=torch.long),
            'label': torch.stack(labels)
        }
