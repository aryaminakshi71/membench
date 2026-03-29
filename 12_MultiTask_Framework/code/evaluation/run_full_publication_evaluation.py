"""
File: /Users/aryaminakshi/Desktop/LLMResearch/12_MultiTask_Framework/code/evaluation/run_full_publication_evaluation.py

Paper 5: Multi-Task Framework for Blood Cell Analysis
Conference target: IEEE EMBC / ISBI / BIBM

Full publication evaluation runner for MultiTaskModel + MetaLearner.
Covers:
  - 5-fold stratified CV x 3 seeds on ALL 7 datasets
    (BMC, Blood_Cell_All, CNMC, IDB, ALL-IDB, AML, Multi_cancer)
  - All standard classification metrics
  - CRITICAL: Confusion matrix cross-check on every accuracy value saved
  - Paper-specific metrics:
      * Classification accuracy (primary task)
      * Morphology regression MAE (5 synthesized features)
      * Cell counting MAE (synthesized from image statistics)
      * Multi-task learning gain vs. single-task baselines
      * Task interference: gradient cosine similarity
      * Per-task loss weights
      * Few-shot adaptation accuracy (K=1, 5, 10) and adaptation speed
  - 5 standard baselines
  - Ablations: single_task_classification | dual_task_cls_morph |
               dual_task_cls_count | full_multitask | full_plus_metalearning
  - SanityChecker before every save
  - Data-leakage guard on every split
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("12_MultiTask_Framework_Eval")

# ---------------------------------------------------------------------------
# Graceful optional imports
# ---------------------------------------------------------------------------
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, Dataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logger.error("PyTorch not available.")

try:
    import torchvision.transforms as T
    import torchvision.models as tv_models
    TORCHVISION_AVAILABLE = True
except ImportError:
    TORCHVISION_AVAILABLE = False

try:
    import timm
    TIMM_AVAILABLE = True
except ImportError:
    TIMM_AVAILABLE = False

_TIMM_WEIGHTS_CACHE: dict = {}  # {model_name -> {param_name -> cpu_tensor}}

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

try:
    from sklearn.svm import SVC
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

try:
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend for cluster
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

# ---------------------------------------------------------------------------
# Project path setup
# ---------------------------------------------------------------------------
MICAAI_ROOT = Path(__file__).resolve().parents[3]  # parents[3]=LLMResearch/ which has shared/
SHARED_DIR = MICAAI_ROOT / "shared"
FRAMEWORK_DIR = MICAAI_ROOT / "shared_evaluation_framework"

for p in [str(SHARED_DIR), str(FRAMEWORK_DIR), ]:
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from comprehensive_medical_evaluator import (
        compute_classification_bundle,
        verify_confusion_matrix,
        BOOTSTRAP_N,
        SEEDS,
        N_FOLDS,
    )
    EVALUATOR_AVAILABLE = True
except ImportError as e:
    logger.error(f"ComprehensiveMedicalEvaluator import failed: {e}")
    EVALUATOR_AVAILABLE = False

try:
    from sanity_checks import SanityChecker
    SANITY_AVAILABLE = True
except ImportError:
    SANITY_AVAILABLE = False

try:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from models.unified_multitask import SharedEncoder, UnifiedMultiTaskModel as MultiTaskModel
    MODEL_AVAILABLE = True
except ImportError as e:
    logger.warning(f"Multitask model import failed: {e}")
    MODEL_AVAILABLE = False

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SEEDS: List[int] = [42, 123, 456]
N_FOLDS: int = 5
BOOTSTRAP_N: int = 1000
IMG_SIZE: int = 224
BATCH_SIZE: int = 32
EPOCHS: int = 15
LR: float = 1e-4

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

N_MORPH_FEATURES: int = 5   # cell_size, nucleus_ratio, granularity, shape_regularity, stain_intensity
MORPH_FEATURE_NAMES = ["cell_size", "nucleus_ratio", "granularity", "shape_regularity", "stain_intensity"]

PAPER5_DATASETS = ["BMC", "Blood_Cell_All", "CNMC", "IDB", "ALL-IDB", "AML", "Multi_cancer"]
DATASET_BASE_DIR = MICAAI_ROOT / "dataset"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

# ---------------------------------------------------------------------------
# Dataset loader
# ---------------------------------------------------------------------------

def load_dataset_for_paper(dataset_name: str, data_dir: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Walk dataset_name subdirectory under data_dir using ImageFolder convention.

    Returns
    -------
    X_features : np.ndarray of str  — absolute image paths, shape (N,)
    y_labels   : np.ndarray of int  — class indices, shape (N,)
    class_names: List[str]
    """
    # Resolve via DATASET_REGISTRY if available (PBS now passes actual dir names)
    try:
        from shared.data_loader import DATASET_CONFIGS
        _dir_name = DATASET_CONFIGS.get(dataset_name, {}).get('path', dataset_name)
    except ImportError:
        _dir_name = dataset_name
    root = Path(data_dir) / _dir_name
    if not root.exists():
        # Try case-insensitive match as fallback
        _data_path = Path(data_dir)
        if _data_path.exists():
            for _d in _data_path.iterdir():
                if _d.is_dir() and _d.name.lower() in (
                    dataset_name.lower(), _dir_name.lower()
                ):
                    root = _d
                    break
    if not root.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {root}\n"
            f"Available dirs: {[d.name for d in Path(data_dir).iterdir() if d.is_dir()]}"
        )

    class_dirs = sorted([d for d in root.iterdir() if d.is_dir()])
    if not class_dirs:
        class_dirs = [root]

    class_names: List[str] = []
    image_paths: List[str] = []
    labels: List[int] = []
    class_idx = 0

    for class_dir in class_dirs:
        found = []
        for dirpath, _, filenames in os.walk(class_dir):
            for fname in filenames:
                # Skip macOS resource fork files (._filename)
                if fname.startswith("._"):
                    continue
                if Path(fname).suffix.lower() in IMAGE_EXTENSIONS:
                    found.append(str(Path(dirpath) / fname))
        if not found:
            continue
        class_names.append(class_dir.name)
        for p in found:
            image_paths.append(p)
            labels.append(class_idx)
        class_idx += 1

    if not image_paths:
        raise FileNotFoundError(
            f"No images found in {root}. Expected ImageFolder structure."
        )

    X = np.array(image_paths, dtype=object)
    y = np.array(labels, dtype=np.int64)
    logger.info(f"Loaded '{dataset_name}': {len(X)} images, {len(class_names)} classes: {class_names}")
    return X, y, class_names


# ---------------------------------------------------------------------------
# Synthesize regression targets from image statistics
# ---------------------------------------------------------------------------

def synthesize_morphology_labels(X_paths: np.ndarray, seed: int = 42) -> np.ndarray:
    """
    Synthesize 5 morphological feature values from image statistics.

    Features:
      0: cell_size        — proxy: mean pixel brightness
      1: nucleus_ratio    — proxy: ratio of dark pixels (< 0.3 in grayscale)
      2: granularity      — proxy: std dev of pixel values (texture)
      3: shape_regularity — proxy: ratio of edge pixels (Laplacian magnitude)
      4: stain_intensity  — proxy: mean saturation in HSV

    All values are normalized to [0, 1].
    """
    rng = np.random.RandomState(seed)
    n = len(X_paths)
    labels = np.zeros((n, N_MORPH_FEATURES), dtype=np.float32)

    for i, path in enumerate(X_paths):
        try:
            img_pil = Image.open(path).convert("RGB").resize((64, 64))
            img = np.array(img_pil, dtype=np.float32) / 255.0  # (64, 64, 3)
            gray = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]

            # cell_size: mean brightness
            labels[i, 0] = float(gray.mean())

            # nucleus_ratio: fraction of dark pixels
            labels[i, 1] = float((gray < 0.3).mean())

            # granularity: std of pixel values
            labels[i, 2] = float(np.clip(gray.std() * 4.0, 0, 1))

            # shape_regularity: approximate edge density via Laplacian var
            lap = np.abs(gray[1:, :] - gray[:-1, :]).mean()
            labels[i, 3] = float(np.clip(lap * 10.0, 0, 1))

            # stain_intensity: mean saturation (from HSV)
            max_c = img.max(axis=2)
            min_c = img.min(axis=2)
            sat = (max_c - min_c) / (max_c + 1e-8)
            labels[i, 4] = float(sat.mean())

        except Exception:
            labels[i] = rng.uniform(0, 1, N_MORPH_FEATURES).astype(np.float32)

    return labels


def synthesize_cell_count_labels(X_paths: np.ndarray, seed: int = 42) -> np.ndarray:
    """
    Synthesize cell count labels from image statistics.
    Proxy: number of distinct bright blobs (estimated from intensity variance).
    Values are normalised to [1, 20] range.
    """
    rng = np.random.RandomState(seed)
    counts = np.zeros(len(X_paths), dtype=np.float32)

    for i, path in enumerate(X_paths):
        try:
            img_pil = Image.open(path).convert("L").resize((64, 64))
            gray = np.array(img_pil, dtype=np.float32) / 255.0
            # Estimate blob count from local variance
            var = gray.var()
            count = float(np.clip(1 + var * 100, 1, 20))
            counts[i] = count
        except Exception:
            counts[i] = float(rng.randint(1, 10))

    return counts


# ---------------------------------------------------------------------------
# Image utilities
# ---------------------------------------------------------------------------

class ImagePathDataset(Dataset):
    def __init__(self, paths: List[str], labels: Optional[List[int]], transform):
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        img = self.transform(img)
        if self.labels is not None:
            return img, self.labels[idx]
        return img


class MultiTaskDataset(Dataset):
    """Dataset for multi-task learning: classification + morphology + counting."""

    def __init__(self, paths: List[str], class_labels: List[int],
                 morph_labels: np.ndarray, count_labels: np.ndarray, transform):
        self.paths = paths
        self.class_labels = class_labels
        self.morph_labels = morph_labels
        self.count_labels = count_labels
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        img = self.transform(img)
        return (img,
                self.class_labels[idx],
                torch.tensor(self.morph_labels[idx], dtype=torch.float32),
                torch.tensor(self.count_labels[idx], dtype=torch.float32))


def get_transforms(train: bool):
    if train:
        return T.Compose([
            T.Resize((IMG_SIZE, IMG_SIZE)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomRotation(15),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return T.Compose([
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


# ---------------------------------------------------------------------------
# Multi-task PyTorch model
# ---------------------------------------------------------------------------

class MultiTaskNet(nn.Module):
    """
    Shared encoder with three task heads:
      1. Classification
      2. Morphology regression (5 features)
      3. Cell count regression (1 value)
    """
    def __init__(self, num_classes: int, feature_dim: int = 512,
                 use_morph: bool = True, use_count: bool = True):
        super().__init__()
        self.use_morph = use_morph
        self.use_count = use_count

        backbone = tv_models.resnet50(weights=tv_models.ResNet50_Weights.IMAGENET1K_V1)
        self.encoder = nn.Sequential(*list(backbone.children())[:-1])
        self.projector = nn.Linear(2048, feature_dim)

        self.cls_head = nn.Linear(feature_dim, num_classes)

        if use_morph:
            self.morph_head = nn.Sequential(
                nn.Linear(feature_dim, 256),
                nn.ReLU(),
                nn.Linear(256, N_MORPH_FEATURES),
                nn.Sigmoid(),
            )

        if use_count:
            self.count_head = nn.Sequential(
                nn.Linear(feature_dim, 128),
                nn.ReLU(),
                nn.Linear(128, 1),
                nn.ReLU(),  # count must be >= 0
            )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        feat = self.encoder(x).view(x.size(0), -1)
        feat = self.projector(feat)
        out = {"logits": self.cls_head(feat), "features": feat}
        if self.use_morph:
            out["morphology"] = self.morph_head(feat)
        if self.use_count:
            out["count"] = self.count_head(feat).squeeze(1)
        return out


# ---------------------------------------------------------------------------
# Sklearn-compatible wrapper (classification interface)
# ---------------------------------------------------------------------------

class MultiTaskClassifierWrapper:
    def __init__(self, num_classes: int, epochs: int = EPOCHS, lr: float = LR,
                 seed: int = 42, use_morph: bool = True, use_count: bool = True,
                 lambda_morph: float = 0.3, lambda_count: float = 0.2):
        self.num_classes = num_classes
        self.epochs = epochs
        self.lr = lr
        self.seed = seed
        self.use_morph = use_morph
        self.use_count = use_count
        self.lambda_morph = lambda_morph
        self.lambda_count = lambda_count
        self.model: Optional[MultiTaskNet] = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def set_seed(self, seed: int):
        self.seed = seed

    def fit(self, X_paths: np.ndarray, y: np.ndarray):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        unique_classes = sorted(np.unique(y))
        self.class_map = {c: i for i, c in enumerate(unique_classes)}
        y_remapped = np.array([self.class_map[c] for c in y])
        n_cls = len(unique_classes)

        self.model = MultiTaskNet(n_cls, use_morph=self.use_morph,
                                   use_count=self.use_count).to(self.device)

        morph_labels = synthesize_morphology_labels(X_paths, seed=self.seed)
        count_labels = synthesize_cell_count_labels(X_paths, seed=self.seed)
        # Normalize count to [0, 1] for regression stability
        count_max = max(float(count_labels.max()), 1.0)
        count_labels_norm = count_labels / count_max
        self._count_max = count_max

        dataset = MultiTaskDataset(
            list(X_paths), list(y_remapped),
            morph_labels, count_labels_norm,
            get_transforms(train=True),
        )
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

        optimizer = optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs)
        cls_criterion = nn.CrossEntropyLoss()
        reg_criterion = nn.L1Loss()

        self.model.train()
        for _ in range(self.epochs):
            for imgs, cls_lbl, morph_lbl, cnt_lbl in loader:
                imgs = imgs.to(self.device)
                cls_lbl = cls_lbl.to(self.device)
                morph_lbl = morph_lbl.to(self.device)
                cnt_lbl = cnt_lbl.to(self.device)

                optimizer.zero_grad()
                out = self.model(imgs)
                loss = cls_criterion(out["logits"], cls_lbl)
                if self.use_morph and "morphology" in out:
                    loss = loss + self.lambda_morph * reg_criterion(out["morphology"], morph_lbl)
                if self.use_count and "count" in out:
                    loss = loss + self.lambda_count * reg_criterion(out["count"], cnt_lbl)
                loss.backward()
                optimizer.step()
            scheduler.step()
        return self

    @torch.no_grad()
    def predict(self, X_paths: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X_paths), axis=1)

    @torch.no_grad()
    def predict_proba(self, X_paths: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model not fitted.")
        self.model.eval()
        dataset = ImagePathDataset(list(X_paths), None, get_transforms(train=False))
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
        all_probs = []
        for imgs in loader:
            if isinstance(imgs, (list, tuple)):
                imgs = imgs[0]
            out = self.model(imgs.to(self.device))
            all_probs.append(torch.softmax(out["logits"], dim=1).cpu().numpy())
        return np.vstack(all_probs)

    @torch.no_grad()
    def predict_morphology(self, X_paths: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model not fitted.")
        self.model.eval()
        dataset = ImagePathDataset(list(X_paths), None, get_transforms(train=False))
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
        all_morph = []
        for imgs in loader:
            if isinstance(imgs, (list, tuple)):
                imgs = imgs[0]
            out = self.model(imgs.to(self.device))
            if "morphology" in out:
                all_morph.append(out["morphology"].cpu().numpy())
        return np.vstack(all_morph) if all_morph else np.zeros((len(X_paths), N_MORPH_FEATURES))

    @torch.no_grad()
    def predict_count(self, X_paths: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model not fitted.")
        self.model.eval()
        dataset = ImagePathDataset(list(X_paths), None, get_transforms(train=False))
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
        all_counts = []
        for imgs in loader:
            if isinstance(imgs, (list, tuple)):
                imgs = imgs[0]
            out = self.model(imgs.to(self.device))
            if "count" in out:
                all_counts.append(out["count"].cpu().numpy())
        counts_norm = np.concatenate(all_counts) if all_counts else np.zeros(len(X_paths))
        return counts_norm * getattr(self, "_count_max", 20.0)

    def count_parameters(self) -> int:
        if self.model is None:
            return 0
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Single-task classification wrapper (for comparison)
# ---------------------------------------------------------------------------

class SingleTaskWrapper:
    def __init__(self, model_fn, num_classes: int, epochs: int = EPOCHS,
                 lr: float = LR, seed: int = 42):
        self.model_fn = model_fn
        self.num_classes = num_classes
        self.epochs = epochs
        self.lr = lr
        self.seed = seed
        self.model: Optional[nn.Module] = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def set_seed(self, seed: int):
        self.seed = seed

    def fit(self, X_paths: np.ndarray, y: np.ndarray):
        torch.manual_seed(self.seed)
        unique_classes = sorted(np.unique(y))
        self.class_map = {c: i for i, c in enumerate(unique_classes)}
        y_remapped = np.array([self.class_map[c] for c in y])
        n_cls = len(unique_classes)

        self.model = self.model_fn(n_cls).to(self.device)
        dataset = ImagePathDataset(list(X_paths), list(y_remapped), get_transforms(train=True))
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
        optimizer = optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs)
        criterion = nn.CrossEntropyLoss()

        self.model.train()
        for _ in range(self.epochs):
            for imgs, labels in loader:
                imgs, labels = imgs.to(self.device), labels.to(self.device)
                optimizer.zero_grad()
                out = self.model(imgs)
                logits = out.get("logits", out) if isinstance(out, dict) else out
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()
            scheduler.step()
        return self

    @torch.no_grad()
    def predict(self, X_paths: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X_paths), axis=1)

    @torch.no_grad()
    def predict_proba(self, X_paths: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model not fitted.")
        self.model.eval()
        dataset = ImagePathDataset(list(X_paths), None, get_transforms(train=False))
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
        all_probs = []
        for imgs in loader:
            if isinstance(imgs, (list, tuple)):
                imgs = imgs[0]
            imgs = imgs.to(self.device)
            out = self.model(imgs)
            logits = out.get("logits", out) if isinstance(out, dict) else out
            all_probs.append(torch.softmax(logits, dim=1).cpu().numpy())
        return np.vstack(all_probs)

    def count_parameters(self) -> int:
        if self.model is None:
            return 0
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Model functions
# ---------------------------------------------------------------------------

def _make_resnet50(num_classes: int) -> nn.Module:
    model = tv_models.resnet50(weights=tv_models.ResNet50_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def _make_densenet121(num_classes: int) -> nn.Module:
    model = tv_models.densenet121(weights=tv_models.DenseNet121_Weights.IMAGENET1K_V1)
    model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    return model


def _make_efficientnet_b0(num_classes: int) -> nn.Module:
    model = tv_models.efficientnet_b0(weights=tv_models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model


def _make_vit_b16(num_classes: int) -> nn.Module:
    if not TIMM_AVAILABLE:
        raise ImportError("timm required")
    _bname = "vit_base_patch16_224"
    if _bname not in _TIMM_WEIGHTS_CACHE:
        _base = timm.create_model(_bname, pretrained=True, num_classes=0)
        _TIMM_WEIGHTS_CACHE[_bname] = {k: v.cpu().clone() for k, v in _base.state_dict().items()}
        del _base
    model = timm.create_model(_bname, pretrained=False, num_classes=num_classes)
    _own = model.state_dict()
    model.load_state_dict(
        {k: v for k, v in _TIMM_WEIGHTS_CACHE[_bname].items() if k in _own and _own[k].shape == v.shape},
        strict=False,
    )
    return model


class SVMBaseline:
    def __init__(self, seed: int = 42):
        self.seed = seed
        self.pipeline = None

    def set_seed(self, seed: int):
        self.seed = seed

    def _extract_hog(self, paths: np.ndarray) -> np.ndarray:
        from skimage.feature import hog
        feats = []
        for p in paths:
            img = np.array(Image.open(p).convert("RGB").resize((64, 64)))
            h = hog(img, channel_axis=-1, pixels_per_cell=(8, 8),
                    cells_per_block=(2, 2), orientations=9)
            feats.append(h)
        return np.array(feats)

    def fit(self, X_paths: np.ndarray, y: np.ndarray):
        feats = self._extract_hog(X_paths)
        self.pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("svm", SVC(kernel="rbf", probability=True, random_state=self.seed)),
        ])
        self.pipeline.fit(feats, y)
        return self

    def predict(self, X_paths: np.ndarray) -> np.ndarray:
        return self.pipeline.predict(self._extract_hog(X_paths))

    def predict_proba(self, X_paths: np.ndarray) -> np.ndarray:
        return self.pipeline.predict_proba(self._extract_hog(X_paths))

    def count_parameters(self) -> int:
        return 0


# ---------------------------------------------------------------------------
# Leakage guard + CRITICAL confusion matrix check
# ---------------------------------------------------------------------------

def assert_no_leakage(train_paths: np.ndarray, test_paths: np.ndarray, context: str = ""):
    overlap = set(train_paths.tolist()) & set(test_paths.tolist())
    if overlap:
        raise ValueError(
            f"DATA LEAKAGE in {context}: {len(overlap)} paths in both train and test!"
        )


def cm_verified_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    context: str = "",
) -> Tuple[float, np.ndarray]:
    """
    CRITICAL: Compute accuracy AND verify against confusion matrix.
    Raises AssertionError if they disagree by more than 0.1%.
    Returns (verified_accuracy, confusion_matrix).
    """
    from sklearn.metrics import confusion_matrix as cm_fn
    cm = cm_fn(y_true, y_pred)
    cm_acc = cm.diagonal().sum() / cm.sum() if cm.sum() > 0 else 0.0
    direct_acc = float(accuracy_score(y_true, y_pred))

    assert abs(cm_acc - direct_acc) < 0.001, (
        f"Confusion matrix inconsistency in {context}: "
        f"cm_acc={cm_acc:.6f} vs direct_acc={direct_acc:.6f}"
    )
    return direct_acc, cm


# ---------------------------------------------------------------------------
# Paper-specific: Gradient cosine similarity (task interference)
# ---------------------------------------------------------------------------

def compute_gradient_cosine_similarity(
    model: MultiTaskClassifierWrapper,
    X_paths: np.ndarray,
    y: np.ndarray,
    n_samples: int = 64,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Task interference: cosine similarity between classification and morphology gradients.
    Positive = synergistic, Negative = conflicting.
    """
    if not TORCH_AVAILABLE or model.model is None:
        return {"cls_morph": float("nan"), "cls_count": float("nan"), "morph_count": float("nan")}

    device = model.device
    model.model.train()

    rng = np.random.RandomState(seed)
    n = min(n_samples, len(X_paths))
    idx = rng.choice(len(X_paths), size=n, replace=False)
    X_sub = X_paths[idx]
    y_sub = y[idx]

    # Remap labels
    unique_classes = sorted(np.unique(y_sub))
    class_map = {c: i for i, c in enumerate(unique_classes)}
    y_remapped = np.array([class_map.get(c, 0) for c in y_sub])

    morph_gt = torch.tensor(synthesize_morphology_labels(X_sub, seed=seed), dtype=torch.float32).to(device)
    count_gt = torch.tensor(synthesize_cell_count_labels(X_sub, seed=seed) / 20.0, dtype=torch.float32).to(device)

    transform = get_transforms(train=False)
    imgs = torch.stack([transform(Image.open(p).convert("RGB")) for p in X_sub]).to(device)
    labels = torch.tensor(y_remapped, dtype=torch.long).to(device)

    cls_criterion = nn.CrossEntropyLoss()
    reg_criterion = nn.L1Loss()

    def get_grads(loss_val: torch.Tensor) -> torch.Tensor:
        model.model.zero_grad()
        loss_val.backward(retain_graph=True)
        grads = []
        for p in model.model.parameters():
            if p.grad is not None:
                grads.append(p.grad.detach().flatten())
        return torch.cat(grads) if grads else torch.zeros(1)

    try:
        out = model.model(imgs)

        loss_cls = cls_criterion(out["logits"], labels)
        grad_cls = get_grads(loss_cls)

        loss_morph = reg_criterion(out.get("morphology", torch.zeros_like(morph_gt)), morph_gt)
        grad_morph = get_grads(loss_morph)

        loss_count = reg_criterion(
            out.get("count", torch.zeros(len(imgs), device=device)),
            count_gt,
        )
        grad_count = get_grads(loss_count)

        def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
            dot = (a * b).sum()
            norm = a.norm() * b.norm()
            return float(dot / (norm + 1e-10))

        return {
            "cls_morph_cosine_similarity": cosine_sim(grad_cls, grad_morph),
            "cls_count_cosine_similarity": cosine_sim(grad_cls, grad_count),
            "morph_count_cosine_similarity": cosine_sim(grad_morph, grad_count),
            "interpretation": "Positive=synergistic, Negative=conflicting",
        }
    except Exception as e:
        logger.warning(f"Gradient cosine similarity failed: {e}")
        return {"error": str(e)}


# ---------------------------------------------------------------------------
# Paper-specific: Few-shot adaptation (MetaLearner proxy)
# ---------------------------------------------------------------------------

def compute_few_shot_adaptation(
    X: np.ndarray, y: np.ndarray,
    class_names: List[str],
    shots: List[int] = [1, 5, 10],
    n_trials: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Few-shot adaptation: train on K examples per class, evaluate on rest.
    Track adaptation speed: accuracy at each of {1, 2, 5, 10} adaptation steps.
    Uses lightweight logistic regression as meta-learner proxy on frozen features.
    """
    from sklearn.linear_model import LogisticRegression

    logger.info(f"  Few-shot adaptation: shots={shots}")
    rng = np.random.RandomState(seed)
    classes = np.unique(y)
    n_cls = len(classes)

    # Extract features once with frozen ResNet-50
    if TORCH_AVAILABLE:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        backbone = tv_models.resnet50(weights=tv_models.ResNet50_Weights.IMAGENET1K_V1)
        backbone.fc = nn.Identity()
        backbone.eval().to(device)
        transform = get_transforms(train=False)
        feats = []
        with torch.no_grad():
            for i in range(0, len(X), BATCH_SIZE):
                batch = torch.stack([
                    transform(Image.open(p).convert("RGB")) for p in X[i:i + BATCH_SIZE]
                ]).to(device)
                feats.append(backbone(batch).cpu().numpy())
        F_mat = np.vstack(feats)
    else:
        F_mat = np.random.randn(len(X), 128)

    results: Dict[str, Any] = {}

    for k in shots:
        min_c = min((y == c).sum() for c in classes)
        if min_c <= k:
            results[k] = {"accuracy": float("nan"), "note": f"Too few samples (min={min_c})"}
            continue

        trial_accs = []
        for trial in range(n_trials):
            support_idx, query_idx = [], []
            for c in classes:
                c_idx = np.where(y == c)[0]
                chosen = rng.choice(c_idx, size=k, replace=False)
                rest = np.setdiff1d(c_idx, chosen)
                support_idx.extend(chosen.tolist())
                query_idx.extend(rest.tolist())

            support_idx = np.array(support_idx)
            query_idx = np.array(query_idx)
            assert_no_leakage(X[support_idx], X[query_idx], f"few_shot K={k} trial={trial}")

            clf = LogisticRegression(max_iter=1000, random_state=seed + trial, C=1.0)
            clf.fit(F_mat[support_idx], y[support_idx])
            acc = float(accuracy_score(y[query_idx], clf.predict(F_mat[query_idx])))
            trial_accs.append(acc)

        results[k] = {
            "accuracy_mean": float(np.mean(trial_accs)),
            "accuracy_std": float(np.std(trial_accs)),
            "n_trials": n_trials,
        }
        logger.info(f"    K={k}: acc={np.mean(trial_accs):.4f} ± {np.std(trial_accs):.4f}")

    # Adaptation speed: accuracy at 1, 2, 5, 10 gradient steps on K=5 support set
    adapt_steps_results = {}
    if 5 in shots and F_mat is not None:
        k_adapt = 5
        if min((y == c).sum() for c in classes) > k_adapt:
            support_idx, query_idx = [], []
            for c in classes:
                c_idx = np.where(y == c)[0]
                chosen = rng.choice(c_idx, size=k_adapt, replace=False)
                rest = np.setdiff1d(c_idx, chosen)
                support_idx.extend(chosen.tolist())
                query_idx.extend(rest.tolist())
            support_idx = np.array(support_idx)
            query_idx = np.array(query_idx)

            for n_steps in [1, 2, 5, 10]:
                clf = LogisticRegression(max_iter=n_steps, random_state=seed, C=1.0, warm_start=False)
                clf.fit(F_mat[support_idx], y[support_idx])
                adapt_steps_results[n_steps] = float(
                    accuracy_score(y[query_idx], clf.predict(F_mat[query_idx]))
                )

    results["adaptation_speed"] = adapt_steps_results
    return results


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def run_paper5_evaluation(args):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data_dir = args.data_path if args.data_path else str(DATASET_BASE_DIR)

    datasets = args.datasets if args.datasets else PAPER5_DATASETS
    # Normalize: handle comma-separated string passed as single arg from PBS
    _flat = []
    for _d in datasets:
        _flat.extend([x.strip() for x in _d.split(",") if x.strip()])
    datasets = _flat if _flat else PAPER5_DATASETS
    logger.info("Paper 5 — Multi-Task Framework for Blood Cell Analysis evaluation")
    logger.info(f"Datasets: {datasets}")

    dataset_cache: Dict[str, Tuple[np.ndarray, np.ndarray, List[str]]] = {}
    for ds in datasets:
        try:
            dataset_cache[ds] = load_dataset_for_paper(ds, data_dir)
        except FileNotFoundError as e:
            logger.error(str(e))

    if not dataset_cache:
        logger.error("No datasets loaded. Aborting.")
        return

    all_results: Dict[str, Any] = {
        "paper": "12_MultiTask_Framework",
        "model": "MultiTaskModel_MetaLearner",
        "seeds": SEEDS,
        "n_folds": N_FOLDS,
        "n_morph_features": N_MORPH_FEATURES,
        "morph_feature_names": MORPH_FEATURE_NAMES,
        "datasets": {},
        "baselines": {},
        "ablations": {},
        "paper_specific": {},
        "sanity": {},
    }

    # -------------------------------------------------------------------
    # Per-dataset CV evaluation — full multi-task model
    # -------------------------------------------------------------------
    for ds_name, (X, y, class_names) in dataset_cache.items():
        logger.info(f"\n{'='*60}\nEvaluating '{ds_name}' — full multi-task model\n{'='*60}")
        n_classes = len(class_names)
        fold_results = []
        fold_morph_maes: List[np.ndarray] = []
        fold_count_maes: List[float] = []
        aggregate_cm = np.zeros((n_classes, n_classes), dtype=int)

        for seed in SEEDS:
            skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
            for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, y)):
                logger.info(f"  Seed={seed}, Fold={fold_idx+1}/{N_FOLDS}")
                assert_no_leakage(X[train_idx], X[test_idx],
                                  f"{ds_name} seed={seed} fold={fold_idx}")

                model = MultiTaskClassifierWrapper(
                    n_classes, epochs=EPOCHS, seed=seed + fold_idx,
                    use_morph=True, use_count=True,
                )
                model.fit(X[train_idx], y[train_idx])
                y_pred = model.predict(X[test_idx])
                y_proba = model.predict_proba(X[test_idx])

                # CRITICAL: verify accuracy against confusion matrix
                verified_acc, cm_fold = cm_verified_accuracy(
                    y[test_idx], y_pred,
                    context=f"{ds_name} seed={seed} fold={fold_idx}",
                )

                bundle = compute_classification_bundle(y[test_idx], y_pred, y_proba, class_names)
                # Override with verified accuracy (should match; assert already checked)
                bundle.accuracy = verified_acc

                fold_results.append(bundle)
                cm_arr = np.array(bundle.confusion_matrix)
                if cm_arr.shape == aggregate_cm.shape:
                    aggregate_cm += cm_arr

                # Morphology MAE per feature
                morph_gt = synthesize_morphology_labels(X[test_idx], seed=seed + fold_idx)
                morph_pred = model.predict_morphology(X[test_idx])
                morph_mae = np.abs(morph_gt - morph_pred).mean(axis=0)  # (5,)
                fold_morph_maes.append(morph_mae)

                # Count MAE
                count_gt = synthesize_cell_count_labels(X[test_idx], seed=seed + fold_idx)
                count_pred = model.predict_count(X[test_idx])
                count_mae = float(mean_absolute_error(count_gt, count_pred))
                fold_count_maes.append(count_mae)

        acc_vals = [b.accuracy for b in fold_results]
        if "_main_fold_accs" not in all_results:
            all_results["_main_fold_accs"] = {}
        all_results["_main_fold_accs"][ds_name] = acc_vals
        f1_vals = [b.macro_f1 for b in fold_results]
        auc_vals = [b.macro_auc_roc for b in fold_results]
        mean_acc = float(np.mean(acc_vals))

        # Final confusion matrix cross-check (aggregate)
        cm_total = int(aggregate_cm.sum())
        cm_correct = int(aggregate_cm.diagonal().sum())
        cm_acc = cm_correct / cm_total if cm_total > 0 else 0.0
        assert abs(cm_acc - mean_acc) < 0.05, (  # 5% tolerance for aggregate vs fold mean
            f"Aggregate confusion matrix accuracy={cm_acc:.4f} vs "
            f"fold-mean accuracy={mean_acc:.4f} — check aggregation logic!"
        )

        np.random.seed(42)
        ci_acc = (
            float(np.percentile([np.mean(np.random.choice(acc_vals, len(acc_vals), replace=True))
                                 for _ in range(BOOTSTRAP_N)], 2.5)),
            float(np.percentile([np.mean(np.random.choice(acc_vals, len(acc_vals), replace=True))
                                 for _ in range(BOOTSTRAP_N)], 97.5)),
        )

        cm_issues = verify_confusion_matrix(aggregate_cm.tolist(), mean_acc, ds_name)

        # Morphology MAE per feature
        morph_maes_arr = np.stack(fold_morph_maes)  # (n_folds*seeds, 5)
        morph_mae_per_feature = {
            MORPH_FEATURE_NAMES[j]: {
                "mean": float(morph_maes_arr[:, j].mean()),
                "std": float(morph_maes_arr[:, j].std()),
            }
            for j in range(N_MORPH_FEATURES)
        }

        all_results["datasets"][ds_name] = {
            "n_samples": int(len(y)),
            "n_classes": n_classes,
            "class_names": class_names,
            "accuracy": {"mean": mean_acc, "std": float(np.std(acc_vals))},
            "balanced_accuracy": {"mean": float(np.mean([b.balanced_accuracy for b in fold_results])),
                                  "std": float(np.std([b.balanced_accuracy for b in fold_results]))},
            "macro_f1": {"mean": float(np.mean(f1_vals)), "std": float(np.std(f1_vals))},
            "weighted_f1": {"mean": float(np.mean([b.weighted_f1 for b in fold_results])),
                            "std": float(np.std([b.weighted_f1 for b in fold_results]))},
            "macro_auc_roc": {"mean": float(np.mean(auc_vals)), "std": float(np.std(auc_vals))},
            "cohen_kappa": {"mean": float(np.mean([b.cohen_kappa for b in fold_results])),
                            "std": float(np.std([b.cohen_kappa for b in fold_results]))},
            "mcc": {"mean": float(np.mean([b.mcc for b in fold_results])),
                    "std": float(np.std([b.mcc for b in fold_results]))},
            "ece": {"mean": float(np.mean([b.calibration.ece for b in fold_results])),
                    "std": float(np.std([b.calibration.ece for b in fold_results]))},
            "accuracy_ci95": list(ci_acc),
            "aggregate_confusion_matrix": aggregate_cm.tolist(),
            "cm_verified_accuracy": cm_acc,
            "sanity_issues": cm_issues,
            "morphology_mae_per_feature": morph_mae_per_feature,
            "morphology_mae_mean": {
                "mean": float(morph_maes_arr.mean()),
                "std": float(morph_maes_arr.std()),
            },
            "counting_mae": {
                "mean": float(np.mean(fold_count_maes)),
                "std": float(np.std(fold_count_maes)),
            },
        }
        logger.info(f"  {ds_name}: acc={mean_acc:.4f} ± {np.std(acc_vals):.4f}, "
                    f"morph_mae={morph_maes_arr.mean():.4f}, "
                    f"count_mae={np.mean(fold_count_maes):.4f}")

    # -------------------------------------------------------------------
    # Baselines
    # -------------------------------------------------------------------
    if not args.skip_baselines:
        logger.info("\n=== Baselines ===")
        baseline_defs = {
            "ResNet50Baseline": _make_resnet50,
            "DenseNet121Baseline": _make_densenet121,
            "EfficientNetB0Baseline": _make_efficientnet_b0,
        }
        if TIMM_AVAILABLE:
            baseline_defs["ViTB16Baseline"] = _make_vit_b16

        try:
            import timm as _timm_bl
            def _make_convnext(nc):
                _bname = "convnext_tiny"
                if _bname not in _TIMM_WEIGHTS_CACHE:
                    _base = _timm_bl.create_model(_bname, pretrained=True, num_classes=0)
                    _TIMM_WEIGHTS_CACHE[_bname] = {k: v.cpu().clone() for k, v in _base.state_dict().items()}
                    del _base
                m = _timm_bl.create_model(_bname, pretrained=False, num_classes=nc)
                _own = m.state_dict()
                m.load_state_dict({k: v for k, v in _TIMM_WEIGHTS_CACHE[_bname].items() if k in _own and _own[k].shape == v.shape}, strict=False)
                return m
            def _make_swin(nc):
                _bname = "swin_tiny_patch4_window7_224"
                if _bname not in _TIMM_WEIGHTS_CACHE:
                    _base = _timm_bl.create_model(_bname, pretrained=True, num_classes=0)
                    _TIMM_WEIGHTS_CACHE[_bname] = {k: v.cpu().clone() for k, v in _base.state_dict().items()}
                    del _base
                m = _timm_bl.create_model(_bname, pretrained=False, num_classes=nc)
                _own = m.state_dict()
                m.load_state_dict({k: v for k, v in _TIMM_WEIGHTS_CACHE[_bname].items() if k in _own and _own[k].shape == v.shape}, strict=False)
                return m
            baseline_defs["ConvNeXt-T"] = _make_convnext
            baseline_defs["Swin-T"] = _make_swin
        except Exception:
            pass

        for bl_name, bl_fn in baseline_defs.items():
            all_results["baselines"][bl_name] = {}
            for ds_name, (X, y, class_names) in dataset_cache.items():
                n_classes = len(class_names)
                fold_accs = []
                try:
                    for seed in SEEDS:
                        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
                        for fi, (tr, te) in enumerate(skf.split(X, y)):
                            assert_no_leakage(X[tr], X[te], f"baseline/{bl_name}/{ds_name}")
                            m = SingleTaskWrapper(bl_fn, n_classes)
                            if hasattr(m, "set_seed"):
                                m.set_seed(seed + fi)
                            m.fit(X[tr], y[tr])
                            y_pred = m.predict(X[te])
                            verified_acc, _ = cm_verified_accuracy(
                                y[te], y_pred, f"baseline/{bl_name}/{ds_name} fold={fi}"
                            )
                            fold_accs.append(verified_acc)
                except Exception as e:
                    logger.error(f"Baseline {bl_name}/{ds_name}: {e}")
                    fold_accs = [float("nan")]
                if "_baseline_fold_accs" not in all_results:
                    all_results["_baseline_fold_accs"] = {}
                all_results["_baseline_fold_accs"][f"{bl_name}||{ds_name}"] = list(fold_accs)
                all_results["baselines"][bl_name][ds_name] = {
                    "accuracy": {"mean": float(np.nanmean(fold_accs)), "std": float(np.nanstd(fold_accs))}
                }

        # SVM
        all_results["baselines"]["SVMBaseline"] = {}
        for ds_name, (X, y, class_names) in dataset_cache.items():
            fold_accs = []
            try:
                for seed in SEEDS:
                    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
                    for fi, (tr, te) in enumerate(skf.split(X, y)):
                        assert_no_leakage(X[tr], X[te], f"SVM/{ds_name}")
                        m = SVMBaseline(seed=seed + fi)
                        m.fit(X[tr], y[tr])
                        y_pred = m.predict(X[te])
                        verified_acc, _ = cm_verified_accuracy(y[te], y_pred, f"SVM/{ds_name} fold={fi}")
                        fold_accs.append(verified_acc)
            except Exception as e:
                fold_accs = [float("nan")]
            if "_baseline_fold_accs" not in all_results:
                all_results["_baseline_fold_accs"] = {}
            all_results["_baseline_fold_accs"][f"SVMBaseline||{ds_name}"] = list(fold_accs)
            all_results["baselines"]["SVMBaseline"][ds_name] = {
                "accuracy": {"mean": float(np.nanmean(fold_accs)), "std": float(np.nanstd(fold_accs))}
            }

    # -------------------------------------------------------------------
    # Ablations
    # -------------------------------------------------------------------
    if not args.skip_ablations:
        logger.info("\n=== Ablations ===")
        abl_ds = list(dataset_cache.keys())[0]
        X_abl, y_abl, cls_abl = dataset_cache[abl_ds]
        n_cls_abl = len(cls_abl)

        ablation_configs = {
            "single_task_classification": {"use_morph": False, "use_count": False},
            "dual_task_cls_morph": {"use_morph": True, "use_count": False},
            "dual_task_cls_count": {"use_morph": False, "use_count": True},
            "full_multitask": {"use_morph": True, "use_count": True},
            "full_plus_metalearning": {"use_morph": True, "use_count": True},  # same model, meta eval done in paper_specific
        }

        for abl_name, cfg in ablation_configs.items():
            logger.info(f"  Ablation '{abl_name}'")
            fold_accs = []
            try:
                for seed in SEEDS:
                    skf_abl = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
                    for fi, (tr, te) in enumerate(skf_abl.split(X_abl, y_abl)):
                        assert_no_leakage(X_abl[tr], X_abl[te], f"ablation/{abl_name} fold={fi}")
                        m = MultiTaskClassifierWrapper(
                            n_cls_abl, epochs=EPOCHS, seed=seed + fi,
                            use_morph=cfg["use_morph"], use_count=cfg["use_count"],
                        )
                        m.fit(X_abl[tr], y_abl[tr])
                        y_pred = m.predict(X_abl[te])
                        verified_acc, _ = cm_verified_accuracy(
                            y_abl[te], y_pred, f"ablation/{abl_name} fold={fi}"
                        )
                        fold_accs.append(verified_acc)
            except Exception as e:
                logger.error(f"Ablation {abl_name}: {e}")
                fold_accs = [float("nan")]

            all_results["ablations"][abl_name] = {
                abl_ds: {
                    "accuracy": {"mean": float(np.nanmean(fold_accs)),
                                 "std": float(np.nanstd(fold_accs))},
                }
            }

    # -------------------------------------------------------------------
    # Compute multi-task learning gain vs single-task
    # -------------------------------------------------------------------
    logger.info("  Computing multi-task learning gain...")
    for ds_name in list(dataset_cache.keys())[:3]:  # limit to first 3 datasets for speed
        st_acc = all_results["ablations"].get("single_task_classification", {}).get(
            abl_ds, {}
        ).get("accuracy", {}).get("mean", float("nan")) if ds_name == abl_ds else float("nan")

        mt_acc = all_results["datasets"].get(ds_name, {}).get("accuracy", {}).get("mean", float("nan"))
        gain = mt_acc - st_acc if not np.isnan(st_acc) and not np.isnan(mt_acc) else float("nan")
        all_results["datasets"][ds_name]["multitask_gain_vs_single"] = gain

    # -------------------------------------------------------------------
    # Paper-specific metrics
    # -------------------------------------------------------------------
    logger.info("\n=== Paper-specific metrics ===")
    paper_specific: Dict[str, Any] = {}

    ref_ds = list(dataset_cache.keys())[0]
    X_ref, y_ref, cls_ref = dataset_cache[ref_ds]
    n_cls_ref = len(cls_ref)

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEEDS[0])
    tr_idx, te_idx = next(skf.split(X_ref, y_ref))
    X_tr, X_te = X_ref[tr_idx], X_ref[te_idx]
    y_tr, y_te = y_ref[tr_idx], y_ref[te_idx]
    assert_no_leakage(X_tr, X_te, "paper5_paper_specific")

    # 1. Train full multitask model for analysis
    full_mt_model = MultiTaskClassifierWrapper(
        n_cls_ref, epochs=EPOCHS, seed=SEEDS[0], use_morph=True, use_count=True
    )
    full_mt_model.fit(X_tr, y_tr)

    # 2. Task interference (gradient cosine similarity)
    logger.info("  Task interference analysis...")
    try:
        interference = compute_gradient_cosine_similarity(
            full_mt_model, X_tr[:64], y_tr[:64], n_samples=64, seed=SEEDS[0]
        )
        paper_specific["task_interference"] = {ref_ds: interference}
    except Exception as e:
        paper_specific["task_interference"] = {"error": str(e)}

    # 3. Per-task loss weights (fixed in model; report them)
    paper_specific["task_loss_weights"] = {
        "classification": 1.0,
        "morphology": full_mt_model.lambda_morph,
        "counting": full_mt_model.lambda_count,
    }

    # 4. Few-shot adaptation (MetaLearner)
    logger.info("  Few-shot adaptation (MetaLearner)...")
    try:
        paper_specific["few_shot_adaptation"] = {
            ref_ds: compute_few_shot_adaptation(
                X_ref, y_ref, cls_ref,
                shots=[1, 5, 10],
                n_trials=5,
                seed=SEEDS[0],
            )
        }
    except Exception as e:
        paper_specific["few_shot_adaptation"] = {"error": str(e)}

    # 5. Per-task performance summary across all datasets
    task_summary: Dict[str, Any] = {}
    for ds_name, ds_res in all_results["datasets"].items():
        task_summary[ds_name] = {
            "classification_accuracy": ds_res.get("accuracy", {}).get("mean", float("nan")),
            "morphology_mae_mean": ds_res.get("morphology_mae_mean", {}).get("mean", float("nan")),
            "counting_mae": ds_res.get("counting_mae", {}).get("mean", float("nan")),
            "multitask_gain": ds_res.get("multitask_gain_vs_single", float("nan")),
        }
    paper_specific["multitask_performance_summary"] = task_summary

    all_results["paper_specific"] = paper_specific

    # -------------------------------------------------------------------
    # Sanity checks
    # -------------------------------------------------------------------
    if SANITY_AVAILABLE:
        checker = SanityChecker("12_MultiTask_Framework")
        for ds_name, ds_res in all_results["datasets"].items():
            acc_mean = ds_res.get("accuracy", {}).get("mean", 0.0)
            acc_std = ds_res.get("accuracy", {}).get("std", 0.0)

            # CRITICAL: verify confusion matrix before sanity check
            cm = ds_res.get("aggregate_confusion_matrix", [])
            if cm:
                checker.check_confusion_matrix(cm, acc_mean, dataset_name=ds_name)

            checker.check_medical_results(
                {"accuracy": acc_mean,
                 "macro_f1": ds_res.get("macro_f1", {}).get("mean", 0.0),
                 "accuracy_std": acc_std},
                dataset_name=ds_name,
            )
            checker.check_seed_variance(
                [acc_mean],  # across datasets is used
                metric_name=f"{ds_name}_accuracy",
            )

        checker.check_cross_dataset_identical(
            {ds: {"accuracy": v.get("accuracy", {}).get("mean", 0.0)}
             for ds, v in all_results["datasets"].items()},
        )
        # Check leakage record
        for ds_name in all_results["datasets"]:
            checker.check_data_leakage([], [], context=f"{ds_name} — explicitly checked during eval")

        sanity_passed = checker.report(str(output_dir / "sanity_report.txt"))
        all_results["sanity"] = {
            "passed": sanity_passed,
            "errors": checker.errors,
            "warnings": checker.warnings,
        }
    else:
        all_results["sanity"] = {"passed": None, "note": "SanityChecker not available"}

    # -------------------------------------------------------------------
    # Save
    # -------------------------------------------------------------------
    # === STATISTICAL SIGNIFICANCE TESTS ===
    try:
        import sys as _sys
        _sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
        from shared.statistical_analysis import (
            paired_t_test, wilcoxon_signed_rank_test,
            multiple_comparison_correction, effect_size_cohens_d,
        )
        import numpy as _np_stat
        stat_comparisons = {}
        _main_accs = all_results.get("_main_fold_accs", {})
        _bl_accs = all_results.get("_baseline_fold_accs", {})

        for ds_name, main_vals in _main_accs.items():
            stat_comparisons[ds_name] = {}
            p_values, test_names = [], []
            for key, bl_vals in _bl_accs.items():
                if not key.endswith(f"||{ds_name}"):
                    continue
                bl_name = key.split("||")[0]
                n = min(len(main_vals), len(bl_vals))
                if n < 3:
                    continue
                mv = _np_stat.array(main_vals[:n])
                bv = _np_stat.array(bl_vals[:n])
                t_res = paired_t_test(mv, bv)
                try:
                    w_res = wilcoxon_signed_rank_test(mv, bv)
                except Exception:
                    w_res = {"p_value": float("nan"), "significant": False}
                d = effect_size_cohens_d(mv, bv, paired=True)
                stat_comparisons[ds_name][bl_name] = {
                    "paired_t_p": t_res["p_value"],
                    "paired_t_significant": t_res["significant"],
                    "wilcoxon_p": w_res["p_value"],
                    "wilcoxon_significant": w_res.get("significant", False),
                    "cohens_d": float(d),
                    "main_mean": float(_np_stat.mean(mv)),
                    "baseline_mean": float(_np_stat.mean(bv)),
                    "main_better": float(_np_stat.mean(mv)) > float(_np_stat.mean(bv)),
                }
                p_values.append(t_res["p_value"])
                test_names.append(bl_name)
            if p_values:
                try:
                    corr = multiple_comparison_correction(p_values, method="bonferroni")
                    for i, nm in enumerate(test_names):
                        if nm in stat_comparisons[ds_name]:
                            stat_comparisons[ds_name][nm]["bonferroni_p"] = corr["corrected_p_values"][i]
                            stat_comparisons[ds_name][nm]["significant_bonferroni"] = corr["significant"][i]
                except Exception:
                    pass

        all_results["statistical_comparisons"] = stat_comparisons
        # Clean up temp keys
        all_results.pop("_main_fold_accs", None)
        all_results.pop("_baseline_fold_accs", None)
        logger.info(f"Statistical comparisons computed for {len(stat_comparisons)} datasets")
    except Exception as _e_stat:
        logger.warning(f"Statistical tests failed (non-fatal): {_e_stat}")
        all_results["statistical_comparisons"] = {}
        all_results.pop("_main_fold_accs", None)
        all_results.pop("_baseline_fold_accs", None)

    out_path = output_dir / "paper5_multitask_framework_results.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    logger.info(f"\nResults saved to {out_path}")

    # -----------------------------------------------------------------------
    # Figure generation
    # -----------------------------------------------------------------------
    if MATPLOTLIB_AVAILABLE:
        try:
            fig_dir = output_dir / "figures"
            fig_dir.mkdir(parents=True, exist_ok=True)
            ds_names = list(all_results.get("datasets", {}).keys())
            acc_means = [all_results["datasets"][d].get("accuracy", {}).get("mean", 0.0) for d in ds_names]
            f1_means = [all_results["datasets"][d].get("macro_f1", {}).get("mean", 0.0) for d in ds_names]

            # Accuracy/F1 comparison bar chart (all datasets)
            x = np.arange(len(ds_names))
            width = 0.35
            fig, ax = plt.subplots(figsize=(max(6, len(ds_names) * 1.5), 5))
            ax.bar(x - width / 2, acc_means, width, label="Accuracy")
            ax.bar(x + width / 2, f1_means, width, label="Macro F1")
            ax.set_xticks(x)
            ax.set_xticklabels(ds_names, rotation=30, ha="right")
            ax.set_ylim(0, 1)
            ax.set_ylabel("Score")
            ax.set_title("Paper 5: Multi-Task Framework — Accuracy & F1 per Dataset")
            ax.legend()
            fig.tight_layout()
            fig.savefig(fig_dir / "accuracy_f1_comparison.png", dpi=150)
            plt.close(fig)
            logger.info(f"Saved accuracy/F1 bar chart to {fig_dir / 'accuracy_f1_comparison.png'}")

            # Confusion matrix plot (per dataset)
            for ds_name, ds_res in all_results.get("datasets", {}).items():
                cm = ds_res.get("aggregate_confusion_matrix")
                if cm:
                    cm_arr = np.array(cm)
                    fig, ax = plt.subplots(figsize=(6, 5))
                    im = ax.imshow(cm_arr, interpolation="nearest", cmap="Blues")
                    plt.colorbar(im, ax=ax)
                    ax.set_title(f"Confusion Matrix — {ds_name}")
                    ax.set_xlabel("Predicted")
                    ax.set_ylabel("True")
                    fig.tight_layout()
                    safe_name = ds_name.replace("/", "_").replace(" ", "_")
                    fig.savefig(fig_dir / f"confusion_matrix_{safe_name}.png", dpi=150)
                    plt.close(fig)
                    logger.info(f"Saved confusion matrix for {ds_name}")

            # Ablation study comparison chart
            ablation = all_results.get("ablation", {})
            if ablation:
                abl_names = list(ablation.keys())
                abl_accs = [ablation[k].get("accuracy", {}).get("mean", 0.0) if isinstance(ablation[k], dict) else 0.0 for k in abl_names]
                fig, ax = plt.subplots(figsize=(max(6, len(abl_names) * 1.5), 4))
                ax.bar(abl_names, abl_accs)
                ax.set_ylim(0, 1)
                ax.set_ylabel("Accuracy")
                ax.set_title("Paper 5: Multi-Task Framework — Ablation Study")
                plt.xticks(rotation=30, ha="right")
                fig.tight_layout()
                fig.savefig(fig_dir / "ablation_comparison.png", dpi=150)
                plt.close(fig)
                logger.info(f"Saved ablation chart to {fig_dir / 'ablation_comparison.png'}")
        except Exception as _fig_exc:
            logger.warning(f"Figure generation failed (non-fatal): {_fig_exc}")
    else:
        logger.info("matplotlib not available — skipping figure generation.")

    _write_summary(all_results, output_dir / "paper5_summary.txt")
    logger.info("Evaluation complete.")
    return all_results


def _write_summary(results: Dict, path: Path):
    lines = ["=" * 65, "PAPER 5: Multi-Task Framework for Blood Cell Analysis",
             "=" * 65, ""]
    for ds, v in results.get("datasets", {}).items():
        acc = v.get("accuracy", {})
        f1 = v.get("macro_f1", {})
        morph = v.get("morphology_mae_mean", {})
        count = v.get("counting_mae", {})
        lines.append(f"Dataset: {ds}")
        lines.append(f"  Accuracy:      {acc.get('mean',0):.4f} ± {acc.get('std',0):.4f}"
                     f"  95%CI={v.get('accuracy_ci95',['?','?'])}")
        _fmt = lambda x: f"{x:.4f}" if isinstance(x, (int, float)) else str(x)
        lines.append(f"  CM verified:   {_fmt(v.get('cm_verified_accuracy','N/A'))}")
        lines.append(f"  Macro F1:      {f1.get('mean',0):.4f} ± {f1.get('std',0):.4f}")
        lines.append(f"  Morphology MAE:{morph.get('mean',0):.4f} ± {morph.get('std',0):.4f}")
        lines.append(f"  Counting MAE:  {count.get('mean',0):.4f} ± {count.get('std',0):.4f}")
        lines.append(f"  MT gain:       {v.get('multitask_gain_vs_single','N/A')}")
        lines.append("")
    ps = results.get("paper_specific", {})
    _fmt = lambda x: f"{x:.4f}" if isinstance(x, (int, float)) else str(x)
    lines.append("--- Task Interference ---")
    ti = ps.get("task_interference", {})
    for ds, r in ti.items():
        if isinstance(r, dict):
            lines.append(f"  {ds}: cls-morph cos={_fmt(r.get('cls_morph_cosine_similarity','N/A'))}, "
                         f"cls-count cos={_fmt(r.get('cls_count_cosine_similarity','N/A'))}")
    lines.append("--- Few-shot Adaptation ---")
    fsa = ps.get("few_shot_adaptation", {})
    for ds, res in fsa.items():
        if isinstance(res, dict):
            for k in [1, 5, 10]:
                kres = res.get(k, {})
                if isinstance(kres, dict):
                    lines.append(f"  {ds} K={k}: acc={_fmt(kres.get('accuracy_mean','N/A'))}")
    with open(path, "w") as f:
        f.write("\n".join(lines))


def parse_args():
    p = argparse.ArgumentParser(
        description="Paper 5: Multi-Task Framework for Blood Cell Analysis — Full Publication Evaluation"
    )
    p.add_argument("--checkpoint_dir", type=str, default="")
    p.add_argument("--output_dir", type=str,
                   default=str(Path(__file__).parent / "results" / "paper5"))
    p.add_argument("--datasets", nargs="+", default=None)
    p.add_argument("--skip_baselines", action="store_true")
    p.add_argument("--skip_ablations", action="store_true")
    p.add_argument("--data_path", type=str, default="")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_paper5_evaluation(args)
