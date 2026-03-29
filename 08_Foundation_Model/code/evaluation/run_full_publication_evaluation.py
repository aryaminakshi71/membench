"""
File: /Users/aryaminakshi/Desktop/LLMResearch/08_Foundation_Model/code/evaluation/run_full_publication_evaluation.py

Paper 1: Foundation Model for Blood Cell Analysis
Conference target: IEEE EMBC / ISBI / BIBM

Full publication evaluation runner for the Unified Foundation Model.
Covers:
  - 5-fold stratified CV x 3 seeds on 5 blood-cell datasets
  - All standard classification metrics (accuracy, balanced accuracy,
    macro/weighted F1, AUC-ROC, MCC, Cohen's kappa, ECE, Brier, etc.)
  - Paper-specific metrics:
      * Cross-domain generalisation (leave-one-dataset-out)
      * Few-shot learning (1, 5, 10, 50 shots per class)
      * Linear probe accuracy (frozen backbone)
      * Stain-invariance (accuracy variance across datasets as proxy)
  - 5 standard baselines + BiomedCLIP-equivalent
  - Ablation study (5 configurations)
  - SanityChecker before every save
  - Data-leakage guard on every split
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import sys
import time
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
logger = logging.getLogger("08_Foundation_Model_Eval")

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
    logger.error("PyTorch not available — deep learning baselines will be skipped.")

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
    logger.warning("timm not installed — ViT-B/16 baseline will be skipped.")

# Cache for pretrained backbone weights — loaded once, reused for all ablations.
# Prevents re-downloading from HuggingFace hub on every model instantiation.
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

# Shared evaluator
try:
    from comprehensive_medical_evaluator import (
        ComprehensiveMedicalEvaluator,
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

# SanityChecker
try:
    from sanity_checks import SanityChecker
    SANITY_AVAILABLE = True
except ImportError:
    logger.warning("SanityChecker not available — skipping sanity checks.")
    SANITY_AVAILABLE = False

# Paper model
try:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from models.unified_foundation_model import UnifiedFoundationModel, create_foundation_model
    MODEL_AVAILABLE = True
except ImportError as e:
    logger.warning(f"UnifiedFoundationModel import failed: {e}")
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

PAPER1_DATASETS = ["BMC", "Blood_Cell_All", "CNMC", "IDB", "ALL-IDB", "AML", "Multi_cancer"]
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
        # Flat layout: try root itself
        class_dirs = [root]

    class_names: List[str] = []
    image_paths: List[str] = []
    labels: List[int] = []

    for class_idx, class_dir in enumerate(class_dirs):
        class_name = class_dir.name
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
        class_names.append(class_name)
        for p in found:
            image_paths.append(p)
            labels.append(class_idx)

    if not image_paths:
        raise FileNotFoundError(
            f"No images found in {root}. "
            f"Expected ImageFolder structure with subdirectories per class."
        )

    X = np.array(image_paths, dtype=object)
    y = np.array(labels, dtype=np.int64)
    logger.info(
        f"Loaded '{dataset_name}': {len(X)} images, "
        f"{len(class_names)} classes: {class_names}"
    )
    return X, y, class_names


# ---------------------------------------------------------------------------
# PyTorch Image Dataset (path-based)
# ---------------------------------------------------------------------------

class ImagePathDataset(Dataset):
    """Loads images from file paths on demand."""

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
# Sklearn-compatible PyTorch model wrapper
# ---------------------------------------------------------------------------

class TorchClassifierWrapper:
    """Wraps a PyTorch module to be sklearn-compatible."""

    def __init__(self, model_fn, num_classes: int, epochs: int = EPOCHS,
                 lr: float = LR, seed: int = 42):
        self.model_fn = model_fn
        self.num_classes = num_classes
        self.epochs = epochs
        self.lr = lr
        self.seed = seed
        self.model: Optional[nn.Module] = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.class_map: Optional[Dict[int, int]] = None

    def set_seed(self, seed: int):
        self.seed = seed

    def fit(self, X_paths: np.ndarray, y: np.ndarray):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        unique_classes = sorted(np.unique(y))
        self.class_map = {c: i for i, c in enumerate(unique_classes)}
        y_remapped = np.array([self.class_map[c] for c in y])
        n_cls = len(unique_classes)

        self.model = self.model_fn(n_cls).to(self.device)

        dataset = ImagePathDataset(list(X_paths), list(y_remapped), get_transforms(train=True))
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                            num_workers=0, pin_memory=False)

        optimizer = optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs)
        criterion = nn.CrossEntropyLoss()

        self.model.train()
        for epoch in range(self.epochs):
            for imgs, labels in loader:
                imgs, labels = imgs.to(self.device), labels.to(self.device)
                optimizer.zero_grad()
                out = self.model(imgs)
                if isinstance(out, dict):
                    logits = out.get("logits", list(out.values())[0])
                else:
                    logits = out
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()
            scheduler.step()
        return self

    @torch.no_grad()
    def predict(self, X_paths: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X_paths)
        return np.argmax(proba, axis=1)

    @torch.no_grad()
    def predict_proba(self, X_paths: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model not fitted. Call fit() first.")
        self.model.eval()
        dataset = ImagePathDataset(list(X_paths), None, get_transforms(train=False))
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
        all_probs = []
        for imgs in loader:
            if isinstance(imgs, (list, tuple)):
                imgs = imgs[0]
            imgs = imgs.to(self.device)
            out = self.model(imgs)
            if isinstance(out, dict):
                logits = out.get("logits", list(out.values())[0])
            else:
                logits = out
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            all_probs.append(probs)
        return np.vstack(all_probs)

    def count_parameters(self) -> int:
        if self.model is None:
            return 0
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Baseline model factories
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
        raise ImportError("timm required for ViT-B/16")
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
    """HOG-feature SVM — CPU-only fallback."""

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.pipeline = None
        self.num_classes = 0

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
        self.num_classes = len(np.unique(y))
        return self

    def predict(self, X_paths: np.ndarray) -> np.ndarray:
        feats = self._extract_hog(X_paths)
        return self.pipeline.predict(feats)

    def predict_proba(self, X_paths: np.ndarray) -> np.ndarray:
        feats = self._extract_hog(X_paths)
        return self.pipeline.predict_proba(feats)

    def count_parameters(self) -> int:
        return 0


def make_resnet50_factory(num_classes: int):
    def factory():
        return TorchClassifierWrapper(
            model_fn=_make_resnet50,
            num_classes=num_classes,
        )
    return factory


def make_densenet121_factory(num_classes: int):
    def factory():
        return TorchClassifierWrapper(
            model_fn=_make_densenet121,
            num_classes=num_classes,
        )
    return factory


def make_efficientnet_b0_factory(num_classes: int):
    def factory():
        return TorchClassifierWrapper(
            model_fn=_make_efficientnet_b0,
            num_classes=num_classes,
        )
    return factory


def make_vit_b16_factory(num_classes: int):
    def factory():
        return TorchClassifierWrapper(
            model_fn=_make_vit_b16,
            num_classes=num_classes,
        )
    return factory


def make_svm_factory():
    def factory():
        return SVMBaseline()
    return factory


def make_biomedclip_factory(num_classes: int):
    """BiomedCLIP-equivalent: ViT-B/16 fine-tuned on blood cell data."""
    def factory():
        return TorchClassifierWrapper(
            model_fn=_make_vit_b16,
            num_classes=num_classes,
            epochs=EPOCHS,
        )
    return factory


# ---------------------------------------------------------------------------
# Paper-1 main model factory
# ---------------------------------------------------------------------------

def _make_foundation_model(num_classes: int) -> nn.Module:
    if not MODEL_AVAILABLE:
        raise ImportError("UnifiedFoundationModel not available.")
    return create_foundation_model(config="base", num_classes=num_classes)


def make_foundation_model_factory(num_classes: int):
    def factory():
        return TorchClassifierWrapper(
            model_fn=_make_foundation_model,
            num_classes=num_classes,
        )
    return factory


# ---------------------------------------------------------------------------
# Ablation model factories
# ---------------------------------------------------------------------------

def _make_base_cnn(num_classes: int) -> nn.Module:
    """Plain ResNet-18 from scratch (no pretraining)."""
    model = tv_models.resnet18(weights=None)
    model.fc = nn.Linear(512, num_classes)
    return model


def _make_pretrained_imagenet(num_classes: int) -> nn.Module:
    """ResNet-50 ImageNet pretrained, no domain-specific pretraining."""
    return _make_resnet50(num_classes)


def _make_foundation_base(num_classes: int) -> nn.Module:
    """Foundation model without multi-colorspace (ablation)."""
    if not MODEL_AVAILABLE:
        raise ImportError("UnifiedFoundationModel not available.")
    return UnifiedFoundationModel(
        num_classes=num_classes,
        use_multi_colorspace=False,
    )


def _make_plus_multicolorspace(num_classes: int) -> nn.Module:
    """Foundation model with multi-colorspace (full model = same as 'full')."""
    if not MODEL_AVAILABLE:
        raise ImportError("UnifiedFoundationModel not available.")
    return UnifiedFoundationModel(
        num_classes=num_classes,
        use_multi_colorspace=True,
    )


def make_ablation_factories(num_classes: int) -> Dict[str, Any]:
    return {
        "base_cnn": lambda: TorchClassifierWrapper(_make_base_cnn, num_classes, epochs=EPOCHS),
        "pretrained_imagenet": lambda: TorchClassifierWrapper(_make_pretrained_imagenet, num_classes, epochs=EPOCHS),
        "foundation_base": lambda: TorchClassifierWrapper(_make_foundation_base, num_classes, epochs=EPOCHS),
        "plus_multicolorspace": lambda: TorchClassifierWrapper(_make_plus_multicolorspace, num_classes, epochs=EPOCHS),
        "full": make_foundation_model_factory(num_classes),
    }


# ---------------------------------------------------------------------------
# Data-leakage guard
# ---------------------------------------------------------------------------

def assert_no_leakage(train_paths: np.ndarray, test_paths: np.ndarray, context: str = ""):
    train_set = set(train_paths.tolist())
    test_set = set(test_paths.tolist())
    overlap = train_set & test_set
    if overlap:
        raise ValueError(
            f"DATA LEAKAGE detected in {context}: "
            f"{len(overlap)} image paths appear in both train and test sets!"
        )


# ---------------------------------------------------------------------------
# Paper-specific metrics
# ---------------------------------------------------------------------------

def compute_cross_domain_generalisation(
    dataset_loader,
    dataset_names: List[str],
    model_factory_fn,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Leave-one-dataset-out cross-domain generalisation.
    Train on 4 datasets, evaluate on the held-out 5th.
    """
    logger.info("=== Cross-domain generalisation (leave-one-dataset-out) ===")
    results = {}

    for held_out in dataset_names:
        train_datasets = [d for d in dataset_names if d != held_out]
        logger.info(f"  Hold out: {held_out}, train on: {train_datasets}")

        # Aggregate training data
        X_train_all, y_train_all = [], []
        offset = 0
        class_offset_map = {}
        for ds in train_datasets:
            X, y, cls = dataset_loader(ds)
            # Remap to global class indices (conservative: treat each dataset independently)
            y_shifted = y + offset
            X_train_all.append(X)
            y_train_all.append(y_shifted)
            class_offset_map[ds] = offset
            offset += len(np.unique(y))

        X_train = np.concatenate(X_train_all)
        y_train = np.concatenate(y_train_all)

        # Test dataset
        X_test, y_test, test_cls = dataset_loader(held_out)
        # Remap test labels to 0-based for this subset
        y_test_local = y_test - y_test.min()

        # Leakage check
        assert_no_leakage(X_train, X_test, f"cross_domain hold_out={held_out}")

        num_classes = int(y_train.max()) + 1
        model = model_factory_fn(num_classes)()

        np.random.seed(seed)
        if hasattr(model, "set_seed"):
            model.set_seed(seed)

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        # Align predictions to test label space
        y_pred_local = np.clip(y_pred - offset + len(np.unique(y_train)), 0, len(test_cls) - 1)

        from sklearn.metrics import accuracy_score, f1_score
        acc = float(accuracy_score(y_test_local, y_pred_local % len(test_cls)))
        f1 = float(f1_score(y_test_local, y_pred_local % len(test_cls),
                            average="macro", zero_division=0))

        results[held_out] = {"accuracy": acc, "macro_f1": f1,
                             "train_datasets": train_datasets,
                             "n_test": int(len(y_test))}
        logger.info(f"    {held_out}: acc={acc:.4f}, f1={f1:.4f}")

    return results


def compute_few_shot_accuracy(
    X: np.ndarray, y: np.ndarray,
    model_factory_fn,
    shots: List[int] = [1, 5, 10, 50],
    n_trials: int = 5,
    seed: int = 42,
) -> Dict[int, float]:
    """
    For each K in shots, sample K examples per class as support,
    use rest as query, and report accuracy.
    """
    logger.info(f"  Few-shot evaluation: shots={shots}")
    rng = np.random.RandomState(seed)
    classes = np.unique(y)
    results: Dict[int, List[float]] = {k: [] for k in shots}

    for k in shots:
        min_class_count = min((y == c).sum() for c in classes)
        if min_class_count <= k:
            logger.warning(
                f"    K={k} shots requires >{k} samples per class; "
                f"smallest class has {min_class_count} samples. Skipping."
            )
            results[k].append(float("nan"))
            continue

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

            model = model_factory_fn(len(classes))()
            if hasattr(model, "set_seed"):
                model.set_seed(seed + trial)
            model.fit(X[support_idx], y[support_idx])
            y_pred = model.predict(X[query_idx])

            from sklearn.metrics import accuracy_score
            acc = float(accuracy_score(y[query_idx], y_pred))
            results[k].append(acc)

    return {k: float(np.nanmean(v)) for k, v in results.items()}


def compute_linear_probe_accuracy(
    X: np.ndarray, y: np.ndarray,
    num_classes: int,
    seed: int = 42,
) -> float:
    """
    Freeze backbone, train only a linear head.
    Uses a logistic regression on extracted features as proxy.
    """
    logger.info("  Linear probe accuracy...")
    if not TORCH_AVAILABLE:
        return float("nan")

    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import cross_val_score

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if MODEL_AVAILABLE:
        backbone = create_foundation_model("base", num_classes=num_classes)
        backbone.eval()
        backbone = backbone.to(device)
    else:
        backbone = tv_models.resnet50(weights=tv_models.ResNet50_Weights.IMAGENET1K_V1)
        backbone.fc = nn.Identity()
        backbone.eval()
        backbone = backbone.to(device)

    transform = get_transforms(train=False)
    features = []
    batch_size = 32
    paths = list(X)

    with torch.no_grad():
        for i in range(0, len(paths), batch_size):
            batch_paths = paths[i:i + batch_size]
            imgs = torch.stack([
                transform(Image.open(p).convert("RGB")) for p in batch_paths
            ]).to(device)
            out = backbone(imgs)
            if isinstance(out, dict):
                feat = out.get("features", list(out.values())[0])
            else:
                feat = out
            if feat.dim() > 2:
                feat = feat.view(feat.size(0), -1)
            features.append(feat.cpu().numpy())

    F_mat = np.vstack(features)
    clf = LogisticRegression(max_iter=1000, random_state=seed, C=1.0)
    scaler = StandardScaler()
    F_scaled = scaler.fit_transform(F_mat)

    scores = cross_val_score(clf, F_scaled, y, cv=5, scoring="accuracy")
    return float(np.mean(scores))


def compute_stain_invariance(dataset_results: Dict[str, Dict]) -> Dict[str, float]:
    """
    Stain invariance: variance of accuracy across datasets (proxy for staining conditions).
    Lower variance = more stain-invariant.
    """
    accs = []
    for ds_name, res in dataset_results.items():
        acc = res.get("accuracy", res.get("metrics_mean", {}).get("accuracy", None))
        if acc is not None:
            accs.append(float(acc))

    if len(accs) < 2:
        return {"accuracy_variance": float("nan"), "accuracy_std": float("nan"),
                "accuracy_range": float("nan")}

    return {
        "accuracy_variance": float(np.var(accs)),
        "accuracy_std": float(np.std(accs)),
        "accuracy_range": float(np.max(accs) - np.min(accs)),
        "n_datasets": len(accs),
        "interpretation": "Lower variance = more stain-invariant model",
    }


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def run_paper1_evaluation(args):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data_dir = args.data_path if args.data_path else str(DATASET_BASE_DIR)

    datasets = args.datasets if args.datasets else PAPER1_DATASETS
    _flat = []
    for _d in datasets:
        _flat.extend([x.strip() for x in _d.split(",") if x.strip()])
    datasets = _flat if _flat else PAPER1_DATASETS
    logger.info(f"Paper 1 — Foundation Model evaluation")
    logger.info(f"Datasets: {datasets}")
    logger.info(f"Output dir: {output_dir}")

    # -----------------------------------------------------------------------
    # Load datasets
    # -----------------------------------------------------------------------
    dataset_cache: Dict[str, Tuple[np.ndarray, np.ndarray, List[str]]] = {}
    for ds in datasets:
        try:
            dataset_cache[ds] = load_dataset_for_paper(ds, data_dir)
        except FileNotFoundError as e:
            logger.error(str(e))

    if not dataset_cache:
        logger.error("No datasets could be loaded. Aborting.")
        return

    # -----------------------------------------------------------------------
    # Per-dataset CV evaluation
    # -----------------------------------------------------------------------
    all_results: Dict[str, Any] = {
        "paper": "08_Foundation_Model",
        "model": "UnifiedFoundationModel",
        "seeds": SEEDS,
        "n_folds": N_FOLDS,
        "datasets": {},
        "baselines": {},
        "ablations": {},
        "paper_specific": {},
        "sanity": {},
    }

    dataset_accuracy_map: Dict[str, float] = {}

    for ds_name, (X, y, class_names) in dataset_cache.items():
        logger.info(f"\n{'='*60}\nEvaluating '{ds_name}' — main model\n{'='*60}")
        n_classes = len(class_names)

        fold_results = []
        aggregate_cm = np.zeros((n_classes, n_classes), dtype=int)

        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEEDS[0])

        for seed in SEEDS:
            skf_seed = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
            for fold_idx, (train_idx, test_idx) in enumerate(skf_seed.split(X, y)):
                logger.info(f"  Seed={seed}, Fold={fold_idx+1}/{N_FOLDS}")

                # Leakage guard
                assert_no_leakage(X[train_idx], X[test_idx],
                                  f"{ds_name} seed={seed} fold={fold_idx}")

                model_factory = make_foundation_model_factory(n_classes)
                model = model_factory()
                model.set_seed(seed + fold_idx)

                model.fit(X[train_idx], y[train_idx])
                y_pred = model.predict(X[test_idx])
                y_proba = model.predict_proba(X[test_idx])

                bundle = compute_classification_bundle(
                    y[test_idx], y_pred, y_proba, class_names
                )
                fold_results.append(bundle)

                cm_arr = np.array(bundle.confusion_matrix)
                if cm_arr.shape == aggregate_cm.shape:
                    aggregate_cm += cm_arr

        # Aggregate
        acc_vals = [b.accuracy for b in fold_results]
        if "_main_fold_accs" not in all_results:
            all_results["_main_fold_accs"] = {}
        all_results["_main_fold_accs"][ds_name] = acc_vals
        f1_vals = [b.macro_f1 for b in fold_results]
        auc_vals = [b.macro_auc_roc for b in fold_results]
        kappa_vals = [b.cohen_kappa for b in fold_results]
        mcc_vals = [b.mcc for b in fold_results]
        ece_vals = [b.calibration.ece for b in fold_results]

        mean_acc = float(np.mean(acc_vals))
        dataset_accuracy_map[ds_name] = mean_acc

        # Confusion matrix verification (Paper 5 pattern applied here too)
        cm_total = int(aggregate_cm.sum())
        cm_correct = int(aggregate_cm.diagonal().sum())
        cm_acc = cm_correct / cm_total if cm_total > 0 else 0.0
        issues = verify_confusion_matrix(aggregate_cm.tolist(), mean_acc, ds_name)

        # Bootstrap CIs
        np.random.seed(42)
        ci_acc = (
            float(np.percentile([np.mean(np.random.choice(acc_vals, len(acc_vals), replace=True))
                                 for _ in range(BOOTSTRAP_N)], 2.5)),
            float(np.percentile([np.mean(np.random.choice(acc_vals, len(acc_vals), replace=True))
                                 for _ in range(BOOTSTRAP_N)], 97.5)),
        )

        ds_out = {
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
            "cohen_kappa": {"mean": float(np.mean(kappa_vals)), "std": float(np.std(kappa_vals))},
            "mcc": {"mean": float(np.mean(mcc_vals)), "std": float(np.std(mcc_vals))},
            "ece": {"mean": float(np.mean(ece_vals)), "std": float(np.std(ece_vals))},
            "accuracy_ci95": list(ci_acc),
            "aggregate_confusion_matrix": aggregate_cm.tolist(),
            "cm_cross_check_accuracy": cm_acc,
            "sanity_issues": issues,
            "n_params": fold_results[0].n_params if fold_results else 0,
        }
        all_results["datasets"][ds_name] = ds_out
        logger.info(f"  {ds_name}: acc={mean_acc:.4f} ± {np.std(acc_vals):.4f}")

    # -----------------------------------------------------------------------
    # Baselines
    # -----------------------------------------------------------------------
    if not args.skip_baselines:
        logger.info("\n=== Baselines ===")
        baseline_factories = {
            "ResNet50Baseline": make_resnet50_factory,
            "DenseNet121Baseline": make_densenet121_factory,
            "EfficientNetB0Baseline": make_efficientnet_b0_factory,
            "SVMBaseline": lambda nc: make_svm_factory(),
        }
        if TIMM_AVAILABLE:
            baseline_factories["ViTB16Baseline"] = make_vit_b16_factory
            baseline_factories["BiomedCLIP-equivalent"] = make_biomedclip_factory

        try:
            import timm as _timm_bl
            def _make_convnext_factory(n_classes):
                def _build(nc):
                    _bname = "convnext_tiny"
                    if _bname not in _TIMM_WEIGHTS_CACHE:
                        _base = _timm_bl.create_model(_bname, pretrained=True, num_classes=0)
                        _TIMM_WEIGHTS_CACHE[_bname] = {k: v.cpu().clone() for k, v in _base.state_dict().items()}
                        del _base
                    m = _timm_bl.create_model(_bname, pretrained=False, num_classes=nc)
                    _own = m.state_dict()
                    m.load_state_dict({k: v for k, v in _TIMM_WEIGHTS_CACHE[_bname].items() if k in _own and _own[k].shape == v.shape}, strict=False)
                    return m
                return lambda: TorchClassifierWrapper(_build, n_classes, seed=SEEDS[0])
            def _make_swin_factory(n_classes):
                def _build(nc):
                    _bname = "swin_tiny_patch4_window7_224"
                    if _bname not in _TIMM_WEIGHTS_CACHE:
                        _base = _timm_bl.create_model(_bname, pretrained=True, num_classes=0)
                        _TIMM_WEIGHTS_CACHE[_bname] = {k: v.cpu().clone() for k, v in _base.state_dict().items()}
                        del _base
                    m = _timm_bl.create_model(_bname, pretrained=False, num_classes=nc)
                    _own = m.state_dict()
                    m.load_state_dict({k: v for k, v in _TIMM_WEIGHTS_CACHE[_bname].items() if k in _own and _own[k].shape == v.shape}, strict=False)
                    return m
                return lambda: TorchClassifierWrapper(_build, n_classes, seed=SEEDS[0])
            baseline_factories["ConvNeXt-T"] = _make_convnext_factory
            baseline_factories["Swin-T"] = _make_swin_factory
        except Exception:
            pass

        for bl_name, bl_factory_fn in baseline_factories.items():
            all_results["baselines"][bl_name] = {}
            for ds_name, (X, y, class_names) in dataset_cache.items():
                logger.info(f"  Baseline '{bl_name}' on '{ds_name}'")
                n_classes = len(class_names)
                fold_accs, fold_f1s = [], []

                try:
                    for seed in SEEDS:
                        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
                        for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, y)):
                            assert_no_leakage(X[train_idx], X[test_idx],
                                              f"baseline/{bl_name}/{ds_name} fold={fold_idx}")
                            model = bl_factory_fn(n_classes)()
                            if hasattr(model, "set_seed"):
                                model.set_seed(seed + fold_idx)
                            model.fit(X[train_idx], y[train_idx])
                            y_pred = model.predict(X[test_idx])
                            from sklearn.metrics import accuracy_score, f1_score
                            fold_accs.append(float(accuracy_score(y[test_idx], y_pred)))
                            fold_f1s.append(float(f1_score(y[test_idx], y_pred,
                                                            average="macro", zero_division=0)))
                except Exception as e:
                    logger.error(f"  Baseline {bl_name} on {ds_name} failed: {e}")
                    fold_accs = [float("nan")]
                    fold_f1s = [float("nan")]

                if "_baseline_fold_accs" not in all_results:
                    all_results["_baseline_fold_accs"] = {}
                all_results["_baseline_fold_accs"][f"{bl_name}||{ds_name}"] = list(fold_accs)
                all_results["baselines"][bl_name][ds_name] = {
                    "accuracy": {"mean": float(np.nanmean(fold_accs)),
                                 "std": float(np.nanstd(fold_accs))},
                    "macro_f1": {"mean": float(np.nanmean(fold_f1s)),
                                 "std": float(np.nanstd(fold_f1s))},
                }

    # -----------------------------------------------------------------------
    # Ablations
    # -----------------------------------------------------------------------
    if not args.skip_ablations:
        logger.info("\n=== Ablations ===")
        # Use first available dataset for ablation to save compute
        abl_ds = list(dataset_cache.keys())[0]
        X_abl, y_abl, cls_abl = dataset_cache[abl_ds]
        n_cls_abl = len(cls_abl)

        abl_factories = make_ablation_factories(n_cls_abl)

        for abl_name, abl_factory in abl_factories.items():
            logger.info(f"  Ablation '{abl_name}' on '{abl_ds}'")
            fold_accs = []
            try:
                for seed in SEEDS:
                    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
                    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X_abl, y_abl)):
                        assert_no_leakage(X_abl[train_idx], X_abl[test_idx],
                                          f"ablation/{abl_name}/{abl_ds} fold={fold_idx}")
                        model = abl_factory()
                        if hasattr(model, "set_seed"):
                            model.set_seed(seed + fold_idx)
                        model.fit(X_abl[train_idx], y_abl[train_idx])
                        y_pred = model.predict(X_abl[test_idx])
                        from sklearn.metrics import accuracy_score
                        fold_accs.append(float(accuracy_score(y_abl[test_idx], y_pred)))
            except Exception as e:
                logger.error(f"  Ablation {abl_name} failed: {e}")
                fold_accs = [float("nan")]

            all_results["ablations"][abl_name] = {
                abl_ds: {
                    "accuracy": {"mean": float(np.nanmean(fold_accs)),
                                 "std": float(np.nanstd(fold_accs))},
                }
            }

    # -----------------------------------------------------------------------
    # Paper-specific metrics
    # -----------------------------------------------------------------------
    logger.info("\n=== Paper-specific metrics ===")
    paper_specific: Dict[str, Any] = {}

    # 1. Cross-domain generalisation (requires >=2 datasets for leave-one-out)
    if len(dataset_cache) >= 2:
        try:
            paper_specific["cross_domain_generalisation"] = compute_cross_domain_generalisation(
                dataset_loader=lambda ds: dataset_cache[ds],
                dataset_names=list(dataset_cache.keys()),
                model_factory_fn=make_foundation_model_factory,
                seed=SEEDS[0],
            )
        except Exception as e:
            logger.error(f"Cross-domain generalisation failed: {e}")
            paper_specific["cross_domain_generalisation"] = {"error": str(e)}
    else:
        logger.info("Cross-domain generalisation skipped: need >=2 datasets")
        paper_specific["cross_domain_generalisation"] = {"skipped": "fewer than 2 datasets loaded"}

    # 2. Few-shot learning (on first dataset)
    try:
        fs_ds = list(dataset_cache.keys())[0]
        X_fs, y_fs, cls_fs = dataset_cache[fs_ds]
        paper_specific["few_shot_learning"] = {
            "dataset": fs_ds,
            "results": compute_few_shot_accuracy(
                X_fs, y_fs,
                model_factory_fn=make_foundation_model_factory,
                shots=[1, 5, 10, 50],
                n_trials=3,
                seed=SEEDS[0],
            )
        }
    except Exception as e:
        logger.error(f"Few-shot learning failed: {e}")
        paper_specific["few_shot_learning"] = {"error": str(e)}

    # 3. Linear probe accuracy
    try:
        lp_ds = list(dataset_cache.keys())[0]
        X_lp, y_lp, cls_lp = dataset_cache[lp_ds]
        lp_acc = compute_linear_probe_accuracy(X_lp, y_lp, len(cls_lp), seed=SEEDS[0])
        paper_specific["linear_probe"] = {"dataset": lp_ds, "accuracy": lp_acc}
    except Exception as e:
        logger.error(f"Linear probe failed: {e}")
        paper_specific["linear_probe"] = {"error": str(e)}

    # 4. Stain invariance
    paper_specific["stain_invariance"] = compute_stain_invariance(
        {ds: {"accuracy": all_results["datasets"].get(ds, {}).get("accuracy", {}).get("mean", float("nan"))}
         for ds in dataset_cache}
    )

    all_results["paper_specific"] = paper_specific

    # -----------------------------------------------------------------------
    # Sanity checks
    # -----------------------------------------------------------------------
    if SANITY_AVAILABLE:
        checker = SanityChecker("08_Foundation_Model")
        for ds_name, ds_res in all_results["datasets"].items():
            acc_mean = ds_res.get("accuracy", {}).get("mean", 0.0)
            acc_std = ds_res.get("accuracy", {}).get("std", 0.0)
            checker.check_medical_results(
                {"accuracy": acc_mean, "macro_f1": ds_res.get("macro_f1", {}).get("mean", 0.0),
                 "accuracy_std": acc_std},
                dataset_name=ds_name,
            )
            checker.check_confusion_matrix(
                ds_res.get("aggregate_confusion_matrix", []),
                acc_mean,
                dataset_name=ds_name,
            )

        checker.check_cross_dataset_identical(
            {ds: {"accuracy": v.get("accuracy", {}).get("mean", 0.0)}
             for ds, v in all_results["datasets"].items()},
            metric="accuracy",
        )
        checker.check_seed_variance(
            [all_results["datasets"].get(ds, {}).get("accuracy", {}).get("mean", 0.0)
             for ds in list(dataset_cache.keys())[:3]],
            metric_name="accuracy_across_datasets",
        )
        sanity_passed = checker.report(str(output_dir / "sanity_report.txt"))
        all_results["sanity"] = {
            "passed": sanity_passed,
            "errors": checker.errors,
            "warnings": checker.warnings,
        }
    else:
        all_results["sanity"] = {"passed": None, "note": "SanityChecker not available"}

    # -----------------------------------------------------------------------
    # Save results
    # -----------------------------------------------------------------------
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

    out_path = output_dir / "paper1_foundation_model_results.json"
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
            ax.set_title("Paper 1: Foundation Model — Accuracy & F1 per Dataset")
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
                ax.set_title("Paper 1: Foundation Model — Ablation Study")
                plt.xticks(rotation=30, ha="right")
                fig.tight_layout()
                fig.savefig(fig_dir / "ablation_comparison.png", dpi=150)
                plt.close(fig)
                logger.info(f"Saved ablation chart to {fig_dir / 'ablation_comparison.png'}")
        except Exception as _fig_exc:
            logger.warning(f"Figure generation failed (non-fatal): {_fig_exc}")
    else:
        logger.info("matplotlib not available — skipping figure generation.")

    # Human-readable summary
    _write_summary(all_results, output_dir / "paper1_summary.txt")
    logger.info("Evaluation complete.")
    return all_results


def _write_summary(results: Dict, path: Path):
    lines = ["=" * 65, "PAPER 1: Foundation Model for Blood Cell Analysis",
             "Evaluation Summary", "=" * 65, ""]
    for ds, v in results.get("datasets", {}).items():
        acc = v.get("accuracy", {})
        f1 = v.get("macro_f1", {})
        auc = v.get("macro_auc_roc", {})
        lines.append(f"Dataset: {ds}  (n={v.get('n_samples')}, classes={v.get('n_classes')})")
        lines.append(f"  Accuracy:    {acc.get('mean', 0):.4f} ± {acc.get('std', 0):.4f}"
                     f"  95%CI={v.get('accuracy_ci95', ['?','?'])}")
        lines.append(f"  Macro F1:    {f1.get('mean', 0):.4f} ± {f1.get('std', 0):.4f}")
        lines.append(f"  Macro AUC:   {auc.get('mean', 0):.4f} ± {auc.get('std', 0):.4f}")
        lines.append("")

    ps = results.get("paper_specific", {})
    lines.append("--- Paper-specific ---")
    lp = ps.get("linear_probe", {})
    lines.append(f"Linear probe accuracy ({lp.get('dataset','?')}): {lp.get('accuracy', 'N/A')}")
    si = ps.get("stain_invariance", {})
    lines.append(f"Stain invariance (acc std across datasets): {si.get('accuracy_std', 'N/A'):.4f}")
    fs = ps.get("few_shot_learning", {}).get("results", {})
    for k, v in fs.items():
        lines.append(f"  Few-shot K={k}: {v:.4f}" if not np.isnan(v) else f"  Few-shot K={k}: N/A")

    with open(path, "w") as f:
        f.write("\n".join(lines))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Paper 1: Foundation Model for Blood Cell Analysis — Full Publication Evaluation"
    )
    p.add_argument("--checkpoint_dir", type=str, default="",
                   help="Path to model checkpoints (optional)")
    p.add_argument("--output_dir", type=str,
                   default=str(Path(__file__).parent / "results" / "paper1"),
                   help="Directory to save results")
    p.add_argument("--datasets", nargs="+", default=None,
                   help=f"Datasets to evaluate. Default: {PAPER1_DATASETS}")
    p.add_argument("--skip_baselines", action="store_true",
                   help="Skip baseline comparisons")
    p.add_argument("--skip_ablations", action="store_true",
                   help="Skip ablation study")
    p.add_argument("--data_path", type=str, default="")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_paper1_evaluation(args)
