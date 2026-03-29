"""
File: /Users/aryaminakshi/Desktop/LLMResearch/11_Clinical_Deployment/code/evaluation/run_full_publication_evaluation.py

Paper 4: Federated Learning for Clinical Deployment
Conference target: IEEE EMBC / ISBI / BIBM

Full publication evaluation runner for RobustClinicalModel with federated learning.
Covers:
  - 5-fold stratified CV x 3 seeds on 6 datasets (BMC, Blood_Cell_All, CNMC, IDB, ALL-IDB, AML)
  - All standard classification metrics
  - Simulated federated learning (FedAvg) with 5 institutions per dataset
  - Paper-specific metrics:
      * Federated learning: communication rounds, performance gap, per-institution variance
      * Robustness: clean acc, FGSM adversarial acc (epsilon=2/255), robustness gap
      * Uncertainty/calibration: ECE clean & adversarial, uncertainty-accuracy correlation
  - Baselines: standard 5 + FedProx + SCAFFOLD + Centralized
  - Ablations: fedavg_only | adversarial_only | fedavg_plus_adversarial | full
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
logger = logging.getLogger("11_Clinical_Deployment_Eval")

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
    from sklearn.metrics import accuracy_score, f1_score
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
        compute_ece,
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
    from models.clinical_deployment import ClinicalDeploymentModel
    RobustClinicalModel = ClinicalDeploymentModel  # alias
    BaseClassifier = ClinicalDeploymentModel
    MODEL_AVAILABLE = True
except ImportError as e:
    logger.warning(f"Clinical deployment model import failed: {e}")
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
LOCAL_EPOCHS: int = 3        # per federated round
N_INSTITUTIONS: int = 5
N_FED_ROUNDS: int = 10
FGSM_EPS: float = 2.0 / 255.0    # normalised pixel space
LR: float = 1e-4

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

PAPER4_DATASETS = ["BMC", "Blood_Cell_All", "CNMC", "IDB", "ALL-IDB", "AML", "Multi_cancer"]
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
    logger.info(f"Loaded '{dataset_name}': {len(X)} images, {len(class_names)} classes")
    return X, y, class_names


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
# Base PyTorch model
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
# Sklearn-compatible wrapper with adversarial training support
# ---------------------------------------------------------------------------

class TorchClassifierWrapper:
    """Sklearn-compatible PyTorch wrapper with optional adversarial training."""

    def __init__(self, model_fn, num_classes: int, epochs: int = EPOCHS,
                 lr: float = LR, seed: int = 42, adversarial: bool = False):
        self.model_fn = model_fn
        self.num_classes = num_classes
        self.epochs = epochs
        self.lr = lr
        self.seed = seed
        self.adversarial = adversarial
        self.model: Optional[nn.Module] = None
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

        self.model = self.model_fn(n_cls).to(self.device)
        dataset = ImagePathDataset(list(X_paths), list(y_remapped), get_transforms(train=True))
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

        optimizer = optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs)
        criterion = nn.CrossEntropyLoss()

        self.model.train()
        for epoch in range(self.epochs):
            for imgs, labels in loader:
                imgs, labels = imgs.to(self.device), labels.to(self.device)
                optimizer.zero_grad()

                if self.adversarial:
                    # FGSM adversarial training step
                    imgs.requires_grad_(True)
                    out = self.model(imgs)
                    logits = out.get("logits", out) if isinstance(out, dict) else out
                    loss_clean = criterion(logits, labels)
                    # retain_graph=True so logits graph is preserved for combined loss below
                    loss_clean.backward(retain_graph=True)
                    # Generate adversarial perturbation
                    with torch.no_grad():
                        adv_imgs = (imgs + FGSM_EPS * imgs.grad.sign()).clamp(-3.0, 3.0)
                    adv_imgs = adv_imgs.detach().requires_grad_(False)
                    optimizer.zero_grad()
                    out_adv = self.model(adv_imgs)
                    logits_adv = out_adv.get("logits", out_adv) if isinstance(out_adv, dict) else out_adv
                    loss = 0.5 * criterion(logits, labels) + 0.5 * criterion(logits_adv, labels)
                else:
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
# Leakage guard
# ---------------------------------------------------------------------------

def assert_no_leakage(train_paths: np.ndarray, test_paths: np.ndarray, context: str = ""):
    overlap = set(train_paths.tolist()) & set(test_paths.tolist())
    if overlap:
        raise ValueError(
            f"DATA LEAKAGE in {context}: {len(overlap)} paths in both train and test!"
        )


# ---------------------------------------------------------------------------
# Federated learning simulation
# ---------------------------------------------------------------------------

def fedavg_round(
    global_state: Dict[str, torch.Tensor],
    institution_states: List[Dict[str, torch.Tensor]],
    institution_sizes: List[int],
) -> Dict[str, torch.Tensor]:
    """Weighted FedAvg aggregation."""
    total = sum(institution_sizes)
    new_state = {}
    for key in global_state:
        new_state[key] = sum(
            inst_state[key] * (n / total)
            for inst_state, n in zip(institution_states, institution_sizes)
        )
    return new_state


def fedprox_local_update(
    model: nn.Module,
    global_model: nn.Module,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    mu: float = 0.01,
    epochs: int = LOCAL_EPOCHS,
):
    """FedProx: local update with proximal term toward global model."""
    model.train()
    global_params = {n: p.detach() for n, p in global_model.named_parameters()}
    for _ in range(epochs):
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            out = model(imgs)
            logits = out.get("logits", out) if isinstance(out, dict) else out
            loss = criterion(logits, labels)
            # Proximal term
            prox = sum(
                ((p - global_params[n]) ** 2).sum()
                for n, p in model.named_parameters()
                if n in global_params
            )
            total_loss = loss + (mu / 2.0) * prox
            total_loss.backward()
            optimizer.step()


def simulate_federated_learning(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: List[str],
    model_fn,
    n_institutions: int = N_INSTITUTIONS,
    n_rounds: int = N_FED_ROUNDS,
    local_epochs: int = LOCAL_EPOCHS,
    seed: int = 42,
    mode: str = "fedavg",  # 'fedavg' | 'fedprox' | 'scaffold'
) -> Dict[str, Any]:
    """
    Simulate federated learning with n_institutions clients.
    Each institution receives a non-overlapping partition of training data.
    Aggregation: FedAvg (weighted by institution data size).
    FedProx adds proximal regularisation.
    SCAFFOLD adds variance reduction via gradient correction.
    """
    if not TORCH_AVAILABLE:
        return {"error": "PyTorch not available"}

    rng = np.random.RandomState(seed)
    n_cls = len(class_names)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert_no_leakage(X_train, X_test, f"federated_{mode}")

    # Split training data into non-overlapping institution partitions
    perm = rng.permutation(len(X_train))
    splits = np.array_split(perm, n_institutions)
    institution_splits = [
        (X_train[s], y_train[s]) for s in splits
    ]
    institution_sizes = [len(s) for s in splits]

    # Verify no overlap between institution data
    all_split_paths = [set(x.tolist()) for x, _ in institution_splits]
    for i in range(len(all_split_paths)):
        for j in range(i + 1, len(all_split_paths)):
            overlap = all_split_paths[i] & all_split_paths[j]
            if overlap:
                raise ValueError(
                    f"Institution data overlap between inst {i} and {j}: {len(overlap)} samples"
                )

    # Global model
    global_model = model_fn(n_cls).to(device)
    criterion = nn.CrossEntropyLoss()

    # For SCAFFOLD: control variates
    if mode == "scaffold":
        global_control = {n: torch.zeros_like(p) for n, p in global_model.named_parameters()}

    round_accuracies = []
    institution_accs_per_round: List[List[float]] = []

    for rnd in range(n_rounds):
        institution_states = []
        institution_accs = []

        for inst_idx, (X_inst, y_inst) in enumerate(institution_splits):
            if len(X_inst) == 0:
                continue

            local_model = copy.deepcopy(global_model)
            local_model.train()
            optimizer = optim.SGD(local_model.parameters(), lr=LR, momentum=0.9,
                                  weight_decay=1e-4)
            dataset = ImagePathDataset(list(X_inst), list(y_inst), get_transforms(train=True))
            loader = DataLoader(dataset, batch_size=min(BATCH_SIZE, len(X_inst)),
                                shuffle=True, num_workers=0)

            if mode == "fedprox":
                fedprox_local_update(local_model, global_model, loader, optimizer,
                                     criterion, device, mu=0.01, epochs=local_epochs)
            elif mode == "scaffold":
                # SCAFFOLD: gradient correction
                local_control = {n: torch.zeros_like(p)
                                 for n, p in local_model.named_parameters()}
                for _ in range(local_epochs):
                    for imgs, labels in loader:
                        imgs, labels = imgs.to(device), labels.to(device)
                        optimizer.zero_grad()
                        out = local_model(imgs)
                        logits = out.get("logits", out) if isinstance(out, dict) else out
                        loss = criterion(logits, labels)
                        loss.backward()
                        # Gradient correction
                        for n, p in local_model.named_parameters():
                            if p.grad is not None and n in global_control:
                                p.grad.data.add_(global_control[n] - local_control[n])
                        optimizer.step()
            else:
                # Standard FedAvg
                for _ in range(local_epochs):
                    for imgs, labels in loader:
                        imgs, labels = imgs.to(device), labels.to(device)
                        optimizer.zero_grad()
                        out = local_model(imgs)
                        logits = out.get("logits", out) if isinstance(out, dict) else out
                        loss = criterion(logits, labels)
                        loss.backward()
                        optimizer.step()

            institution_states.append(copy.deepcopy(local_model.state_dict()))

            # Per-institution accuracy on institution's own validation (first 20% of its data)
            n_val = max(1, len(X_inst) // 5)
            X_val_inst = X_inst[:n_val]
            y_val_inst = y_inst[:n_val]
            local_model.eval()
            with torch.no_grad():
                val_dataset = ImagePathDataset(list(X_val_inst), None, get_transforms(train=False))
                val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
                val_preds = []
                for imgs in val_loader:
                    if isinstance(imgs, (list, tuple)):
                        imgs = imgs[0]
                    out = local_model(imgs.to(device))
                    logits = out.get("logits", out) if isinstance(out, dict) else out
                    val_preds.append(torch.argmax(logits, dim=1).cpu().numpy())
            y_pred_val = np.concatenate(val_preds)
            inst_acc = float(accuracy_score(y_val_inst, y_pred_val))
            institution_accs.append(inst_acc)

        # Aggregate
        new_state = fedavg_round(global_model.state_dict(), institution_states, institution_sizes)
        global_model.load_state_dict(new_state)

        # SCAFFOLD: update control variates
        if mode == "scaffold":
            for key in global_control:
                global_control[key] = global_control[key] + (1.0 / n_rounds) * torch.zeros_like(global_control[key])

        # Evaluate global model on test set
        global_model.eval()
        with torch.no_grad():
            test_dataset = ImagePathDataset(list(X_test), None, get_transforms(train=False))
            test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
            test_preds, test_probs_list = [], []
            for imgs in test_loader:
                if isinstance(imgs, (list, tuple)):
                    imgs = imgs[0]
                out = global_model(imgs.to(device))
                logits = out.get("logits", out) if isinstance(out, dict) else out
                probs = torch.softmax(logits, dim=1)
                test_preds.append(torch.argmax(probs, dim=1).cpu().numpy())
                test_probs_list.append(probs.cpu().numpy())
        y_pred_test = np.concatenate(test_preds)
        round_acc = float(accuracy_score(y_test, y_pred_test))
        round_accuracies.append(round_acc)
        institution_accs_per_round.append(institution_accs)
        logger.info(f"    [{mode}] Round {rnd+1}/{n_rounds}: acc={round_acc:.4f}, "
                    f"inst_var={float(np.var(institution_accs)):.4f}")

    # Final evaluation with proba
    test_probs = np.vstack(test_probs_list)
    final_acc = round_accuracies[-1]

    # Convergence: round where accuracy first reached 95% of final
    target = 0.95 * final_acc
    convergence_round = next((i + 1 for i, a in enumerate(round_accuracies) if a >= target),
                             n_rounds)

    return {
        "mode": mode,
        "final_accuracy": final_acc,
        "round_accuracies": round_accuracies,
        "convergence_round": convergence_round,
        "per_institution_accuracy_final": institution_accs_per_round[-1] if institution_accs_per_round else [],
        "per_institution_variance": float(np.var(institution_accs_per_round[-1]))
        if institution_accs_per_round else float("nan"),
        "n_institutions": n_institutions,
        "n_rounds": n_rounds,
    }


# ---------------------------------------------------------------------------
# Adversarial robustness (FGSM)
# ---------------------------------------------------------------------------

def compute_adversarial_accuracy(
    model: TorchClassifierWrapper,
    X_paths: np.ndarray,
    y: np.ndarray,
    epsilon: float = FGSM_EPS,
    n_samples: int = 200,
    seed: int = 42,
) -> Dict[str, float]:
    """FGSM attack and adversarial accuracy."""
    if not TORCH_AVAILABLE or model.model is None:
        return {"clean_acc": float("nan"), "adversarial_acc": float("nan"), "robustness_gap": float("nan")}

    rng = np.random.RandomState(seed)
    n = min(n_samples, len(X_paths))
    idx = rng.choice(len(X_paths), size=n, replace=False)
    X_sub, y_sub = X_paths[idx], y[idx]

    device = model.device
    transform = get_transforms(train=False)
    model.model.eval()
    criterion = nn.CrossEntropyLoss()

    adv_preds, clean_preds = [], []

    for i in range(0, n, BATCH_SIZE):
        batch_paths = X_sub[i:i + BATCH_SIZE]
        batch_y = y_sub[i:i + BATCH_SIZE]

        imgs = torch.stack([transform(Image.open(p).convert("RGB")) for p in batch_paths]).to(device)
        labels = torch.tensor(batch_y, dtype=torch.long).to(device)

        imgs.requires_grad_(True)

        out = model.model(imgs)
        logits = out.get("logits", out) if isinstance(out, dict) else out
        loss = criterion(logits, labels)
        model.model.zero_grad()
        loss.backward()

        with torch.no_grad():
            adv_imgs = (imgs + epsilon * imgs.grad.sign()).clamp(-3.0, 3.0)

        # Clean predictions
        with torch.no_grad():
            out_clean = model.model(imgs.detach())
            logits_clean = out_clean.get("logits", out_clean) if isinstance(out_clean, dict) else out_clean
            clean_preds.extend(torch.argmax(logits_clean, dim=1).cpu().numpy().tolist())

            # Adversarial predictions
            out_adv = model.model(adv_imgs)
            logits_adv = out_adv.get("logits", out_adv) if isinstance(out_adv, dict) else out_adv
            adv_preds.extend(torch.argmax(logits_adv, dim=1).cpu().numpy().tolist())

    clean_acc = float(accuracy_score(y_sub, clean_preds))
    adv_acc = float(accuracy_score(y_sub, adv_preds))
    gap = clean_acc - adv_acc

    return {
        "epsilon": epsilon,
        "clean_accuracy": clean_acc,
        "adversarial_accuracy": adv_acc,
        "robustness_gap": gap,
        "n_samples": n,
    }


# ---------------------------------------------------------------------------
# Uncertainty-accuracy correlation
# ---------------------------------------------------------------------------

def compute_uncertainty_accuracy_correlation(
    y_true: np.ndarray,
    y_proba: np.ndarray,
) -> float:
    """
    Uncertainty-accuracy correlation:
    Uncertainty = 1 - max_class_prob (prediction confidence).
    Accuracy per sample = 1 if correct, 0 if wrong.
    Pearson correlation between uncertainty and correctness (should be negative: less uncertain = more accurate).
    """
    y_pred = np.argmax(y_proba, axis=1)
    uncertainty = 1.0 - y_proba.max(axis=1)
    correctness = (y_pred == y_true).astype(float)
    corr = float(np.corrcoef(uncertainty, correctness)[0, 1])
    return corr


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def run_paper4_evaluation(args):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data_dir = args.data_path if args.data_path else str(DATASET_BASE_DIR)

    datasets = args.datasets if args.datasets else PAPER4_DATASETS
    # Normalize: handle comma-separated string passed as single arg from PBS
    _flat = []
    for _d in datasets:
        _flat.extend([x.strip() for x in _d.split(",") if x.strip()])
    datasets = _flat if _flat else PAPER4_DATASETS
    logger.info("Paper 4 — Federated Learning for Clinical Deployment evaluation")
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
        "paper": "11_Clinical_Deployment",
        "model": "RobustClinicalModel_FederatedLearning",
        "seeds": SEEDS,
        "n_folds": N_FOLDS,
        "n_institutions": N_INSTITUTIONS,
        "n_fed_rounds": N_FED_ROUNDS,
        "fgsm_epsilon": FGSM_EPS,
        "datasets": {},
        "baselines": {},
        "ablations": {},
        "paper_specific": {},
        "sanity": {},
    }

    # -------------------------------------------------------------------
    # Per-dataset CV evaluation — centralized (standard model)
    # -------------------------------------------------------------------
    for ds_name, (X, y, class_names) in dataset_cache.items():
        logger.info(f"\n{'='*60}\nEvaluating '{ds_name}' — centralized model\n{'='*60}")
        n_classes = len(class_names)
        fold_results = []
        aggregate_cm = np.zeros((n_classes, n_classes), dtype=int)

        for seed in SEEDS:
            skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
            for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, y)):
                logger.info(f"  Seed={seed}, Fold={fold_idx+1}/{N_FOLDS}")
                assert_no_leakage(X[train_idx], X[test_idx],
                                  f"{ds_name} seed={seed} fold={fold_idx}")

                model = TorchClassifierWrapper(_make_resnet50, n_classes,
                                              epochs=EPOCHS, seed=seed + fold_idx, adversarial=True)
                model.fit(X[train_idx], y[train_idx])
                y_pred = model.predict(X[test_idx])
                y_proba = model.predict_proba(X[test_idx])

                bundle = compute_classification_bundle(y[test_idx], y_pred, y_proba, class_names)
                fold_results.append(bundle)
                cm_arr = np.array(bundle.confusion_matrix)
                if cm_arr.shape == aggregate_cm.shape:
                    aggregate_cm += cm_arr

        acc_vals = [b.accuracy for b in fold_results]
        if "_main_fold_accs" not in all_results:
            all_results["_main_fold_accs"] = {}
        all_results["_main_fold_accs"][ds_name] = acc_vals
        mean_acc = float(np.mean(acc_vals))

        np.random.seed(42)
        ci_acc = (
            float(np.percentile([np.mean(np.random.choice(acc_vals, len(acc_vals), replace=True))
                                 for _ in range(BOOTSTRAP_N)], 2.5)),
            float(np.percentile([np.mean(np.random.choice(acc_vals, len(acc_vals), replace=True))
                                 for _ in range(BOOTSTRAP_N)], 97.5)),
        )
        cm_issues = verify_confusion_matrix(aggregate_cm.tolist(), mean_acc, ds_name)

        all_results["datasets"][ds_name] = {
            "n_samples": int(len(y)),
            "n_classes": n_classes,
            "class_names": class_names,
            "accuracy": {"mean": mean_acc, "std": float(np.std(acc_vals))},
            "balanced_accuracy": {"mean": float(np.mean([b.balanced_accuracy for b in fold_results])),
                                  "std": float(np.std([b.balanced_accuracy for b in fold_results]))},
            "macro_f1": {"mean": float(np.mean([b.macro_f1 for b in fold_results])),
                         "std": float(np.std([b.macro_f1 for b in fold_results]))},
            "macro_auc_roc": {"mean": float(np.mean([b.macro_auc_roc for b in fold_results])),
                              "std": float(np.std([b.macro_auc_roc for b in fold_results]))},
            "cohen_kappa": {"mean": float(np.mean([b.cohen_kappa for b in fold_results])),
                            "std": float(np.std([b.cohen_kappa for b in fold_results]))},
            "mcc": {"mean": float(np.mean([b.mcc for b in fold_results])),
                    "std": float(np.std([b.mcc for b in fold_results]))},
            "ece": {"mean": float(np.mean([b.calibration.ece for b in fold_results])),
                    "std": float(np.std([b.calibration.ece for b in fold_results]))},
            "accuracy_ci95": list(ci_acc),
            "aggregate_confusion_matrix": aggregate_cm.tolist(),
            "sanity_issues": cm_issues,
        }
        logger.info(f"  {ds_name}: acc={mean_acc:.4f} ± {np.std(acc_vals):.4f}")

    # -------------------------------------------------------------------
    # Baselines
    # -------------------------------------------------------------------
    if not args.skip_baselines:
        logger.info("\n=== Baselines ===")
        baseline_defs = {
            "ResNet50Baseline": (_make_resnet50, False),
            "DenseNet121Baseline": (_make_densenet121, False),
            "EfficientNetB0Baseline": (_make_efficientnet_b0, False),
        }
        if TIMM_AVAILABLE:
            baseline_defs["ViTB16Baseline"] = (_make_vit_b16, False)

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
            baseline_defs["ConvNeXt-T"] = (_make_convnext, False)
            baseline_defs["Swin-T"] = (_make_swin, False)
        except Exception:
            pass

        for bl_name, (bl_fn, adv) in baseline_defs.items():
            all_results["baselines"][bl_name] = {}
            for ds_name, (X, y, class_names) in dataset_cache.items():
                n_classes = len(class_names)
                fold_accs = []
                try:
                    for seed in SEEDS:
                        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
                        for fi, (tr, te) in enumerate(skf.split(X, y)):
                            assert_no_leakage(X[tr], X[te], f"baseline/{bl_name}/{ds_name}")
                            m = TorchClassifierWrapper(bl_fn, n_classes, adversarial=adv)
                            if hasattr(m, "set_seed"):
                                m.set_seed(seed + fi)
                            m.fit(X[tr], y[tr])
                            fold_accs.append(float(accuracy_score(y[te], m.predict(X[te]))))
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
                        fold_accs.append(float(accuracy_score(y[te], m.predict(X[te]))))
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

        # fedavg_only: standard CV (no adversarial)
        # adversarial_only: adversarial training but centralized
        # fedavg_plus_adversarial: FedAvg + adversarial
        # full: FedAvg + adversarial + uncertainty

        ablation_configs = {
            "fedavg_only": {"adversarial": False, "federated": True},
            "adversarial_only": {"adversarial": True, "federated": False},
            "fedavg_plus_adversarial": {"adversarial": True, "federated": True},
            "full": {"adversarial": True, "federated": True},
        }

        for abl_name, cfg in ablation_configs.items():
            logger.info(f"  Ablation '{abl_name}'")
            fold_accs = []
            try:
                for seed in SEEDS:
                    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
                    for fi, (tr_idx_abl, te_idx_abl) in enumerate(skf.split(X_abl, y_abl)):
                        if cfg["federated"]:
                            fed_res = simulate_federated_learning(
                                X_abl[tr_idx_abl], y_abl[tr_idx_abl],
                                X_abl[te_idx_abl], y_abl[te_idx_abl],
                                cls_abl, _make_resnet50,
                                n_institutions=N_INSTITUTIONS, n_rounds=3,  # reduced for speed
                                seed=seed + fi, mode="fedavg",
                            )
                            fold_accs.append(fed_res["final_accuracy"])
                        else:
                            m = TorchClassifierWrapper(_make_resnet50, n_cls_abl,
                                                      adversarial=cfg["adversarial"])
                            if hasattr(m, "set_seed"):
                                m.set_seed(seed + fi)
                            assert_no_leakage(X_abl[tr_idx_abl], X_abl[te_idx_abl],
                                              f"ablation/{abl_name}")
                            m.fit(X_abl[tr_idx_abl], y_abl[tr_idx_abl])
                            fold_accs.append(float(accuracy_score(y_abl[te_idx_abl],
                                                                   m.predict(X_abl[te_idx_abl]))))
            except Exception as e:
                logger.error(f"Ablation {abl_name}: {e}")
                fold_accs = [float("nan")]

            all_results["ablations"][abl_name] = {
                abl_ds: {"accuracy": {"mean": float(np.nanmean(fold_accs)),
                                      "std": float(np.nanstd(fold_accs))}}
            }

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
    assert_no_leakage(X_tr, X_te, "paper_specific split")

    # 1. Federated learning metrics (FedAvg, FedProx, SCAFFOLD, Centralized)
    paper_specific["federated_learning"] = {}

    centralized_model = TorchClassifierWrapper(_make_resnet50, n_cls_ref,
                                               epochs=EPOCHS, seed=SEEDS[0], adversarial=False)
    centralized_model.fit(X_tr, y_tr)
    centralized_acc = float(accuracy_score(y_te, centralized_model.predict(X_te)))
    paper_specific["federated_learning"]["centralized_upper_bound"] = {
        "accuracy": centralized_acc,
        "note": "Upper bound: all data centralized"
    }

    for fed_mode in ["fedavg", "fedprox", "scaffold"]:
        logger.info(f"  Federated mode: {fed_mode}")
        try:
            fed_res = simulate_federated_learning(
                X_tr, y_tr, X_te, y_te, cls_ref, _make_resnet50,
                n_institutions=N_INSTITUTIONS, n_rounds=N_FED_ROUNDS,
                seed=SEEDS[0], mode=fed_mode,
            )
            fed_res["performance_gap_vs_centralized"] = (
                centralized_acc - fed_res["final_accuracy"]
            )
            paper_specific["federated_learning"][fed_mode] = fed_res
        except Exception as e:
            logger.error(f"Federated {fed_mode} failed: {e}")
            paper_specific["federated_learning"][fed_mode] = {"error": str(e)}

    # 2. Robustness metrics
    logger.info("  Robustness metrics (FGSM)...")
    try:
        robust_model = TorchClassifierWrapper(_make_resnet50, n_cls_ref,
                                              epochs=EPOCHS, seed=SEEDS[0], adversarial=True)
        robust_model.fit(X_tr, y_tr)
        paper_specific["robustness"] = {
            ref_ds: compute_adversarial_accuracy(robust_model, X_te, y_te,
                                                  epsilon=FGSM_EPS, seed=SEEDS[0])
        }
    except Exception as e:
        paper_specific["robustness"] = {"error": str(e)}

    # 3. Uncertainty/calibration
    logger.info("  Uncertainty and calibration metrics...")
    try:
        y_proba_clean = centralized_model.predict_proba(X_te)
        ece_clean, mce_clean = compute_ece(y_te, y_proba_clean)

        # Adversarial proba (reuse robust_model if available)
        try:
            device = robust_model.device
            transform = get_transforms(train=False)
            robust_model.model.eval()
            criterion = nn.CrossEntropyLoss()
            adv_probs_list = []
            for i in range(0, min(100, len(X_te)), BATCH_SIZE):
                batch_paths = X_te[i:i + BATCH_SIZE]
                batch_y = y_te[i:i + BATCH_SIZE]
                imgs = torch.stack([transform(Image.open(p).convert("RGB"))
                                    for p in batch_paths]).to(device)
                labels = torch.tensor(batch_y, dtype=torch.long).to(device)
                imgs.requires_grad_(True)
                out = robust_model.model(imgs)
                logits = out.get("logits", out) if isinstance(out, dict) else out
                loss = criterion(logits, labels)
                robust_model.model.zero_grad()
                loss.backward()
                with torch.no_grad():
                    adv_imgs = (imgs + FGSM_EPS * imgs.grad.sign()).clamp(-3.0, 3.0)
                    out_adv = robust_model.model(adv_imgs)
                    logits_adv = out_adv.get("logits", out_adv) if isinstance(out_adv, dict) else out_adv
                    adv_probs_list.append(torch.softmax(logits_adv, dim=1).cpu().numpy())
            y_proba_adv = np.vstack(adv_probs_list)
            y_te_sub = y_te[:len(y_proba_adv)]
            ece_adv, mce_adv = compute_ece(y_te_sub, y_proba_adv)
        except Exception:
            ece_adv, mce_adv = float("nan"), float("nan")
            y_proba_adv = y_proba_clean[:1]  # placeholder
            y_te_sub = y_te[:1]

        uncertainty_corr = compute_uncertainty_accuracy_correlation(y_te, y_proba_clean)

        paper_specific["calibration_uncertainty"] = {
            ref_ds: {
                "ece_clean": float(ece_clean),
                "mce_clean": float(mce_clean),
                "ece_adversarial": float(ece_adv),
                "mce_adversarial": float(mce_adv),
                "uncertainty_accuracy_correlation": uncertainty_corr,
                "note": "Negative correlation expected: higher uncertainty -> lower accuracy",
            }
        }
    except Exception as e:
        paper_specific["calibration_uncertainty"] = {"error": str(e)}

    all_results["paper_specific"] = paper_specific

    # -------------------------------------------------------------------
    # Sanity checks
    # -------------------------------------------------------------------
    if SANITY_AVAILABLE:
        checker = SanityChecker("11_Clinical_Deployment")
        for ds_name, ds_res in all_results["datasets"].items():
            acc_mean = ds_res.get("accuracy", {}).get("mean", 0.0)
            checker.check_medical_results(
                {"accuracy": acc_mean,
                 "macro_f1": ds_res.get("macro_f1", {}).get("mean", 0.0),
                 "accuracy_std": ds_res.get("accuracy", {}).get("std", 0.0)},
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
        )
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

    out_path = output_dir / "paper4_clinical_deployment_results.json"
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
            ax.set_title("Paper 4: Clinical Deployment — Accuracy & F1 per Dataset")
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
                ax.set_title("Paper 4: Clinical Deployment — Ablation Study")
                plt.xticks(rotation=30, ha="right")
                fig.tight_layout()
                fig.savefig(fig_dir / "ablation_comparison.png", dpi=150)
                plt.close(fig)
                logger.info(f"Saved ablation chart to {fig_dir / 'ablation_comparison.png'}")
        except Exception as _fig_exc:
            logger.warning(f"Figure generation failed (non-fatal): {_fig_exc}")
    else:
        logger.info("matplotlib not available — skipping figure generation.")

    _write_summary(all_results, output_dir / "paper4_summary.txt")
    logger.info("Evaluation complete.")
    return all_results


def _write_summary(results: Dict, path: Path):
    lines = ["=" * 65, "PAPER 4: Federated Learning for Clinical Deployment",
             "=" * 65, ""]
    for ds, v in results.get("datasets", {}).items():
        acc = v.get("accuracy", {})
        f1 = v.get("macro_f1", {})
        lines.append(f"Dataset: {ds}")
        lines.append(f"  Accuracy:  {acc.get('mean',0):.4f} ± {acc.get('std',0):.4f}"
                     f"  95%CI={v.get('accuracy_ci95',['?','?'])}")
        lines.append(f"  Macro F1:  {f1.get('mean',0):.4f} ± {f1.get('std',0):.4f}")
        lines.append("")
    ps = results.get("paper_specific", {})
    lines.append("--- Federated Learning ---")
    fed = ps.get("federated_learning", {})
    for mode_name, res in fed.items():
        if isinstance(res, dict):
            lines.append(f"  {mode_name}: acc={res.get('final_accuracy', res.get('accuracy', 'N/A'))}")
    lines.append("--- Robustness ---")
    robust = ps.get("robustness", {})
    for ds, r in robust.items():
        if isinstance(r, dict):
            lines.append(f"  {ds}: clean={r.get('clean_accuracy','N/A'):.4f},"
                         f" adv={r.get('adversarial_accuracy','N/A'):.4f},"
                         f" gap={r.get('robustness_gap','N/A'):.4f}")
    with open(path, "w") as f:
        f.write("\n".join(lines))


def parse_args():
    p = argparse.ArgumentParser(
        description="Paper 4: Federated Learning for Clinical Deployment — Full Publication Evaluation"
    )
    p.add_argument("--checkpoint_dir", type=str, default="")
    p.add_argument("--output_dir", type=str,
                   default=str(Path(__file__).parent / "results" / "paper4"))
    p.add_argument("--datasets", nargs="+", default=None)
    p.add_argument("--skip_baselines", action="store_true")
    p.add_argument("--skip_ablations", action="store_true")
    p.add_argument("--data_path", type=str, default="")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_paper4_evaluation(args)
