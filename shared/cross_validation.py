"""
Cross-validation utilities for medical imaging data.
Handles medical data specificities like small sample sizes and class imbalance.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from typing import List, Dict, Any, Callable
from sklearn.model_selection import KFold, StratifiedKFold, LeaveOneOut
from collections import defaultdict
import os
import json
from tqdm import tqdm


def k_fold_cross_validation_medical(
    X: List[Any],
    y: List[Any],
    model_factory: Callable,
    k: int = 5,
    random_state: int = 42,
    task_type: str = "classification"  # "classification" or "segmentation"
) -> Dict[str, Any]:
    """
    K-fold cross-validation for medical imaging data.
    
    Args:
        X: List of input data (images, features, etc.)
        y: List of labels or masks
        model_factory: Function that creates a new model instance
        k: Number of folds
        random_state: Random seed
        task_type: Type of task ("classification" or "segmentation")
    
    Returns:
        Dictionary with CV results and statistics
    """
    kf = KFold(n_splits=k, shuffle=True, random_state=random_state)
    fold_results = []
    
    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X)):
        print(f"--- Running Fold {fold_idx + 1}/{k} ---")
        
        # Split data
        X_train = [X[i] for i in train_idx]
        y_train = [y[i] for i in train_idx]
        X_val = [X[i] for i in val_idx]
        y_val = [y[i] for i in val_idx]
        
        # Create and train model
        model = model_factory()
        if hasattr(model, 'train'):
            model.train(X_train, y_train)
        
        # Evaluate
        if task_type == "classification":
            from .medical_metrics import evaluate_classification_metrics
            preds = model.predict(X_val)
            metrics = evaluate_classification_metrics(preds, np.array(y_val))
        else:  # segmentation
            from .medical_metrics import evaluate_segmentation_metrics
            preds = model.predict(X_val)
            metrics = evaluate_segmentation_metrics(preds, y_val)
        
        metrics['fold'] = fold_idx + 1
        fold_results.append(metrics)
    
    # Aggregate statistics
    all_metrics = defaultdict(list)
    for result in fold_results:
        for key, value in result.items():
            if key != 'fold' and isinstance(value, (int, float)):
                all_metrics[key].append(value)
    
    cv_statistics = {}
    for metric, values in all_metrics.items():
        cv_statistics[f"{metric}_mean"] = float(np.mean(values))
        cv_statistics[f"{metric}_std"] = float(np.std(values))
        cv_statistics[f"{metric}_ci_lower"] = float(np.percentile(values, 2.5))
        cv_statistics[f"{metric}_ci_upper"] = float(np.percentile(values, 97.5))
    
    return {
        "n_splits": k,
        "fold_results": fold_results,
        "cv_statistics": cv_statistics
    }


def stratified_k_fold_cross_validation_medical(
    X: List[Any],
    y: List[Any],
    model_factory: Callable,
    k: int = 5,
    random_state: int = 42,
    task_type: str = "classification"
) -> Dict[str, Any]:
    """
    Stratified k-fold CV for medical data (ensures balanced class distribution).
    """
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=random_state)
    fold_results = []
    
    # Convert y to array for stratification
    y_array = np.array(y)
    if task_type == "segmentation":
        # For segmentation, use class distribution
        y_stratify = [np.sum(mask > 0) for mask in y]
    else:
        y_stratify = y_array
    
    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y_stratify)):
        print(f"--- Running Stratified Fold {fold_idx + 1}/{k} ---")
        
        X_train = [X[i] for i in train_idx]
        y_train = [y[i] for i in train_idx]
        X_val = [X[i] for i in val_idx]
        y_val = [y[i] for i in val_idx]
        
        model = model_factory()
        if hasattr(model, 'train'):
            model.train(X_train, y_train)
        
        if task_type == "classification":
            from .medical_metrics import evaluate_classification_metrics
            preds = model.predict(X_val)
            metrics = evaluate_classification_metrics(preds, np.array(y_val))
        else:
            from .medical_metrics import evaluate_segmentation_metrics
            preds = model.predict(X_val)
            metrics = evaluate_segmentation_metrics(preds, y_val)
        
        metrics['fold'] = fold_idx + 1
        fold_results.append(metrics)
    
    # Aggregate
    all_metrics = defaultdict(list)
    for result in fold_results:
        for key, value in result.items():
            if key != 'fold' and isinstance(value, (int, float)):
                all_metrics[key].append(value)
    
    cv_statistics = {}
    for metric, values in all_metrics.items():
        cv_statistics[f"{metric}_mean"] = float(np.mean(values))
        cv_statistics[f"{metric}_std"] = float(np.std(values))
        cv_statistics[f"{metric}_ci_lower"] = float(np.percentile(values, 2.5))
        cv_statistics[f"{metric}_ci_upper"] = float(np.percentile(values, 97.5))
    
    return {
        "n_splits": k,
        "stratified": True,
        "fold_results": fold_results,
        "cv_statistics": cv_statistics
    }


def leave_one_out_cross_validation_medical(
    X: List[Any],
    y: List[Any],
    model_factory: Callable,
    task_type: str = "classification"
) -> Dict[str, Any]:
    """
    Leave-one-out CV for small medical datasets.
    """
    loo = LeaveOneOut()
    fold_results = []
    
    for fold_idx, (train_idx, val_idx) in enumerate(loo.split(X)):
        if (fold_idx + 1) % 10 == 0:
            print(f"--- Running LOO Fold {fold_idx + 1}/{len(X)} ---")
        
        X_train = [X[i] for i in train_idx]
        y_train = [y[i] for i in train_idx]
        X_val = [X[val_idx[0]]]
        y_val = [y[val_idx[0]]]
        
        model = model_factory()
        if hasattr(model, 'train'):
            model.train(X_train, y_train)
        
        if task_type == "classification":
            from .medical_metrics import evaluate_classification_metrics
            preds = model.predict(X_val)
            metrics = evaluate_classification_metrics(preds, np.array(y_val))
        else:
            from .medical_metrics import evaluate_segmentation_metrics
            preds = model.predict(X_val)
            metrics = evaluate_segmentation_metrics(preds, y_val)
        
        metrics['fold'] = fold_idx + 1
        fold_results.append(metrics)
    
    # Aggregate
    all_metrics = defaultdict(list)
    for result in fold_results:
        for key, value in result.items():
            if key != 'fold' and isinstance(value, (int, float)):
                all_metrics[key].append(value)
    
    cv_statistics = {}
    for metric, values in all_metrics.items():
        cv_statistics[f"{metric}_mean"] = float(np.mean(values))
        cv_statistics[f"{metric}_std"] = float(np.std(values))
        cv_statistics[f"{metric}_ci_lower"] = float(np.percentile(values, 2.5))
        cv_statistics[f"{metric}_ci_upper"] = float(np.percentile(values, 97.5))
    
    return {
        "n_splits": len(X),
        "leave_one_out": True,
        "fold_results": fold_results,
        "cv_statistics": cv_statistics
    }


def bootstrap_confidence_intervals_medical(
    X: List[Any],
    y: List[Any],
    model_factory: Callable,
    n_bootstrap: int = 1000,
    task_type: str = "classification",
    confidence_level: float = 0.95
) -> Dict[str, Any]:
    """
    Bootstrap confidence intervals for medical metrics.
    """
    n = len(X)
    bootstrap_results = []
    
    for i in range(n_bootstrap):
        if (i + 1) % 100 == 0:
            print(f"--- Bootstrap {i + 1}/{n_bootstrap} ---")
        
        # Resample with replacement
        indices = np.random.choice(n, size=n, replace=True)
        X_boot = [X[i] for i in indices]
        y_boot = [y[i] for i in indices]
        
        # Train and evaluate
        model = model_factory()
        if hasattr(model, 'train'):
            model.train(X_boot, y_boot)
        
        if task_type == "classification":
            from .medical_metrics import evaluate_classification_metrics
            preds = model.predict(X_boot)
            metrics = evaluate_classification_metrics(preds, np.array(y_boot))
        else:
            from .medical_metrics import evaluate_segmentation_metrics
            preds = model.predict(X_boot)
            metrics = evaluate_segmentation_metrics(preds, y_boot)
        
        bootstrap_results.append(metrics)
    
    # Calculate CIs
    ci_results = {}
    for metric in bootstrap_results[0].keys():
        if isinstance(bootstrap_results[0][metric], (int, float)):
            values = [r[metric] for r in bootstrap_results]
            lower = (1 - confidence_level) / 2 * 100
            upper = (1 + confidence_level) / 2 * 100
            ci_results[metric] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "ci_lower": float(np.percentile(values, lower)),
                "ci_upper": float(np.percentile(values, upper))
            }
    
    return {
        "n_bootstrap": n_bootstrap,
        "confidence_level": confidence_level,
        "bootstrap_results": ci_results
    }


class CrossValidator:
    """
    PyTorch-based cross-validator for training models with k-fold CV.
    Designed for use with PyTorch datasets and models.
    """
    
    def __init__(
        self,
        model_class: Callable,
        model_kwargs: Dict[str, Any] = None,
        n_folds: int = 5,
        device: torch.device = None,
        save_dir: str = None
    ):
        """
        Initialize cross-validator.
        
        Args:
            model_class: Callable that returns a model instance (function or class)
            model_kwargs: Dictionary of keyword arguments to pass to model_class
            n_folds: Number of folds for cross-validation
            device: PyTorch device (defaults to cuda if available, else cpu)
            save_dir: Directory to save fold results (optional)
        """
        self.model_class = model_class
        self.model_kwargs = model_kwargs or {}
        self.n_folds = n_folds
        self.device = device if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.save_dir = save_dir

        if self.save_dir:
            if os.path.isfile(self.save_dir):
                raise NotADirectoryError(
                    f"save_dir path exists as a file, not directory: {self.save_dir}\n"
                    f"Please remove the file or specify a different directory path."
                )
            os.makedirs(self.save_dir, exist_ok=True)
    
    def run(
        self,
        dataset: torch.utils.data.Dataset,
        epochs: int,
        batch_size: int,
        lr: float,
        early_stopping_patience: int = None,
        criterion: nn.Module = None,
        optimizer_class: type = None,
        scheduler_class: type = None,
        scheduler_kwargs: Dict[str, Any] = None
    ) -> List[Dict[str, Any]]:
        """
        Run k-fold cross-validation.
        
        Args:
            dataset: PyTorch dataset
            epochs: Number of training epochs per fold
            batch_size: Batch size for training
            lr: Learning rate
            early_stopping_patience: Patience for early stopping (None to disable)
            criterion: Loss function (defaults to CrossEntropyLoss)
            optimizer_class: Optimizer class (defaults to AdamW)
            scheduler_class: Learning rate scheduler class (optional)
            scheduler_kwargs: Arguments for scheduler (optional)
        
        Returns:
            List of dictionaries, one per fold, containing metrics
        """
        if criterion is None:
            criterion = nn.CrossEntropyLoss()
        
        if optimizer_class is None:
            optimizer_class = optim.AdamW
        
        # Create k-fold splits
        kf = KFold(n_splits=self.n_folds, shuffle=True, random_state=42)
        indices = list(range(len(dataset)))
        fold_results = []
        
        for fold_idx, (train_idx, val_idx) in enumerate(kf.split(indices)):
            print(f"\n{'='*60}")
            print(f"Fold {fold_idx + 1}/{self.n_folds}")
            print(f"{'='*60}")
            
            # Create train and validation subsets
            train_subset = Subset(dataset, train_idx)
            val_subset = Subset(dataset, val_idx)
            
            train_loader = DataLoader(
                train_subset,
                batch_size=batch_size,
                shuffle=True,
                num_workers=2,
                pin_memory=True if self.device.type == 'cuda' else False
            )
            
            val_loader = DataLoader(
                val_subset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=2,
                pin_memory=True if self.device.type == 'cuda' else False
            )
            
            # Create model for this fold
            model = self.model_class()
            if isinstance(model, nn.Module):
                model = model.to(self.device)
            
            # Optimizer
            optimizer = optimizer_class(model.parameters(), lr=lr, weight_decay=1e-4)
            
            # Scheduler (optional)
            scheduler = None
            if scheduler_class is not None:
                scheduler_kwargs = scheduler_kwargs or {}
                scheduler = scheduler_class(optimizer, **scheduler_kwargs)
            
            # Early stopping
            best_val_acc = 0.0
            best_model_state = None
            patience_counter = 0
            
            # Training loop
            for epoch in range(1, epochs + 1):
                # Train
                model.train()
                train_loss = 0.0
                train_correct = 0
                train_total = 0
                
                for batch in tqdm(train_loader, desc=f'Epoch {epoch}/{epochs}', leave=False):
                    images = batch['image'].to(self.device)
                    labels = batch['label'].to(self.device)
                    
                    optimizer.zero_grad()
                    outputs = model(images)
                    
                    # Handle dict outputs
                    if isinstance(outputs, dict):
                        logits = outputs.get('logits', outputs.get('classification', list(outputs.values())[0]))
                    else:
                        logits = outputs
                    
                    loss = criterion(logits, labels)
                    loss.backward()
                    optimizer.step()
                    
                    train_loss += loss.item()
                    _, predicted = logits.max(1)
                    train_total += labels.size(0)
                    train_correct += predicted.eq(labels).sum().item()
                
                # Validate
                model.eval()
                val_loss = 0.0
                val_correct = 0
                val_total = 0
                
                with torch.no_grad():
                    for batch in val_loader:
                        images = batch['image'].to(self.device)
                        labels = batch['label'].to(self.device)
                        
                        # Skip incomplete batches
                        if images.size(0) < 2:
                            continue
                        
                        outputs = model(images)
                        
                        if isinstance(outputs, dict):
                            logits = outputs.get('logits', outputs.get('classification', list(outputs.values())[0]))
                        else:
                            logits = outputs
                        
                        loss = criterion(logits, labels)
                        val_loss += loss.item()
                        _, predicted = logits.max(1)
                        val_total += labels.size(0)
                        val_correct += predicted.eq(labels).sum().item()
                
                train_acc = 100.0 * train_correct / train_total
                val_acc = 100.0 * val_correct / val_total
                
                if scheduler:
                    scheduler.step()
                
                # Early stopping
                if early_stopping_patience is not None:
                    if val_acc > best_val_acc:
                        best_val_acc = val_acc
                        best_model_state = model.state_dict().copy()
                        patience_counter = 0
                    else:
                        patience_counter += 1
                        if patience_counter >= early_stopping_patience:
                            print(f"  Early stopping at epoch {epoch}")
                            if best_model_state is not None:
                                model.load_state_dict(best_model_state)
                            break
                else:
                    if val_acc > best_val_acc:
                        best_val_acc = val_acc
                        best_model_state = model.state_dict().copy()
                
                if epoch % 10 == 0 or epoch == 1:
                    print(f"  Epoch {epoch}: Train Acc={train_acc:.2f}%, Val Acc={val_acc:.2f}%")
            
            # Final evaluation on validation set
            if best_model_state is not None:
                model.load_state_dict(best_model_state)
            
            model.eval()
            final_val_correct = 0
            final_val_total = 0
            
            with torch.no_grad():
                for batch in val_loader:
                    images = batch['image'].to(self.device)
                    labels = batch['label'].to(self.device)
                    
                    outputs = model(images)
                    if isinstance(outputs, dict):
                        logits = outputs.get('logits', outputs.get('classification', list(outputs.values())[0]))
                    else:
                        logits = outputs
                    
                    _, predicted = logits.max(1)
                    final_val_total += labels.size(0)
                    final_val_correct += predicted.eq(labels).sum().item()
            
            final_val_acc = 100.0 * final_val_correct / final_val_total
            
            fold_result = {
                'fold': fold_idx + 1,
                'accuracy': final_val_acc / 100.0,  # Store as 0-1 range
                'best_val_acc': best_val_acc / 100.0,
                'train_samples': len(train_subset),
                'val_samples': len(val_subset)
            }
            
            fold_results.append(fold_result)
            print(f"  Fold {fold_idx + 1} complete: Accuracy = {final_val_acc:.2f}%")
        
        # Save results if save_dir is provided
        if self.save_dir:
            # Ensure the directory exists before writing
            # Defensive check: self.save_dir must be a directory, not a file
            if os.path.isfile(self.save_dir):
                raise NotADirectoryError(
                    f"save_dir path exists as a file, not directory: {self.save_dir}\n"
                    f"This usually happens when --save_dir points to a file path.\n"
                    f"Please specify a directory path (e.g., 'checkpoints' not 'checkpoints/cv_results.json')."
                )
            os.makedirs(self.save_dir, exist_ok=True)
            results_path = os.path.join(self.save_dir, 'cv_results.json')
            with open(results_path, 'w') as f:
                json.dump(fold_results, f, indent=2)
            print(f"\nResults saved to: {results_path}")
        
        return fold_results
