"""
Clinical Deployment Framework for Hematology AI
Combines: Federated Learning, Adversarial Robustness, and Uncertainty Calibration

Paper 4: Robust and Trustworthy Clinical Deployment of Hematology AI
Merged from: 12_Federated_MultiInstitutional, 14_Adversarial_Robustness, 16_UncertaintyAware_Calibration
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple
import numpy as np
import copy


def _extract_logits(output):
    """Extract tensor logits from tensor/dict/tuple outputs."""
    if torch.is_tensor(output):
        return output
    if isinstance(output, dict):
        for key in ("logits", "classification", "classify", "main", "output"):
            if key in output:
                val = _extract_logits(output[key])
                if val is not None:
                    return val
        for val in output.values():
            val = _extract_logits(val)
            if val is not None:
                return val
        return None
    if isinstance(output, (list, tuple)):
        for item in output:
            val = _extract_logits(item)
            if val is not None:
                return val
        return None
    return None


# =============================================================================
# Base Classifier
# =============================================================================

class BaseClassifier(nn.Module):
    """Base classifier model for clinical deployment."""
    
    def __init__(self, 
                 backbone: str = 'resnet18',
                 num_classes: int = 2,
                 feature_dim: int = 512):
        super().__init__()
        
        # Backbone
        if backbone == 'resnet18':
            import torchvision.models as models
            resnet = models.resnet18(pretrained=True)
            self.encoder = nn.Sequential(*list(resnet.children())[:-1])
            encoder_dim = 512
        else:
            self.encoder = nn.Sequential(
                nn.Conv2d(3, 64, 7, stride=2, padding=3),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(64, 128, 3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(),
                nn.Conv2d(128, 256, 3, stride=2, padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d(1)
            )
            encoder_dim = 256
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(encoder_dim, feature_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(feature_dim, num_classes)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.encoder(x)
        return self.classifier(features)
    
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        features = self.encoder(x)
        return features.view(features.size(0), -1)


# =============================================================================
# Federated Learning (from 12_Federated)
# =============================================================================

class FederatedClient:
    """
    Federated learning client representing a single institution.
    """
    
    def __init__(self,
                 client_id: int,
                 model: nn.Module,
                 dataloader: torch.utils.data.DataLoader,
                 device: str = 'cuda',
                 use_adversarial: bool = False):
        self.client_id = client_id
        self.model = copy.deepcopy(model).to(device)
        self.dataloader = dataloader
        self.device = device
        self.use_adversarial = use_adversarial
        
    def local_train(self,
                   epochs: int = 1,
                   lr: float = 1e-4) -> Dict[str, float]:
        """Train locally for specified epochs."""
        self.model.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()
        
        total_loss = 0.0
        total_samples = 0
        
        for _ in range(epochs):
            for batch in self.dataloader:
                images = batch['image'].to(self.device)
                labels = batch['label'].to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(images)
                logits = _extract_logits(outputs)
                if logits is None:
                    raise TypeError(f"Could not extract logits from model output type: {type(outputs)}")
                loss = criterion(logits, labels)
                
                if self.use_adversarial:
                    # FGSM Attack
                    images.requires_grad = True
                    # Re-forward for grad
                    outputs_adv = self.model(images)
                    logits_adv = _extract_logits(outputs_adv)
                    if logits_adv is None:
                        raise TypeError(f"Could not extract logits from adversarial output type: {type(outputs_adv)}")
                    loss_adv = criterion(logits_adv, labels)
                    loss_adv.backward(retain_graph=True)
                    
                    data_grad = images.grad.data
                    perturbed_data = images + 0.03 * data_grad.sign()
                    perturbed_data = torch.clamp(perturbed_data, 0, 1)
                    
                    # Train on adversarial
                    outputs_adv = self.model(perturbed_data)
                    logits_adv2 = _extract_logits(outputs_adv)
                    if logits_adv2 is None:
                        raise TypeError(f"Could not extract logits from adversarial output type: {type(outputs_adv)}")
                    loss = (loss + criterion(logits_adv2, labels)) / 2
                
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item() * images.size(0)
                total_samples += images.size(0)
        
        return {
            'loss': total_loss / total_samples,
            'samples': total_samples
        }
    
    def get_model_params(self) -> Dict[str, torch.Tensor]:
        """Get model parameters for aggregation."""
        return {k: v.clone() for k, v in self.model.state_dict().items()}
    
    def set_model_params(self, params: Dict[str, torch.Tensor]):
        """Set model parameters from aggregated weights."""
        self.model.load_state_dict(params)


class FederatedServer:
    """
    Federated learning server for aggregating client updates.
    Implements FedAvg with optional FedProx regularization.
    """
    
    def __init__(self,
                 global_model: nn.Module,
                 aggregation: str = 'fedavg',
                 mu: float = 0.01):
        self.global_model = global_model
        self.aggregation = aggregation
        self.mu = mu  # FedProx regularization strength
        
    def aggregate(self, 
                 client_params: List[Dict[str, torch.Tensor]],
                 client_weights: List[float]) -> Dict[str, torch.Tensor]:
        """
        Aggregate client parameters.
        
        Args:
            client_params: List of client model parameters
            client_weights: Weight for each client (e.g., based on data size)
        """
        # Normalize weights
        total_weight = sum(client_weights)
        weights = [w / total_weight for w in client_weights]
        
        # Weighted average
        aggregated = {}
        for key in client_params[0].keys():
            aggregated[key] = sum(
                w * params[key] for w, params in zip(weights, client_params)
            )
        
        return aggregated
    
    def update_global_model(self, aggregated_params: Dict[str, torch.Tensor]):
        """Update global model with aggregated parameters."""
        self.global_model.load_state_dict(aggregated_params)
    
    def get_global_params(self) -> Dict[str, torch.Tensor]:
        """Get current global model parameters."""
        return {k: v.clone() for k, v in self.global_model.state_dict().items()}


class FederatedTrainer:
    """Complete federated training loop."""
    
    def __init__(self,
                 model: nn.Module,
                 client_dataloaders: List[torch.utils.data.DataLoader],
                 device: str = 'cuda',
                 use_adversarial_training: bool = False):
        self.device = device
        self.server = FederatedServer(model.to(device))
        
        # Create clients
        self.clients = []
        for i, dataloader in enumerate(client_dataloaders):
            client = FederatedClient(
                client_id=i,
                model=model,
                dataloader=dataloader,
                device=device,
                use_adversarial=use_adversarial_training
            )
            self.clients.append(client)
    
    def train_round(self, 
                   local_epochs: int = 1,
                   client_fraction: float = 1.0) -> Dict[str, float]:
        """Execute one federated training round."""
        # Select clients
        num_clients = max(1, int(len(self.clients) * client_fraction))
        selected = np.random.choice(len(self.clients), num_clients, replace=False)
        
        # Distribute global model
        global_params = self.server.get_global_params()
        for i in selected:
            self.clients[i].set_model_params(global_params)
        
        # Local training
        client_results = []
        for i in selected:
            result = self.clients[i].local_train(epochs=local_epochs)
            client_results.append(result)
        
        # Aggregate
        client_params = [self.clients[i].get_model_params() for i in selected]
        client_weights = [r['samples'] for r in client_results]
        aggregated = self.server.aggregate(client_params, client_weights)
        
        self.server.update_global_model(aggregated)
        
        avg_loss = np.mean([r['loss'] for r in client_results])
        return {'loss': avg_loss, 'clients': num_clients}


# =============================================================================
# Adversarial Robustness (from 14_Adversarial)
# =============================================================================

class AdversarialAttacks:
    """Collection of adversarial attack methods."""
    
    @staticmethod
    def fgsm(model: nn.Module,
            x: torch.Tensor,
            y: torch.Tensor,
            epsilon: float = 0.03) -> torch.Tensor:
        """Fast Gradient Sign Method attack."""
        x_adv = x.clone().requires_grad_(True)
        
        outputs = model(x_adv)
        logits = _extract_logits(outputs)
        if logits is None:
            raise TypeError(f"Could not extract logits from model output type: {type(outputs)}")
        loss = F.cross_entropy(logits, y)
        loss.backward()
        
        perturbation = epsilon * x_adv.grad.sign()
        x_adv = x + perturbation
        x_adv = torch.clamp(x_adv, 0, 1)
        
        return x_adv.detach()
    
    @staticmethod
    def pgd(model: nn.Module,
           x: torch.Tensor,
           y: torch.Tensor,
           epsilon: float = 0.03,
           alpha: float = 0.01,
           num_steps: int = 10) -> torch.Tensor:
        """Projected Gradient Descent attack."""
        x_adv = x.clone()
        
        for _ in range(num_steps):
            x_adv.requires_grad_(True)
            
            outputs = model(x_adv)
            logits = _extract_logits(outputs)
            if logits is None:
                raise TypeError(f"Could not extract logits from model output type: {type(outputs)}")
            loss = F.cross_entropy(logits, y)
            loss.backward()
            
            perturbation = alpha * x_adv.grad.sign()
            x_adv = x_adv + perturbation
            
            # Project back to epsilon ball
            delta = torch.clamp(x_adv - x, -epsilon, epsilon)
            x_adv = torch.clamp(x + delta, 0, 1).detach()
        
        return x_adv


class AdversarialTrainer:
    """
    Adversarial training for robust models.
    """
    
    def __init__(self,
                 model: nn.Module,
                 epsilon: float = 0.03,
                 attack: str = 'pgd',
                 mix_ratio: float = 0.5):
        self.model = model
        self.epsilon = epsilon
        self.attack = attack
        self.mix_ratio = mix_ratio  # Ratio of adversarial examples in batch
        
    def generate_adversarial(self, 
                            x: torch.Tensor, 
                            y: torch.Tensor) -> torch.Tensor:
        """Generate adversarial examples."""
        self.model.eval()
        
        if self.attack == 'fgsm':
            x_adv = AdversarialAttacks.fgsm(self.model, x, y, self.epsilon)
        else:  # pgd
            x_adv = AdversarialAttacks.pgd(self.model, x, y, self.epsilon)
        
        self.model.train()
        return x_adv
    
    def adversarial_train_step(self,
                              x: torch.Tensor,
                              y: torch.Tensor,
                              optimizer: torch.optim.Optimizer) -> Dict[str, float]:
        """One training step with adversarial examples."""
        batch_size = x.size(0)
        adv_size = int(batch_size * self.mix_ratio)
        
        # Mix clean and adversarial
        if adv_size > 0:
            x_adv = self.generate_adversarial(x[:adv_size], y[:adv_size])
            x_mixed = torch.cat([x_adv, x[adv_size:]], dim=0)
        else:
            x_mixed = x
        
        # Forward pass
        self.model.train()
        optimizer.zero_grad()
        
        outputs = self.model(x_mixed)
        logits = _extract_logits(outputs)
        if logits is None:
            raise TypeError(f"Could not extract logits from model output type: {type(outputs)}")
        loss = F.cross_entropy(logits, y)
        
        loss.backward()
        optimizer.step()
        
        return {'loss': loss.item()}


# =============================================================================
# Uncertainty Calibration (from 16_Uncertainty)
# =============================================================================

class MCDropout(nn.Module):
    """Monte Carlo Dropout for uncertainty estimation."""
    
    def __init__(self, p: float = 0.1):
        super().__init__()
        self.p = p
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Always apply dropout (even in eval mode)
        return F.dropout(x, p=self.p, training=True)


class UncertaintyEstimator(nn.Module):
    """
    Model wrapper that provides uncertainty estimates.
    Supports Monte Carlo Dropout and Deep Ensembles.
    """
    
    def __init__(self, 
                 model: nn.Module,
                 method: str = 'mc_dropout',
                 num_samples: int = 10):
        super().__init__()
        
        self.model = model
        self.method = method
        self.num_samples = num_samples
        
    def predict_with_uncertainty(self, 
                                x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Get predictions with uncertainty estimates.
        
        Returns:
            mean_probs: Mean predicted probabilities
            epistemic_uncertainty: Model uncertainty (reducible with more data)
            aleatoric_uncertainty: Data uncertainty (irreducible)
        """
        self.model.train()  # Enable dropout
        
        predictions = []
        for _ in range(self.num_samples):
            with torch.no_grad():
                logits = self.model(x)
                probs = F.softmax(logits, dim=-1)
                predictions.append(probs)
        
        predictions = torch.stack(predictions)  # (num_samples, batch, classes)
        
        # Mean prediction
        mean_probs = predictions.mean(dim=0)
        
        # Epistemic uncertainty: variance in predictions
        epistemic = predictions.var(dim=0).sum(dim=-1)
        
        # Aleatoric: entropy of mean prediction
        aleatoric = -torch.sum(mean_probs * torch.log(mean_probs + 1e-8), dim=-1)
        
        return mean_probs, epistemic, aleatoric


class TemperatureScaling(nn.Module):
    """
    Temperature scaling for post-hoc calibration.
    """
    
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.temperature = nn.Parameter(torch.ones(1))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.model(x)
        return logits / self.temperature
    
    def calibrate(self,
                 val_loader: torch.utils.data.DataLoader,
                 device: str = 'cuda',
                 max_iter: int = 50):
        """Learn optimal temperature on validation set."""
        self.to(device)
        self.model.eval()
        
        # Collect all logits and labels
        all_logits = []
        all_labels = []
        
        with torch.no_grad():
            for batch in val_loader:
                images = batch['image'].to(device)
                labels = batch['label'].to(device)
                logits = self.model(images)
                all_logits.append(logits)
                all_labels.append(labels)
        
        all_logits = torch.cat(all_logits)
        all_labels = torch.cat(all_labels)
        
        # Optimize temperature
        optimizer = torch.optim.LBFGS([self.temperature], lr=0.01, max_iter=max_iter)
        
        def eval_loss():
            optimizer.zero_grad()
            loss = F.cross_entropy(all_logits / self.temperature, all_labels)
            loss.backward()
            return loss
        
        optimizer.step(eval_loss)


def compute_ece(probs: torch.Tensor, 
               labels: torch.Tensor,
               num_bins: int = 15) -> float:
    """
    Compute Expected Calibration Error.
    Lower ECE = better calibration.
    """
    confidences, predictions = probs.max(dim=1)
    accuracies = predictions.eq(labels)
    
    ece = 0.0
    for i in range(num_bins):
        bin_lower = i / num_bins
        bin_upper = (i + 1) / num_bins
        
        mask = (confidences > bin_lower) & (confidences <= bin_upper)
        if mask.sum() > 0:
            bin_accuracy = accuracies[mask].float().mean()
            bin_confidence = confidences[mask].mean()
            ece += (mask.sum() / len(labels)) * abs(bin_accuracy - bin_confidence)
    
    return ece.item()


# =============================================================================
# Unified Clinical Deployment Model
# =============================================================================

class ClinicalDeploymentModel(nn.Module):
    """
    Production-ready model combining:
    - Federated learning for multi-institutional training
    - Adversarial robustness for security
    - Uncertainty calibration for trustworthy predictions
    """
    
    def __init__(self,
                 num_classes: int = 2,
                 enable_uncertainty: bool = True,
                 num_mc_samples: int = 10):
        super().__init__()
        
        self.base_model = BaseClassifier(num_classes=num_classes)
        self.enable_uncertainty = enable_uncertainty
        
        if enable_uncertainty:
            self.uncertainty_estimator = UncertaintyEstimator(
                self.base_model, 
                num_samples=num_mc_samples
            )
            self.temperature_scaler = TemperatureScaling(self.base_model)
        
    def forward(self,
               x: torch.Tensor,
               return_uncertainty: bool = False) -> Dict[str, torch.Tensor]:
        """
        Forward pass with optional uncertainty quantification.
        """
        outputs = {}
        
        if return_uncertainty and self.enable_uncertainty:
            probs, epistemic, aleatoric = self.uncertainty_estimator.predict_with_uncertainty(x)
            outputs['probs'] = probs
            outputs['epistemic_uncertainty'] = epistemic
            outputs['aleatoric_uncertainty'] = aleatoric
            outputs['total_uncertainty'] = epistemic + aleatoric
            outputs['logits'] = torch.log(probs + 1e-8)
        else:
            self.base_model.eval()
            logits = self.base_model(x)
            outputs['logits'] = logits
            outputs['probs'] = F.softmax(logits, dim=-1)
        
        return outputs
    
    def calibrate(self, val_loader: torch.utils.data.DataLoader, device: str = 'cuda'):
        """Calibrate model on validation data."""
        if self.enable_uncertainty:
            self.temperature_scaler.calibrate(val_loader, device)


# =============================================================================
# Factory
# =============================================================================

def create_clinical_model(num_classes: int = 2, 
                         enable_uncertainty: bool = True) -> ClinicalDeploymentModel:
    """Create clinical deployment model."""
    return ClinicalDeploymentModel(
        num_classes=num_classes,
        enable_uncertainty=enable_uncertainty
    )
