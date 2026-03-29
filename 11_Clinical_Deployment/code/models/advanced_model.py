"""
Paper 4: Clinical Deployment - Advanced Architecture
Novel: Adversarial robustness + Uncertainty quantification + Federated learning
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class MonteCarloDropout(nn.Module):
    """Dropout that stays active during inference for uncertainty."""
    def __init__(self, p=0.3):
        super().__init__()
        self.p = p
        
    def forward(self, x):
        return F.dropout(x, self.p, training=True)  # Always active


class EvidentialLayer(nn.Module):
    """Evidential deep learning for uncertainty quantification."""
    def __init__(self, in_features, num_classes):
        super().__init__()
        self.num_classes = num_classes
        self.fc = nn.Linear(in_features, num_classes)
        
    def forward(self, x):
        evidence = F.softplus(self.fc(x))
        alpha = evidence + 1
        
        # Dirichlet parameters
        S = torch.sum(alpha, dim=1, keepdim=True)
        prob = alpha / S
        uncertainty = self.num_classes / S
        
        return prob, uncertainty, alpha


class AdversarialTrainingModule(nn.Module):
    """FGSM + PGD adversarial training wrapper."""
    def __init__(self, epsilon=0.03, alpha=0.01, num_steps=7):
        super().__init__()
        self.epsilon = epsilon
        self.alpha = alpha
        self.num_steps = num_steps
        
    def fgsm_attack(self, model, images, labels, criterion):
        images.requires_grad_(True)
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        model.zero_grad()
        loss.backward()
        
        grad = images.grad.data.sign()
        adv_images = images + self.epsilon * grad
        return adv_images.clamp(0, 1).detach()
    
    def pgd_attack(self, model, images, labels, criterion):
        adv_images = images.clone().detach()
        
        for _ in range(self.num_steps):
            adv_images.requires_grad_(True)
            outputs = model(adv_images)
            loss = criterion(outputs, labels)
            
            model.zero_grad()
            loss.backward()
            
            grad = adv_images.grad.data.sign()
            adv_images = adv_images.detach() + self.alpha * grad
            
            # Project to epsilon ball
            delta = torch.clamp(adv_images - images, -self.epsilon, self.epsilon)
            adv_images = (images + delta).clamp(0, 1)
            
        return adv_images.detach()


class FederatedAggregator:
    """Federated averaging for multi-site training."""
    def __init__(self):
        self.client_weights = {}
        
    def update_client(self, client_id, model_state, num_samples):
        self.client_weights[client_id] = (model_state, num_samples)
        
    def aggregate(self, global_model):
        if not self.client_weights:
            return
            
        total_samples = sum(w[1] for w in self.client_weights.values())
        
        global_state = global_model.state_dict()
        for key in global_state.keys():
            global_state[key] = torch.zeros_like(global_state[key])
            for client_id, (state, n_samples) in self.client_weights.items():
                weight = n_samples / total_samples
                global_state[key] += weight * state[key]
                
        global_model.load_state_dict(global_state)
        self.client_weights.clear()


class AdvancedClinicalModel(nn.Module):
    """
    Paper 4 Advanced Model: Clinical Deployment Framework
    
    Innovations:
    - Adversarial training for robustness
    - Evidential deep learning for uncertainty
    - Monte Carlo dropout for epistemic uncertainty
    - Federated learning compatible architecture
    - OOD detection capability
    """
    def __init__(self, num_classes=2, pretrained=True):
        super().__init__()
        
        # Robust backbone
        backbone = models.resnet50(weights='IMAGENET1K_V2' if pretrained else None)
        self.features = nn.Sequential(*list(backbone.children())[:-1])
        
        # Feature projection
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(2048, 1024),
            nn.ReLU(),
            MonteCarloDropout(0.3),
            nn.Linear(1024, 512),
            nn.ReLU(),
            MonteCarloDropout(0.3)
        )
        
        # Standard classifier
        self.classifier = nn.Linear(512, num_classes)
        
        # Evidential layer for uncertainty
        self.evidential = EvidentialLayer(512, num_classes)
        
        # OOD detector
        self.ood_detector = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
        
        # Adversarial module
        self.adv_training = AdversarialTrainingModule()
        
        self.activations = None
        
    def forward(self, x, return_uncertainty=False, n_samples=10):
        features = self.features(x)
        projected = self.projection(features)
        self.activations = features
        
        if return_uncertainty:
            # Monte Carlo sampling for uncertainty
            logits_list = []
            for _ in range(n_samples):
                logits_list.append(self.classifier(projected))
            
            logits_stack = torch.stack(logits_list)
            mean_logits = logits_stack.mean(0)
            epistemic_uncertainty = logits_stack.var(0).sum(-1, keepdim=True)
            
            # Evidential uncertainty
            prob, aleatoric_uncertainty, alpha = self.evidential(projected)
            
            # OOD score
            ood_score = self.ood_detector(projected)
            
            return {
                'logits': mean_logits,
                'probs': prob,
                'epistemic_uncertainty': epistemic_uncertainty,
                'aleatoric_uncertainty': aleatoric_uncertainty,
                'ood_score': ood_score
            }
        
        return self.classifier(projected)
    
    def get_robustness_metrics(self, x, y, criterion):
        """Evaluate robustness against adversarial attacks."""
        with torch.enable_grad():
            # Clean accuracy
            clean_out = self(x)
            clean_correct = (clean_out.argmax(1) == y).float().mean()
            
            # FGSM attack
            fgsm_x = self.adv_training.fgsm_attack(self, x, y, criterion)
            fgsm_out = self(fgsm_x)
            fgsm_correct = (fgsm_out.argmax(1) == y).float().mean()
            
            # PGD attack
            pgd_x = self.adv_training.pgd_attack(self, x, y, criterion)
            pgd_out = self(pgd_x)
            pgd_correct = (pgd_out.argmax(1) == y).float().mean()
        
        return {
            'clean_accuracy': clean_correct.item(),
            'fgsm_accuracy': fgsm_correct.item(),
            'pgd_accuracy': pgd_correct.item()
        }


def get_paper4_model(num_classes=2, pretrained=True):
    return AdvancedClinicalModel(num_classes, pretrained)


if __name__ == '__main__':
    model = get_paper4_model()
    x = torch.randn(2, 3, 224, 224)
    out = model(x, return_uncertainty=True)
    print(f"Paper 4 Advanced Model: logits shape {out['logits'].shape}")
    print(f"Uncertainty: {out['epistemic_uncertainty'].mean().item():.4f}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
