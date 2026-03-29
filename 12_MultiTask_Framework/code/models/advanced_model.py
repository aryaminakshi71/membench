"""
Paper 5: Multi-Task Learning Framework - Advanced Architecture
Novel: Vision-language fusion + Causal reasoning + Continual learning + Meta-learning
"""
import torch
import torch.nn as nn
from torchvision import models


class VisionLanguageEncoder(nn.Module):
    """Simple vision-language fusion without heavy transformers."""
    def __init__(self, vision_dim, text_dim=256, hidden_dim=512):
        super().__init__()
        
        # Text embedding for class descriptions
        self.text_embeddings = nn.Embedding(100, text_dim)  # 100 vocab size
        self.text_encoder = nn.LSTM(text_dim, hidden_dim // 2, bidirectional=True, batch_first=True)
        
        # Vision-text fusion
        self.fusion = nn.Sequential(
            nn.Linear(vision_dim + hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, vision_dim)
        )
        
    def forward(self, vision_features, text_tokens=None):
        if text_tokens is None:
            return vision_features
            
        text_emb = self.text_embeddings(text_tokens)
        text_out, _ = self.text_encoder(text_emb)
        text_features = text_out[:, -1, :]  # Last hidden state
        
        combined = torch.cat([vision_features, text_features], dim=1)
        return self.fusion(combined) + vision_features  # Residual


class CausalInferenceModule(nn.Module):
    """Causal reasoning for robust predictions."""
    def __init__(self, feature_dim):
        super().__init__()
        
        # Intervention network
        self.intervention = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.ReLU(),
            nn.Linear(feature_dim, feature_dim)
        )
        
        # Counterfactual predictor
        self.counterfactual = nn.Sequential(
            nn.Linear(feature_dim * 2, feature_dim),
            nn.ReLU(),
            nn.Linear(feature_dim, feature_dim)
        )
        
    def forward(self, x, do_intervention=False):
        if do_intervention:
            # Apply intervention
            intervened = self.intervention(x)
            combined = torch.cat([x, intervened], dim=1)
            return self.counterfactual(combined)
        return x


class ContinualLearningMemory(nn.Module):
    """Experience replay buffer for continual learning."""
    def __init__(self, memory_size=1000, feature_dim=512):
        super().__init__()
        self.memory_size = memory_size
        self.register_buffer('memory', torch.zeros(memory_size, feature_dim))
        self.register_buffer('labels', torch.zeros(memory_size, dtype=torch.long))
        self.register_buffer('count', torch.tensor(0))
        
    def store(self, features, labels):
        batch_size = features.size(0)
        idx = self.count % self.memory_size
        
        for i in range(batch_size):
            self.memory[(idx + i) % self.memory_size] = features[i]
            self.labels[(idx + i) % self.memory_size] = labels[i]
            
        self.count += batch_size
        
    def sample(self, batch_size):
        max_idx = min(self.count.item(), self.memory_size)
        if max_idx == 0:
            return None, None
            
        indices = torch.randint(0, max_idx, (batch_size,))
        return self.memory[indices], self.labels[indices]


class MetaLearningModule(nn.Module):
    """MAML-inspired meta-learning for few-shot adaptation."""
    def __init__(self, feature_dim, num_classes):
        super().__init__()
        
        # Task-specific adaptation layers
        self.adapter = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.ReLU(),
            nn.Linear(feature_dim, feature_dim)
        )
        
        # Meta-classifier
        self.meta_classifier = nn.Linear(feature_dim, num_classes)
        
    def forward(self, x, adapt=False):
        if adapt:
            x = self.adapter(x) + x  # Residual adaptation
        return self.meta_classifier(x)


class AdvancedMultiTaskModel(nn.Module):
    """
    Paper 5 Advanced Model: Multi-Task Learning Framework
    
    Innovations:
    - Vision-language fusion for semantic understanding
    - Causal reasoning for robust predictions
    - Continual learning with experience replay
    - Meta-learning for few-shot adaptation
    - Multi-task heads with task-specific adapters
    """
    def __init__(self, num_classes=2, pretrained=True):
        super().__init__()
        
        # Shared backbone
        backbone = models.efficientnet_b2(weights='IMAGENET1K_V1' if pretrained else None)
        self.features = backbone.features
        feature_dim = 1408
        
        # Shared encoder
        self.shared_encoder = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
        # Vision-language module
        self.vl_encoder = VisionLanguageEncoder(512)
        
        # Causal module
        self.causal = CausalInferenceModule(512)
        
        # Continual learning memory
        self.memory = ContinualLearningMemory(memory_size=2000, feature_dim=512)
        
        # Meta-learning module
        self.meta = MetaLearningModule(512, num_classes)
        
        # Multi-task heads
        self.classification_head = nn.Linear(512, num_classes)
        self.segmentation_head = nn.Sequential(
            nn.ConvTranspose2d(feature_dim, 256, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(256, 64, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 1, 4, 2, 1)
        )
        self.regression_head = nn.Linear(512, 1)  # Cell count regression
        
        # Task-specific adapters
        self.task_adapters = nn.ModuleDict({
            'classification': nn.Sequential(nn.Linear(512, 512), nn.ReLU()),
            'segmentation': nn.Sequential(nn.Linear(512, 512), nn.ReLU()),
            'regression': nn.Sequential(nn.Linear(512, 512), nn.ReLU())
        })
        
        self.activations = None
        
    def forward(self, x, task='classification', text_tokens=None, use_causal=False, meta_adapt=False):
        # Extract features
        features = self.features(x)
        self.activations = features
        
        # Shared encoding
        shared = self.shared_encoder(features)
        
        # Vision-language fusion
        shared = self.vl_encoder(shared, text_tokens)
        
        # Causal reasoning
        if use_causal:
            shared = self.causal(shared, do_intervention=True)
        
        # Task-specific adaptation
        if task in self.task_adapters:
            adapted = self.task_adapters[task](shared) + shared
        else:
            adapted = shared
        
        # Task-specific outputs
        if task == 'classification':
            if meta_adapt:
                return self.meta(adapted, adapt=True)
            return self.classification_head(adapted)
        
        elif task == 'segmentation':
            return self.segmentation_head(features)
        
        elif task == 'regression':
            return self.regression_head(adapted)
        
        else:
            return self.classification_head(adapted)
    
    def get_all_predictions(self, x):
        """Get predictions from all task heads."""
        features = self.features(x)
        shared = self.shared_encoder(features)
        
        return {
            'classification': self.classification_head(self.task_adapters['classification'](shared) + shared),
            'segmentation': self.segmentation_head(features),
            'regression': self.regression_head(self.task_adapters['regression'](shared) + shared)
        }


def get_paper5_model(num_classes=2, pretrained=True):
    return AdvancedMultiTaskModel(num_classes, pretrained)


if __name__ == '__main__':
    model = get_paper5_model()
    x = torch.randn(2, 3, 224, 224)
    out = model(x, task='classification')
    print(f"Paper 5 Advanced Model: classification output shape {out.shape}")
    
    all_out = model.get_all_predictions(x)
    print(f"Segmentation output shape: {all_out['segmentation'].shape}")
    print(f"Regression output shape: {all_out['regression'].shape}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
