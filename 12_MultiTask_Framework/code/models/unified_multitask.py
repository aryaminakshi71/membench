"""
Unified Multi-Task Framework for Comprehensive Blood Cell Analysis
Combines: Vision-Language, Causal Reasoning, Continual Learning, Meta-Learning,
          Active Learning, Multi-Task Prediction, and Temporal Analysis

Paper 5: Unified Multi-Task Framework for Comprehensive Blood Cell Analysis
Merged from: 06_VisionLanguage, 11_Causal, 13_Continual, 15_MetaLearning, 
             17_ActiveLearning, 18_MultiTask, 19_Temporal
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Any
import numpy as np


# =============================================================================
# Shared Backbone
# =============================================================================

class SharedEncoder(nn.Module):
    """Shared feature encoder for all tasks."""
    
    def __init__(self, feature_dim: int = 512):
        super().__init__()
        
        import torchvision.models as models
        resnet = models.resnet18(pretrained=True)
        self.encoder = nn.Sequential(*list(resnet.children())[:-1])
        self.projector = nn.Linear(512, feature_dim)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.encoder(x)
        features = features.view(features.size(0), -1)
        return self.projector(features)


# =============================================================================
# Vision-Language Module (from 06_VisionLanguage)
# =============================================================================

class VisionLanguageModule(nn.Module):
    """
    Vision-language model for hematology.
    Maps images to natural language descriptions.
    """
    
    def __init__(self, 
                 visual_dim: int = 512,
                 text_dim: int = 512,
                 vocab_size: int = 5000,
                 max_seq_len: int = 100):
        super().__init__()
        
        self.visual_dim = visual_dim
        self.text_dim = text_dim
        self.max_seq_len = max_seq_len
        
        # Visual to text space projection
        self.visual_projection = nn.Linear(visual_dim, text_dim)
        
        # Text encoder (simple transformer)
        self.token_embedding = nn.Embedding(vocab_size, text_dim)
        self.position_embedding = nn.Embedding(max_seq_len, text_dim)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=text_dim, nhead=8, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        
        # Text decoder for generation
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=text_dim, nhead=8, batch_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=2)
        
        self.output_projection = nn.Linear(text_dim, vocab_size)
        
    def encode_text(self, tokens: torch.Tensor) -> torch.Tensor:
        """Encode text tokens to embeddings."""
        seq_len = tokens.size(1)
        positions = torch.arange(seq_len, device=tokens.device).unsqueeze(0)
        
        embeddings = self.token_embedding(tokens) + self.position_embedding(positions)
        return self.transformer(embeddings)
    
    def generate_description(self, 
                            visual_features: torch.Tensor,
                            max_length: int = 50) -> torch.Tensor:
        """Generate text description from visual features."""
        batch_size = visual_features.size(0)
        device = visual_features.device
        
        # Project visual features
        memory = self.visual_projection(visual_features).unsqueeze(1)
        
        # Auto-regressive generation (simplified)
        generated = torch.zeros(batch_size, max_length, dtype=torch.long, device=device)
        
        for t in range(max_length):
            positions = torch.arange(t + 1, device=device).unsqueeze(0)
            tgt_embed = self.token_embedding(generated[:, :t+1]) + self.position_embedding(positions)
            
            output = self.decoder(tgt_embed, memory)
            logits = self.output_projection(output[:, -1])
            generated[:, t] = logits.argmax(dim=-1)
        
        return generated
    
    def contrastive_loss(self,
                        visual_features: torch.Tensor,
                        text_features: torch.Tensor,
                        temperature: float = 0.07) -> torch.Tensor:
        """CLIP-style contrastive loss."""
        visual_proj = F.normalize(self.visual_projection(visual_features), dim=-1)
        text_proj = F.normalize(text_features.mean(dim=1), dim=-1)
        
        logits = torch.mm(visual_proj, text_proj.t()) / temperature
        labels = torch.arange(len(visual_proj), device=logits.device)
        
        loss_v2t = F.cross_entropy(logits, labels)
        loss_t2v = F.cross_entropy(logits.t(), labels)
        
        return (loss_v2t + loss_t2v) / 2


# =============================================================================
# Causal Reasoning Module (from 11_Causal)
# =============================================================================

class CausalModule(nn.Module):
    """
    Causal reasoning for morphology-based diagnosis.
    Models causal relationships between features and outcomes.
    """
    
    def __init__(self, 
                 feature_dim: int = 512,
                 num_confounders: int = 10):
        super().__init__()
        
        # Causal structure learning
        self.treatment_encoder = nn.Linear(feature_dim, 128)  # Treatment (morphology)
        self.confounder_encoder = nn.Linear(feature_dim, num_confounders)  # Confounders
        self.outcome_predictor = nn.Linear(128 + num_confounders, 2)  # Outcome
        
        # Intervention mask
        self.intervention_mask = nn.Parameter(torch.ones(feature_dim))
        
    def forward(self, 
               features: torch.Tensor,
               intervene: bool = False) -> Dict[str, torch.Tensor]:
        """
        Forward with optional do-calculus intervention.
        """
        # Apply intervention mask (simulate do(X=x))
        if intervene:
            features = features * torch.sigmoid(self.intervention_mask)
        
        treatment = self.treatment_encoder(features)
        confounders = torch.sigmoid(self.confounder_encoder(features))
        
        combined = torch.cat([treatment, confounders], dim=-1)
        outcome = self.outcome_predictor(combined)
        
        return {
            'outcome': outcome,
            'treatment': treatment,
            'confounders': confounders
        }
    
    def compute_causal_effect(self,
                             features_treated: torch.Tensor,
                             features_control: torch.Tensor) -> torch.Tensor:
        """Compute Average Treatment Effect (ATE)."""
        out_treated = self.forward(features_treated, intervene=True)['outcome']
        out_control = self.forward(features_control, intervene=True)['outcome']
        
        ate = (out_treated.softmax(dim=-1)[:, 1] - out_control.softmax(dim=-1)[:, 1]).mean()
        return ate


# =============================================================================
# Continual Learning Module (from 13_Continual)
# =============================================================================

class EWC:
    """Elastic Weight Consolidation for continual learning."""
    
    def __init__(self, model: nn.Module, lambda_ewc: float = 1000):
        self.model = model
        self.lambda_ewc = lambda_ewc
        self.fisher = {}
        self.optimal_params = {}
        
    def compute_fisher(self, dataloader: torch.utils.data.DataLoader, device: str):
        """Compute Fisher information matrix."""
        self.model.eval()
        fisher = {n: torch.zeros_like(p) for n, p in self.model.named_parameters()}
        
        for batch in dataloader:
            x = batch['image'].to(device)
            y = batch['label'].to(device)
            
            self.model.zero_grad()
            output = self.model(x)
            loss = F.cross_entropy(output, y)
            loss.backward()
            
            for n, p in self.model.named_parameters():
                if p.grad is not None:
                    fisher[n] += p.grad.pow(2)
        
        # Normalize
        for n in fisher:
            fisher[n] /= len(dataloader)
        
        # Store
        self.fisher = fisher
        self.optimal_params = {n: p.clone() for n, p in self.model.named_parameters()}
    
    def penalty(self) -> torch.Tensor:
        """EWC penalty term."""
        loss = 0.0
        for n, p in self.model.named_parameters():
            if n in self.fisher:
                loss += (self.fisher[n] * (p - self.optimal_params[n]).pow(2)).sum()
        return self.lambda_ewc * loss


class ContinualLearningModule(nn.Module):
    """Continual learning for new disease subtypes."""
    
    def __init__(self, base_model: nn.Module, method: str = 'ewc'):
        super().__init__()
        self.base_model = base_model
        self.method = method
        self.ewc = EWC(base_model) if method == 'ewc' else None
        self.task_id = 0
        
    def forward(self, x):
        """Forward pass through the base model."""
        return self.base_model(x)
        
    def learn_new_task(self, dataloader, device: str):
        """Learn a new task while preserving old knowledge."""
        if self.method == 'ewc' and self.task_id > 0:
            self.ewc.compute_fisher(dataloader, device)
        self.task_id += 1


# =============================================================================
# Meta-Learning Module (from 15_MetaLearning)
# =============================================================================

class MAML(nn.Module):
    """
    Model-Agnostic Meta-Learning for few-shot adaptation.
    """
    
    def __init__(self, 
                 model: nn.Module,
                 inner_lr: float = 0.01,
                 num_inner_steps: int = 5):
        super().__init__()
        self.model = model
        self.inner_lr = inner_lr
        self.num_inner_steps = num_inner_steps
        
    def clone_model(self) -> nn.Module:
        """Create a copy of the model for inner loop."""
        import copy
        return copy.deepcopy(self.model)
    
    def adapt(self,
             support_x: torch.Tensor,
             support_y: torch.Tensor) -> nn.Module:
        """Adapt model to support set (inner loop)."""
        adapted_model = self.clone_model()
        
        for _ in range(self.num_inner_steps):
            output = adapted_model(support_x)
            loss = F.cross_entropy(output, support_y)
            
            grads = torch.autograd.grad(loss, adapted_model.parameters())
            
            with torch.no_grad():
                for param, grad in zip(adapted_model.parameters(), grads):
                    param -= self.inner_lr * grad
        
        return adapted_model
    
    def meta_loss(self,
                 tasks: List[Dict[str, torch.Tensor]]) -> torch.Tensor:
        """Compute meta-learning loss across tasks."""
        total_loss = 0.0
        
        for task in tasks:
            # Adapt to support set
            adapted = self.adapt(task['support_x'], task['support_y'])
            
            # Evaluate on query set
            output = adapted(task['query_x'])
            loss = F.cross_entropy(output, task['query_y'])
            total_loss += loss
        
        return total_loss / len(tasks)


# =============================================================================
# Active Learning Module (from 17_ActiveLearning)
# =============================================================================

class ActiveLearningStrategy:
    """Active learning strategies for efficient annotation."""
    
    @staticmethod
    def uncertainty_sampling(model: nn.Module,
                            unlabeled_data: torch.Tensor,
                            k: int = 10) -> torch.Tensor:
        """Select samples with highest prediction uncertainty."""
        model.eval()
        with torch.no_grad():
            logits = model(unlabeled_data)
            probs = F.softmax(logits, dim=-1)
            
            # Entropy-based uncertainty
            entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=-1)
            
            _, indices = entropy.topk(k)
        
        return indices
    
    @staticmethod
    def diversity_sampling(features: torch.Tensor, k: int = 10) -> torch.Tensor:
        """Select diverse samples using k-means++ initialization."""
        N = features.size(0)
        device = features.device
        
        indices = []
        # Start with random sample
        idx = np.random.randint(N)
        indices.append(idx)
        
        for _ in range(k - 1):
            # Compute distances to nearest selected point
            selected = features[indices]
            dist = torch.cdist(features, selected).min(dim=1)[0]
            
            # Probabilistic selection based on distance
            prob = dist.pow(2)
            prob = prob / prob.sum()
            
            idx = torch.multinomial(prob, 1).item()
            indices.append(idx)
        
        return torch.tensor(indices, device=device)
    
    @staticmethod
    def badge(model: nn.Module,
             unlabeled_data: torch.Tensor,
             k: int = 10) -> torch.Tensor:
        """BADGE: Batch Active learning by Diverse Gradient Embeddings."""
        model.eval()
        
        # Get gradient embeddings
        grad_embeddings = []
        for x in unlabeled_data:
            x = x.unsqueeze(0).requires_grad_(True)
            logits = model(x)
            
            # Compute gradient w.r.t. most likely class
            pred = logits.argmax()
            loss = logits[0, pred]
            loss.backward()
            
            grad_embeddings.append(x.grad.flatten())
        
        grad_embeddings = torch.stack(grad_embeddings)
        
        # K-means++ on gradient embeddings
        return ActiveLearningStrategy.diversity_sampling(grad_embeddings, k)


# =============================================================================
# Multi-Task Prediction Module (from 18_MultiTask)
# =============================================================================

class MultiTaskHead(nn.Module):
    """Multi-task prediction heads for various blood metrics."""
    
    def __init__(self, 
                 feature_dim: int = 512,
                 task_configs: Dict[str, Dict] = None):
        super().__init__()
        
        default_tasks = {
            'classification': {'type': 'cls', 'num_classes': 2},
            'cell_count': {'type': 'reg', 'output_dim': 1},
            'morphology_score': {'type': 'reg', 'output_dim': 8},
            'subtype': {'type': 'cls', 'num_classes': 5},
            'severity': {'type': 'ordinal', 'num_levels': 4}
        }
        
        self.task_configs = task_configs or default_tasks
        self.heads = nn.ModuleDict()
        
        for task_name, config in self.task_configs.items():
            if config['type'] == 'cls':
                self.heads[task_name] = nn.Linear(feature_dim, config['num_classes'])
            elif config['type'] == 'reg':
                self.heads[task_name] = nn.Linear(feature_dim, config['output_dim'])
            elif config['type'] == 'ordinal':
                self.heads[task_name] = nn.Linear(feature_dim, config['num_levels'] - 1)
        
    def forward(self, features: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Predict all tasks."""
        outputs = {}
        for task_name, head in self.heads.items():
            outputs[task_name] = head(features)
        return outputs
    
    def compute_loss(self,
                    outputs: Dict[str, torch.Tensor],
                    targets: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Compute multi-task loss."""
        losses = {}
        
        for task_name, output in outputs.items():
            if task_name not in targets:
                continue
            
            config = self.task_configs[task_name]
            target = targets[task_name]
            
            if config['type'] == 'cls':
                losses[task_name] = F.cross_entropy(output, target)
            elif config['type'] == 'reg':
                losses[task_name] = F.mse_loss(output, target)
            elif config['type'] == 'ordinal':
                # Ordinal regression loss
                cumulative = torch.sigmoid(output)
                losses[task_name] = F.binary_cross_entropy(cumulative, 
                    (target.unsqueeze(-1) > torch.arange(output.size(-1)).to(target.device)).float())
        
        return losses


# =============================================================================
# Temporal Analysis Module (from 19_Temporal)
# =============================================================================

class TemporalModule(nn.Module):
    """
    Temporal analysis for disease progression modeling.
    Processes sequential blood test data.
    """
    
    def __init__(self,
                 feature_dim: int = 512,
                 hidden_dim: int = 256,
                 num_layers: int = 2):
        super().__init__()
        
        # LSTM for temporal modeling
        self.lstm = nn.LSTM(
            input_size=feature_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True
        )
        
        # Temporal attention
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
        
        # Progression prediction
        self.progression_head = nn.Linear(hidden_dim * 2, 3)  # stable, improving, worsening
        
        # Time-to-event prediction
        self.survival_head = nn.Linear(hidden_dim * 2, 1)  # Cox hazard
        
    def forward(self, 
               sequence: torch.Tensor,
               lengths: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Process temporal sequence.
        
        Args:
            sequence: (batch, seq_len, feature_dim)
            lengths: Optional sequence lengths
        """
        # LSTM encoding
        lstm_out, (h_n, c_n) = self.lstm(sequence)
        
        # Temporal attention
        attn_weights = F.softmax(self.attention(lstm_out), dim=1)
        context = (attn_weights * lstm_out).sum(dim=1)
        
        # Predictions
        progression = self.progression_head(context)
        hazard = self.survival_head(context)
        
        return {
            'progression': progression,
            'hazard': hazard,
            'attention_weights': attn_weights.squeeze(-1),
            'temporal_features': context
        }


# =============================================================================
# Unified Multi-Task Model
# =============================================================================

class UnifiedMultiTaskModel(nn.Module):
    """
    Unified Multi-Task Framework combining all modules.
    """
    
    def __init__(self,
                 feature_dim: int = 512,
                 num_classes: int = 2,
                 use_vision_language: bool = True,
                 use_causal: bool = True,
                 use_temporal: bool = True):
        super().__init__()
        
        self.feature_dim = feature_dim
        
        # Shared encoder
        self.encoder = SharedEncoder(feature_dim=feature_dim)
        
        # Multi-task heads
        self.multi_task_head = MultiTaskHead(feature_dim=feature_dim)
        
        # Optional modules
        self.use_vision_language = use_vision_language
        self.use_causal = use_causal
        self.use_temporal = use_temporal
        
        if use_vision_language:
            self.vl_module = VisionLanguageModule(visual_dim=feature_dim)
        
        if use_causal:
            self.causal_module = CausalModule(feature_dim=feature_dim)
        
        if use_temporal:
            self.temporal_module = TemporalModule(feature_dim=feature_dim)
    
    def forward(self,
               x: torch.Tensor,
               mode: str = 'classify',
               **kwargs) -> Dict[str, Any]:
        """
        Forward pass supporting multiple modes.
        
        Modes:
        - 'classify': Standard classification
        - 'multitask': All prediction heads
        - 'explain': Vision-language explanation
        - 'causal': Causal analysis
        - 'temporal': Temporal sequence analysis
        """
        outputs = {}
        
        # Encode
        if mode != 'temporal':
            features = self.encoder(x)
            outputs['features'] = features
        
        if mode == 'classify':
            outputs.update(self.multi_task_head(features))
            
        elif mode == 'multitask':
            outputs['tasks'] = self.multi_task_head(features)
            
        elif mode == 'explain' and self.use_vision_language:
            description = self.vl_module.generate_description(features)
            outputs['description'] = description
            
        elif mode == 'causal' and self.use_causal:
            causal_out = self.causal_module(features, intervene=kwargs.get('intervene', False))
            outputs.update(causal_out)
            
        elif mode == 'temporal' and self.use_temporal:
            # x should be (batch, seq_len, C, H, W)
            batch, seq_len = x.size(0), x.size(1)
            x_flat = x.view(batch * seq_len, *x.shape[2:])
            features_flat = self.encoder(x_flat)
            features_seq = features_flat.view(batch, seq_len, -1)
            
            temporal_out = self.temporal_module(features_seq)
            outputs.update(temporal_out)
        
        return outputs


# =============================================================================
# Factory
# =============================================================================

def create_multitask_model(config: str = 'full') -> UnifiedMultiTaskModel:
    """Create multi-task model."""
    configs = {
        'minimal': {'use_vision_language': False, 'use_causal': False, 'use_temporal': False},
        'vl_only': {'use_vision_language': True, 'use_causal': False, 'use_temporal': False},
        'full': {'use_vision_language': True, 'use_causal': True, 'use_temporal': True}
    }
    
    return UnifiedMultiTaskModel(**configs.get(config, configs['full']))
