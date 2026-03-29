"""
Hierarchical Interpretable Graph Model for Cell Morphology Reasoning
Combines: CNN-Graph hybrid, Pathway-aware GNN, and Hypergraph for multi-cell analysis

Paper 2: Interpretable Hierarchical Graph Neural Networks for Hematology
Merged from: 03_Interpretable_CNN_Graph, 07_PathwayAware_CellInteractions, 08_Hypergraph_MultiCellType
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_mean_pool
from torch_geometric.data import Data
from typing import Dict, List, Optional, Tuple


# =============================================================================
# Cell Feature Extraction (CNN Component)
# =============================================================================

class CellFeatureExtractor(nn.Module):
    """
    CNN-based feature extractor for individual cells.
    Extracts both visual features and morphological attributes.
    """
    
    def __init__(self, 
                 backbone: str = 'resnet18',
                 feature_dim: int = 256,
                 num_morphology_features: int = 8,
                 use_morphology: bool = True):
        super().__init__()
        
        self.feature_dim = feature_dim
        self.num_morphology_features = num_morphology_features
        self.use_morphology = use_morphology
        
        # Visual feature backbone
        if backbone == 'resnet18':
            import torchvision.models as models
            resnet = models.resnet18(pretrained=True)
            self.visual_encoder = nn.Sequential(*list(resnet.children())[:-1])
            visual_dim = 512
        else:
            self.visual_encoder = nn.Sequential(
                nn.Conv2d(3, 64, 7, stride=2, padding=3),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(64, 128, 3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d(1),
            )
            visual_dim = 128
        
        # Morphology prediction heads
        self.morphology_heads = nn.ModuleDict({
            'area': nn.Linear(visual_dim, 1),
            'eccentricity': nn.Linear(visual_dim, 1),
            'chromatin_density': nn.Linear(visual_dim, 1),
            'nc_ratio': nn.Linear(visual_dim, 1),
            'perimeter': nn.Linear(visual_dim, 1),
            'solidity': nn.Linear(visual_dim, 1),
            'texture_entropy': nn.Linear(visual_dim, 1),
            'circularity': nn.Linear(visual_dim, 1),
        })
        
        # Combine visual and morphology features
        self.feature_fusion = nn.Sequential(
            nn.Linear(visual_dim + num_morphology_features, feature_dim),
            nn.ReLU(),
            nn.LayerNorm(feature_dim)
        )
        
    def forward(self, cell_images: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Extract features from cell images.
        
        Args:
            cell_images: (N, C, H, W) tensor of cell images
            
        Returns:
            features: (N, feature_dim) combined features
            morphology: Dict of morphological predictions
        """
        # Visual features
        visual_features = self.visual_encoder(cell_images)
        visual_features = visual_features.view(visual_features.size(0), -1)
        
        # Predict morphological attributes
        morphology = {}
        morphology_list = []
        for name, head in self.morphology_heads.items():
            pred = torch.sigmoid(head(visual_features))  # Normalize to [0, 1]
            morphology[name] = pred
            morphology_list.append(pred)
        
        morphology_features = torch.cat(morphology_list, dim=-1)
        
        if not self.use_morphology:
            morphology_features = torch.zeros_like(morphology_features)

        # Fuse features
        combined = torch.cat([visual_features, morphology_features], dim=-1)
        features = self.feature_fusion(combined)
        
        return features, morphology


# =============================================================================
# Graph Construction
# =============================================================================

class CellGraphBuilder(nn.Module):
    """
    Builds cell-graphs from cell features and spatial coordinates.
    Supports multiple graph construction strategies.
    """
    
    def __init__(self, 
                 distance_threshold: float = 50.0,
                 k_neighbors: int = 5,
                 connection_type: str = 'knn'):
        super().__init__()
        
        self.distance_threshold = distance_threshold
        self.k_neighbors = k_neighbors
        self.connection_type = connection_type
        
    def forward(self,
                features: torch.Tensor,
                positions: torch.Tensor,
                batch_idx: Optional[torch.Tensor] = None) -> Data:
        """
        Build graph from cell features and positions.
        
        Args:
            features: (N, feature_dim) cell features
            positions: (N, 2) cell centroid positions
            batch_idx: (N,) batch indices for batched processing
            
        Returns:
            PyG Data object
        """
        N = features.size(0)
        
        if self.connection_type == 'radius':
            # Distance-based connections
            dist_matrix = torch.cdist(positions, positions)
            adj = (dist_matrix < self.distance_threshold) & (dist_matrix > 0)
            edge_index = adj.nonzero().t()
            
        elif self.connection_type == 'knn':
            # K-nearest neighbors
            dist_matrix = torch.cdist(positions, positions)
            _, indices = torch.topk(dist_matrix, k=min(self.k_neighbors + 1, N), 
                                   dim=1, largest=False)
            # Remove self-loops
            indices = indices[:, 1:]  # Skip first (self)
            
            # Build edge index
            src = torch.arange(N, device=features.device).unsqueeze(1).expand(-1, indices.size(1))
            edge_index = torch.stack([src.flatten(), indices.flatten()], dim=0)
            
        else:  # fully_connected
            src = torch.arange(N, device=features.device).unsqueeze(1).expand(N, N).flatten()
            dst = torch.arange(N, device=features.device).unsqueeze(0).expand(N, N).flatten()
            mask = src != dst
            edge_index = torch.stack([src[mask], dst[mask]], dim=0)
        
        return Data(x=features, edge_index=edge_index, pos=positions, batch=batch_idx)


# =============================================================================
# Graph Attention Network with Interpretability
# =============================================================================

class InterpretableGAT(nn.Module):
    """
    Graph Attention Network that provides interpretable attention weights.
    """
    
    def __init__(self,
                 in_dim: int = 256,
                 hidden_dim: int = 128,
                 out_dim: int = 64,
                 num_heads: int = 4,
                 num_layers: int = 3,
                 dropout: float = 0.1):
        super().__init__()
        
        self.num_layers = num_layers
        
        # GAT layers
        self.gat_layers = nn.ModuleList()
        self.gat_layers.append(
            GATConv(in_dim, hidden_dim, heads=num_heads, dropout=dropout)
        )
        
        for _ in range(num_layers - 2):
            self.gat_layers.append(
                GATConv(hidden_dim * num_heads, hidden_dim, heads=num_heads, dropout=dropout)
            )
        
        self.gat_layers.append(
            GATConv(hidden_dim * num_heads, out_dim, heads=1, concat=False, dropout=dropout)
        )
        
        # For storing attention weights
        self.attention_weights = []
        
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Forward pass with attention weight extraction.
        
        Returns:
            node_features: Updated node features
            attention_weights: List of attention weights per layer
        """
        self.attention_weights = []
        
        for i, layer in enumerate(self.gat_layers):
            x, (edge_idx, alpha) = layer(x, edge_index, return_attention_weights=True)
            self.attention_weights.append(alpha)
            
            if i < self.num_layers - 1:
                x = F.elu(x)
        
        return x, self.attention_weights


# =============================================================================
# Pathway-Aware Multi-Scale Graph (from 07_PathwayAware)
# =============================================================================

class PathwayAwareGNN(nn.Module):
    """
    Multi-scale GNN that models cell-cell interactions as biological pathways.
    
    Scales:
    1. Cell level: Individual cell features
    2. Pair level: Cell-cell interaction features
    3. Community level: Cell neighborhood features
    """
    
    def __init__(self,
                 cell_dim: int = 256,
                 pair_dim: int = 128,
                 community_dim: int = 64,
                 num_communities: int = 10):
        super().__init__()
        
        # Cell-level encoder
        self.cell_encoder = nn.Sequential(
            nn.Linear(cell_dim, cell_dim),
            nn.ReLU(),
            nn.LayerNorm(cell_dim)
        )
        
        # Pair-level (edge) encoder
        self.pair_encoder = nn.Sequential(
            nn.Linear(cell_dim * 2, pair_dim),
            nn.ReLU(),
            nn.LayerNorm(pair_dim)
        )
        
        # Cell-level GNN
        self.cell_gnn = GATConv(cell_dim, cell_dim // 2, heads=2)
        
        # Community aggregation
        self.num_communities = num_communities
        self.community_assignment = nn.Linear(cell_dim, num_communities)
        self.community_encoder = nn.Sequential(
            nn.Linear(cell_dim, community_dim),
            nn.ReLU(),
            nn.LayerNorm(community_dim)
        )
        
        # Multi-scale fusion
        self.fusion = nn.Linear(cell_dim + pair_dim + community_dim, cell_dim)
        
    def forward(self, 
                x: torch.Tensor, 
                edge_index: torch.Tensor,
                batch: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict]:
        """
        Multi-scale graph processing.
        
        Returns:
            features: Fused multi-scale features
            intermediates: Dict of intermediate representations
        """
        N = x.size(0)
        
        # Cell level
        cell_features = self.cell_encoder(x)
        cell_gnn_out = self.cell_gnn(cell_features, edge_index)
        
        # Pair level (aggregate edge features)
        src, dst = edge_index
        pair_input = torch.cat([cell_features[src], cell_features[dst]], dim=-1)
        pair_features = self.pair_encoder(pair_input)
        
        # Aggregate pair features to nodes
        pair_agg = torch.zeros(N, pair_features.size(-1), device=x.device)
        pair_agg.scatter_add_(0, dst.unsqueeze(-1).expand(-1, pair_features.size(-1)), pair_features)
        
        # Community level (soft clustering)
        community_logits = self.community_assignment(cell_features)
        community_weights = F.softmax(community_logits, dim=-1)
        
        # Pool by community
        community_features = torch.mm(community_weights.t(), cell_features)  # (C, cell_dim)
        community_features = self.community_encoder(community_features)  # (C, community_dim)
        
        # Assign community features back to nodes
        node_community = torch.mm(community_weights, community_features)  # (N, community_dim)
        
        # Fuse all scales
        fused = torch.cat([cell_gnn_out, pair_agg, node_community], dim=-1)
        out = self.fusion(fused)
        
        intermediates = {
            'cell_features': cell_gnn_out,
            'pair_features': pair_agg,
            'community_features': node_community,
            'community_assignments': community_weights
        }
        
        return out, intermediates


# =============================================================================
# Hypergraph Neural Network (from 08_Hypergraph)
# =============================================================================

class HypergraphConv(nn.Module):
    """
    Hypergraph convolution layer.
    A hyperedge can connect multiple nodes (not just pairs).
    """
    
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        
        self.node_transform = nn.Linear(in_dim, out_dim)
        # edge_features are aggregated from transformed nodes, so their
        # feature size is out_dim (not in_dim).
        self.edge_transform = nn.Linear(out_dim, out_dim)
        self.combine = nn.Linear(out_dim * 2, out_dim)
        
    def forward(self, 
                x: torch.Tensor,
                hyperedge_index: torch.Tensor,
                num_hyperedges: int) -> torch.Tensor:
        """
        Hypergraph convolution.
        
        Args:
            x: Node features (N, in_dim)
            hyperedge_index: (2, E) where [0] is node index, [1] is hyperedge index
            num_hyperedges: Number of hyperedges
            
        Returns:
            Updated node features (N, out_dim)
        """
        x.size(0)
        node_idx, edge_idx = hyperedge_index
        
        # Transform node features
        x_transformed = self.node_transform(x)
        
        # Aggregate nodes to hyperedges
        edge_features = torch.zeros(num_hyperedges, x_transformed.size(-1), device=x.device)
        edge_features.scatter_add_(0, 
            edge_idx.unsqueeze(-1).expand(-1, x_transformed.size(-1)), 
            x_transformed[node_idx]
        )
        
        # Count nodes per hyperedge for normalization
        edge_counts = torch.zeros(num_hyperedges, device=x.device)
        edge_counts.scatter_add_(0, edge_idx, torch.ones_like(edge_idx, dtype=torch.float))
        edge_features = edge_features / (edge_counts.unsqueeze(-1) + 1e-8)
        
        # Transform edge features
        edge_features = self.edge_transform(edge_features)
        
        # Aggregate hyperedges back to nodes
        node_messages = torch.zeros_like(x_transformed)
        node_messages.scatter_add_(0,
            node_idx.unsqueeze(-1).expand(-1, edge_features.size(-1)),
            edge_features[edge_idx]
        )
        
        # Combine with original
        combined = torch.cat([x_transformed, node_messages], dim=-1)
        return self.combine(combined)


class HypergraphModule(nn.Module):
    """
    Hypergraph neural network for modeling higher-order cell relationships.
    """
    
    def __init__(self,
                 in_dim: int = 256,
                 hidden_dim: int = 128,
                 out_dim: int = 64,
                 num_layers: int = 2):
        super().__init__()
        
        self.layers = nn.ModuleList()
        self.layers.append(HypergraphConv(in_dim, hidden_dim))
        
        for _ in range(num_layers - 2):
            self.layers.append(HypergraphConv(hidden_dim, hidden_dim))
        
        if num_layers > 1:
            self.layers.append(HypergraphConv(hidden_dim, out_dim))
        
    def forward(self, 
                x: torch.Tensor,
                hyperedge_index: torch.Tensor,
                num_hyperedges: int) -> torch.Tensor:
        """Forward through hypergraph layers."""
        for i, layer in enumerate(self.layers):
            x = layer(x, hyperedge_index, num_hyperedges)
            if i < len(self.layers) - 1:
                x = F.relu(x)
        return x


def build_hyperedges_from_positions(positions: torch.Tensor, 
                                    radius: float = 100.0,
                                    min_nodes: int = 3) -> Tuple[torch.Tensor, int]:
    """
    Build hyperedges based on spatial neighborhoods.
    Each node creates a hyperedge containing its neighbors within radius.
    """
    N = positions.size(0)
    dist_matrix = torch.cdist(positions, positions)
    
    node_indices = []
    edge_indices = []
    hyperedge_count = 0
    
    for i in range(N):
        neighbors = torch.where(dist_matrix[i] < radius)[0]
        if len(neighbors) >= min_nodes:
            for n in neighbors:
                node_indices.append(n.item())
                edge_indices.append(hyperedge_count)
            hyperedge_count += 1
    
    if hyperedge_count == 0:
        # Fallback: create hyperedges from all nodes
        return torch.tensor([[0], [0]], device=positions.device), 1
    
    hyperedge_index = torch.tensor([node_indices, edge_indices], 
                                   dtype=torch.long, 
                                   device=positions.device)
    
    return hyperedge_index, hyperedge_count


# =============================================================================
# Explanation Generation
# =============================================================================

class ExplanationGenerator(nn.Module):
    """
    Generates human-readable explanations from model predictions.
    """
    
    def __init__(self, feature_names: List[str] = None):
        super().__init__()
        
        self.feature_names = feature_names or [
            'area', 'eccentricity', 'chromatin_density', 'nc_ratio',
            'perimeter', 'solidity', 'texture_entropy', 'circularity'
        ]
        
    def generate_explanation(self,
                            morphology: Dict[str, torch.Tensor],
                            attention_weights: List[torch.Tensor],
                            prediction: torch.Tensor,
                            class_names: List[str] = ['Normal', 'Abnormal']) -> Dict:
        """
        Generate textual explanation.
        """
        pred_class = prediction.argmax(dim=-1).item()
        pred_prob = F.softmax(prediction, dim=-1)[0, pred_class].item()
        
        # Feature importance from morphology
        importance = {}
        for name, value in morphology.items():
            importance[name] = value.mean().item()
        
        # Sort features by importance
        sorted_features = sorted(importance.items(), key=lambda x: abs(x[1] - 0.5), reverse=True)
        
        # Generate explanation text
        explanation = {
            'prediction': class_names[pred_class],
            'confidence': pred_prob,
            'top_features': sorted_features[:3],
            'text': f"Predicted {class_names[pred_class]} with {pred_prob*100:.1f}% confidence. "
                   f"Key features: {sorted_features[0][0]} ({sorted_features[0][1]:.2f}), "
                   f"{sorted_features[1][0]} ({sorted_features[1][1]:.2f})."
        }
        
        return explanation


# =============================================================================
# Main Unified Model
# =============================================================================

class HierarchicalInterpretableGraphModel(nn.Module):
    """
    Unified Hierarchical Interpretable Graph Model for Hematology.
    
    Integrates:
    - CNN-based cell feature extraction with morphology prediction (03)
    - Pathway-aware multi-scale GNN (07)
    - Hypergraph for higher-order relationships (08)
    - Interpretable attention and explanation generation
    """
    
    def __init__(self,
                 num_classes: int = 2,
                 cell_feature_dim: int = 256,
                 gat_hidden_dim: int = 128,
                 gat_out_dim: int = 64,
                 num_gat_layers: int = 3,
                 use_pathway: bool = True,
                 use_hypergraph: bool = True,
                 use_graph_attention: bool = True,
                 use_morphology_prediction: bool = True):
        super().__init__()
        
        self.use_pathway = use_pathway
        self.use_hypergraph = use_hypergraph
        self.use_graph_attention = use_graph_attention
        self.use_morphology_prediction = use_morphology_prediction
        
        # Cell feature extraction
        self.cell_extractor = CellFeatureExtractor(
            feature_dim=cell_feature_dim,
            use_morphology=use_morphology_prediction
        )
        
        # Graph construction
        self.graph_builder = CellGraphBuilder(
            k_neighbors=5,
            connection_type='knn'
        )
        
        # Interpretable GAT
        self.gat = InterpretableGAT(
            in_dim=cell_feature_dim,
            hidden_dim=gat_hidden_dim,
            out_dim=gat_out_dim,
            num_layers=num_gat_layers
        )
        
        # Projection for non-graph (base CNN) mode
        if not use_graph_attention:
            self.cell_to_gat = nn.Linear(cell_feature_dim, gat_out_dim)
        
        # Pathway-aware module (optional)
        if use_pathway:
            self.pathway_module = PathwayAwareGNN(
                cell_dim=cell_feature_dim
            )
        
        # Hypergraph module (optional)
        if use_hypergraph:
            self.hypergraph_module = HypergraphModule(
                in_dim=gat_out_dim,
                hidden_dim=gat_hidden_dim,
                out_dim=gat_out_dim
            )
        
        # Final classifier
        final_dim = gat_out_dim
        if use_pathway:
            final_dim += cell_feature_dim
        if use_hypergraph:
            final_dim += gat_out_dim
            
        self.classifier = nn.Sequential(
            nn.Linear(final_dim, gat_hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(gat_hidden_dim, num_classes)
        )
        
        # Explanation generator
        self.explainer = ExplanationGenerator()
        
    def forward(self,
                cell_images: torch.Tensor,
                positions: torch.Tensor = None,
                batch_idx: Optional[torch.Tensor] = None,
                generate_explanation: bool = False) -> Dict[str, torch.Tensor]:
        """
        Forward pass through the hierarchical graph model.
        
        Args:
            cell_images: (N, C, H, W) cell image patches
            positions: (N, 2) cell centroid positions
            batch_idx: (N,) batch indices
            generate_explanation: Whether to generate textual explanations
            
        Returns:
            Dict with predictions, features, and optionally explanations
        """
        outputs = {}
        
        if positions is None:
             # Dummy positions for non-spatial datasets (create batch-level graph)
             positions = torch.zeros(cell_images.size(0), 2, device=cell_images.device)
        
        # Extract cell features
        cell_features, morphology = self.cell_extractor(cell_images)
        outputs['morphology'] = morphology
        
        graph_data = self.graph_builder(cell_features, positions, batch_idx)
        
        # GAT with attention
        if self.use_graph_attention:
            gat_features, attention_weights = self.gat(graph_data.x, graph_data.edge_index)
            outputs['attention_weights'] = attention_weights
        else:
            # Bypass GAT, project directly
            gat_features = self.cell_to_gat(cell_features)
            attention_weights = []
            outputs['attention_weights'] = attention_weights
        
        # Combine features
        combined = [gat_features]
        
        # Pathway module
        if self.use_pathway:
            pathway_out, pathway_intermediates = self.pathway_module(
                cell_features, graph_data.edge_index, batch_idx
            )
            combined.append(pathway_out)
            outputs['pathway'] = pathway_intermediates
        
        # Hypergraph module
        if self.use_hypergraph:
            hyperedge_index, num_hyperedges = build_hyperedges_from_positions(
                positions, radius=100.0
            )
            hypergraph_out = self.hypergraph_module(
                gat_features, hyperedge_index, num_hyperedges
            )
            combined.append(hypergraph_out)
        
        # Fuse and classify
        fused = torch.cat(combined, dim=-1)
        
        # Graph-level pooling
        if batch_idx is not None:
            pooled = global_mean_pool(fused, batch_idx)
        else:
            pooled = fused.mean(dim=0, keepdim=True)
        
        logits = self.classifier(pooled)
        outputs['logits'] = logits
        outputs['features'] = pooled
        
        # Generate explanation if requested
        if generate_explanation:
            outputs['explanation'] = self.explainer.generate_explanation(
                morphology, attention_weights, logits
            )
        
        return outputs


# =============================================================================
# Factory Function
# =============================================================================

def create_graph_model(
    config: str = 'full',
    num_classes: int = 2
) -> HierarchicalInterpretableGraphModel:
    """
    Create a hierarchical graph model.
    
    Args:
        config: 'gat_only', 'pathway', 'hypergraph', or 'full'
        num_classes: Number of output classes
        
    Returns:
        HierarchicalInterpretableGraphModel instance
    """
    configs = {
        'gat_only': {'use_pathway': False, 'use_hypergraph': False},
        'pathway': {'use_pathway': True, 'use_hypergraph': False},
        'hypergraph': {'use_pathway': False, 'use_hypergraph': True},
        'full': {'use_pathway': True, 'use_hypergraph': True},
    }
    
    cfg = configs.get(config, configs['full'])
    
    return HierarchicalInterpretableGraphModel(
        num_classes=num_classes,
        **cfg
    )
