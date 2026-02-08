"""
Causal interventions for manipulating Neural Collapse.

Implements label smoothing, temperature scaling, and direct rank control (PCA, orthogonal expansion).
Used to establish causality: NC severity -> forgetting magnitude.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


def label_smoothing_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float
) -> torch.Tensor:
    """
    Label smoothing regularization.
    
    Prevents hard clustering of features by smoothing target distribution.
    y_smooth = (1-α) * y_true + α * uniform
    
    Args:
        logits: Classification logits (batch_size, num_classes)
        targets: Target labels (batch_size,)
        alpha: Smoothing strength (0 = no smoothing, 1 = uniform)
    
    Returns:
        loss: Scalar loss value
    """
    num_classes = logits.size(1)
    
    # One-hot encode
    y_onehot = F.one_hot(targets, num_classes=num_classes).float()
    
    # Smooth
    y_smooth = (1.0 - alpha) * y_onehot + (alpha / num_classes)
    
    # Cross-entropy
    loss = -(y_smooth * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
    
    return loss


def temperature_scale_logits(
    logits: torch.Tensor,
    T: float
) -> torch.Tensor:
    """
    Temperature scaling for logits.
    
    Softens probability distribution: higher T -> softer probabilities.
    Prevents tight clustering of features around class means.
    
    Args:
        logits: Classification logits (batch_size, num_classes)
        T: Temperature (T=1 is standard, T>1 softens, T<1 hardens)
    
    Returns:
        scaled_logits: Scaled logits
    """
    return logits / T


def compute_pca_projection(
    features: torch.Tensor,
    k: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute PCA projection to top-k principal components.
    
    Used to directly control representation rank and induce collapse.
    
    Args:
        features: Feature matrix (N, D)
        k: Number of principal components to keep
    
    Returns:
        V_k: Projection matrix (D, k) - top k eigenvectors
        mean: Mean of features (D,)
    """
    with torch.no_grad():
        # Center features
        mean = features.mean(dim=0, keepdim=True)
        centered = features - mean
        
        # SVD
        U, S, Vh = torch.linalg.svd(centered, full_matrices=False)
        
        # Top-k eigenvectors (right singular vectors)
        V_k = Vh[:k].T  # (D, k)
        
        return V_k, mean.squeeze(0)


def apply_pca_projection(
    features: torch.Tensor,
    V_k: torch.Tensor,
    mean: torch.Tensor
) -> torch.Tensor:
    """
    Apply PCA projection to features.
    
    Args:
        features: Feature matrix (N, D)
        V_k: Projection matrix (D, k)
        mean: Feature mean (D,)
    
    Returns:
        projected: Projected features (N, k)
    """
    # Center
    centered = features - mean.unsqueeze(0)
    
    # Project
    projected = centered @ V_k
    
    return projected


def random_orthogonal_expansion(
    d: int,
    d_expanded: int,
    device: str = "cpu"
) -> torch.Tensor:
    """
    Create random orthogonal expansion matrix Q ∈ R^(d_expanded × d).
    
    Used to artificially increase feature dimensionality without changing task accuracy.
    Q^T Q = I and QQ^T ≈ I (approximately preserves distances).
    
    Args:
        d: Original dimension
        d_expanded: Expanded dimension (d_expanded >= d)
        device: Device
    
    Returns:
        Q: Orthogonal matrix (d_expanded, d)
    """
    # Random matrix
    A = torch.randn(d_expanded, d, device=device)
    
    # QR decomposition to orthogonalize
    Q, R = torch.linalg.qr(A)
    
    return Q[:d_expanded, :d]


class InterventionTrainer:
    """
    Wrapper for training with interventions.
    
    Applies label smoothing, temperature scaling, or PCA projection during/after training.
    """
    
    def __init__(self, model: nn.Module, device: str):
        self.model = model
        self.device = device
    
    def train_with_label_smoothing(
        self,
        loader,
        optimizer,
        epochs: int = 5,
        alpha: float = 0.1
    ) -> None:
        """
        Train with label smoothing regularization.
        
        Args:
            loader: Training data loader
            optimizer: Optimizer
            epochs: Number of epochs
            alpha: Label smoothing strength
        """
        self.model.train()
        
        for _ in range(epochs):
            for x, y in loader:
                x, y = x.to(self.device), y.to(self.device)
                
                logits = self.model(x)
                loss = label_smoothing_loss(logits, y, alpha)
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        
        self.model.eval()
    
    def train_with_temperature(
        self,
        loader,
        optimizer,
        epochs: int = 5,
        T: float = 1.5
    ) -> None:
        """
        Train with temperature scaling.
        
        Args:
            loader: Training data loader
            optimizer: Optimizer
            epochs: Number of epochs
            T: Temperature value
        """
        self.model.train()
        
        for _ in range(epochs):
            for x, y in loader:
                x, y = x.to(self.device), y.to(self.device)
                
                logits = self.model(x)
                scaled_logits = temperature_scale_logits(logits, T)
                loss = F.cross_entropy(scaled_logits, y)
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        
        self.model.eval()
    
    def project_features_pca(
        self,
        loader,
        k: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Extract features and project to PCA subspace.
        
        Args:
            loader: Data loader
            k: Number of components to keep
        
        Returns:
            V_k: Projection matrix (feat_dim, k)
            mean: Feature mean (feat_dim,)
        """
        # Extract features
        self.model.eval()
        all_features = []
        
        with torch.no_grad():
            for x, _ in loader:
                x = x.to(self.device)
                _, h = self.model(x, return_features=True)
                all_features.append(h.cpu())
        
        features = torch.cat(all_features, dim=0)
        
        # Compute PCA
        V_k, mean = compute_pca_projection(features, k)
        
        return V_k, mean
