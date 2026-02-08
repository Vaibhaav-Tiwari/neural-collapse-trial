"""
Phase 3: Dispersion Regularizer

Implements NC-aware geometry regularization to maintain feature diversity.

Core idea: Prevent neural collapse during training by maximizing within-class variance
while maintaining between-class separation.

Loss: L_disp = -log Tr(Σ_W) + λ * Σ exp(-||μ_c - μ_c'||²)
"""

import torch
import torch.nn as nn
from typing import Dict, Tuple
from collections import defaultdict


class RunningClassStats:
    """
    Maintains running estimates of class means and within-class covariance
    using exponential moving averages (EMA).
    
    Memory efficient: no need to store all samples.
    """
    
    def __init__(
        self,
        num_classes: int,
        feat_dim: int,
        momentum: float = 0.9,
        device: str = "cpu"
    ):
        """
        Args:
            num_classes: Number of classes
            feat_dim: Feature dimension (penultimate layer size)
            momentum: EMA momentum (higher = slower updates)
            device: Device
        """
        self.num_classes = num_classes
        self.feat_dim = feat_dim
        self.momentum = momentum
        self.device = device
        
        # Running estimates
        self.means = torch.zeros(num_classes, feat_dim, device=device)
        self.cov_trace = torch.zeros(num_classes, device=device)
        self.counts = torch.zeros(num_classes, device=device)
    
    @torch.no_grad()
    def update(self, features: torch.Tensor, labels: torch.Tensor) -> None:
        """
        Update running statistics with new batch.
        
        Args:
            features: Feature batch (batch_size, feat_dim)
            labels: Label batch (batch_size,)
        """
        for c in range(self.num_classes):
            mask = (labels == c)
            if mask.sum() == 0:
                continue
            
            feats_c = features[mask]
            
            # Batch mean
            mean_c = feats_c.mean(dim=0)
            
            # Batch trace (proxy for within-class variance)
            var_c = ((feats_c - mean_c) ** 2).sum(dim=1).mean()
            
            # EMA update
            self.means[c] = self.momentum * self.means[c] + (1.0 - self.momentum) * mean_c
            self.cov_trace[c] = self.momentum * self.cov_trace[c] + (1.0 - self.momentum) * var_c
            self.counts[c] += mask.sum()
    
    def within_class_trace(self) -> torch.Tensor:
        """
        Compute average within-class variance (trace).
        
        Returns:
            trace: Scalar tensor
        """
        return self.cov_trace.mean()
    
    def between_class_separation(self) -> torch.Tensor:
        """
        Compute mean pairwise distance between class means.
        
        Returns:
            separation: Scalar tensor (mean squared distance)
        """
        means = self.means
        
        # Compute all pairwise distances
        sep = 0.0
        count = 0
        for i in range(self.num_classes):
            for j in range(i + 1, self.num_classes):
                dist_sq = torch.norm(means[i] - means[j]) ** 2
                sep = sep + dist_sq
                count += 1
        
        if count > 0:
            return sep / count
        else:
            return torch.tensor(0.0, device=self.device)


def dispersion_loss(
    stats: RunningClassStats,
    lambda_sep: float = 1.0,
    eps: float = 1e-6
) -> torch.Tensor:
    """
    Compute dispersion regularization loss.
    
    L_disp = -log(Tr(Σ_W) + ε) + λ * mean_sep
    
    First term: maximize within-class variance (prevent collapse)
    Second term: maintain between-class separation
    
    Args:
        stats: RunningClassStats object
        lambda_sep: Weight for separation term
        eps: Numerical stability constant
    
    Returns:
        loss: Scalar loss value
    """
    # Maximize within-class variance (minimize variance loss)
    within = stats.within_class_trace()
    loss_within = -torch.log(within + eps)
    
    # Maintain between-class separation
    between = stats.between_class_separation()
    # Penalize if classes get too close (exp decays as distance increases)
    loss_between = torch.exp(-between)
    
    # Total loss
    loss = loss_within + lambda_sep * loss_between
    
    return loss


# Baseline Methods for Comparison

class EWC:
    """
    Elastic Weight Consolidation (Kirkpatrick et al., 2017).
    
    Protects important weights from previous tasks using Fisher Information Matrix.
    """
    
    def __init__(
        self,
        model: nn.Module,
        dataloader,
        device: str,
        lambda_ewc: float = 1000.0
    ):
        """
        Args:
            model: Neural network
            dataloader: Training data loader for computing Fisher matrix
            device: Device
            lambda_ewc: Regularization strength
        """
        self.lambda_ewc = lambda_ewc
        self.device = device
        
        # Store weights
        self.params = {
            n: p.clone().detach()
            for n, p in model.named_parameters()
        }
        
        # Compute Fisher matrix
        self.fisher = self._compute_fisher(model, dataloader)
    
    def _compute_fisher(self, model: nn.Module, dataloader) -> Dict[str, torch.Tensor]:
        """
        Compute empirical Fisher Information Matrix.
        
        Args:
            model: Neural network
            dataloader: Data loader
        
        Returns:
            fisher: Dict mapping parameter names to Fisher diagonals
        """
        fisher = {
            n: torch.zeros_like(p)
            for n, p in model.named_parameters()
        }
        
        model.eval()
        
        for x, y in dataloader:
            x, y = x.to(self.device), y.to(self.device)
            
            # Forward and loss
            logits = model(x)
            loss = nn.functional.cross_entropy(logits, y)
            
            # Backward to compute gradients
            model.zero_grad()
            loss.backward()
            
            # Accumulate Fisher: F = E[g g^T] ≈ g^2
            for n, p in model.named_parameters():
                if p.grad is not None:
                    fisher[n] += p.grad.data ** 2
        
        # Average over batches
        for n in fisher:
            fisher[n] /= len(dataloader)
        
        return fisher
    
    def penalty(self, model: nn.Module) -> torch.Tensor:
        """
        Compute EWC penalty.
        
        L_EWC = Σ_i F_i (θ_i - θ*_i)²
        
        Args:
            model: Current model
        
        Returns:
            penalty: Scalar loss
        """
        loss = 0.0
        
        for n, p in model.named_parameters():
            if n in self.fisher:
                loss = loss + (
                    self.fisher[n] * (p - self.params[n]) ** 2
                ).sum()
        
        return self.lambda_ewc * loss


class LwF:
    """
    Learning without Forgetting (Li & Hoiem, 2017).
    
    Uses knowledge distillation: match old task outputs on new task data.
    """
    
    def __init__(
        self,
        model_old: nn.Module,
        num_old_classes: int,
        num_new_classes: int,
        device: str,
        lambda_lwf: float = 1.0,
        temperature: float = 2.0
    ):
        """
        Args:
            model_old: Old model (frozen)
            num_old_classes: Number of old classes
            num_new_classes: Number of new classes
            device: Device
            lambda_lwf: Distillation weight
            temperature: Softness of KL divergence
        """
        self.model_old = model_old.eval()
        self.num_old_classes = num_old_classes
        self.num_new_classes = num_new_classes
        self.lambda_lwf = lambda_lwf
        self.temperature = temperature
        self.device = device
    
    def distillation_loss(
        self,
        model_new: nn.Module,
        x: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute KL divergence between old and new outputs on old classes.
        
        Args:
            model_new: New model
            x: Input batch
        
        Returns:
            loss: Scalar distillation loss
        """
        with torch.no_grad():
            logits_old = self.model_old(x)[:, :self.num_old_classes]
            p_old = torch.nn.functional.softmax(logits_old / self.temperature, dim=1)
        
        logits_new = model_new(x)[:, :self.num_old_classes]
        log_p_new = torch.nn.functional.log_softmax(logits_new / self.temperature, dim=1)
        
        # KL divergence
        loss = -torch.sum(p_old * log_p_new, dim=1).mean()
        
        return self.lambda_lwf * loss
