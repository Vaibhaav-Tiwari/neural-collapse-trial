"""
Neural Collapse metrics computation.

Implements NC1 (within-class collapse), NC2 (ETF alignment), NC3 (self-duality),
effective rank, and dormancy metrics from the paper.

References:
    Papyan et al. 2020: Neural Collapse Under MSE Loss: Proximity to and Dynamics on the Central Path
"""

import torch
import torch.nn as nn
from typing import Dict, Tuple
import numpy as np


def extract_features(model: nn.Module, dataloader, device: str = "cpu") -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Extract penultimate layer features and labels from entire dataloader.
    
    Args:
        model: Neural network with return_features=True support
        dataloader: Data loader
        device: Device to compute on
    
    Returns:
        features: (N, D) feature matrix
        labels: (N,) label vector
    """
    model.eval()
    all_features = []
    all_labels = []
    
    with torch.no_grad():
        for x, y in dataloader:
            x = x.to(device)
            _, h = model(x, return_features=True)
            all_features.append(h.cpu())
            all_labels.append(y.cpu())
    
    features = torch.cat(all_features, dim=0)
    labels = torch.cat(all_labels, dim=0)
    
    return features, labels


def compute_nc1(features: torch.Tensor, labels: torch.Tensor) -> float:
    """
    Compute NC1: Within-class variability collapse metric.
    
    NC1 = Tr(Σ_W) / Tr(Σ_B)
    
    Lower values indicate stronger collapse (features tightly clustered around class means).
    
    Args:
        features: (N, D) feature matrix
        labels: (N,) label vector
    
    Returns:
        nc1: NC1 score (scalar)
    """
    num_classes = len(torch.unique(labels))
    D = features.size(1)
    
    # Class means
    class_means = []
    within_class_cov = torch.zeros(D, D)
    
    for c in range(num_classes):
        mask = (labels == c)
        if mask.sum() == 0:
            continue
        
        feats_c = features[mask]  # (n_c, D)
        mean_c = feats_c.mean(dim=0)  # (D,)
        class_means.append(mean_c)
        
        # Within-class covariance for class c
        centered = feats_c - mean_c
        cov_c = (centered.T @ centered) / feats_c.size(0)
        within_class_cov += cov_c
    
    within_class_cov /= num_classes
    
    # Global mean
    global_mean = features.mean(dim=0)
    
    # Between-class covariance
    between_class_cov = torch.zeros(D, D)
    for c, mean_c in enumerate(class_means):
        diff = mean_c - global_mean
        between_class_cov += torch.outer(diff, diff)
    between_class_cov /= num_classes
    
    # NC1 = Tr(Σ_W) / Tr(Σ_B)
    tr_within = torch.trace(within_class_cov)
    tr_between = torch.trace(between_class_cov)
    
    nc1 = (tr_within / (tr_between + 1e-8)).item()
    
    return nc1


def compute_nc2(features: torch.Tensor, labels: torch.Tensor) -> float:
    """
    Compute NC2: Equiangular Tight Frame (ETF) alignment.
    
    NC2 measures alignment of class means to simplex ETF structure.
    Lower values indicate better ETF alignment.
    
    Args:
        features: (N, D) feature matrix
        labels: (N,) label vector
    
    Returns:
        nc2: NC2 score (scalar)
    """
    num_classes = len(torch.unique(labels))
    D = features.size(1)
    
    # Compute class means
    class_means = torch.zeros(num_classes, D)
    for c in range(num_classes):
        mask = (labels == c)
        if mask.sum() > 0:
            class_means[c] = features[mask].mean(dim=0)
    
    # Normalize class means
    class_means = class_means / (torch.norm(class_means, dim=1, keepdim=True) + 1e-8)
    
    # Compute pairwise cosines
    gram = class_means @ class_means.T  # (C, C)
    
    # ETF has off-diagonal elements = -1/(C-1)
    expected_value = -1.0 / (num_classes - 1)
    
    # NC2 = mean absolute difference from expected
    off_diag_sum = 0.0
    count = 0
    for i in range(num_classes):
        for j in range(i + 1, num_classes):
            off_diag_sum += (gram[i, j] - expected_value).abs().item()
            count += 1
    
    nc2 = off_diag_sum / max(count, 1)
    
    return nc2


def compute_nc3(model: nn.Module, features: torch.Tensor, labels: torch.Tensor, 
                device: str = "cpu") -> float:
    """
    Compute NC3: Self-duality (classifier weights alignment with class means).
    
    Lower values indicate better alignment (w^(c) ∝ h̄^(c)).
    
    Args:
        model: Neural network (to access classifier weights)
        features: (N, D) feature matrix
        labels: (N,) label vector
        device: Device
    
    Returns:
        nc3: NC3 score (scalar)
    """
    num_classes = len(torch.unique(labels))
    
    # Get classifier weights
    W = model.fc.weight.data  # (num_classes, D)
    
    # Compute class means
    class_means = torch.zeros(num_classes, W.size(1), device=device)
    for c in range(num_classes):
        mask = (labels == c)
        if mask.sum() > 0:
            class_means[c] = features[mask].mean(dim=0)
    
    # Normalize both
    W_norm = W / (torch.norm(W, dim=1, keepdim=True) + 1e-8)
    M_norm = class_means / (torch.norm(class_means, dim=1, keepdim=True) + 1e-8)
    
    # Cosine similarity between w^(c) and h̄^(c)
    cosine_sims = (W_norm * M_norm).sum(dim=1)
    
    # NC3 = mean(cosine_sim) - 1 (ideally should be 1)
    nc3 = (cosine_sims.mean().item() - 1.0)
    
    return nc3


def compute_effective_rank(features: torch.Tensor) -> float:
    """
    Compute effective rank via exponential entropy of singular values.
    
    srank(A) = exp(-Σ_i p_i log(p_i))
    where p_i = σ_i / Σ_j σ_j (normalized singular values).
    
    Effective rank close to D indicates full-rank; close to 1 indicates rank deficiency.
    
    Args:
        features: (N, D) feature matrix
    
    Returns:
        erank: Effective rank (scalar)
    """
    # Compute SVD
    U, S, Vh = torch.linalg.svd(features, full_matrices=False)
    
    # Normalize singular values to probabilities
    p = S / S.sum()
    
    # Entropy: Σ_i p_i log(p_i)
    entropy = -(p * torch.log(p + 1e-10)).sum()
    
    # Effective rank
    erank = torch.exp(entropy).item()
    
    return erank


def compute_dead_relu_ratio(model: nn.Module, dataloader, layer_name: str = None,
                           threshold: float = 1e-5, device: str = "cpu") -> float:
    """
    Compute ratio of "dead" ReLU neurons (neurons that never activate above threshold).
    
    Args:
        model: Neural network
        dataloader: Data loader for computing activations
        layer_name: Name of ReLU layer (if None, use all ReLU layers)
        threshold: Activation threshold for "alive"
        device: Device
    
    Returns:
        dead_ratio: Ratio of dead neurons (0.0 to 1.0)
    """
    model.eval()
    
    # Register hooks to capture activations
    activations = {}
    
    def get_activation(name):
        def hook(model, input, output):
            activations[name] = output.detach()
        return hook
    
    # Register hooks on ReLU layers
    hooks = []
    for name, module in model.named_modules():
        if isinstance(module, nn.ReLU):
            if layer_name is None or layer_name in name:
                hooks.append(module.register_forward_hook(get_activation(name)))
    
    # Forward pass to collect activations
    with torch.no_grad():
        for x, _ in dataloader:
            x = x.to(device)
            model(x)
    
    # Remove hooks
    for hook in hooks:
        hook.remove()
    
    # Compute dead neuron ratio
    total_dead = 0
    total_neurons = 0
    
    for name, act in activations.items():
        # act: (total_batch_size, num_neurons) or similar
        # Flatten and check which neurons never exceed threshold
        act_flat = act.view(-1, act.size(-1)) if len(act.shape) > 2 else act
        
        max_activations = act_flat.max(dim=0).values
        dead = (max_activations < threshold).sum().item()
        
        total_dead += dead
        total_neurons += max_activations.size(0)
    
    if total_neurons == 0:
        return 0.0
    
    dead_ratio = total_dead / total_neurons
    
    return dead_ratio


def compute_all_nc_metrics(model: nn.Module, dataloader, device: str = "cpu") -> Dict[str, float]:
    """
    Compute all Neural Collapse metrics in one pass.
    
    Args:
        model: Neural network
        dataloader: Data loader
        device: Device
    
    Returns:
        metrics: Dictionary with keys: nc1, nc2, nc3, eff_rank
    """
    features, labels = extract_features(model, dataloader, device)
    
    nc1 = compute_nc1(features, labels)
    nc2 = compute_nc2(features, labels)
    nc3 = compute_nc3(model, features, labels, device)
    eff_rank = compute_effective_rank(features)
    
    return {
        "nc1": nc1,
        "nc2": nc2,
        "nc3": nc3,
        "eff_rank": eff_rank
    }
