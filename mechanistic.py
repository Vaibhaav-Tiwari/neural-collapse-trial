"""
Phase 2: Mechanistic Pipeline

Tracks dormancy emergence, effective rank collapse, and neural collapse timing.
Validates causal chain: dormancy -> rank deficiency -> NC1 collapse -> forgetting.
"""

import torch
import torch.nn as nn
from typing import Dict, Tuple, List
from metrics_nc import extract_features, compute_nc1, compute_effective_rank, compute_dead_relu_ratio


def track_dormancy_per_layer(
    model: nn.Module,
    dataloader,
    device: str,
    threshold: float = 1e-5
) -> Dict[str, float]:
    """
    Compute dead ReLU ratio per layer.
    
    Args:
        model: Neural network
        dataloader: Data loader for computing activations
        device: Device
        threshold: Activation threshold for "alive"
    
    Returns:
        dormancy: Dict mapping layer name to dead ratio
    """
    model.eval()
    
    # Collect max activations per neuron per layer
    layer_activations = {}
    
    def get_activation_hook(name):
        def hook(module, input, output):
            if name not in layer_activations:
                layer_activations[name] = []
            # Max activation per neuron across batch
            if len(output.shape) > 2:
                # Conv layer: (batch, channels, h, w)
                act_flat = output.view(output.size(0), output.size(1), -1).max(dim=2).values
            else:
                # Linear layer: (batch, features)
                act_flat = output
            layer_activations[name].append(act_flat.detach().cpu())
        return hook
    
    # Register hooks on ReLU layers
    hooks = []
    for name, module in model.named_modules():
        if isinstance(module, nn.ReLU):
            hooks.append(module.register_forward_hook(get_activation_hook(name)))
    
    # Forward pass
    with torch.no_grad():
        for x, _ in dataloader:
            x = x.to(device)
            model(x)
    
    # Remove hooks
    for hook in hooks:
        hook.remove()
    
    # Compute dead ratio per layer
    dormancy = {}
    for layer_name, activations in layer_activations.items():
        # Concatenate all batches: (total_samples, num_neurons)
        all_acts = torch.cat(activations, dim=0)
        
        # Max activation per neuron
        max_per_neuron = all_acts.max(dim=0).values
        
        # Dead: never exceed threshold
        dead_count = (max_per_neuron < threshold).sum().item()
        total_neurons = max_per_neuron.size(0)
        
        dead_ratio = dead_count / total_neurons if total_neurons > 0 else 0.0
        
        # Simplify layer name for readability
        simple_name = layer_name.split('.')[-2] if '.' in layer_name else layer_name
        dormancy[simple_name] = dead_ratio
    
    return dormancy


def track_mechanistic_metrics(
    model: nn.Module,
    train_loader,
    test_loader,
    optimizer,
    device: str,
    epochs: int = 30,
    log_every: int = 1
) -> Dict:
    """
    Track NC1, effective rank, and dormancy over training epochs.
    
    Args:
        model: Neural network
        train_loader: Training data loader
        test_loader: Test data loader (for metrics)
        optimizer: Optimizer
        device: Device
        epochs: Number of training epochs
        log_every: Log every N epochs
    
    Returns:
        logs: Dict with 'epoch', 'nc1', 'rank', 'dormancy', 'train_loss'
    """
    logs = {
        'epoch': [],
        'nc1': [],
        'rank': [],
        'dormancy': {},
        'train_loss': []
    }
    
    model.train()
    
    for epoch in range(epochs):
        # Training
        epoch_loss = 0.0
        num_batches = 0
        
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = nn.functional.cross_entropy(logits, y)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            num_batches += 1
        
        avg_loss = epoch_loss / max(num_batches, 1)
        
        # Log metrics periodically
        if epoch % log_every == 0:
            print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f}")
            
            # Extract features and compute metrics
            features, labels = extract_features(model, test_loader, device)
            
            nc1 = compute_nc1(features, labels)
            rank = compute_effective_rank(features)
            
            # Track dormancy per layer
            dormancy_dict = track_dormancy_per_layer(model, test_loader, device)
            
            logs['epoch'].append(epoch)
            logs['nc1'].append(nc1)
            logs['rank'].append(rank)
            logs['train_loss'].append(avg_loss)
            
            # Initialize dormancy lists if needed
            for layer_name, ratio in dormancy_dict.items():
                if layer_name not in logs['dormancy']:
                    logs['dormancy'][layer_name] = []
                logs['dormancy'][layer_name].append(ratio)
            
            print(f"  NC1: {nc1:.4f}, Rank: {rank:.2f}")
            print(f"  Dormancy: {dormancy_dict}")
    
    return logs


def compute_temporal_ordering(logs: Dict) -> Dict[str, float]:
    """
    Analyze temporal ordering of mechanistic variables.
    
    Computes when each variable starts changing significantly.
    
    Args:
        logs: Logs from track_mechanistic_metrics
    
    Returns:
        onsets: Dict with 'dormancy_onset', 'rank_onset', 'nc1_onset' (epoch numbers)
    """
    onsets = {}
    
    # Find onset of dormancy (first significant increase)
    if 'dormancy' in logs and len(logs['dormancy']) > 0:
        first_layer = list(logs['dormancy'].keys())[0]
        dormancy_vals = logs['dormancy'][first_layer]
        
        # Onset: when dormancy exceeds 0.1 (10%)
        for i, val in enumerate(dormancy_vals):
            if val > 0.1:
                onsets['dormancy_onset'] = logs['epoch'][i]
                break
        else:
            onsets['dormancy_onset'] = None
    
    # Find onset of rank collapse (when rank drops below 70% of initial)
    if len(logs['rank']) > 0:
        initial_rank = logs['rank'][0]
        threshold = initial_rank * 0.7
        
        for i, val in enumerate(logs['rank']):
            if val < threshold:
                onsets['rank_onset'] = logs['epoch'][i]
                break
        else:
            onsets['rank_onset'] = None
    
    # Find onset of NC1 collapse (when NC1 drops below 0.1)
    if len(logs['nc1']) > 0:
        for i, val in enumerate(logs['nc1']):
            if val < 0.1:
                onsets['nc1_onset'] = logs['epoch'][i]
                break
        else:
            onsets['nc1_onset'] = None
    
    return onsets
