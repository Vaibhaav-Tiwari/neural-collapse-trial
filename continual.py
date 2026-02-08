"""
Continual learning training loop and evaluation utilities.

Implements standard SGD training with optional interventions (label smoothing, temperature scaling).
Tracks forgetting as max drop in accuracy on previous tasks.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from typing import Tuple, List, Dict


def train_task(
    model: nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    device: str,
    epochs: int = 5,
    temp: float = 1.0,
    ls_alpha: float = 0.0,
    verbose: bool = True
) -> None:
    """
    Train model on a single task.
    
    Args:
        model: Neural network
        loader: Training data loader
        optimizer: Optimizer (e.g., SGD)
        device: Device to train on
        epochs: Number of training epochs
        temp: Temperature for logit scaling (>1 softens probabilities)
        ls_alpha: Label smoothing strength (0 = no smoothing, 1 = uniform)
        verbose: Whether to print progress
    """
    model.train()
    
    iterator = enumerate(loader)
    if verbose:
        iterator = tqdm(iterator, total=len(loader), desc="Training")
    
    for epoch in range(epochs):
        if verbose and epoch > 0:
            iterator = tqdm(enumerate(loader), total=len(loader), desc=f"Epoch {epoch+1}/{epochs}")
        
        for batch_idx, (x, y) in enumerate(loader):
            x, y = x.to(device), y.to(device)
            
            # Forward pass
            logits = model(x)
            
            # Optional: temperature scaling
            if temp != 1.0:
                logits = logits / temp
            
            # Compute loss
            if ls_alpha > 0.0:
                # Label smoothing loss
                num_classes = logits.size(1)
                y_onehot = F.one_hot(y, num_classes=num_classes).float()
                y_smooth = (1.0 - ls_alpha) * y_onehot + (ls_alpha / num_classes)
                loss = -(y_smooth * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
            else:
                # Standard cross-entropy
                loss = F.cross_entropy(logits, y)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    
    model.eval()


def eval_task(model: nn.Module, loader, device: str) -> float:
    """
    Evaluate model accuracy on a task.
    
    Args:
        model: Neural network
        loader: Evaluation data loader
        device: Device to evaluate on
    
    Returns:
        accuracy: Fraction of correct predictions (0.0 to 1.0)
    """
    model.eval()
    correct, total = 0, 0
    
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            preds = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    
    accuracy = correct / total if total > 0 else 0.0
    return accuracy


def compute_forgetting(accuracy_matrix: List[List[float]]) -> List[float]:
    """
    Compute forgetting metric for each task.
    
    Forgetting of task i = max(Accuracy[k, i] for k <= i) - Accuracy[final, i]
    
    Args:
        accuracy_matrix: (num_tasks, num_tasks) matrix where element [i, j]
                        is accuracy on task j after training through task i.
    
    Returns:
        forgetting: List of forgetting values per task
    """
    num_tasks = len(accuracy_matrix)
    forgetting = []
    
    for task_id in range(num_tasks - 1):  # Not counting last task
        # Max accuracy on task_id achieved up to task_id
        max_acc = max(accuracy_matrix[k][task_id] for k in range(task_id + 1))
        # Final accuracy on task_id after all training
        final_acc = accuracy_matrix[-1][task_id]
        # Forgetting
        forget = max_acc - final_acc
        forgetting.append(forget)
    
    return forgetting


def continual_learning_benchmark(
    model: nn.Module,
    train_loaders: List,
    test_loaders: List,
    optimizer: torch.optim.Optimizer,
    device: str,
    epochs_per_task: int = 5,
    temp: float = 1.0,
    ls_alpha: float = 0.0
) -> Tuple[List[List[float]], List[float]]:
    """
    Run continual learning benchmark: sequential task learning with forgetting evaluation.
    
    Args:
        model: Neural network
        train_loaders: List of training data loaders (one per task)
        test_loaders: List of test data loaders (one per task)
        optimizer: Optimizer
        device: Device
        epochs_per_task: Epochs per task
        temp: Temperature scaling
        ls_alpha: Label smoothing
    
    Returns:
        accuracy_matrix: (num_tasks, num_tasks) accuracy matrix
        forgetting: List of forgetting values per task
    """
    num_tasks = len(train_loaders)
    accuracy_matrix = []
    
    for task_id in range(num_tasks):
        print(f"\n--- Task {task_id + 1}/{num_tasks} ---")
        
        # Train on task
        train_task(
            model,
            train_loaders[task_id],
            optimizer,
            device,
            epochs=epochs_per_task,
            temp=temp,
            ls_alpha=ls_alpha,
            verbose=True
        )
        
        # Evaluate on all tasks seen so far
        task_accs = []
        for eval_task_id in range(task_id + 1):
            acc = eval_task(model, test_loaders[eval_task_id], device)
            task_accs.append(acc)
            print(f"  Task {eval_task_id + 1} accuracy: {acc:.4f}")
        
        accuracy_matrix.append(task_accs)
    
    # Compute forgetting
    forgetting = compute_forgetting(accuracy_matrix)
    avg_forgetting = sum(forgetting) / len(forgetting) if forgetting else 0.0
    
    print(f"\n=== Summary ===")
    print(f"Forgetting per task: {[f'{f:.4f}' for f in forgetting]}")
    print(f"Average forgetting: {avg_forgetting:.4f}")
    
    return accuracy_matrix, forgetting
