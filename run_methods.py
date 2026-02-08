"""
Phase 3: Dispersion Regularizer + Baselines Runner

Implements and compares:
1. Fine-tuning (FT) baseline
2. EWC (Elastic Weight Consolidation)
3. DispReg (Proposed dispersion regularizer)
4. EWC + DispReg (Hybrid)

Produces results table comparing methods on accuracy and forgetting.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import os
from typing import List, Dict, Tuple

from data import make_split_cifar10
from models import ResNet18Features
from continual import eval_task
from metrics_nc import compute_all_nc_metrics, extract_features, compute_nc1
from dispersion import RunningClassStats, dispersion_loss, EWC
from viz import plot_method_comparison


def train_task_dispreg(
    model: nn.Module,
    loader,
    optimizer,
    stats: RunningClassStats,
    device: str,
    epochs: int = 5,
    gamma: float = 0.1,
    lambda_sep: float = 1.0,
    verbose: bool = True
) -> None:
    """
    Train with dispersion regularization.
    
    Args:
        model: Neural network
        loader: Training data loader
        optimizer: Optimizer
        stats: RunningClassStats for tracking class statistics
        device: Device
        epochs: Training epochs
        gamma: Regularization strength
        lambda_sep: Weight for separation term
        verbose: Print progress
    """
    model.train()
    
    for epoch in range(epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            
            # Forward pass with feature extraction
            logits, feats = model(x, return_features=True)
            
            # Cross-entropy loss
            ce_loss = F.cross_entropy(logits, y)
            
            # Update running statistics
            stats.update(feats.detach(), y)
            
            # Dispersion regularization
            disp_loss = dispersion_loss(stats, lambda_sep=lambda_sep)
            
            # Total loss
            total_loss = ce_loss + gamma * disp_loss
            
            # Backward
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
        
        if verbose and (epoch + 1) % 2 == 0:
            print(f"  Epoch {epoch+1}/{epochs} - CE: {ce_loss.item():.4f}, Disp: {disp_loss.item():.4f}")
    
    model.eval()


def train_task_ewc(
    model: nn.Module,
    loader,
    optimizer,
    device: str,
    ewc_obj: EWC = None,
    epochs: int = 5,
    verbose: bool = True
) -> None:
    """
    Train with EWC penalty.
    
    Args:
        model: Neural network
        loader: Training data loader
        optimizer: Optimizer
        device: Device
        ewc_obj: EWC object (None for first task)
        epochs: Training epochs
        verbose: Print progress
    """
    model.train()
    
    for epoch in range(epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            
            logits = model(x)
            ce_loss = F.cross_entropy(logits, y)
            
            # Add EWC penalty if provided
            ewc_penalty = ewc_obj.penalty(model) if ewc_obj else 0.0
            
            total_loss = ce_loss + ewc_penalty
            
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
        
        if verbose and (epoch + 1) % 2 == 0:
            print(f"  Epoch {epoch+1}/{epochs} - CE: {ce_loss.item():.4f}")
    
    model.eval()


def train_task_ewc_dispreg(
    model: nn.Module,
    loader,
    optimizer,
    stats: RunningClassStats,
    device: str,
    ewc_obj: EWC = None,
    epochs: int = 5,
    gamma: float = 0.1,
    verbose: bool = True
) -> None:
    """
    Train with both EWC and dispersion regularization (hybrid).
    
    Args:
        model: Neural network
        loader: Training data loader
        optimizer: Optimizer
        stats: RunningClassStats
        device: Device
        ewc_obj: EWC object
        epochs: Training epochs
        gamma: DispReg strength
        verbose: Print progress
    """
    model.train()
    
    for epoch in range(epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            
            logits, feats = model(x, return_features=True)
            ce_loss = F.cross_entropy(logits, y)
            
            # Dispersion loss
            stats.update(feats.detach(), y)
            disp_loss = dispersion_loss(stats)
            
            # EWC penalty
            ewc_penalty = ewc_obj.penalty(model) if ewc_obj else 0.0
            
            # Total
            total_loss = ce_loss + gamma * disp_loss + ewc_penalty
            
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
        
        if verbose and (epoch + 1) % 2 == 0:
            print(f"  Epoch {epoch+1}/{epochs} - CE: {ce_loss:.4f}, Disp: {disp_loss:.4f}")
    
    model.eval()


def run_baseline_comparison(
    train_loaders: List,
    test_loaders: List,
    device: str,
    epochs_per_task: int = 5,
    learning_rate: float = 0.1
) -> Dict[str, Dict]:
    """
    Run all methods and collect results.
    
    Args:
        train_loaders: Training data loaders
        test_loaders: Test data loaders
        device: Device
        epochs_per_task: Epochs per task
        learning_rate: Learning rate
    
    Returns:
        results: Dict with results for each method
    """
    num_tasks = len(train_loaders)
    methods = ['ft', 'ewc', 'dispreg', 'ewc_dispreg']
    
    results = {m: {'accuracies': [], 'forgetting': []} for m in methods}
    
    for method in methods:
        print(f"\n=== Method: {method.upper()} ===")
        
        model = ResNet18Features(num_classes=2).to(device)
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=learning_rate,
            momentum=0.9,
            weight_decay=5e-4
        )
        
        # Initialize stats for DispReg
        stats = RunningClassStats(num_classes=2, feat_dim=512, device=device)
        
        ewc_obj = None
        accuracy_history = []
        
        for task_id in range(num_tasks):
            print(f"\nTask {task_id + 1}/{num_tasks}")
            
            # Train
            if method == 'ft':
                # Standard fine-tuning
                model.train()
                for epoch in range(epochs_per_task):
                    for x, y in train_loaders[task_id]:
                        x, y = x.to(device), y.to(device)
                        logits = model(x)
                        loss = F.cross_entropy(logits, y)
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                model.eval()
            
            elif method == 'ewc':
                # EWC
                train_task_ewc(
                    model,
                    train_loaders[task_id],
                    optimizer,
                    device,
                    ewc_obj=ewc_obj,
                    epochs=epochs_per_task,
                    verbose=False
                )
                
                # Learn Fisher matrix for this task
                if task_id < num_tasks - 1:
                    ewc_obj = EWC(model, train_loaders[task_id], device, lambda_ewc=1000.0)
            
            elif method == 'dispreg':
                train_task_dispreg(
                    model,
                    train_loaders[task_id],
                    optimizer,
                    stats,
                    device,
                    epochs=epochs_per_task,
                    gamma=0.1,
                    verbose=False
                )
            
            elif method == 'ewc_dispreg':
                train_task_ewc_dispreg(
                    model,
                    train_loaders[task_id],
                    optimizer,
                    stats,
                    device,
                    ewc_obj=ewc_obj,
                    epochs=epochs_per_task,
                    gamma=0.1,
                    verbose=False
                )
                
                # Learn Fisher for next task
                if task_id < num_tasks - 1:
                    ewc_obj = EWC(model, train_loaders[task_id], device, lambda_ewc=1000.0)
            
            # Evaluate on all tasks
            task_accs = []
            for eval_id in range(task_id + 1):
                acc = eval_task(model, test_loaders[eval_id], device)
                task_accs.append(acc)
                print(f"  Task {eval_id + 1}: {acc:.4f}")
            
            accuracy_history.append(task_accs)
        
        # Compute final accuracies and forgetting
        final_accs = [accuracy_history[-1][i] for i in range(num_tasks - 1)]
        initial_accs = [accuracy_history[i][i] for i in range(num_tasks - 1)]
        forgetting = [initial_accs[i] - final_accs[i] for i in range(len(initial_accs))]
        
        results[method]['accuracies'] = final_accs
        results[method]['forgetting'] = forgetting
        
        avg_acc = sum(final_accs) / len(final_accs) if final_accs else 0.0
        avg_forget = sum(forgetting) / len(forgetting) if forgetting else 0.0
        
        print(f"\nMethod {method.upper()} Results:")
        print(f"  Avg Accuracy: {avg_acc:.4f}")
        print(f"  Avg Forgetting: {avg_forget:.4f}")
    
    return results


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    
    os.makedirs("results", exist_ok=True)
    
    # Load data
    print("Loading Split-CIFAR10...")
    train_loaders, test_loaders = make_split_cifar10(batch_size=128)
    
    # Run comparisons
    results = run_baseline_comparison(
        train_loaders,
        test_loaders,
        device,
        epochs_per_task=5,
        learning_rate=0.1
    )
    
    # Plot comparison
    print("\nGenerating comparison plot...")
    methods = ['ft', 'ewc', 'dispreg', 'ewc_dispreg']
    accuracies = {m: results[m]['accuracies'] for m in methods}
    forgettings = {m: results[m]['forgetting'] for m in methods}
    
    plot_method_comparison(
        methods,
        accuracies,
        forgettings,
        "results/method_comparison.png"
    )
    
    # Print summary table
    print("\n=== Summary Table (Split-CIFAR10) ===")
    print(f"{'Method':<15} {'Avg Acc':<12} {'Avg Forget':<12}")
    print("-" * 40)
    for method in methods:
        avg_acc = sum(results[method]['accuracies']) / len(results[method]['accuracies']) if results[method]['accuracies'] else 0
        avg_forget = sum(results[method]['forgetting']) / len(results[method]['forgetting']) if results[method]['forgetting'] else 0
        print(f"{method.upper():<15} {avg_acc:<12.4f} {avg_forget:<12.4f}")
    
    print("\n=== Phase 3 Complete ===")
    print("Generated figures:")
    print("  - results/method_comparison.png")


if __name__ == "__main__":
    main()
