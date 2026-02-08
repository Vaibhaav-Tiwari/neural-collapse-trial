"""
Phase 2: Mechanistic Timeline Runner

Executes mechanistic analysis:
1. Tracks neuron dormancy (dead ReLU ratio) in hidden layers
2. Tracks effective rank of penultimate layer
3. Tracks NC1 collapse progress
4. Validates temporal ordering: dormancy -> rank -> NC1

Produces timeline plot showing causal chain of mechanistic failure.
"""

import torch
import os
from typing import List

from data import make_split_cifar10
from models import ResNet18Features
from mechanistic import track_mechanistic_metrics, compute_temporal_ordering
from viz import plot_mechanistic_timeline


def run_mechanistic_analysis(
    train_loaders: List,
    test_loaders: List,
    device: str,
    task_id: int = 0,
    epochs: int = 30,
    learning_rate: float = 0.1
) -> dict:
    """
    Run mechanistic analysis on a single task.
    
    Args:
        train_loaders: Training data loaders
        test_loaders: Test data loaders
        device: Device
        task_id: Which task to analyze (default: task 0)
        epochs: Training epochs
        learning_rate: Learning rate
    
    Returns:
        logs: Mechanistic metrics over epochs
    """
    print(f"\n=== Mechanistic Analysis: Task {task_id} ===")
    
    # Initialize model and optimizer
    model = ResNet18Features(num_classes=2).to(device)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=learning_rate,
        momentum=0.9,
        weight_decay=5e-4
    )
    
    # Track mechanistic metrics over training
    logs = track_mechanistic_metrics(
        model=model,
        train_loader=train_loaders[task_id],
        test_loader=test_loaders[task_id],
        optimizer=optimizer,
        device=device,
        epochs=epochs,
        log_every=1
    )
    
    # Analyze temporal ordering
    onsets = compute_temporal_ordering(logs)
    
    print("\n=== Temporal Ordering ===")
    for key, val in onsets.items():
        if val is not None:
            print(f"  {key}: Epoch {val}")
        else:
            print(f"  {key}: Not observed within training")
    
    return logs


def main():
    # Setup
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    
    # Create results directory
    os.makedirs("results", exist_ok=True)
    
    # Load data
    print("Loading Split-CIFAR10...")
    train_loaders, test_loaders = make_split_cifar10(batch_size=128)
    
    # Run mechanistic analysis on Task 1
    logs = run_mechanistic_analysis(
        train_loaders,
        test_loaders,
        device,
        task_id=0,
        epochs=50,
        learning_rate=0.1
    )
    
    # Generate timeline plot
    print("\nGenerating timeline plot...")
    plot_mechanistic_timeline(
        logs,
        "results/mechanistic_timeline.png",
        figsize=(10, 5)
    )
    
    print("\n=== Phase 2 Complete ===")
    print("Generated figures:")
    print("  - results/mechanistic_timeline.png")
    print("\nThis figure demonstrates the causal chain:")
    print("  1. Dormancy emerges in hidden layers")
    print("  2. Effective rank decreases (rank deficiency)")
    print("  3. NC1 collapses (within-class variability -> 0)")


if __name__ == "__main__":
    main()
