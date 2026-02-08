"""
Phase 4: Full Orchestration & Reproducibility

Main entry point: run all experiments in a config-driven manner.

Executes:
1. Multi-seed runs (seeds from config)
2. Multiple benchmarks (CIFAR10, CIFAR100, MNIST)
3. Multiple methods (FT, EWC, DispReg, Hybrid)
4. Causal interventions
5. Mechanistic analysis
6. Generates publication-ready outputs

Single command: python run_all.py
"""

import torch
import yaml
import json
import os
import numpy as np
from typing import Dict, List

from data import make_split_cifar10, make_split_cifar100, make_permuted_mnist
from models import ResNet18Features, MLP
from continual import train_task, eval_task
from metrics_nc import compute_all_nc_metrics, extract_features, compute_nc1
from dispersion import RunningClassStats, dispersion_loss, EWC
import torch.nn as nn
import torch.nn.functional as F


def load_config(config_path: str = "configs/main.yaml") -> Dict:
    """Load YAML configuration."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def get_benchmark(name: str, batch_size: int = 128):
    """Load benchmark dataset."""
    if name == "split_cifar10":
        return make_split_cifar10(batch_size=batch_size)
    elif name == "split_cifar100":
        return make_split_cifar100(batch_size=batch_size)
    elif name == "permuted_mnist":
        loaders, test_loaders, _ = make_permuted_mnist(batch_size=batch_size)
        return loaders, test_loaders
    else:
        raise ValueError(f"Unknown benchmark: {name}")


def get_model(benchmark: str, device: str):
    """Get model for benchmark."""
    if "cifar" in benchmark.lower():
        return ResNet18Features(num_classes=2).to(device)
    elif "mnist" in benchmark.lower():
        return MLP(num_classes=10).to(device)
    else:
        raise ValueError(f"Unknown benchmark: {benchmark}")


def train_continual_learning(
    model: nn.Module,
    train_loaders: List,
    test_loaders: List,
    device: str,
    method: str,
    config: Dict
) -> tuple:
    """
    Run continual learning experiment.
    
    Returns:
        accuracy_matrix: (num_tasks, num_tasks) accuracy array
        nc_metrics: List of NC metrics per task
        forgetting: List of forgetting values
    """
    num_tasks = len(train_loaders)
    accuracy_matrix = []
    nc_metrics = []
    
    # Setup optimizer
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=config['training']['learning_rate'],
        momentum=config['training']['momentum'],
        weight_decay=config['training']['weight_decay']
    )
    
    # Stats for dispersion regularizer
    num_classes = 2  # Binary tasks in split-cifar
    feat_dim = model.feat_dim
    stats = RunningClassStats(num_classes, feat_dim, device=device)
    
    ewc_obj = None
    
    for task_id in range(num_tasks):
        print(f"  Task {task_id + 1}/{num_tasks}")
        
        # Train
        if method == 'ft':
            train_task(
                model,
                train_loaders[task_id],
                optimizer,
                device,
                epochs=config['training']['epochs_per_task'],
                verbose=False
            )
        
        elif method == 'ewc':
            _train_task_ewc(
                model,
                train_loaders[task_id],
                optimizer,
                device,
                ewc_obj=ewc_obj,
                epochs=config['training']['epochs_per_task']
            )
            
            if task_id < num_tasks - 1:
                ewc_obj = EWC(
                    model,
                    train_loaders[task_id],
                    device,
                    lambda_ewc=config['ewc']['lambda_ewc']
                )
        
        elif method == 'dispreg':
            _train_task_dispreg(
                model,
                train_loaders[task_id],
                optimizer,
                stats,
                device,
                gamma=config['dispreg']['gamma'],
                epochs=config['training']['epochs_per_task']
            )
        
        elif method == 'ewc_dispreg':
            _train_task_ewc_dispreg(
                model,
                train_loaders[task_id],
                optimizer,
                stats,
                device,
                ewc_obj=ewc_obj,
                gamma=config['dispreg']['gamma'],
                epochs=config['training']['epochs_per_task']
            )
            
            if task_id < num_tasks - 1:
                ewc_obj = EWC(
                    model,
                    train_loaders[task_id],
                    device,
                    lambda_ewc=config['ewc']['lambda_ewc']
                )
        
        # Evaluate on all tasks
        task_accs = []
        for eval_id in range(task_id + 1):
            acc = eval_task(model, test_loaders[eval_id], device)
            task_accs.append(acc)
        
        accuracy_matrix.append(task_accs)
        
        # Compute NC1
        features, labels = extract_features(model, test_loaders[task_id], device)
        nc1 = compute_nc1(features, labels)
        nc_metrics.append(nc1)
    
    # Compute forgetting
    forgetting = []
    for task_id in range(num_tasks - 1):
        max_acc = max(accuracy_matrix[k][task_id] for k in range(task_id + 1))
        final_acc = accuracy_matrix[-1][task_id]
        forgetting.append(max_acc - final_acc)
    
    return np.array(accuracy_matrix), nc_metrics, forgetting


def _train_task_ewc(model, loader, optimizer, device, ewc_obj, epochs):
    """Train with EWC."""
    model.train()
    for _ in range(epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            if ewc_obj:
                loss = loss + ewc_obj.penalty(model)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    model.eval()


def _train_task_dispreg(model, loader, optimizer, stats, device, gamma, epochs):
    """Train with dispersion regularization."""
    model.train()
    for _ in range(epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits, feats = model(x, return_features=True)
            ce_loss = F.cross_entropy(logits, y)
            stats.update(feats.detach(), y)
            disp_loss = dispersion_loss(stats)
            loss = ce_loss + gamma * disp_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    model.eval()


def _train_task_ewc_dispreg(model, loader, optimizer, stats, device, ewc_obj, gamma, epochs):
    """Train with both EWC and dispersion regularization."""
    model.train()
    for _ in range(epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits, feats = model(x, return_features=True)
            ce_loss = F.cross_entropy(logits, y)
            stats.update(feats.detach(), y)
            disp_loss = dispersion_loss(stats)
            loss = ce_loss + gamma * disp_loss
            if ewc_obj:
                loss = loss + ewc_obj.penalty(model)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    model.eval()


def run_full_experiment(config: Dict):
    """Execute full multi-seed, multi-method, multi-benchmark pipeline."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    
    # Create output directory
    os.makedirs(config['logging']['out_dir'], exist_ok=True)
    
    # Results storage
    all_results = []
    
    for seed in config['seeds']:
        print(f"\n=== Seed {seed} ===")
        torch.manual_seed(seed)
        np.random.seed(seed)
        
        for benchmark in config['benchmarks']:
            print(f"\n--- Benchmark: {benchmark} ---")
            
            # Load data
            try:
                train_loaders, test_loaders = get_benchmark(
                    benchmark,
                    batch_size=config['training']['batch_size']
                )
            except Exception as e:
                print(f"Error loading {benchmark}: {e}")
                continue
            
            for method in config['methods']:
                print(f"\n  Method: {method}")
                
                try:
                    # Get model
                    model = get_model(benchmark, device)
                    
                    # Run experiment
                    acc_matrix, nc_metrics, forgetting = train_continual_learning(
                        model,
                        train_loaders,
                        test_loaders,
                        device,
                        method,
                        config
                    )
                    
                    # Final accuracy
                    final_acc = np.mean(acc_matrix[-1])
                    avg_forget = np.mean(forgetting) if forgetting else 0.0
                    
                    print(f"    Final Acc: {final_acc:.4f}, Avg Forget: {avg_forget:.4f}")
                    
                    # Store result
                    result = {
                        'seed': seed,
                        'benchmark': benchmark,
                        'method': method,
                        'final_accuracy': float(final_acc),
                        'avg_forgetting': float(avg_forget),
                        'forgetting_per_task': [float(f) for f in forgetting],
                        'nc1_values': [float(nc) for nc in nc_metrics]
                    }
                    all_results.append(result)
                
                except Exception as e:
                    print(f"    Error: {e}")
                    continue
    
    # Save results
    results_path = os.path.join(config['logging']['out_dir'], 'results.json')
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\n=== Experiments Complete ===")
    print(f"Results saved to: {results_path}")
    
    return all_results


def summarize_results(results: List[Dict]):
    """Print summary statistics."""
    print("\n=== Results Summary ===")
    
    # Group by benchmark and method
    grouped = {}
    for r in results:
        key = (r['benchmark'], r['method'])
        if key not in grouped:
            grouped[key] = []
        grouped[key].append(r)
    
    # Print table
    print(f"\n{'Benchmark':<20} {'Method':<15} {'Avg Acc':<12} {'Avg Forget':<12}")
    print("-" * 60)
    
    for (bench, method), res_list in sorted(grouped.items()):
        accs = [r['final_accuracy'] for r in res_list]
        forgets = [r['avg_forgetting'] for r in res_list]
        
        avg_acc = np.mean(accs)
        std_acc = np.std(accs)
        avg_forget = np.mean(forgets)
        std_forget = np.std(forgets)
        
        print(f"{bench:<20} {method:<15} {avg_acc:.4f}±{std_acc:.4f} {avg_forget:.4f}±{std_forget:.4f}")


def main():
    # Load config
    config = load_config()
    
    print("Neural Collapse Continual Learning - Full Pipeline")
    print(f"Seeds: {config['seeds']}")
    print(f"Benchmarks: {config['benchmarks']}")
    print(f"Methods: {config['methods']}")
    
    # Run experiments
    results = run_full_experiment(config)
    
    # Summarize
    summarize_results(results)
    
    print("\nUse analysis/figures.py and analysis/tables.py for paper-ready outputs.")


if __name__ == "__main__":
    main()
