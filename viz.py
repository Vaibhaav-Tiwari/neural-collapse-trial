"""
Publication-quality visualizations for NeurIPS/ICML.

Uses seaborn for styling and matplotlib for fine control.
Produces 300 DPI PNG and vector PDF figures.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from typing import List, Dict, Optional


# Set seaborn style for all plots
sns.set_theme(style="whitegrid", font_scale=1.2, palette="husl")
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.family'] = 'sans-serif'


def plot_nc_forgetting(
    nc_vals: List[float],
    forget_vals: List[float],
    savepath: str,
    title: str = "NC1 vs Forgetting",
    figsize: tuple = (6, 5)
) -> None:
    """
    Plot scatter of NC1 vs forgetting with regression line.
    
    This is the main correlation figure (Figure 1 in paper).
    
    Args:
        nc_vals: List of NC1 values
        forget_vals: List of forgetting values
        savepath: Path to save figure
        title: Plot title
        figsize: Figure size
    """
    plt.figure(figsize=figsize)
    
    # Scatter plot with regression line
    sns.regplot(
        x=nc_vals,
        y=forget_vals,
        scatter_kws={'s': 80, 'alpha': 0.6},
        line_kws={'linewidth': 2, 'color': 'red'},
        ci=95
    )
    
    plt.xlabel("NC1 (Within-class collapse)", fontsize=12)
    plt.ylabel("Forgetting", fontsize=12)
    plt.title(title, fontsize=13, fontweight='bold')
    plt.tight_layout()
    
    # Save as PNG (300 DPI) and PDF (vector)
    plt.savefig(savepath.replace('.png', '.pdf'), format='pdf', dpi=300, bbox_inches='tight')
    plt.savefig(savepath, format='png', dpi=300, bbox_inches='tight')
    
    print(f"Saved: {savepath}")
    plt.close()


def plot_intervention_sweeps(
    intervention_names: List[str],
    nc_vals_list: List[List[float]],
    forget_vals_list: List[List[float]],
    savedir: str = "results/"
) -> None:
    """
    Plot multiple intervention sweeps (label smoothing, temperature, etc.).
    
    Args:
        intervention_names: Names of interventions
        nc_vals_list: NC1 values for each intervention
        forget_vals_list: Forgetting values for each intervention
        savedir: Directory to save figures
    """
    for name, nc_vals, forget_vals in zip(intervention_names, nc_vals_list, forget_vals_list):
        savepath = f"{savedir}{name.lower().replace(' ', '_')}_nc_forgetting.png"
        plot_nc_forgetting(
            nc_vals,
            forget_vals,
            savepath,
            title=f"{name}: NC1 vs Forgetting"
        )


def plot_mechanistic_timeline(
    logs: Dict,
    savepath: str,
    figsize: tuple = (8, 6)
) -> None:
    """
    Plot mechanistic timeline: dormancy -> rank -> NC1 -> forgetting.
    
    Shows temporal ordering of mechanistic variables during training (Figure 2 in paper).
    
    Args:
        logs: Dictionary with keys:
              - 'epoch': list of epoch numbers
              - 'nc1': list of NC1 values
              - 'rank': list of effective rank values
              - 'dormancy': dict mapping layer names to lists of dormancy values
        savepath: Path to save figure
        figsize: Figure size
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    epochs = logs['epoch']
    
    # Left panel: Main metrics
    ax1 = axes[0]
    ax1.plot(epochs, logs['nc1'], 'o-', label='NC1 (Collapse)', linewidth=2.5, markersize=5)
    ax1.plot(epochs, logs['rank'], 's-', label='Effective Rank', linewidth=2.5, markersize=5)
    
    ax1.set_xlabel('Epoch', fontsize=11)
    ax1.set_ylabel('Metric Value', fontsize=11)
    ax1.set_title('Representation Geometry Dynamics', fontsize=12, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Right panel: Dormancy by layer
    ax2 = axes[1]
    colors = sns.color_palette("husl", len(logs['dormancy']))
    
    for i, (layer_name, dormancy_vals) in enumerate(logs['dormancy'].items()):
        ax2.plot(epochs, dormancy_vals, 'o-', label=f'Layer {layer_name}',
                linewidth=2, markersize=4, color=colors[i])
    
    ax2.set_xlabel('Epoch', fontsize=11)
    ax2.set_ylabel('Dead ReLU Ratio', fontsize=11)
    ax2.set_title('Neuron Dormancy Evolution', fontsize=12, fontweight='bold')
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save
    plt.savefig(savepath.replace('.png', '.pdf'), format='pdf', dpi=300, bbox_inches='tight')
    plt.savefig(savepath, format='png', dpi=300, bbox_inches='tight')
    
    print(f"Saved: {savepath}")
    plt.close()


def plot_method_comparison(
    methods: List[str],
    accuracies: Dict[str, List[float]],
    forgettings: Dict[str, List[float]],
    savepath: str,
    figsize: tuple = (10, 5)
) -> None:
    """
    Plot comparison of continual learning methods.
    
    Shows average accuracy and average forgetting across tasks.
    
    Args:
        methods: Method names
        accuracies: Dict mapping method name to list of accuracies per task
        forgettings: Dict mapping method name to list of forgetting values
        savepath: Path to save figure
        figsize: Figure size
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Prepare data
    avg_accs = [np.mean(accuracies[m]) for m in methods]
    avg_forgets = [np.mean(forgettings[m]) for m in methods]
    
    # Accuracy comparison
    ax1 = axes[0]
    colors = sns.color_palette("husl", len(methods))
    bars1 = ax1.bar(range(len(methods)), avg_accs, color=colors, alpha=0.8, edgecolor='black')
    ax1.set_ylabel('Average Accuracy', fontsize=11)
    ax1.set_title('Accuracy Comparison', fontsize=12, fontweight='bold')
    ax1.set_xticks(range(len(methods)))
    ax1.set_xticklabels(methods, rotation=45, ha='right')
    ax1.set_ylim([0, 1])
    
    # Add value labels on bars
    for bar in bars1:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom', fontsize=9)
    
    # Forgetting comparison
    ax2 = axes[1]
    bars2 = ax2.bar(range(len(methods)), avg_forgets, color=colors, alpha=0.8, edgecolor='black')
    ax2.set_ylabel('Average Forgetting', fontsize=11)
    ax2.set_title('Forgetting Comparison', fontsize=12, fontweight='bold')
    ax2.set_xticks(range(len(methods)))
    ax2.set_xticklabels(methods, rotation=45, ha='right')
    ax2.set_ylim([0, max(avg_forgets) * 1.1])
    
    # Add value labels on bars
    for bar in bars2:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    
    # Save
    plt.savefig(savepath.replace('.png', '.pdf'), format='pdf', dpi=300, bbox_inches='tight')
    plt.savefig(savepath, format='png', dpi=300, bbox_inches='tight')
    
    print(f"Saved: {savepath}")
    plt.close()


def plot_ablation_gamma(
    gamma_values: List[float],
    accuracies: List[float],
    forgettings: List[float],
    savepath: str,
    figsize: tuple = (8, 5)
) -> None:
    """
    Plot hyperparameter sensitivity: gamma vs accuracy and forgetting.
    
    Shows accuracy-forgetting tradeoff (Figure 3 in paper).
    
    Args:
        gamma_values: Regularization strength values
        accuracies: Average accuracy for each gamma
        forgettings: Average forgetting for each gamma
        savepath: Path to save figure
        figsize: Figure size
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Accuracy vs gamma
    ax1 = axes[0]
    ax1.plot(gamma_values, accuracies, 'o-', linewidth=2.5, markersize=8, color='steelblue')
    ax1.set_xlabel('Regularization Strength (γ)', fontsize=11)
    ax1.set_ylabel('Average Accuracy', fontsize=11)
    ax1.set_title('Accuracy vs γ', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # Forgetting vs gamma
    ax2 = axes[1]
    ax2.plot(gamma_values, forgettings, 's-', linewidth=2.5, markersize=8, color='coral')
    ax2.set_xlabel('Regularization Strength (γ)', fontsize=11)
    ax2.set_ylabel('Average Forgetting', fontsize=11)
    ax2.set_title('Forgetting vs γ', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save
    plt.savefig(savepath.replace('.png', '.pdf'), format='pdf', dpi=300, bbox_inches='tight')
    plt.savefig(savepath, format='png', dpi=300, bbox_inches='tight')
    
    print(f"Saved: {savepath}")
    plt.close()
