"""
Analysis: Automated Figure Generation

Loads results.json and generates publication-ready figures.
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


def load_results(results_path: str = "results/results.json"):
    """Load results from JSON."""
    with open(results_path, 'r') as f:
        return json.load(f)


def plot_nc_forgetting_correlation(results, savedir: str = "results/"):
    """
    Plot NC1 vs forgetting across all experiments.
    
    Figure 1 in paper.
    """
    print("\nGenerating NC1-Forgetting correlation plot...")
    
    # Collect data
    all_nc1 = []
    all_forget = []
    
    for r in results:
        if 'nc1_values' in r and r['nc1_values']:
            all_nc1.extend(r['nc1_values'])
            all_forget.extend(r['forgetting_per_task'])
    
    if not all_nc1:
        print("No NC1 data found.")
        return
    
    # Plot
    fig, ax = plt.subplots(figsize=(6, 5))
    
    sns.regplot(
        x=all_nc1,
        y=all_forget,
        scatter_kws={'s': 60, 'alpha': 0.6},
        line_kws={'linewidth': 2, 'color': 'red'},
        ax=ax,
        ci=95
    )
    
    # Compute correlation
    corr = np.corrcoef(all_nc1, all_forget)[0, 1]
    
    ax.set_xlabel("NC1 (Within-class collapse)", fontsize=11)
    ax.set_ylabel("Forgetting", fontsize=11)
    ax.set_title(f"NC1 predicts Forgetting (r = {corr:.3f})", fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    
    # Save
    savepath = f"{savedir}nc1_forgetting_correlation.png"
    plt.savefig(savepath.replace('.png', '.pdf'), format='pdf', dpi=300, bbox_inches='tight')
    plt.savefig(savepath, format='png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved: {savepath}")


def plot_method_comparison_by_benchmark(results, savedir: str = "results/"):
    """
    Compare methods across benchmarks.
    """
    print("\nGenerating method comparison plots...")
    
    benchmarks = sorted(set(r['benchmark'] for r in results))
    
    for bench in benchmarks:
        bench_results = [r for r in results if r['benchmark'] == bench]
        methods = sorted(set(r['method'] for r in bench_results))
        
        # Collect stats
        method_accs = {}
        method_forgets = {}
        
        for method in methods:
            method_res = [r for r in bench_results if r['method'] == method]
            accs = [r['final_accuracy'] for r in method_res]
            forgets = [r['avg_forgetting'] for r in method_res]
            
            method_accs[method] = (np.mean(accs), np.std(accs))
            method_forgets[method] = (np.mean(forgets), np.std(forgets))
        
        # Plot
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        
        # Accuracy
        accs_mean = [method_accs[m][0] for m in methods]
        accs_std = [method_accs[m][1] for m in methods]
        
        axes[0].bar(range(len(methods)), accs_mean, yerr=accs_std, 
                   capsize=5, alpha=0.8, color='steelblue', edgecolor='black')
        axes[0].set_ylabel("Avg Accuracy", fontsize=11)
        axes[0].set_title(f"{bench}: Accuracy", fontsize=12, fontweight='bold')
        axes[0].set_xticks(range(len(methods)))
        axes[0].set_xticklabels([m.upper() for m in methods], rotation=45, ha='right')
        axes[0].set_ylim([0, 1])
        
        # Forgetting
        forgets_mean = [method_forgets[m][0] for m in methods]
        forgets_std = [method_forgets[m][1] for m in methods]
        
        axes[1].bar(range(len(methods)), forgets_mean, yerr=forgets_std, 
                   capsize=5, alpha=0.8, color='coral', edgecolor='black')
        axes[1].set_ylabel("Avg Forgetting", fontsize=11)
        axes[1].set_title(f"{bench}: Forgetting", fontsize=12, fontweight='bold')
        axes[1].set_xticks(range(len(methods)))
        axes[1].set_xticklabels([m.upper() for m in methods], rotation=45, ha='right')
        
        plt.tight_layout()
        
        # Save
        savepath = f"{savedir}{bench}_method_comparison.png"
        plt.savefig(savepath.replace('.png', '.pdf'), format='pdf', dpi=300, bbox_inches='tight')
        plt.savefig(savepath, format='png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Saved: {savepath}")


def plot_seed_statistics(results, savedir: str = "results/"):
    """
    Plot mean and error bars across seeds for each method and benchmark.
    """
    print("\nGenerating seed statistics plots...")
    
    benchmarks = sorted(set(r['benchmark'] for r in results))
    methods = sorted(set(r['method'] for r in results))
    
    # Organize by method and benchmark
    data = {}
    for method in methods:
        for bench in benchmarks:
            key = (bench, method)
            matching = [r for r in results if r['benchmark'] == bench and r['method'] == method]
            
            if matching:
                accs = [r['final_accuracy'] for r in matching]
                forgets = [r['avg_forgetting'] for r in matching]
                
                data[key] = {
                    'accs': accs,
                    'forgets': forgets
                }
    
    # Plot: methods x benchmarks heatmap-style comparison
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    x_pos = np.arange(len(methods))
    width = 0.35
    
    for bench_idx, bench in enumerate(benchmarks):
        ax = axes[bench_idx]
        
        accs = []
        forgets = []
        
        for method in methods:
            key = (bench, method)
            if key in data:
                accs.append(np.mean(data[key]['accs']))
                forgets.append(np.mean(data[key]['forgets']))
            else:
                accs.append(0)
                forgets.append(0)
        
        ax.plot(x_pos, accs, 'o-', label='Accuracy', linewidth=2, markersize=8)
        ax2 = ax.twinx()
        ax2.plot(x_pos, forgets, 's-', label='Forgetting', linewidth=2, markersize=8, color='orange')
        
        ax.set_xlabel("Method", fontsize=11)
        ax.set_ylabel("Accuracy", fontsize=11, color='C0')
        ax2.set_ylabel("Forgetting", fontsize=11, color='orange')
        ax.set_title(bench.upper(), fontsize=12, fontweight='bold')
        ax.set_xticks(x_pos)
        ax.set_xticklabels([m.upper() for m in methods], rotation=45, ha='right')
        
        ax.legend(loc='upper left', fontsize=9)
        ax2.legend(loc='upper right', fontsize=9)
    
    plt.tight_layout()
    
    # Save
    savepath = f"{savedir}seed_statistics.png"
    plt.savefig(savepath.replace('.png', '.pdf'), format='pdf', dpi=300, bbox_inches='tight')
    plt.savefig(savepath, format='png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved: {savepath}")


def main():
    # Load results
    results = load_results()
    
    if not results:
        print("No results found. Run: python run_all.py")
        return
    
    print(f"Loaded {len(results)} experiment results.")
    
    # Generate figures
    plot_nc_forgetting_correlation(results)
    plot_method_comparison_by_benchmark(results)
    plot_seed_statistics(results)
    
    print("\n=== Figure Generation Complete ===")
    print("All figures saved to results/ directory.")
    print("Use these for your paper!")


if __name__ == "__main__":
    main()
