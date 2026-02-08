"""
Analysis: Automated Table Generation

Loads results.json and generates LaTeX-ready tables for the paper.
"""

import json
import numpy as np
from pathlib import Path


def load_results(results_path: str = "results/results.json"):
    """Load results from JSON."""
    with open(results_path, 'r') as f:
        return json.load(f)


def generate_results_table(results):
    """
    Generate Table 2 from paper: Method comparison on benchmarks.
    
    Shows: Final Accuracy, Forgetting, NC1 for each method.
    """
    print("\n=== Table 2: Method Comparison ===\n")
    
    # Group by benchmark and method
    grouped = {}
    for r in results:
        key = (r['benchmark'], r['method'])
        if key not in grouped:
            grouped[key] = []
        grouped[key].append(r)
    
    # Print by benchmark
    benchmarks = sorted(set(r['benchmark'] for r in results))
    
    for bench in benchmarks:
        print(f"\n{bench.upper()}")
        print(f"{'Method':<15} {'Avg Acc':<15} {'Avg Forget':<15} {'NC1':<15}")
        print("-" * 60)
        
        # Get results for this benchmark
        bench_results = [r for r in results if r['benchmark'] == bench]
        methods = sorted(set(r['method'] for r in bench_results))
        
        for method in methods:
            method_res = [r for r in bench_results if r['method'] == method]
            
            accs = [r['final_accuracy'] for r in method_res]
            forgets = [r['avg_forgetting'] for r in method_res]
            
            avg_acc = np.mean(accs)
            std_acc = np.std(accs)
            avg_forget = np.mean(forgets)
            std_forget = np.std(forgets)
            
            print(f"{method.upper():<15} {avg_acc:.4f}±{std_acc:.4f}  {avg_forget:.4f}±{std_forget:.4f}")


def generate_latex_table(results, benchmark: str = "split_cifar10"):
    """Generate LaTeX table for paper."""
    print(f"\n=== LaTeX Table: {benchmark} ===\n")
    
    # Filter results
    bench_results = [r for r in results if r['benchmark'] == benchmark]
    methods = sorted(set(r['method'] for r in bench_results))
    
    # Collect statistics
    stats = {}
    for method in methods:
        method_res = [r for r in bench_results if r['method'] == method]
        accs = [r['final_accuracy'] for r in method_res]
        forgets = [r['avg_forgetting'] for r in method_res]
        
        stats[method] = {
            'acc': (np.mean(accs), np.std(accs)),
            'forget': (np.mean(forgets), np.std(forgets))
        }
    
    # LaTeX table
    latex = "\\begin{tabular}{|l|cc|cc|}\n"
    latex += "\\hline\n"
    latex += "Method & \\multicolumn{2}{c}{Accuracy} & \\multicolumn{2}{c}{Forgetting} \\\\\n"
    latex += "\\hline\n"
    
    for method in methods:
        acc_mean, acc_std = stats[method]['acc']
        forget_mean, forget_std = stats[method]['forget']
        
        latex += f"{method.upper()} & {acc_mean:.4f} & $\\pm{acc_std:.4f}$ & "
        latex += f"{forget_mean:.4f} & $\\pm{forget_std:.4f}$ \\\\\n"
    
    latex += "\\hline\n"
    latex += "\\end{tabular}\n"
    
    print(latex)


def generate_correlation_summary(results):
    """
    Summarize NC1-forgetting correlations.
    """
    print("\n=== NC1-Forgetting Correlation ===\n")
    
    for bench in sorted(set(r['benchmark'] for r in results)):
        bench_results = [r for r in results if r['benchmark'] == bench]
        
        # Collect NC1 and forgetting values
        nc1_vals = []
        forget_vals = []
        
        for r in bench_results:
            if 'nc1_values' in r and r['nc1_values']:
                nc1_vals.extend(r['nc1_values'])
                forget_vals.extend(r['forgetting_per_task'])
        
        if len(nc1_vals) > 1:
            # Compute correlation
            corr = np.corrcoef(nc1_vals, forget_vals)[0, 1]
            print(f"{bench}: r = {corr:.4f}")


def main():
    # Load results
    results = load_results()
    
    if not results:
        print("No results found. Run: python run_all.py")
        return
    
    # Generate summaries
    generate_results_table(results)
    generate_latex_table(results, benchmark="split_cifar10")
    generate_correlation_summary(results)
    
    print("\n=== Analysis Complete ===")
    print("Copy LaTeX tables into your paper.")


if __name__ == "__main__":
    main()
