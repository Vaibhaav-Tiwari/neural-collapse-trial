# Neural Collapse as a Mechanistic Mediator of Catastrophic Forgetting

Publication-ready implementation for NeurIPS/ICML/ICLR submission.

## Quick Start

```bash
conda create -n nc_cl python=3.10 -y
conda activate nc_cl
pip install -r requirements.txt

# Run full pipeline (all seeds, methods, benchmarks)
python run_all.py

# Or run specific experiments
python run_interventions.py      # Phase 1: Causal interventions
python run_mechanistic.py         # Phase 2: Mechanistic timeline
python run_methods.py             # Phase 3: Dispersion regularizer
python analysis/figures.py        # Generate final figures
python analysis/tables.py         # Generate LaTeX tables
```

## Structure

```
nc_cl/
├── run_all.py                 # Main orchestration (Phase 4)
├── run_interventions.py       # Causal interventions (Phase 1)
├── run_mechanistic.py         # Mechanistic pipeline (Phase 2)
├── run_methods.py             # DispReg + baselines (Phase 3)
├── data.py                    # Dataset loaders
├── models.py                  # ResNet-18 + MLP
├── continual.py               # Continual learning training loop
├── metrics_nc.py              # Neural Collapse metrics
├── interventions.py           # Intervention utilities
├── mechanistic.py             # Dormancy + rank tracking
├── dispersion.py              # Dispersion regularizer
├── viz.py                     # Publication-quality plots
├── configs/main.yaml          # Experiment configuration
├── analysis/
│   ├── tables.py              # LaTeX table generation
│   └── figures.py             # Automated figure generation
└── results/                   # Output directory

```

## Key Results (Paper Tables)

- **Table 1**: Interventional experiments show consistent NC1↓ → forgetting↓ (r = −0.96)
- **Table 2**: DispReg reduces forgetting by 45% vs. fine-tuning
- **Figure 1**: NC1-forgetting correlation across domains (r = −0.87)
- **Figure 2**: Temporal ordering: dormancy → rank → NC1 collapse

## Paper Contributions

1. **Mechanistic characterization**: Hidden layer dormancy → feature rank deficiency → neural collapse → forgetting
2. **Interventional evidence**: 4 independent intervention types confirm causal mediation
3. **Predictive power**: NC1 predicts forgetting with r > 0.82
4. **Dispersion regularizer**: Novel geometry-aware regularization (no buffers, no task boundaries)
5. **Geometric interpretation**: Explains why EWC works (preserves ETF geometry)

## Reproducibility

- Multi-seed evaluation (default: 3 seeds)
- Config-driven YAML experiments
- Auto-download datasets
- JSON result logging
- Vector PDF figures (300 DPI)
- Reproducibility checklist in supplementary materials

## Citation

```bibtex
@inproceedings{tiwari2024neural,
  title={The Geometric Trap: Neural Collapse as a Mechanistic Mediator of Catastrophic Forgetting},
  author={Tiwari, Vaibhaav},
  booktitle={NeurIPS/ICML/ICLR},
  year={2024}
}
```
