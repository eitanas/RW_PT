# Percolation in a Kinetic Random Geometric Graph

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Percolation transition in a dynamic geometric network**: N walkers in 2D with a repulsive pair potential evolve via **Metropolis Monte Carlo**. Links form when walkers are within connectivity range \(R_{\text{conn}}\). The order parameter (largest connected component fraction) undergoes a phase transition as λ₂ = \(R_{\text{conn}}/R_{\text{int}}\) increases.

*Context:* Motivated by disease spread on contact networks—agents are individuals, connectivity is contact range; the transition marks the threshold for large outbreaks.

---

## Quick Start

```bash
pip install -r requirements.txt
python run.py test
```

---

## Main Results

### Phase transition and critical phenomena

Order parameter (GCC fraction), Binder cumulant, susceptibility, and finite-size scaling collapse:

![Phase transition results](artifacts/pt_results.png)

### Critical exponent analysis

Scaling fits and FSS collapse for λ₁ = 0.2 and 0.3:

![Critical exponents λ₁=0.2](critical_exponents_analysis/critical_exponents_l1_0.2.png)

![Critical exponents λ₁=0.3](critical_exponents_analysis/critical_exponents_l1_0.3.png)

### Network cluster snapshots

Spatial configuration before, during, and after the percolation transition:

![Network clusters λ₁=0.2](critical_exponents_analysis/network_clusters_l1_0.2.png)

![Network clusters λ₁=0.3](critical_exponents_analysis/network_clusters_l1_0.3.png)

### Exponent summary

![Exponent summary table](critical_exponents_analysis/exponent_summary_table.png)

---

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/kinetic-percolation.git
cd kinetic-percolation
pip install -r requirements.txt
```

**Dependencies:** numpy, scipy, networkx, pyyaml, matplotlib

---

## Usage

| Command | Description |
|---------|-------------|
| `python run.py verify [--quick\|--fast]` | Parameter sweep; each run → `artifacts/runs/{mode}_{timestamp}/` |
| `python run.py plot [--out=DIR]` | Order parameter, Binder U, χ, FSS figures |
| `python run.py clusters [--from-verify] [--out=DIR]` | Cluster snapshots before/during/after transition |
| `python run.py test` | verify --quick + plot + clusters |

All parameters in [config.yaml](config.yaml).

---

## Project Structure

```
├── run.py                 # CLI entry point
├── config.yaml            # Simulation and sweep parameters
├── requirements.txt
├── PROJECT.md             # Full model specification (energy, dynamics, critical phenomena)
├── src/
│   ├── simulation.py      # Metropolis MC, geometric connectivity
│   ├── lambda_utils.py    # λ₁, λ₂ ↔ physical ranges
│   ├── phase_transition_analysis.py  # Binder, χ, FSS
│   ├── plot_style.py
│   ├── verify.py
│   ├── plot_pt.py
│   └── plot_clusters.py
├── critical_exponents_analysis/
│   ├── analyze_exponents.py
│   └── generate_cluster_viz.py
└── artifacts/
    ├── pt_results.png, verification_plots.png
    ├── verification_results.npz, critical_exponent_data.npz
    └── runs/              # Per-run outputs (no overwrite)
```

---

## Parameters (config.yaml)

| Parameter | Meaning |
|-----------|---------|
| λ₁ | Packing fraction \(\rho \pi R_{\text{int}}^2\) |
| λ₂ | Connectivity range / interaction range (control parameter) |
| β | Inverse temperature |
| N | System size (number of agents) |

---

## Citation

If you use this code in your research, please cite:

```bibtex
@software{kinetic_percolation,
  title = {Percolation in a Kinetic Random Geometric Graph},
  year = {2025},
  url = {https://github.com/YOUR_USERNAME/kinetic-percolation}
}
```

---

## License

MIT License — see [LICENSE](LICENSE).
