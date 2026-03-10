# Percolation Transition in a Kinetic Random Geometric Graph

## Research Goal

We study **percolation in a dynamic geometric network** of interacting agents: N walkers evolve via **Metropolis Monte Carlo** in 2D, with a **repulsive pair potential** within an interaction range. Links in the network form when agents are within a (possibly larger) connectivity range. The system exhibits a **percolation transition** as the connectivity range increases—from a fragmented phase to a percolating phase with a giant connected component. The goal is to locate the critical point λ₂,c and characterize the transition using the order parameter, Binder cumulant, susceptibility, and finite-size scaling.

**Context:** The model is motivated by **disease spread** on contact networks: agents represent individuals, and connectivity corresponds to contact range (within which transmission can occur). The percolation transition marks the threshold above which a large outbreak becomes possible.

---

## Model: Geometry and Agents

- **Spatial domain**: 2D box with **periodic boundary conditions** (torus), \(x \in [0, L)\), \(y \in [0, L)\). Periodic BC eliminate surface bias and ensure the finite system mimics bulk behavior, as required in Monte Carlo simulations.
- **Area**: \(A = L^2\).
- **Agents**: N point particles (walkers), labeled \(i = 1, \ldots, N\).
- **Positions**: \((x_i(t), y_i(t))\) at discrete time \(t\); initially drawn uniformly in \([0,L)^2\).
- **Number density**: \(\rho = N/A\).

---

## Energy and Pair Potential

Each pair of walkers \(i, j\) at distance \(r_{ij}\) contributes a **pair energy** \(E_{ij}\) that depends on \(r_{ij}\) and the **interaction range** \(R_{\text{int}}\):

\[
E_{ij} = \begin{cases}
0 & r_{ij} \geq R_{\text{int}} \\
E_{\text{pair}}(r_{ij}) & r_{ij} < R_{\text{int}}
\end{cases}
\]

The total energy of walker \(i\) is \(E_i = \sum_{j \neq i} E_{ij}\). The energy is **short-ranged**: beyond \(R_{\text{int}}\) there is no interaction.

### Energy Function Types

The code supports several forms for \(E_{\text{pair}}(r)\) (with \(r^2 \leq R_{\text{int}}^2\)):

| Type | Formula | Description |
|------|---------|-------------|
| hard-shell | \(E_0\) | Constant repulsive energy inside the shell |
| linear | \(E_0 (1 - r^2/R_{\text{int}}^2)\) | Linear slope; zero at \(R_{\text{int}}\), \(E_0\) at center |
| **shell-end-linear** | \(E_0 (2 - r^2/R_{\text{int}}^2)\) | Hard shell + linear; \(E_0\) at \(R_{\text{int}}\), \(2E_0\) at center |
| elastic | \(E_0 (R_{\text{int}} - r)^2 / R_{\text{int}}^2\) | Spring-like |

The default (active) form is **shell-end-linear**:
\[
E_{\text{pair}}(r) = E_0 \left( 2 - \frac{r^2}{R_{\text{int}}^2} \right), \quad r < R_{\text{int}}
\]

This is **repulsive**: energy increases as walkers approach. The effective force is \(F = -\partial E/\partial r \propto r\), pushing walkers apart.

### Energy Constant and Step Probability

\[
E_0 = -\frac{\ln p_{\text{step}}}{\beta}
\]

where \(p_{\text{step}}\) is the desired acceptance probability when a move increases the energy by \(E_0\). With \(p_{\text{step}} = e^{-15}\), we get \(E_0 = 15/\beta\). The Metropolis rule \(p = e^{-\beta \Delta E}\) then gives \(p = p_{\text{step}}\) when \(\Delta E = E_0\).

---

## Dynamics: Metropolis Monte Carlo

The dynamics are **Metropolis Monte Carlo** on a lattice:

1. **Proposed move**: Each walker attempts a step \((\Delta x, \Delta y)\) with \(\Delta x, \Delta y \in \{-1, 0, 1\}\) (9 options including no move), drawn uniformly.
2. **Boundary**: With periodic BC, positions wrap: \((x + \Delta x) \mod L\), \((y + \Delta y) \mod L\). No hard walls; the domain is a torus.
3. **Acceptance**: Compute \(\Delta E = E^{\text{new}} - E^{\text{old}}\) for the moving walker.  
   - If \(\Delta E \leq 0\): accept.  
   - If \(\Delta E > 0\): accept with probability \(p = e^{-\beta \Delta E}\); otherwise reject and revert to the previous position.

Walkers are updated sequentially. The system samples configurations with Boltzmann weight \(\propto e^{-\beta E}\); the dynamics are **equilibrium** with respect to the pair potential.

---

## Connectivity (Network)

The **connectivity range** \(R_{\text{conn}}\) can be larger than \(R_{\text{int}}\). At each time step, the **instantaneous adjacency matrix** is

\[
A_{ij}(t) = \Theta(R_{\text{conn}} - r_{ij}(t))
\]

where \(r_{ij}\) is the **minimum-image distance** on the torus (periodic BC). Two walkers are connected if \(r_{ij} \leq R_{\text{conn}}\). The connectivity graph is a **random geometric graph** at each instant; it evolves because positions change. Connectivity is an **observable**—it does not enter the energy or the dynamics.

---

## Parameter Definitions

| Symbol | Name | Definition | Role |
|--------|------|------------|------|
| \(N\) | Number of walkers | \(N = \lfloor \lambda_1 A / R_{\text{int}}^2 \rfloor\) | Set by λ₁, \(A\), \(R_{\text{int}}\) |
| \(A\) | Area | \((x_{\max}-x_{\min})(y_{\max}-y_{\min})\) | Geometry |
| \(R_{\text{int}}\) | Interaction range | Range of pair potential | Energy, packing |
| \(R_{\text{conn}}\) | Connectivity range | Distance threshold for links | Control parameter |
| \(\lambda_1\) | Packing fraction | \(\lambda_1 = N R_{\text{int}}^2 / A\); hence \(N = \lfloor \lambda_1 A / R_{\text{int}}^2 \rfloor\) | Dimensionless packing |
| \(\lambda_2\) | Connectivity ratio | \(\lambda_2 = R_{\text{conn}} / R_{\text{int}}\) | Main control parameter |
| \(\beta\) | Inverse temperature | \(\beta = 1/(k_B T)\); Metropolis: \(p = e^{-\beta \Delta E}\) | Dynamics |
| \(p_{\text{step}}\) | Step probability | Target \(p\) when \(\Delta E = E_0\); e.g. \(e^{-15}\) | Sets \(E_0\) |
| \(E_0\) | Energy constant | \(E_0 = -\ln(p_{\text{step}})/\beta\) | Pair potential scale |
| \(T\) | Time steps | Number of MC steps | Simulation length |
| \(n_r\) | Realizations | Independent runs | Ensemble average |

### Relation Between Parameters

Given \(\lambda_1\), \(\lambda_2\), \(N\), \(A\):
\[
R_{\text{int}} = \sqrt{\frac{\lambda_1 A}{N}}, \quad R_{\text{conn}} = \lambda_2 \, R_{\text{int}}
\]

(When \(N\) is fixed by \(\lambda_1\) via \(N = \lfloor \lambda_1 A / R_{\text{int}}^2 \rfloor\), the relation is implicit.)

---

## Order Parameter

\[
m = \frac{\text{GCC}}{N}
\]

Fraction of walkers in the largest connected component. Below the percolation threshold, \(m \sim O(1/N)\); above it, \(m = O(1)\). We average \(m\) over time (after equilibration) and over realizations.

### Autocorrelation and Thinning

Metropolis dynamics produce **highly correlated** sequential states. To obtain statistically independent samples, we:

1. **Discard equilibration**: Drop the first `equilibration_discard` sweeps.
2. **Estimate autocorrelation time**: Compute the exponential autocorrelation time \(\tau_{\text{exp}}\) of the GCC observable (first lag where \(C(t)/C(0) < 1/e\)).
3. **Thin**: Sample only every `thin_by` sweeps (with `thin_by` chosen \(\gtrsim \tau_{\text{exp}}\)).

Config: `autocorrelation.equilibration_discard`, `autocorrelation.thin_by`.

---

## Critical Phenomena Analysis

### Binder Cumulant

\[
U = 1 - \frac{\langle m^4 \rangle}{3\langle m^2 \rangle^2}
\]

Curves \(U(\lambda_2)\) for different \(N\) cross near \(\lambda_{2,c}\).

### Susceptibility

\[
\chi = N \left( \langle m^2 \rangle - \langle m \rangle^2 \right)
\]

Peaks at the critical point.

### Finite-Size Scaling

Scaled variables: \(x = (\lambda_2 - \lambda_{2,c}) N^{1/\nu}\), \(y = m N^{\beta_c/\nu}\). We use 2D percolation exponents \(\nu \approx 4/3\), \(\beta_c \approx 5/36\).

---

## Scan Protocol

1. Fix \(\lambda_1\), \(A\), \(\beta\) (hence \(N\)).
2. Sweep \(\lambda_2\) over sub- and supercritical range.
3. Run one Metropolis trajectory; for each \(\lambda_2\), build the connectivity graph from the same trajectory and compute GCC (λ₂ does not affect dynamics).
4. Average over time and realizations; compute \(\langle m \rangle\), \(U\), \(\chi\) vs \(\lambda_2\).
5. Repeat for several \(N\) for finite-size scaling.

---

## Implementation

The current `src/simulation.py` implements **Metropolis dynamics** with: lattice steps ±1, **periodic boundary conditions** (torus), repulsive pair potential (shell-end-linear), and Metropolis acceptance. Connectivity uses **minimum-image distance** on the torus. Autocorrelation handling (equilibration discard, thinning) is in `phase_transition_analysis.py` and applied in the verification sweep.

---

## Obtaining a More Pronounced Transition

| Parameter | Effect |
|-----------|--------|
| **N ↑** | Most important: larger systems give a sharper transition (less finite-size smearing). Use \(N \geq 5000\), ideally 10000–20000. |
| **λ₁** | Keep ~0.2–0.3; higher values move into the percolating regime. |
| **β** | Secondary; β ≈ 1 is fine. |
| **λ₂ sweep** | Finer grid near λ₂,c (e.g. 2.0–2.8) improves resolution. |
| **Realizations** | More averaging reduces noise. |

**Recommendation:** \(N = 10000\), λ₁ ∈ {0.2, 0.3}, β = 1, λ₂ sweep around 2.0–2.8.

---

## Outputs

Results are saved in `artifacts/` or in parameter-named subfolders (e.g. `artifacts/runs/N10000_l1_0.2-0.3_beta_1/`).

| File | Content |
|------|---------|
| `pt_results.png` | Order parameter, Binder U, χ vs λ₂; FSS collapse |
| `verification_plots.png` | Parameter sweep figures |
| `clusters_*.png` | Spatial snapshots before/after transition |
| `verification_results.npz` | Raw GCC data |
| `fss_collapse*.npz` | FSS scaled variables |
| `params.txt` | Human-readable run parameters |
