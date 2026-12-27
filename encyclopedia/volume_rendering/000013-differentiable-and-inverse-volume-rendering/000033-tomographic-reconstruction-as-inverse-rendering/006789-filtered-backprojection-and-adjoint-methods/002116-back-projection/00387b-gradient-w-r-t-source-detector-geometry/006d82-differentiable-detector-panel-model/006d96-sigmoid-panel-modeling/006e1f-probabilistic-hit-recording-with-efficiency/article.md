# Probabilistic Hit Recording with Efficiency

Also called: Hit Recording and Efficiency, TomOpt probabilistic hit model

## Overview
This method replaces binary muon hit recording with a differentiable probabilistic framework for tomographic reconstruction [S1]. It distinguishes itself from its parent [Sigmoid Panel Modeling](21394-sigmoid-panel-modeling.md) by explicitly applying sigmoid-derived resolution and efficiency factors to individual hits and aggregating them into a total trajectory efficiency [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** True muon position $xytrue$, maximum panel spatial resolution $\sigma_{max}$, maximum panel efficiency $\epsilon_{max}$, and panel model weight $w(xytrue)$ [S1].
*   **Outputs:** Effective spatial resolution $\sigma_{xy,eff}$, hit efficiency $\epsilon_{eff}$, sampled hit position, and total muon efficiency $\epsilon_\mu$ [S1].

**Data Structures:**
The method uses the scalar weight $w(xytrue) \in [0, 1]$ from the parent model, which represents relative panel performance at the hit location [S1].

**Steps:**
1.  **Evaluate Panel Model:** Calculate the weighting factor $w(xytrue)$ based on the true muon position relative to the panel center [S1].
2.  **Compute Effective Resolution:** Calculate the effective spatial resolution $\sigma_{xy,eff}$ using the maximum resolution and the weighting factor [S1].
3.  **Compute Hit Efficiency:** Calculate the hit efficiency $\epsilon_{eff}$ using the maximum efficiency and the weighting factor [S1].
4.  **Sample Hit Position:** To maintain differentiability, a hit is always recorded, but its position is sampled from a Gaussian distribution centered on the true position [S1].
5.  **Compute Total Muon Efficiency:** For a muon trajectory, the total efficiency $\epsilon_\mu$ is computed as the probability of recording at least two hits before and after the passive volume [S1].

**Formulas:**
*   $\sigma_{xy,eff} = \sigma_{max} / w(xytrue)$ [S1]
*   $\epsilon_{eff} = \epsilon_{max} \cdot w(xytrue)$ [S1]
*   $\text{hit}_{xy} \sim \mathcal{N}(xytrue, \sigma_{xy,eff})$ [S1]
*   $\epsilon_\mu = P(\text{at least two hits})$ [S1]
*   Where $xytrue$ is the true muon position, $\sigma_{max}$ is the maximum panel resolution, $\epsilon_{max}$ is the maximum panel efficiency, and $w(xytrue)$ is the panel model weight [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def sample_normal(mean, std):
    """Standard normal sampling using Box-Muller transform."""
    u1 = random.random()
    u2 = random.random()
    z = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
    return mean + std * z

def probabilistic_hit_recording(xytrue, sigma_max, epsilon_max, w):
    """
    Computes effective resolution, hit efficiency, and samples hit position.
    """
    sigma_xy_eff = sigma_max / w
    epsilon_eff = epsilon_max * w
    sampled_hit_x = sample_normal(xytrue[0], sigma_xy_eff)
    sampled_hit_y = sample_normal(xytrue[1], sigma_xy_eff)
    return sigma_xy_eff, epsilon_eff, (sampled_hit_x, sampled_hit_y)

def compute_total_muon_efficiency(hit_efficiencies):
    """
    Computes the probability of at least two hits before and after the passive volume.
    Assumes independent Bernoulli trials for each hit efficiency.
    """
    n = len(hit_efficiencies)
    if n < 2:
        return 0.0
    p_zero = 1.0
    p_one = 0.0
    for i, p in enumerate(hit_efficiencies):
        p_zero *= (1.0 - p)
        prod_others = 1.0
        for j, p_j in enumerate(hit_efficiencies):
            if i != j:
                prod_others *= (1.0 - p_j)
        p_one += p * prod_others
    return 1.0 - p_zero - p_one
```

**Parameters:**
*   $\sigma_{max}$: Maximum spatial resolution. Not given in the sources. [S1]
*   $\epsilon_{max}$: Maximum panel efficiency. Not given in the sources. [S1]
*   $w(xytrue)$: Panel model weight derived from [Sigmoid Panel Modeling](21394-sigmoid-panel-modeling.md). [S1]

**Edge Cases and Pitfalls:**
*   **Resolution Singularity:** If $w(xytrue)$ approaches $0$ (panel edge), $\sigma_{xy,eff}$ approaches infinity [S1]. The sigmoid model ensures $w$ is non-zero, but numerical stability should be considered [S1].
*   **Trajectory Reconstruction:** At least two hits are required to reconstruct a trajectory, but more hits better constrain the uncertainty on trajectory parameters [S1].
*   **Differentiability:** The probabilistic interpretation replaces binary recording to enable gradient flow through detector parameters [S1].

## Subtopics

### Muon Flux Modeling
Models the flux of cosmic-ray muons at sea level as the input particle distribution for tomography simulations, accounting for muon production, energy spectrum, and angular distribution [S1].
*   **Gaisser model (1990):** Valid for zenith angle $\theta < 70^\circ$ and energy $E_\mu > 100/\cos \theta$ GeV. Neglects Earth's curvature and muon decay [S1].
*   **Guan et al. model:** Accounts for Earth's curvature and provides a modified term to improve agreement with experimental data at lower muon energies [S1].
*   **Shukla et al. model:** Provides a closed form for the zenith angle distribution, improving description at all angles including $\theta > 70^\circ$ [S1].
*   **Usage:** TomOpt software allows the user to choose between the Guan et al. model and the Shukla et al. model for muon flux generation [S1].

## Operating characteristics
*   **Time and memory complexity:** Not given in the sources. [S1]
*   **Measured performance:** Not given in the sources. [S1]
*   **Scaling:** Not given in the sources. [S1]
*   **Strengths and limitations:** Enables gradient-based optimization of detector geometry and parameters by making hit recording and efficiency differentiable [S1]. The probabilistic interpretation approximates physical binary recording [S1].
*   **When to use:** Used in differentiable inverse rendering or optimization of detector design in muon tomography [S1].
*   **When not to use:** Not given in the sources. [S1]

## Background
This method originates from the TomOpt software framework for differential optimization of particle detectors in muon tomography [S1]. It was introduced to address the challenge of optimizing detector designs where traditional discrete simulation steps prevent gradient computation [S1]. The probabilistic hit model allows the integration of detector performance characteristics into the optimization loop [S1]. The underlying muon flux models are based on established cosmic ray physics literature [S1].

## Sources
[S1] TomOpt: Differential optimisation for task- and constraint-aware design of particle detectors in the context of muon tomography, https://doi.org/10.1088/2632-2153/ad52e7, fetched 2026-10-26
