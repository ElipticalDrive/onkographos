# MLP Capacity-based Nesting

Also called: Nested MLP SDFs, Spectral Bias Nesting

## Overview
MLP Capacity-based Nesting creates a sequence of nested neural Signed Distance Functions (SDFs) for a single surface by training Multi-Layer Perceptrons (MLPs) with increasing capacity [S1, unofficial]. It exploits the spectral bias of MLPs, which learn lower frequencies first, to produce a hierarchy sorted by inference time and geometric detail [S1, unofficial]. Unlike [BACON-based Nesting](24502-bacon-based-nesting.md), which relies on the multiresolution architecture of BACON networks to define nested neighborhoods within a single network, this method uses distinct MLPs of varying sizes [S1, unofficial].

## How it works
**Inputs:**
- A target surface $S$ and its true SDF $f: \mathbb{R}^3 \rightarrow \mathbb{R}$ [S1, unofficial].
- A number of levels $m$ [S1, unofficial].
- A set of MLP architectures with increasing capacity (e.g., increasing width or depth) [S1, unofficial].

**Outputs:**
- A sequence of $m$ trained MLPs $f_{\theta_1}, \dots, f_{\theta_m}$, where $f_{\theta_j}$ approximates $f$ [S1, unofficial].
- A sequence of nesting thresholds $\delta_1, \dots, \delta_m$ [S1, unofficial].

**Data Structures:**
- Each MLP $f_{\theta_j}$ is defined by parameters $\theta_j$ [S1, unofficial]. The capacity increases with index $j$, implying $f_{\theta_1}$ is the smallest/coarsest and $f_{\theta_m}$ is the largest/finest [S1, unofficial].
- Thresholds $\delta_i$ form a sequence corresponding to the MLPs [S1, unofficial].

**Steps:**
1. **Training:** Train $m$ MLPs $f_{\theta_j}$ to approximate the true SDF $f$, sorted by capacity [S1, unofficial]. Ensure the approximation error is bounded by a small positive number $\varepsilon_j$ for each MLP, satisfying $|f - f_{\theta_j}|_\infty < \varepsilon_j$ [S1, unofficial].
2. **Threshold Calculation:** Compute the nesting thresholds $\delta_i$ using the error bounds $\varepsilon_i$ [S1, unofficial]. The thresholds are defined by the recurrence $\delta_m = \varepsilon_m$ and $\delta_{i-1} = \delta_i + \varepsilon_i$ for $i = 2, \dots, m$ [S1, unofficial]. This ensures the nesting condition $f_{\theta_1} \triangleright \dots \triangleright f_{\theta_m}$ holds [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_nesting_thresholds(epsilon_sequence):
    """
    Computes nesting thresholds delta_i from error bounds epsilon_j.
    Args:
        epsilon_sequence: List of m positive floats [epsilon_1, ..., epsilon_m].
    Returns:
        thresholds: List of m floats [delta_1, ..., delta_m].
    """
    m = len(epsilon_sequence)
    thresholds = [0.0] * m
    # Base case from Proposition 1
    thresholds[m - 1] = epsilon_sequence[m - 1]
    # Recurrence: delta_{i-1} = delta_i + epsilon_i for i = m, m-1, ..., 2
    for i in range(m - 1, 0, -1):
        thresholds[i - 1] = thresholds[i] + epsilon_sequence[i]
    return thresholds

def train_nested_mlps(surface_sdf, num_levels, capacities):
    """
    Trains a sequence of nested MLP SDFs.
    Args:
        surface_sdf: Function returning the true SDF value for a point.
        num_levels: Integer m, the number of MLPs to train.
        capacities: List of m capacity specifications (e.g., layer widths), 
                    sorted from smallest to largest.
    Returns:
        mlps: List of m trained MLP parameter sets.
        thresholds: List of m threshold values delta_i.
    """
    mlps = []
    epsilons = []
    
    # Step 1: Train MLPs with increasing capacity [G]
    # Standard supervised training minimizes the infinity norm error bound epsilon_j [G]
    for j in range(num_levels):
        theta_j = initialize_mlp(capacities[j])
        for epoch in range(1000):
            points = sample_uniform_points(num_samples=1000)
            grads = compute_gradients(theta_j, points, surface_sdf)
            theta_j = update_parameters(theta_j, grads, learning_rate=0.01)
        epsilon_j = estimate_infinity_norm_error(theta_j, surface_sdf, num_samples=1000)
        mlps.append(theta_j)
        epsilons.append(epsilon_j)
    
    # Step 2: Calculate thresholds delta_i using Proposition 1
    thresholds = compute_nesting_thresholds(epsilons)
    return mlps, thresholds
```

**Parameters:**
- $\varepsilon_j$: Small positive number representing the upper bound of the infinity norm error $|f - f_{\theta_j}|_\infty$ [S1, unofficial].
- $m$: Number of MLPs in the sequence [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Spectral Bias Dependency:** The method relies on MLPs exhibiting spectral bias [S1, unofficial].
- **Error Bound Accuracy:** The validity of the thresholds $\delta_i$ depends on accurate estimation of $\varepsilon_j$ [S1, unofficial].
- **Capacity Ordering:** MLPs must be strictly sorted by capacity [S1, unofficial].

## Subtopics

### [BACON-based Nesting](24502-bacon-based-nesting.md)
A method to create a sequence of nested neural SDFs by leveraging the inherent levels of detail of a BACON network. It solves the problem of generating a hierarchy sorted by inference time and geometric detail without requiring separate training runs for each level. Unlike [MLP Capacity-based Nesting](24488-mlp-capacity-based-nesting.md), which relies on spectral bias across distinct MLPs, this method exploits the multiresolution architecture of BACON to define a single network that naturally produces nested neighborhoods. Choose it when a single-network multiresolution approach is preferred over training multiple distinct networks.

## Operating characteristics
- **Time and Memory Complexity:** Not given in the sources [S1, unofficial]. Inference time scales with the capacity of the selected MLP [S1, unofficial].
- **Measured Performance:** Not given in the sources [S1, unofficial].
- **Scaling:** Not given in the sources.
- **Strengths:** Provides a natural hierarchy of detail sorted by inference time and geometric representation capacity [S1, unofficial]. The nesting property allows for efficient rendering by switching between MLPs based on distance or resolution requirements [S1, unofficial].
- **Limitations:** Requires training multiple networks [S1, unofficial]. The nesting is theoretical and depends on the error bounds $\varepsilon_j$ being tight and accurate [S1, unofficial].
- **When to use:** When a hierarchy of SDFs for a single surface is needed, and the surface geometry can be effectively captured by MLPs with varying capacities [S1, unofficial].

## Background
The method is based on the observation that MLPs exhibit spectral bias, learning lower frequencies first [S1, unofficial]. This property allows for the creation of a sequence of neural SDFs sorted by detail representation capacity [S1, unofficial]. The approach was proposed in "Neural Implicit Mapping via Nested Neighborhoods" [S1, unofficial].

## Sources
[S1] Neural Implicit Mapping via Nested Neighborhoods, https://arxiv.org/abs/2201.09147v2, fetched 2026-10-26 (unofficial)
