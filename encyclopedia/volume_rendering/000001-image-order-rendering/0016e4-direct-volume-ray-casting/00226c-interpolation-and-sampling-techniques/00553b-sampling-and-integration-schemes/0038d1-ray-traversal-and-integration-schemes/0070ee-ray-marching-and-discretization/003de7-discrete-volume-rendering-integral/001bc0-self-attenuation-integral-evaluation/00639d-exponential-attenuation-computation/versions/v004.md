# Exponential Attenuation Computation

Also called: Discrete Volume Rendering, Exponential Attenuation Evaluation, Radiance Absorption-Ray Stepping

## Overview
Exponential Attenuation Computation calculates the final color of a sample point in volume rendering by applying colors and densities obtained from a query (such as an MLP network) via a discrete volume rendering formula [S1, unofficial]. It solves the problem of integrating light absorption and emission along a ray segment, specifically handling the self-attenuation integral where the integrand involves an exponential attenuation term based on cumulative density [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A sequence of $N$ sample points along a ray. For each sample $k$ ($1 \le k \le N$), the inputs are the density $\sigma_k$, the color $c_k$, and the depth coordinates $t_k$ and $t_{k+1}$ defining the segment length [S1, unofficial].
*   **Outputs:** The accumulated color $C^*(r)$ and the final transmittance [G].

**Data Structures:**
*   Arrays for densities $\sigma$, colors $c$, and depths $t$ [G].
*   Scalar variables for accumulated transmittance $T$ [G].

**Formulas:**
The final color $C^*(r)$ is computed as [S1, unofficial]:
$$ C^*(r) = \sum_{k=1}^{N} T_k \left(1 - \exp\left(-\sigma_k (t_{k+1} - t_k)\right)\right) c_k $$

The transmittance $T_k$ at sample $k$ is defined as [S1, unofficial]:
$$ T_k = \exp\left(-\sum_{j=1}^{k-1} \sigma_j (t_{j+1} - t_j)\right) $$
where $T_1 = 1$. Here, $\sigma$ is density, $c$ is color, $t$ is depth, and $T$ is transmittance [S1, unofficial].

**Steps:**
1.  Initialize accumulated transmittance $T_{acc} = 1.0$ [G].
2.  Initialize accumulated color $C_{acc} = (0, 0, 0)$ [G].
3.  For each sample $k$ from $1$ to $N$:
    a. Calculate segment length $\Delta t_k = t_{k+1} - t_k$ [G].
    b. Calculate optical depth $\tau_k = \sigma_k \cdot \Delta t_k$ [G].
    c. Calculate absorption factor $A_k = 1 - \exp(-\tau_k)$ [G].
    d. Calculate contribution $contrib_k = T_{acc} \cdot A_k \cdot c_k$ [G].
    e. Add to accumulated color: $C_{acc} \leftarrow C_{acc} + contrib_k$ [G].
    f. Update accumulated transmittance: $T_{acc} \leftarrow T_{acc} \cdot \exp(-\tau_k)$ [G].
4.  Return $C_{acc}$ [G].

**Pseudocode:**
```python
import math

def compute_exponential_attenuation(densities, colors, depths):
    """
    Computes final color using discrete volume rendering formula.
    densities: list of sigma_k
    colors: list of c_k (vectors)
    depths: list of t_k, length N+1
    """
    N = len(densities)
    accumulated_color = [0.0, 0.0, 0.0]
    accumulated_transmittance = 1.0
    
    for k in range(N):
        # Segment length
        delta_t = depths[k+1] - depths[k]
        
        # Optical depth
        sigma = densities[k]
        optical_depth = sigma * delta_t
        
        # Absorption factor: 1 - exp(-sigma * delta_t)
        absorption_factor = 1.0 - math.exp(-optical_depth)
        
        # Contribution: T_k * (1 - exp(-sigma * delta_t)) * c_k
        contribution = [
            accumulated_transmittance * absorption_factor * colors[k][0],
            accumulated_transmittance * absorption_factor * colors[k][1],
            accumulated_transmittance * absorption_factor * colors[k][2]
        ]
        
        # Accumulate color
        accumulated_color[0] += contribution[0]
        accumulated_color[1] += contribution[1]
        accumulated_color[2] += contribution[2]
        
        # Update transmittance: T_{k+1} = T_k * exp(-sigma * delta_t)
        accumulated_transmittance *= math.exp(-optical_depth)
        
    return accumulated_color
```

**Parameters and Edge Cases:**
*   **Precision:** Single-precision `powf` or `exp` functions are generally preferred for performance [S2, unofficial].
*   **Small Steps:** For small march steps (10-100), `powf` is fastest, followed by incremental multiplication [S2, unofficial].
*   **Large Steps:** For large march steps (1000-100,000), `powf` remains fastest; `pow` (double precision) overtakes incremental multiplication due to the cost of repeated multiplications [S2, unofficial].
*   **Pitfalls:** Repeated multiplication for transmittance updates can become expensive for very large numbers of steps [S2, unofficial].

## Subtopics

### [Analytic Accumulator](24250-analytic-accumulator.md)
Computes the exact line integral of absorption over a voxel's support, eliminating variance from the absorption accumulation step. It differs from the Simple Accumulator (single point sample) and Ratio Accumulator (retains noise). Choose when unbiased absorption estimation is required without stochastic noise for that term [G].

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of samples. The cost per sample involves one exponential, one multiplication, and vector additions [G].
*   **Memory Complexity:** $O(1)$ auxiliary space if computed iteratively, or $O(N)$ if storing intermediate transmittances [G].
*   **Performance:** On CPU, low march step counts (10-100) favor CPU over GPU due to kernel launch overhead [S2, unofficial]. On GPU, `powf` is the most efficient method for computing the exponential attenuation term across all step counts [S2, unofficial].
*   **Strengths:** Computationally efficient using general computational units; no specialized hardware acceleration required beyond standard FPU [S1, unofficial].

## Background
The method is rooted in the discrete volume rendering formula used in neural rendering tasks, particularly NeRF-like applications, where MLP network queries provide density and color [S1, unofficial]. The computational demand aligns with general computational units and lookup table units, similar to neural network computations [S1, unofficial].

## Sources
[S1] Neural Rendering and Its Hardware Acceleration: A Review, https://doi.org/10.48550/arxiv.2402.00028, fetched 2026-10-26 (unofficial)
[S2] Optimizing Ray-Marching using CUDA for Volumetric Rendering, https://stephenlee129.github.io/volumetric-ray-marching/, fetched 2026-10-29 (unofficial)
