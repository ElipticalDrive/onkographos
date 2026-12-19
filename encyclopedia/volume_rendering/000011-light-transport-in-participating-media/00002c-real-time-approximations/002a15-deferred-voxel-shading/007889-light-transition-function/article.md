# Light Transition Function

Also called: Light Propagation Volumes (LPV) approximation, Markov Chain Light Transport

## Overview
The Light Transition Function is a real-time global illumination approximation that models light transport as a discrete Markov chain across a voxel grid [S1]. Unlike Monte Carlo path tracing, which requires many samples and cannot be used in real-time, this method uses a deterministic transition matrix approach [S1]. It serves as the core light propagation step within [Deferred Voxel Shading](4685-deferred-voxel-shading.md), distinguishing itself by treating the voxel grid as a state machine where the irradiance at time $t$ depends solely on the state at $t-1$ [S1].

## How it works
### Inputs and Outputs
**Inputs:**
- A voxel grid of resolution $N \times N \times N$ [S1].
- Per-voxel attributes: position $\mathbf{p}_i$, surface normal $\mathbf{n}_i$, and diffuse color $\mathbf{k}_{p_i}$ [S1].
- Initial irradiance distribution $E^0$, derived from direct lighting calculations [S1].
- A damping coefficient $\beta$ to control energy transformation between voxels [S1].

**Outputs:**
- Irradiance field $E^t$ for each voxel at bounce step $t$ [S1].

### Data Structures
The method operates on a 3D array representing the voxel grid [S1]. Each voxel $i$ stores:
- `pos`: 3D vector $(p_x, p_y, p_z)$ representing the voxel position [S1].
- `normal`: 3D vector $(n_x, n_y, n_z)$, normalized [S1].
- `color`: 3D vector $(k_r, k_g, k_b)$ representing diffuse albedo [S1].
- `irradiance`: 3D vector $(E_r, E_g, E_b)$ storing the accumulated light energy [S1].

### Steps
1. **Direct Shading Initialization ($t=0$):** Calculate direct shading for each voxel and store in voxel attributes [S1]. Store this as the initial irradiance $E_{p_i}^0$ [S1].
2. **Transition Iteration ($t > 0$):** For each subsequent bounce, compute the new irradiance $E_{p_i}^{t+1}$ for every voxel $i$ by summing contributions from all other voxels $j$ in the grid [S1]. The contribution is weighted by the transition function $T(V_i, V_j)$ [S1].
3. **Convergence:** Repeat step 2 for a fixed number of iterations or until the change in irradiance falls below a threshold [G]. The process simulates light reaching equilibrium [S1].

### Formulas
The irradiance at voxel $i$ at time $t=1$ is calculated as [S1]:
$$
E_{p_i}^{t=1} = \sum_{j}^{N^3} \frac{E_{p_j}^0}{4\pi} \mathbf{k}_{p_i} |\mathbf{n}_i \cdot \mathbf{p}_j|
$$
Where:
- $E_{p_j}^0$ is the initial irradiance at voxel $j$ [S1].
- $\mathbf{k}_{p_i}$ is the diffuse color of voxel $i$ [S1].
- $\mathbf{n}_i$ is the normal of voxel $i$ [S1].
- $\mathbf{p}_j$ is the position vector of voxel $j$ [S1].

The general transition step for $t+1$ is [S1]:
$$
E_{p_i}^{t+1} = \sum_{j}^{N^3} E_{p_j}^t T(V_i, V_j)
$$

The transition function $T(V_i, V_j)$ is defined as [S1]:
$$
T(V_i, V_j) = \beta \mathbf{k}_{p_i} |n_x p_a + n_y p_b + n_z p_c| \cdot \text{PDF}(V_i, V_j)
$$
Constraints: $0 \leq T \leq 1$ [S1].
Where:
- $\beta$ is a coefficient to transform energy from voxel $i$ to $j$ [S1].
- $\mathbf{k}_{p_i}$ is the color of the receiving voxel $i$ [S1].
- $n_x, n_y, n_z$ are components of the normal $\mathbf{n}_i$ [S1].
- $p_a, p_b, p_c$ are components of the position vector $\mathbf{p}_j$ [S1].
- $\text{PDF}(V_i, V_j)$ is the probability density function of light transmission from voxel $i$ to voxel $j$ [S1].

**Note on Shadowing:** The shadow term (visibility) is explicitly ignored to simplify the problem [S1]. This means occlusion between voxels is not calculated, potentially leading to light leaking through geometry [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def light_transition_function(voxels, num_bounces, beta):
    """
    Simulates global illumination using the Light Transition Function.
    
    Args:
        voxels: List of Voxel objects, each with pos, normal, color, and irradiance.
        num_bounces: Number of indirect light bounces to simulate.
        beta: Damping coefficient for energy transformation.
        
    Returns:
        Updated voxels with final irradiance values.
    """
    N_voxels = len(voxels)
    
    # Step 1: Initialize E^0 (Direct Lighting)
    # voxels[i].irradiance holds E_{p_i}^0 from the parent pass.
    
    for t in range(1, num_bounces + 1):
        new_irradiance = [[0.0, 0.0, 0.0] for _ in range(N_voxels)]
        
        for i in range(N_voxels):
            voxel_i = voxels[i]
            sum_contrib = [0.0, 0.0, 0.0]
            
            for j in range(N_voxels):
                voxel_j = voxels[j]
                
                # Geometric term: |n_x * p_a + n_y * p_b + n_z * p_c|
                geo_term = abs(voxel_i.normal[0] * voxel_j.pos[0] + 
                               voxel_i.normal[1] * voxel_j.pos[1] + 
                               voxel_i.normal[2] * voxel_j.pos[2])
                
                # PDF term: Uniform distribution over sphere is 1/(4*pi)
                pdf = 1.0 / (4.0 * math.pi)
                
                # T(V_i, V_j) = beta * k_i * geo_term * pdf
                t_val = [beta * voxel_i.color[c] * geo_term * pdf for c in range(3)]
                
                # Clamp T to [0, 1]
                t_val = [max(0.0, min(1.0, v)) for v in t_val]
                
                # Contribution: E_{p_j}^t * T(V_i, V_j)
                contrib = [voxel_j.irradiance[c] * t_val[c] for c in range(3)]
                sum_contrib = [sum_contrib[c] + contrib[c] for c in range(3)]
            
            new_irradiance[i] = sum_contrib
            
        # Update irradiance for next iteration
        for i in range(N_voxels):
            voxels[i].irradiance = new_irradiance[i]
            
    return voxels
```

### Parameters
- **$\beta$ (Beta):** A coefficient controlling energy transformation between voxels. Not given in the sources. Typically $< 1$ to simulate absorption.
- **num_bounces:** Number of iterations. Not given in the sources. Typically 2-4 for real-time performance.

### Edge Cases and Pitfalls
- **Shadowing:** The method does not account for occlusion. Light passes through walls [S1]. This is a significant limitation for complex geometry [S1].
- **Precision:** The summation over $N^3$ voxels is computationally expensive. Naive implementation is $O(N^6)$ per bounce. Spatial hashing or voxel cone tracing (as used in the parent method) is required for performance, though the pure Light Transition Function definition implies a dense matrix multiplication [G].
- **Energy Conservation:** Without proper $\beta$ tuning, energy may grow or decay incorrectly. The constraint $0 \leq T \leq 1$ helps, but global energy balance depends on $\beta$ [S1].

## Operating characteristics
- **Time Complexity:** $O(B \cdot N^6)$ for naive implementation, where $B$ is bounces and $N$ is grid resolution. This is prohibitive for real-time. The parent method (Deferred Voxel Shading) uses voxel cone tracing to approximate this sum, reducing complexity to $O(B \cdot N^3 \cdot S)$ where $S$ is samples per voxel [G].
- **Memory Complexity:** $O(N^3)$ to store voxel attributes and irradiance [G].
- **Strengths:** Deterministic, no noise, simple to implement conceptually as a Markov chain [S1].
- **Limitations:** No shadows, high computational cost for dense grids, assumes uniform diffuse surfaces [S1].
- **When to use:** When real-time performance is required and shadows are not critical, or as a base for further approximations like voxel cone tracing [G].

## Background
The Light Transition Function is described in the context of real-time rendering approximations, drawing parallels to Light Propagation Volumes (LPV) [S1]. It is presented as a method to replace Monte Carlo path tracing for real-time scenarios, leveraging the deterministic nature of Markov chains [S1]. The approach is discussed in the paper "Reconstruction of radiance field with neural network for real-time rendering" [S1].

## Sources
[S1] Reconstruction of radiance field with neural network for real-time rendering, https://doi.org/10.54254/2755-2721/6/20230949, fetched 2026-10-26
