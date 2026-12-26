# Hybrid Volume-based Densification

Also called: Point Densitification based on Hybrid Volume

## Overview
Hybrid Volume-based Densification is a strategy that uses a grid-based volumetric representation to supply missing Gaussian points in low-texture, distant, or sky regions where Structure-from-Motion (SfM) initialization fails, preventing empty 2D splats [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** An MLP $f_\theta$ parameterized by $\theta$, a set of rays $\mathbf{R}$, near/far plane distances $u_n, u_f$, and a density threshold $\tau$ [S1].
*   **Outputs:** A set of new 3D Gaussian splats (position, covariance, color, opacity) added to the scene representation [S1].

**Data Structures:**
*   **MLP $f_\theta$:** A Multi-Layer Perceptron taking a 3D location $\mathbf{x}$ and a direction vector $\mathbf{d}$ as input [S1].
*   **Grid-based Volume:** Implicitly defined by the MLP $f_\theta$, mapping $(\mathbf{x}, \mathbf{d})$ to density $\sigma_\theta \in [0, \infty)$ and color $\mathbf{c}_\theta \in [0, 1]^3$ [S1].

**Formulas:**
1.  **MLP Prediction:**
    $$ \mathbf{c}_\theta, \sigma_\theta = f_\theta(\mathbf{x}, \mathbf{d}) $$
    Where $\mathbf{x}$ is the 3D location and $\mathbf{d}$ is the viewing direction [S1].

2.  **Predicted Depth $\hat{\mathbf{D}}_\theta(\mathbf{r})$:**
    The expected depth along a ray $\mathbf{r}$ is approximated by integrating sampled particles weighted by transmittance:
    $$ \hat{\mathbf{D}}_\theta(\mathbf{r}) = \int_{u_n}^{u_f} Q(u) \sigma_\theta(\mathbf{r}(u)) u du $$
    Where $u_n$ and $u_f$ are the near and far clipping planes [S1].

3.  **Accumulated Transmittance $Q(u)$:**
    $$ Q(u) = \exp \left( -\int_{u_n}^u \sigma_\theta(\mathbf{r}(s)) ds \right) $$
    This represents the accumulated transmittance along the ray from near plane $u_n$ to $u$ [S1].

4.  **Gaussian Position and Function:**
    The 3D position $\mathbf{x}$ for a new Gaussian is derived from the ray origin $\mathbf{o}$, direction $\mathbf{d}_\mathbf{r}$, and predicted depth:
    $$ \mathbf{x} = \mathbf{o} + \hat{\mathbf{D}}_\theta(\mathbf{r}) \mathbf{d}_\mathbf{r} $$
    The Gaussian function $G(x)$ uses this position as its mean $\mu$:
    $$ G(x) = e^{-\frac{1}{2}(\mathbf{o} + \hat{\mathbf{D}}_\theta(\mathbf{r})\mathbf{d}_\mathbf{r} - \mu)^T \mathbf{\Sigma}^{-1} (\mathbf{o} + \hat{\mathbf{D}}_\theta(\mathbf{r})\mathbf{d}_\mathbf{r} - \mu)} $$
    Where $\mathbf{\Sigma}$ is the covariance matrix [S1].

**Parameters:**
*   $\tau$: Predefined density threshold for adding new Gaussians. Value not explicitly given in the sources [S1].
*   $u_n, u_f$: Predefined near and far planes for rendering [S1].

**Steps:**
1.  **Warm-up:** Perform warm-up calculations in the grid-based volume to ensure stability of the MLP predictions [S1].
2.  **Candidate Selection:** Select candidate locations $\mathbf{x}$ within a bounded range (implicitly defined by the ray set $\mathbf{R}$ and depth bounds $u_n, u_f$) [S1].
3.  **Density Check:** For each candidate location, evaluate the density $\sigma_\theta$ predicted by $f_\theta$ [S1].
4.  **Densification:** If the density at $\mathbf{x}$ meets or exceeds the threshold $\tau$, introduce a new Gaussian splat into the pipeline with its associated parameters, such as the covariance matrix [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def hybrid_volume_densification(mlp_f_theta, rays, u_n, u_f, threshold_tau, sample_distances):
    """
    Adds new 3D Gaussians based on a grid-based volumetric representation.
    
    Args:
        mlp_f_theta: Callable f_theta(x, d) returning (color, density).
        rays: List of ray objects with attributes .origin and .direction.
        u_n: Near plane distance.
        u_f: Far plane distance.
        threshold_tau: Density threshold for adding new Gaussians.
        sample_distances: List of distances [u_0, u_1, ..., u_{N-1}] along the ray.
        
    Returns:
        new_gaussians: List of new Gaussian splat dictionaries.
    """
    new_gaussians = []
    
    # Step 1: Warm up calculations for stability [S1]
    # [G] Standard practice involves a few forward passes to stabilize MLP outputs.
    for _ in range(3):
        for ray in rays:
            for u in sample_distances:
                point = ray.origin + u * ray.direction
                mlp_f_theta(point, ray.direction)

    for ray in rays:
        # Calculate accumulated transmittance Q(u) for all sample points
        # Q(u) = exp(-integral from u_n to u of sigma_theta(r(s)) ds)
        transmittances = [1.0]  # Q(u_n) = 1.0
        accumulated_sigma = 0.0
        
        for i in range(len(sample_distances) - 1):
            u = sample_distances[i]
            point = ray.origin + u * ray.direction
            _, sigma = mlp_f_theta(point, ray.direction)
            delta_s = sample_distances[i+1] - sample_distances[i]
            accumulated_sigma += sigma * delta_s
            transmittances.append(math.exp(-accumulated_sigma))
        
        # Calculate predicted depth D_hat_theta(r)
        # D_hat = integral from u_n to u_f of Q(u) * sigma_theta(r(u)) * u du
        predicted_depth = 0.0
        for i in range(len(sample_distances) - 1):
            u = sample_distances[i]
            point = ray.origin + u * ray.direction
            _, sigma = mlp_f_theta(point, ray.direction)
            q_u = transmittances[i]
            delta_u = sample_distances[i+1] - sample_distances[i]
            predicted_depth += q_u * sigma * u * delta_u
        
        # Determine 3D position x
        # x = o + D_hat_theta(r) * d_r
        position = ray.origin + predicted_depth * ray.direction
        
        # Evaluate density at this position using the MLP
        _, density = mlp_f_theta(position, ray.direction)
        
        # Step 3 & 4: Check threshold and add Gaussian if met [S1]
        if density >= threshold_tau:
            color, _ = mlp_f_theta(position, ray.direction)
            # [G] Covariance initialization is not specified in the source.
            # A standard approach is an isotropic matrix or inheriting from neighbors.
            covariance = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
            gaussian = {
                "position": position,
                "color": color,
                "opacity": 1.0,
                "covariance": covariance
            }
            new_gaussians.append(gaussian)
            
    return new_gaussians
```

**Edge Cases and Pitfalls:**
*   **Precision:** The points generated by this strategy lack the precision of LiDAR or SfM points [S1]. A hybrid optimization strategy is required to refine these positions [S1].
*   **Stability:** Warm-up calculations are necessary to prevent instability in the grid-based volume during densification [S1].
*   **Empty Splats:** Without this method, low-texture or distant areas result in blank areas that cannot be rendered accurately due to missing SfM points [S1].

## Subtopics

### HO-Gaussian
The specific implementation of this method within the HO-Gaussian framework, which combines this densification with a hybrid optimization strategy to refine the less precise points generated by the volume [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Effectively fills holes in sky, distant, and low-texture regions where SfM fails, preventing empty 2D splats [S1].
*   **Limitations:** The generated points lack the precision of SfM points, necessitating further optimization [S1].
*   **When to use:** In urban scenes or general scenes with significant low-texture or distant regions where initial SfM point clouds are sparse [S1].

## Background
*   **Origin:** Introduced in "HO-Gaussian: Hybrid Optimization of 3D Gaussian Splatting for Urban Scenes" by Li et al. [S1].
*   **History:** Developed to address the limitation of standard 3D Gaussian Splatting, where cloning and splitting operations fail in low-texture or distant areas where initial SfM points are missing [S1].
*   **Usage:** Used in urban scene reconstruction where SfM extraction is poor in certain regions [S1].

## Sources
[S1] HO-Gaussian: Hybrid Optimization of 3D Gaussian Splatting for Urban Scenes, https://doi.org/10.1007/978-3-031-73027-6_2, fetched 2026-10-26
