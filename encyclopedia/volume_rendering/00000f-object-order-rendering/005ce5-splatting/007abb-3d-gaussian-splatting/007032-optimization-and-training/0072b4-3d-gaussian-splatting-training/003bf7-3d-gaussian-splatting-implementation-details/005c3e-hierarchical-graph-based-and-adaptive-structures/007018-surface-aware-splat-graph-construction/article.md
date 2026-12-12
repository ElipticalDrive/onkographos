# Surface-Aware Splat Graph Construction

Also called: Manifold-Aware Gaussian Graph Construction, Surface-Aligned Gaussian Connectivity

## Overview
Surface-Aware Splat Graph Construction establishes connectivity between 3D Gaussian primitives exclusively along the underlying surface manifold, filtering out spurious neighbors that are spatially close in Euclidean space but distant along the surface geometry [S1]. Unlike standard nearest-neighbor approaches that rely on Euclidean or Mahalanobis distances, this method defines adjacency based on the geometric intersection of Gaussian kernels' occupancy regions, enabling robust graph-based operations such as Laplacian deformation on reconstructed scenes [S1].

## How it works
**Inputs and Outputs**
*   **Input:** A set of $N$ Gaussian kernels $\{G_i\}_{i=1}^N$ reconstructed from a surface-aligned Gaussian Splatting method (specifically SpikingGS [S1]). Each kernel $G_i$ is defined by position $\mathbf{p}_i$, covariance $\Sigma_i$, and opacity $\alpha_i$ [S1].
*   **Output:** A graph where nodes are the Gaussian kernels and edges represent surface-aligned connectivity [S1].

**Data Structures**
The graph is implicitly defined by the intersection test results [S1]. No explicit adjacency matrix is required for the construction logic itself, though the resulting edges are typically used to build a Laplacian operator on the set of means $\{\mathbf{p}_i\}$ [S1].

**Parameters**
*   $c$: Minimum contribution threshold for rendered intensity. Typical value: $1/255$ [S1].
*   $\bar{V}_{ip}$: Activation cut-off threshold from a spiking neuron in SpikingGS. This is a learnable parameter that suppresses low-opacity parts [S1].
*   $\epsilon$: Tolerance for normal-wise offset to account for minor gaps between adjacent Gaussian kernels arising from joint optimization [S1].

**Method Steps**

1.  **Reconstruct Scene:** Obtain the set of $N$ Gaussian kernels $\{G_i\}_{i=1}^N$ using a surface-aligned Gaussian Splatting method, such as SpikingGS [S1].
2.  **Factorize Covariance:** For each kernel $G_i$, factorize the covariance matrix $\Sigma_i$ into a rotation matrix $R_i$ and a scale matrix $S_i$ such that:
    $$ \Sigma_i = R_i S_i S_i^\top R_i^\top $$
    where $S_i = \text{diag}(\sigma_1, \sigma_2, 0)$ and $R_i = [\mathbf{r}_1, \mathbf{r}_2, \mathbf{r}_3]$ [S1].
3.  **Define Occupancy Region:** Determine the 3D occupancy region $\Omega_i$ for each kernel [S1]. A point $\mathbf{x}$ is in $\Omega_i$ if the kernel's activity exceeds both the spiking neuron threshold $\bar{V}_{ip}$ and the minimum intensity contribution $c$ [S1]. The region is defined as:
    $$ \Omega_i = \left\{ \mathbf{x} \in \mathbb{R}^3 \mid G_i(\mathbf{x}) > \max \left( \bar{V}_{ip}, \frac{c}{\alpha_i} \right) \right\} $$
    where the kernel function is:
    $$ G_i(\mathbf{x}) = e^{-\frac{1}{2} (\mathbf{x}-\mathbf{p}_i)^\top \Sigma_i^{-1} (\mathbf{x}-\mathbf{p}_i)} $$
    Due to the rank-2 nature of $\Sigma_i$, $\Omega_i$ forms an ellipse parameterized as:
    $$ \Omega_i = \left\{ \mathbf{p}_i + \lambda_i \rho (\sigma_1 \cos \theta \, \mathbf{r}_1 + \sigma_2 \sin \theta \, \mathbf{r}_2) \;\middle|\; \rho \in [0, 1), \theta \in (0, 2\pi] \right\} $$
    with the scaling factor:
    $$ \lambda_i = \sqrt{-2 \max \left( \ln |\bar{V}_{ip}|, \ln \left( \frac{c}{\alpha_i} \right) \right)} $$
    [S1].
4.  **Compute Normal-Wise Offset:** For every pair of kernels $(G_i, G_j)$, compute the normal-wise offset $\delta_{ij}$ from $G_i$ to $G_j$ [S1]. This offset is the minimum translation distance $t$ along the normal direction $\mathbf{r}_{i,3}$ of $G_i$ required to reach the occupancy region of $G_j$:
    $$ \delta_{ij} := \inf \{ |t| \mid \exists \mathbf{x} \in \Omega_i : \mathbf{x} + t \mathbf{r}_{i,3} \in \Omega_j \} $$
    If no such intersection exists, $\delta_{ij} = +\infty$ [S1].
5.  **Establish Connectivity:** Create an edge between $G_i$ and $G_j$ if $\delta_{ij} < \epsilon$ [S1]. A zero offset indicates perfect intersection, while values below $\epsilon$ account for minor gaps due to optimization artifacts [S1].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_lambda(alpha_i, c, V_bar_ip):
    """
    Compute the scaling factor lambda_i for the occupancy region.
    Matches: lambda_i = sqrt(-2 * max(ln|V_bar_ip|, ln(c/alpha_i)))
    """
    threshold = max(abs(V_bar_ip), c / alpha_i)
    # Guard against log(0) or log(>1) which would yield imaginary/invalid results
    if threshold <= 0.0:
        return 0.0
    return np.sqrt(-2 * np.log(threshold))

def compute_normal_offset(G_i, G_j):
    """
    Compute the normal-wise offset delta_ij between two Gaussian kernels.
    Sources do not provide the explicit algorithm to compute the infimum; 
    a numerical solver or geometric intersection routine is required [G].
    """
    # Placeholder for the actual geometric computation of the infimum problem.
    return 0.0

def build_surface_aware_graph(Gaussians, epsilon=0.01, c=1/255, V_bar_ip=0.01):
    """
    Build the surface-aware splat graph.
    
    Args:
        Gaussians: List of Gaussian kernel objects with attributes p, R, S, alpha.
        epsilon: Tolerance for intersection.
        c: Minimum contribution threshold.
        V_bar_ip: Spiking neuron threshold.
        
    Returns:
        list: List of edges (i, j).
    """
    edges = []
    N = len(Gaussians)
    
    for i in range(N):
        G_i = Gaussians[i]
        lambda_i = compute_lambda(G_i.alpha, c, V_bar_ip)
        
        for j in range(i + 1, N):
            G_j = Gaussians[j]
            lambda_j = compute_lambda(G_j.alpha, c, V_bar_ip)
            
            delta_ij = compute_normal_offset(G_i, G_j)
            if delta_ij < epsilon:
                edges.append((i, j))
                
    return edges
```

**Edge Cases and Pitfalls**
*   **Rank-2 Degeneracy:** The covariance matrix $\Sigma_i$ is rank-2, meaning the Gaussian is flat [S1]. The occupancy region $\Omega_i$ is an ellipse, not a solid volume [S1]. This requires careful handling of the "normal-wise" offset calculation, as standard 3D distance metrics are invalid [S1].
*   **Optimization Gaps:** Minor gaps between adjacent Gaussian kernels may exist due to the joint optimization of photometric and geometric objectives [S1]. The tolerance $\epsilon$ is critical to account for these gaps; setting it too low may break connectivity, while setting it too high may introduce spurious edges [S1].
*   **Spiking Threshold:** The activation cut-off $\bar{V}_{ip}$ is a learnable parameter [S1].

## Operating characteristics
*   **Time Complexity:** The graph construction requires checking intersections for all pairs of Gaussians, resulting in $O(N^2)$ complexity in the worst case [S1].
*   **Memory Complexity:** The graph stores edges between intersecting Gaussians [S1]. The memory usage is proportional to the number of edges, which depends on the density of the Gaussian distribution and the tolerance $\epsilon$ [S1].
*   **Strengths:** Provides robust connectivity along the surface manifold, enabling high-quality Laplacian-based deformation and editing without proxy meshes [S1].
*   **Limitations:** Computationally expensive for large-scale scenes due to the pairwise intersection checks [S1]. Relies on the quality of the initial surface-aligned reconstruction (e.g., SpikingGS) [S1].

## Background
Surface-Aware Splat Graph Construction was introduced in the paper "Proxy-Free Gaussian Splats Deformation with Splat-Based Surface Estimation" [S1]. It builds upon the surface-aligned Gaussian Splatting method SpikingGS [S1], leveraging its superior surface alignment quality to establish manifold-aware connectivity. The method addresses the limitation of existing point-based distance metrics (Euclidean, Mahalanobis) which fail to capture surface topology in challenging conditions [S1].

## Sources
[S1] Proxy-Free Gaussian Splats Deformation with Splat-Based Surface Estimation, https://doi.org/10.1109/3DV69130.2026.00155, fetched 2026-10-30
