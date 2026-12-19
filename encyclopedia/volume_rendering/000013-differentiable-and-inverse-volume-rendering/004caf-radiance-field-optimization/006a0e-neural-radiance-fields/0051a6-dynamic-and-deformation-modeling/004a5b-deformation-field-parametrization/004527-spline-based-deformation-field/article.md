# Spline-based Deformation Field

Also called: Cubic B-spline deformation, Time-modulated spline deformation

## Overview
This method parametrizes the deformation field $\mathbf{D}$ using cubic B-splines with time-modulated weights to map world coordinates $(x, y, z)$ at time $t$ to canonical coordinates $(x_0, y_0, z_0)$ [S1, unofficial]. It enables the reconstruction of dynamic scenes from sparse projection data by combining a pre-trained static canonical volume with the learned deformation field [S1, unofficial]. Unlike neural deformation fields that require complex regularization (e.g., elastic energy) to stabilize training, this approach leverages the smoothness and locality of B-splines, allowing reconstruction from as few as two projections [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Sparse few-projection data recorded at intermediate times $t$ during a dynamic experiment; a pre-trained canonical volume $\mathbf{V}_0$ obtained from rich many-projection data (e.g., standard CT) [S1, unofficial].
*   **Outputs:** A deformation field $\mathbf{D}(\mathbf{x}, t)$ defined by B-spline control points and time-modulated weights, enabling the computation of full spatio-temporal field information [S1, unofficial].

**Data Structures:**
The deformation field is represented by a 3D grid of B-spline control points [G]. For each spatial dimension, the field is defined by a set of control points $\mathbf{P}$ and cubic B-spline basis functions $B_i$ [S1, unofficial]. The temporal evolution is handled by time-modulated weights associated with these control points [S1, unofficial]. The exact bit-packing or memory layout of the control points is not specified in the sources.

**Steps:**
1.  **Pre-training (Canonical Volume):** Acquire rich many-projection data and reconstruct the static canonical volume $\mathbf{V}_0$ using standard computed tomography [S1, unofficial].
2.  **Deformation Field Calculation:** From the sparse few-projection data recorded at intermediate times $t$, calculate the deformation field parameters (B-spline control points and time-modulated weights) [S1, unofficial].
3.  **Spatio-Temporal Reconstruction:** Combine the canonical volume $\mathbf{V}_0$ and the calculated deformation field $\mathbf{D}$ to obtain full field spatio-temporal information [S1, unofficial].

**Formulas:**
The mapping from world space to canonical space is defined as:
$$
\mathbf{x}_0 = \mathbf{D}(\mathbf{x}, t)
$$
The radiance field query uses this canonical coordinate:
$$
\mathbf{V}(\mathbf{x}, t) = \mathbf{V}_0(\mathbf{D}(\mathbf{x}, t))
$$
The deformation field $\mathbf{D}$ is parametrized using cubic B-splines with time-modulated weights [S1, unofficial]. The displacement at coordinate $\mathbf{x}=(x,y,z)$ and time $t$ is computed as:
$$
\mathbf{D}(\mathbf{x}, t) = \sum_{i=-1}^{2} \sum_{j=-1}^{2} \sum_{k=-1}^{2} \mathbf{W}_{i,j,k}(t) B_i(x) B_j(y) B_k(z)
$$
where $\mathbf{W}_{i,j,k}(t)$ are the time-modulated control point weights and $B(\cdot)$ is the uniform cubic B-spline basis function [G].

**Parameters:**
*   **Number of Projections:** As few as two [S1, unofficial].
*   **Basis Type:** Cubic B-splines [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Topology Changes:** Deformation fields based on canonical models fail when the scene topology changes over time, as they assume topology-preserving motion [S1, unofficial].
*   **Data Sparsity:** The method is designed for sparse data regimes but requires a pre-trained canonical volume from a data-rich regime [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def cubic_b_spline_basis(u):
    """Standard uniform cubic B-spline basis function [G]."""
    u = np.abs(u)
    if u < 1.0: return (2.0/3.0) - u**2 + 0.5*u**3
    elif u < 2.0: return (4.0/3.0) - 2.0*u**2 + 0.5*u**3
    else: return 0.0

def evaluate_deformation(control_points, time_weights, x, y, z, t):
    """Evaluate D(x,t) using cubic B-splines with time-modulated weights [S1, unofficial]."""
    ix, iy, iz = int(np.floor(x)), int(np.floor(y)), int(np.floor(z))
    dx, dy, dz = x - ix, y - iy, z - iz
    displacement = np.zeros(3)
    for i in range(-1, 3):
        for j in range(-1, 3):
            for k in range(-1, 3):
                w = time_weights[ix+i, iy+j, iz+k, :]
                basis_val = cubic_b_spline_basis(dx - i) * cubic_b_spline_basis(dy - j) * cubic_b_spline_basis(dz - k)
                displacement += w * basis_val
    return displacement

def query_canonical_volume(volume_grid, x0, y0, z0):
    """Trilinear interpolation on the pre-trained canonical volume [G]."""
    ix, iy, iz = int(np.floor(x0)), int(np.floor(y0)), int(np.floor(z0))
    dx, dy, dz = x0 - ix, y0 - iy, z0 - iz
    ix, iy, iz = np.clip([ix, iy, iz], 0, volume_grid.shape[0]-2)
    v000 = volume_grid[ix, iy, iz]
    v100 = volume_grid[ix+1, iy, iz]
    v010 = volume_grid[ix, iy+1, iz]
    v110 = volume_grid[ix+1, iy+1, iz]
    v001 = volume_grid[ix, iy, iz+1]
    v101 = volume_grid[ix+1, iy, iz+1]
    v011 = volume_grid[ix, iy+1, iz+1]
    v111 = volume_grid[ix+1, iy+1, iz+1]
    c = v000*(1-dx)*(1-dy)*(1-dz) + v100*dx*(1-dy)*(1-dz) + v010*(1-dx)*dy*(1-dz) + v110*dx*dy*(1-dz) + v001*(1-dx)*(1-dy)*dz + v101*dx*(1-dy)*dz + v011*(1-dx)*dy*dz + v111*dx*dy*dz
    return c

def render_volume(rays, canonical_volume, control_points, time_weights, t):
    """Ray marching integration along rays at time t [G]."""
    densities = []
    colors = []
    for ray in rays:
        origin, direction = ray
        t_vals = np.linspace(0, 1, 64)
        pts = origin + direction * t_vals[:, None]
        canonical_pts = np.array([evaluate_deformation(control_points, time_weights, p[0], p[1], p[2], t) for p in pts])
        vol_vals = np.array([query_canonical_volume(canonical_volume, cp[0], cp[1], cp[2]) for cp in canonical_pts])
        sigma, c = vol_vals[:, 0], vol_vals[1:]
        alpha = 1 - np.exp(-sigma * 0.01)
        T = np.cumprod(1 - alpha)
        radiance = np.sum(T * alpha * c, axis=0)
        densities.append(np.sum(alpha))
        colors.append(radiance)
    return np.array(densities), np.array(colors)

def train_deformation_field(sparse_projections, canonical_volume, max_iterations=1000, time_steps=None):
    """Optimize B-spline control points and time-modulated weights [S1, unofficial]."""
    control_points = np.random.randn(10, 10, 10, 3) * 0.1
    time_weights = np.random.randn(10, 10, 10, 3, len(time_steps)) * 0.1
    optimizer = lambda params, grad: params - 0.01 * grad # Standard SGD update [G]
    
    for iteration in range(max_iterations):
        total_loss = 0
        for t_idx, t in enumerate(time_steps):
            dens, col = render_volume(sparse_projections['rays'][t_idx], canonical_volume, control_points, time_weights, t)
            loss = np.mean((col - sparse_projections['colors'][t_idx])**2)
            total_loss += loss
            grad_cp, grad_tw = compute_gradients(loss, control_points, time_weights) # Standard autograd [G]
            control_points, time_weights = optimizer(control_points, grad_cp), optimizer(time_weights, grad_tw)
    return control_points, time_weights
```

## Subtopics

### Differentiable Variable-Knot Splines
Fully-differentiable variable-knot splines used as measurement representations [S2, unofficial]. They allow optimization of spline control points and control point weights via automatic differentiation [S2, unofficial]. The method optimizes these parameters to fit the measurement representation [S2, unofficial]. Splines are faster to fit and simpler to interpret than implicit neural networks, while performing equally well in reconstruction quality [S2, unofficial].

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources. However, splines are noted to be faster to fit than implicit neural networks [S2, unofficial].
*   **Measured Performance:** The method demonstrates the ability to reconstruct deformation events from as few as two projections [S1, unofficial].
*   **Strengths:** Enables reconstruction from very sparse data; simpler interpretation and faster fitting compared to neural networks; avoids complex regularization like elastic energy [S1, unofficial][S2, unofficial].
*   **Limitations:** Fails when scene topology changes over time; requires a pre-trained canonical volume from a data-rich regime [S1, unofficial].
*   **When to use:** Dynamic tomography with sparse projection data and topology-preserving motion [S1, unofficial].
*   **When not to use:** Scenes with significant topological changes or when no pre-trained canonical volume is available [S1, unofficial].

## Background
Originating from research in dynamic X-ray computed tomography, this method addresses the challenge of reconstructing dynamic scenes from sparse data [S1, unofficial]. It builds on the principle of canonical space warping, where a static canonical volume is combined with a deformation field to model temporal changes [S1, unofficial]. The use of cubic B-splines provides a smooth, differentiable parametrization that is robust to data sparsity [S1, unofficial]. Related work includes differentiable variable-knot splines for uncalibrated imaging, which highlight the efficiency and interpretability of spline-based representations over neural fields [S2, unofficial].

## Sources
[S1] Neural rendering enables dynamic tomography, https://doi.org/10.48550/arxiv.2410.20558, fetched 2026-10-26 (unofficial)
[S2] Differentiable Uncalibrated Imaging, https://doi.org/10.48550/arXiv.2211.10525, fetched 2026-10-26 (unofficial)
