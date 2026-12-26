# SPH Attribute Entropy for Importance Sampling

Also called: Data importance precomputation, Entropy-based importance

## Overview
SPH Attribute Entropy for Importance Sampling is a precomputation technique that assigns sampling probabilities to SPH particles based on the local information complexity of their attributes and the presence of phase interfaces [S1]. It solves the problem of high-frequency shading errors and subsampling artifacts at phase boundaries by ensuring that regions with high attribute variation or discontinuous phase transitions are sampled more densely [S1]. It differs from naive random discarding by using a structured, data-driven importance grid that accounts for the spatial support of the SPH kernel, and it differs from its sibling [Stochastic Volume Rendering of Multi-Phase SPH Data](3638-stochastic-volume-rendering-of-multi-phase-sph-data.md) by explicitly computing entropy to quantify attribute variation rather than relying solely on stochastic selection heuristics [G].

## How it works
The method operates in two phases: a precomputation phase that builds an importance grid from the particle data, and a runtime phase that queries this grid during ray marching to determine particle sampling probabilities [S1].

### Inputs and Outputs
*   **Inputs:** A particle set $\mathcal{P}$ where each particle $i$ has position $\mathbf{x}_i$, phase $\pi_i$, and attribute values for the visualized SPH attribute $A$ [S1]. The rendering SPH kernel function with finite support radius [S1]. The importance grid resolution and spatial bounds covering the particle domain [S1]. The number of histogram bins $N_{\text{bins}}$ for entropy calculation [S1]. The dilation kernel width (in grid cells) and number of dilation iterations [S1].
*   **Outputs:** An importance grid storing scalar importance values $p_i(\mathbf{x})$ for each cell [S1]. The runtime sampling probability $p(\mathbf{x})$ for any position $\mathbf{x}$ during rendering [S1].

### Data Structures
1.  **Importance Grid:** A 3D regular grid where each cell stores a single floating-point value representing the data importance $p_i(\mathbf{x}_c)$ at the cell center $\mathbf{x}_c$ [S1]. The grid resolution is chosen to cover the bounding box of the particle set [G].
2.  **Histogram:** A temporary array of size $N_{\text{bins}}$ used to compute the entropy of attribute values for particles within a local neighborhood [G].

### Precomputation Steps
The precomputation determines the initial importance for each grid cell and then filters these values to account for the SPH kernel's spatial support and interface detection [S1].

1.  **Initialize Grid:** Create an importance grid of sufficient resolution to cover the particle domain. Initialize all cells to 0 [S1].
2.  **Compute Initial Importance:** For each grid cell $c$ with center $\mathbf{x}_c$:
    a. Identify the set of particles $\mathcal{P}(\mathbf{x}_c)$ lying within this cell [S1].
    b. If $\mathcal{P}(\mathbf{x}_c)$ is empty, set $p_i(\mathbf{x}_c) = 0$ [S1].
    c. If $\mathcal{P}(\mathbf{x}_c)$ contains particles with different phases (i.e., $\exists i, j \in \mathcal{P}(\mathbf{x}_c)$ such that $\pi_i \neq \pi_j$), set $p_i(\mathbf{x}_c) = 1$ [S1].
    d. Otherwise, if all particles in $\mathcal{P}(\mathbf{x}_c)$ have the same phase, compute the entropy of attribute $A$ for these particles:
        i. Bin the attribute values of particles in $\mathcal{P}(\mathbf{x}_c)$ into a normalized histogram $h(b)$ with $N_{\text{bins}}$ bins [S1].
        ii. Compute the entropy:
        $$ \mathbb{H}_{\mathcal{P}(\mathbf{x}_c)}(A) = - \sum_{b=0}^{N_{\text{bins}}-1} h(b) \log_2 h(b) $$
        iii. Normalize the entropy to be independent of histogram size:
        $$ \overline{\mathbb{H}}_{\mathcal{P}(\mathbf{x}_c)}(A) = \frac{2^{\mathbb{H}_{\mathcal{P}(\mathbf{x}_c)}(A)}}{N_{\text{bins}}} $$
        iv. Set $p_i(\mathbf{x}_c) = \mathbb{H}_{\mathcal{P}(\mathbf{x}_c)}(A)$ [S1].
3.  **Filter with Maximum Dilation:** Apply a 3D maximum dilation filter to the importance grid to propagate importance values to neighboring cells, compensating for the fact that SPH approximation at a sampling point depends on particles in neighboring cells [S1].
    a. Define a dilation kernel with width equal to the number of grid cells covered by the finite support of the SPH kernel function used in rendering [S1].
    b. For each cell in the grid, update its importance value to the maximum importance value found in any cell within the dilation kernel [S1].
    c. **Interface Detection:** During dilation, if more than half of the cells in the dilation kernel do not contain any particles, the cell is expected to contain a free-surface interface. In this case, set the cell's importance $p_i(\mathbf{x}_c)$ to 1 [S1].
4.  **Iterate Dilation:** Repeat the dilation step for a user-specified number of iterations. In practice, 1 or 2 iterations are sufficient [S1].

### Runtime Sampling
During ray marching, for a sampling position $\mathbf{x}$:
1.  Query the precomputed importance value $p_i(\mathbf{x})$ from the importance grid cell containing $\mathbf{x}$ [S1].
2.  Combine $p_i(\mathbf{x})$ with the view-dependent transmittance factor $p_t(\mathbf{x})$ to determine the particle sampling probability $p(\mathbf{x})$ according to Equation 9 of the parent article [S1].
3.  Use $p(\mathbf{x})$ to stochastically select particles for the SPH approximation at $\mathbf{x}$ [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
from collections import defaultdict

class Particle:
    def __init__(self, x, y, z, phase, attr):
        self.x = x
        self.y = y
        self.z = z
        self.phase = phase
        self.attr = attr

def compute_entropy(attribute_values, n_bins):
    """Computes raw entropy per Eq. 11."""
    if not attribute_values:
        return 0.0
    min_val = min(attribute_values)
    max_val = max(attribute_values)
    if min_val == max_val:
        return 0.0

    bin_width = (max_val - min_val) / n_bins
    hist = [0.0] * n_bins
    for v in attribute_values:
        b = int((v - min_val) / bin_width)
        if b >= n_bins:
            b = n_bins - 1
        hist[b] += 1.0

    total = sum(hist)
    entropy = 0.0
    for count in hist:
        if count > 0:
            p = count / total
            entropy -= p * math.log2(p)
    return entropy

def precompute_importance_grid(particles, grid_bounds, grid_resolution, n_bins, kernel_width_cells, num_iterations):
    """Precomputes the importance grid for SPH attribute entropy sampling."""
    nx, ny, nz = grid_resolution
    (min_x, max_x), (min_y, max_y), (min_z, max_z) = grid_bounds
    dx = (max_x - min_x) / nx
    dy = (max_y - min_y) / ny
    dz = (max_z - min_z) / nz

    importance_grid = [[[0.0] * nz for _ in range(ny)] for _ in range(nx)]
    has_particles = [[[False] * nz for _ in range(ny)] for _ in range(nx)]

    cell_particles = defaultdict(list)
    for p in particles:
        i = int((p.x - min_x) / dx)
        j = int((p.y - min_y) / dy)
        k = int((p.z - min_z) / dz)
        i = max(0, min(nx - 1, i))
        j = max(0, min(ny - 1, j))
        k = max(0, min(nz - 1, k))
        cell_particles[(i, j, k)].append(p)
        has_particles[i][j][k] = True

    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                if (i, j, k) in cell_particles:
                    plist = cell_particles[(i, j, k)]
                    phases = set(p.phase for p in plist)
                    if len(phases) > 1:
                        importance_grid[i][j][k] = 1.0
                    else:
                        attrs = [p.attr for p in plist]
                        importance_grid[i][j][k] = compute_entropy(attrs, n_bins)

    for _ in range(num_iterations):
        new_grid = [[[0.0] * nz for _ in range(ny)] for _ in range(nx)]
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    i_min = max(0, i - kernel_width_cells)
                    i_max = min(nx - 1, i + kernel_width_cells)
                    j_min = max(0, j - kernel_width_cells)
                    j_max = min(ny - 1, j + kernel_width_cells)
                    k_min = max(0, k - kernel_width_cells)
                    k_max = min(nz - 1, k + kernel_width_cells)

                    empty_count = 0
                    max_imp = 0.0
                    total_cells = (i_max - i_min + 1) * (j_max - j_min + 1) * (k_max - k_min + 1)

                    for ii in range(i_min, i_max + 1):
                        for jj in range(j_min, j_max + 1):
                            for kk in range(k_min, k_max + 1):
                                if not has_particles[ii][jj][kk]:
                                    empty_count += 1
                                else:
                                    if importance_grid[ii][jj][kk] > max_imp:
                                        max_imp = importance_grid[ii][jj][kk]

                    if empty_count > total_cells / 2:
                        new_grid[i][j][k] = 1.0
                    else:
                        new_grid[i][j][k] = max_imp
        importance_grid = new_grid
    return importance_grid
```

### Parameters
*   **$N_{\text{bins}}$:** Number of histogram bins for entropy calculation. Not given in the sources [S1].
*   **Dilation kernel width:** Equal to the number of grid cells covered by the finite support of the SPH kernel function used in rendering [S1].
*   **Dilation iterations:** User-specified number of iterations for the filtering process; 1 or 2 iterations are sufficient in practice [S1].

### Edge Cases and Pitfalls
*   **Phase Interface Discontinuity:** The approximation of phases is discontinuous, leading to edge cases where false distinct phases may be assigned to a sampling point, causing poor surface shading due to high-frequency specular highlights and high opacities [S1].
*   **Subsampling Errors at Interfaces:** Regions with different phases contain phase interfaces provoking surface shading; small SPH subsampling errors lead to poor surface shading due to dependency on normals and high opacities [S1].
*   **Empty Cells:** Cells with no particles are assigned importance 0, which is handled correctly by the interface detection logic during dilation [S1].

## Subtopics

### [Stratified Stochastic Particle Sampling](4711-stratified-stochastic-particle-sampling.md)
Stratified Stochastic Particle Sampling reduces overall sampling error in SPH rendering by selecting well-distributed particle subsets within an acceleration structure's cells. It differs from naive random discarding by enforcing a structured selection process based on cell and position importance, ensuring that the statistical properties of the particle neighborhood are preserved more accurately during ray marching.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** Not given in the sources [S1].
*   **Scaling:** Not given in the sources [S1].
*   **Strengths:** Enables the inclusion of expensive single scattering during volume rendering [S1]. Compensates for the spatial relevance of neighboring grid cells in SPH approximations [S1]. Increases data importance at free-surface interfaces to improve shading [S1]. Adapts sampling density to data importance and view-dependent transmittance, reducing subsampling errors where risk is low while preserving precision where needed [S1].
*   **Limitations:** Discontinuous phase approximation can cause false distinct phase assignments at sampling points [S1]. High opacities and normal dependencies at phase interfaces make the method sensitive to small subsampling errors [S1].
*   **When to Use:** Multi-phase SPH rendering where phase boundaries and attribute variation drive visual importance [S1].
*   **When Not to Use:** Uniform-phase datasets with low attribute variation where uniform sampling suffices [S1].

## Background
The method was introduced in the paper "Stochastic Volume Rendering of Multi-Phase SPH Data" [S1]. It addresses the challenges of rendering SPH data with multiple phases, where traditional uniform sampling can lead to artifacts at phase boundaries [S1]. The use of entropy to measure attribute variation is based on information theory [Sha48], and the normalization of entropy follows Wei et al. [WDS18] [S1].

## Sources
[S1] Stochastic Volume Rendering of Multi‐Phase SPH Data, https://doi.org/10.1111/cgf.14121, fetched 2026-10-27
