# Polynomial and Spline Interpolation
## Overview
Polynomial and Spline Interpolation estimates volume values at arbitrary 3D locations where no discrete data was captured, creating smooth and continuous representations of the 3D volume from discrete acquired data [Interpolation](21959-interpolation.md). It differs from its siblings by offering higher-order continuity ($C^1$ or higher) and smoother gradients than linear methods, while providing explicit geometric control via knot vectors and weights unlike implicit neural representations [G].
## Shared principles
All methods in this family map a continuous query point $\mathbf{p}$ to a discrete support set of control points or vertices $\{\mathbf{v}_i\}$ and compute the interpolated value $u(\mathbf{p})$ as a weighted sum:
$$ u(\mathbf{p}) = \sum_{i} w_i(\mathbf{p}) \cdot \mathbf{v}_i $$
where $w_i(\mathbf{p})$ are basis functions or weights determined by the position of $\mathbf{p}$ relative to the support points [G].

1.  **Coordinate Mapping:** The query point $\mathbf{p}$ is transformed into a local coordinate system (e.g., fractional offsets within a voxel or natural coordinates in an element) [G]. For a grid with origin $\mathbf{x}_0$ and spacing $\mathbf{dx}$, the local coordinate is $\tilde{\mathbf{x}} = (\mathbf{p} - \mathbf{x}_0) / \mathbf{dx}$ [G].
2.  **Support Selection:** A finite set of control points is selected based on the query location [G]. The size of the support depends on the basis function's order:
    *   Linear/Trilinear: 8 corners of the enclosing voxel [G].
    *   Cubic B-Spline/NURBS: $4 \times 4 \times 4$ block of control points [G].
    *   Scattered Data: $k$ nearest neighbors or all $N$ points [G].
3.  **Basis Evaluation:** Weights are computed using basis functions $B_i(\tilde{\mathbf{x}})$ that satisfy specific properties:
    *   **Partition of Unity:** $\sum B_i(\tilde{\mathbf{x}}) = 1$, ensuring constant fields are reproduced exactly [G].
    *   **Continuity:** The polynomial degree $d$ determines continuity $C^{d-1}$ (e.g., $C^0$ for linear, $C^2$ for cubic B-splines) [G].
4.  **Gradient Computation:** Gradients $\nabla u(\mathbf{p})$ are derived by differentiating the basis functions with respect to the query coordinates, enabling differentiable rendering pipelines [G].

**Pseudocode (Trilinear Example):**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def trilinear_interpolate(V, p, origin, spacing):
    # Map to grid coordinates
    grid_p = [(p[d] - origin[d]) / spacing[d] for d in range(3)]
    
    # Check bounds: return 0.0 if outside valid grid range [0, dim-1]
    for d in range(3):
        if grid_p[d] < 0.0 or grid_p[d] >= len(V[d]):
            return 0.0
            
    # Floor for correct negative coordinate handling
    i = math.floor(grid_p[0])
    j = math.floor(grid_p[1])
    k = math.floor(grid_p[2])
    
    # Fractional offsets
    tx = grid_p[0] - i
    ty = grid_p[1] - j
    tz = grid_p[2] - k
    
    # Fetch 8 neighbors
    v000 = V[i][j][k]
    v100 = V[i+1][j][k]
    v010 = V[i][j+1][k]
    v110 = V[i+1][j+1][k]
    v001 = V[i][j][k+1]
    v101 = V[i+1][j][k+1]
    v011 = V[i][j+1][k+1]
    v111 = V[i+1][j+1][k+1]
    
    # Interpolate along x
    v00 = v000 + tx * (v100 - v000)
    v01 = v010 + tx * (v110 - v010)
    v10 = v001 + tx * (v101 - v001)
    v11 = v011 + tx * (v111 - v011)  # Fixed bug: was v111 - v111
    
    # Interpolate along y
    v0 = v00 + ty * (v01 - v00)
    v1 = v10 + ty * (v11 - v10)
    
    # Interpolate along z
    return v0 + tz * (v1 - v0)

def ray_march(V, origin, direction, spacing, num_steps):
    values = []
    for t in range(num_steps):
        p = [origin[d] + direction[d] * t for d in range(3)]
        values.append(trilinear_interpolate(V, p, origin, spacing))
    return values
```
## Subtopics

### [NURBS Spline Representation for Measurement Coordinates](16136-nurbs-spline-representation-for-measurement-coordinates.md)
Represents uncertain measurement coordinates as a NURBS surface with optimized control points and weights, enabling direct enforcement of Radon transform consistency conditions.

### [Multi-scale Feature Interpolation](16183-multi-scale-feature-interpolation.md)
Combines feature representations from multiple resolution levels (scales) to provide a continuous, differentiable feature field, critical for dynamic scene representation in methods like 4D Gaussian Splatting.

### [Hermite-based Interpolation](17109-hermite-based-interpolation.md)
Constructs a continuous field by interpolating both function values and derivative information (gradients) stored at discrete grid points, ensuring $C^1$ continuity across element boundaries [G].

### [Scattered Data Interpolation (Hardy/Shepard)](20173-scattered-data-interpolation-hardy-shepard.md)
Estimates volume values at regular grid points from irregularly spaced sample data, using distance-based basis functions rather than polynomial segments.

### [Interpolation](21959-interpolation.md)
Estimates volume values at arbitrary 3D locations where no discrete data was captured, essential for filling gaps between slices in CT or MRI scans.

### [Trilinear and Linear Sampling](23763-trilinear-and-linear-sampling.md)
Reconstructs continuous scalar or vector fields from discrete voxel grids by computing a weighted sum of the eight corner values of the enclosing voxel, using piecewise linear basis functions that are $C^0$ continuous [G].

### Distance Weighting Filter
- **Definition:** A spatial interpolation filter that assigns weights based on distance to preserve data structure during grid mapping [S1, unofficial].
- **Parameter:** Filter radius determines the spatial extent of the weighting; must be shortened to increase sampling rate [S1, unofficial].
- **Pitfall:** Assumes a constant, second-order distribution of weighting terms based on the filter radius; under-samples areas with high data frequency, causing inner and outer shells to disappear where data density varies [S1, unofficial].
- **Comparison:** Performs worse than the Gaussian filter for preserving accuracy because it lacks a degree of freedom for adjusting sampling frequency independently of radius [S1, unofficial].

### FEM-based Vector Field Interpolation
- **Definition:** A method to display vector fields (e.g., velocity) on a grid with density independent of the computational mesh, using the simulation's shape functions for interpolation [S2, unofficial].
- **Step:** Define bounding box and grid size (e.g., 5x7) for the vector grid. Solve for natural coordinates: For 2D, solve Eq. 6 (quadratic in $\tilde{\tilde{x}}$) for $\tilde{\tilde{x}}$, then substitute into Eq. 9 to compute $\tilde{\tilde{y}}$ (or $\tilde{\tilde{\tilde{x}}}$) [S2, unofficial]. Evaluate shape functions $N_i$ using the computed natural coordinates and calculate the velocity vector [S2, unofficial].
- **Formula:** Vector interpolation: $\tilde{u} = \sum_{i=1}^{N_{npe}} N_i(\tilde{\tilde{x}}) u_i$ [S2, unofficial]. Coefficients for 2D mapping (Eq. 7): $\tilde{\tilde{x}} = -21 + 22 + x3 - 24$, etc. (Source text contains OCR errors for node indices) [S2, unofficial].

### Parametric Interpolation of Spectral Bases
- **Step:** Discretize parameter space of angles $\theta$ and anisotropies $\eta$ into a half-polar-like grid. Anisotropies are log-scaled: $s_j = \ln(1 + \eta_j)$ [S3]. For a query $(\eta, \theta)$, project anisotropy to log-space $s = \ln(1+\eta)$ [S3]. Perform binary search to find bounding grid cell indices $i, j$ such that $\theta_i \le \theta < \theta_{i+1}$ and $s_j \le s < s_{j+1}$ [S3].
- **Pitfall:** Permutation, rotation, and sign ambiguities in eigendecomposition hinder bilinear interpolation. This is resolved by aligning precomputed ALBO eigenproperties to a reference (isotropic LBO) using Hungarian algorithm for permutation, SVD for rotation (Orthogonal Procrustes), and sign correction via diagonal matrix [S3].

## Background
The use of distance weighting filters for sampling scattered data onto rectangular grids for volume visualization was documented in the early 1990s, noting limitations in preserving accuracy compared to Gaussian filters [S1, unofficial]. Finite Element Method (FEM) based vector field interpolation provides a mechanism for evaluating data in element interiors using the same shape functions as the simulation, allowing overlaid vector grids with different spatial dimensionality [S2, unofficial]. More recently, parametric interpolation of spectral bases has been applied to heat kernel textures, using log-scaled anisotropy grids and bilinear interpolation with eigenproperty alignment to handle eigendecomposition ambiguities [S3].
## Sources
[S1] DTIC ADA215533: Sampling Scattered Data Onto Rectangular Grids for Volume Visualization, https://archive.org/details/DTIC_ADA215533, fetched 2026-10-26 (unofficial)
[S2] Visualization methods for high-resolution, transient, 3-D, finite element situations, https://digital.library.unt.edu/ark:/67531/metadc686501/?q=tensor field visualization volume, fetched 2026-10-29 (unofficial)
[S3] Heat Kernel Textures the Geodesic Gaussians That Do Not Splat, https://doi.org/10.1007/978-3-032-37595-7_17, fetched 2026-10-29
