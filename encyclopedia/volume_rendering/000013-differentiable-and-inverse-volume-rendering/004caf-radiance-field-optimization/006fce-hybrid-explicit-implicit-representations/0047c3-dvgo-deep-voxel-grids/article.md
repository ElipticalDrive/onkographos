# DVGO (Deep Voxel Grids)
Also called: Direct Voxel Grid Optimization

## Overview
DVGO is a hybrid explicit-implicit radiance field representation that accelerates novel view synthesis by replacing the density Multi-Layer Perceptron (MLP) of NeRF with dense 3D voxel grids, while retaining a small MLP for view-dependent color inference [S1, unofficial][S2, unofficial][S3]. It solves the high querying cost of fully implicit NeRFs, which are too slow for real-time applications, by replacing the density MLP with explicit voxel grids [S2, unofficial]. Unlike its sibling [Hybrid Representation](7846-hybrid-explicit-implicit-representations.md) which may use sparse structures, DVGO uses dense grids, trading memory for query speed and simpler optimization dynamics, though it remains more susceptible to local minima than pure MLP approaches [S1, unofficial].

## How it works
DVGO operates in two stages: a coarse stage for rapid geometry convergence and a fine stage for high-quality view-dependent rendering [S2, unofficial].

### Inputs and Outputs
*   **Inputs:** A set of images with known camera poses and intrinsics [G].
*   **Outputs:** A rendered color image $\hat{C}(r)$ for a query ray $r$ [S3].

### Data Structures
DVGO maintains explicit voxel grids for density and color features [S2, unofficial][S3]. The layout depends on the stage.

**Coarse Stage ($M^{(c)}$):**
*   $V^{(\sigma, c)}$: A 3D grid storing raw density values $\ddot{\sigma}$ [S2, unofficial].
*   $V^{(rgb, c)}$: A 3D grid storing view-invariant color values $c$ [S2, unofficial].

**Fine Stage ($M^{(f)}$):**
*   $V^{(\sigma, f)}$: A higher-resolution 3D grid storing raw density $\ddot{\sigma}$ [S2, unofficial].
*   $V^{(feat, f)}$: A 3D grid storing color features [S3].
*   $MLP_{\Theta_{rgb}}$: A shallow Multi-Layer Perceptron for view-dependent color [S2, unofficial][S3].

### Parameters
*   $b$: Shift hyperparameter for the softplus activation function [S2, unofficial][S3].
*   $n$: Number of sample points per ray [S3].
*   $\delta_i$: Distance between adjacent sample points $i$ and $i+1$ [S3].
*   $c_{bg}$: Pre-defined background color [S3].

### Algorithm Steps

#### 1. Initialization
Initialize the coarse density grid $V^{(\sigma, c)}$ with zero raw density to prevent suboptimal geometry during early training [S2, unofficial]. Initialize $V^{(rgb, c)}$ and fine-stage grids with random or learned values [G].

#### 2. Ray Sampling
For a pixel corresponding to ray $r$, sample $n$ points $x_i$ along the ray between pre-defined near and far planes [S3].

#### 3. Feature Retrieval and Decoding
The retrieval and decoding process differs by stage [S2, unofficial][S3].

**Coarse Stage Query:**
1.  **Density:** Retrieve raw density $\ddot{\sigma}_i$ from $V^{(\sigma, c)}$ at position $x_i$ using trilinear interpolation:
    $$ \ddot{\sigma}_i = \text{interp}(x_i, V^{(\sigma, c)}) $$
2.  **Color:** Retrieve view-invariant color $c_i^{(c)}$ from $V^{(rgb, c)}$ at position $x_i$ using trilinear interpolation:
    $$ c_i^{(c)} = \text{interp}(x_i, V^{(rgb, c)}) $$

**Fine Stage Query:**
1.  **Density:** Retrieve raw density $\ddot{\sigma}_i$ from $V^{(\sigma, f)}$ at position $x_i$ using trilinear interpolation:
    $$ \ddot{\sigma}_i = \text{interp}(x_i, V^{(\sigma, f)}) $$
2.  **Color Features:** Retrieve feature vector $v_i$ from $V^{(feat, f)}$ at position $x_i$ using trilinear interpolation:
    $$ v_i = \text{interp}(x_i, V^{(feat, f)}) $$
3.  **View-Dependent Color:** Pass the feature vector $v_i$, position $x_i$, and viewing direction $d$ through the shallow MLP:
    $$ c_i^{(f)} = MLP_{\Theta_{rgb}}(v_i, x_i, d) $$
    Positional encoding is applied to $x_i$ and $d$ before entering the MLP [S3].

#### 4. Density Activation
Apply the shifted softplus activation to the raw density to ensure non-negativity [S2, unofficial][S3]:
$$ \sigma_i = \text{softplus}(\ddot{\sigma}_i) = \log(1 + \exp(\ddot{\sigma}_i + b)) $$

#### 5. Volume Rendering
Accumulate the sampled points into a final color $\hat{C}(r)$ using standard volume rendering quadrature [S3]:

1.  Calculate opacity $\alpha_i$:
    $$ \alpha_i = 1 - \exp(-\sigma_i \delta_i) $$
2.  Calculate transmittance $T_i$:
    $$ T_i = \prod_{j=1}^{i-1} (1 - \alpha_j) $$
    (With $T_1 = 1$).
3.  Compute final color:
    $$ \hat{C}(r) = \sum_{i=1}^{n} T_i \alpha_i c_i + T_{n+1} c_{bg} $$
    Where $c_i$ is $c_i^{(c)}$ in the coarse stage or $c_i^{(f)}$ in the fine stage [S2, unofficial][S3].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def softplus(x, b=0.0):
    """Shifted softplus activation for density."""
    return math.log(1.0 + math.exp(x + b))

def positional_encoding(x, num_freq_bands=6):
    """Standard positional encoding using sine and cosine functions [G]."""
    out = []
    for i in range(num_freq_bands):
        freq = 2.0 ** i * math.pi
        out.append(math.sin(freq * x))
        out.append(math.cos(freq * x))
    return out

def trilinear_interpolate_scalar(grid, x, y, z):
    """Trilinear interpolation for a 3D scalar grid."""
    Nx, Ny, Nz = len(grid), len(grid[0]), len(grid[0][0])
    ix = x * (Nx - 1)
    iy = y * (Ny - 1)
    iz = z * (Nz - 1)
    x0, y0, z0 = int(math.floor(ix)), int(math.floor(iy)), int(math.floor(iz))
    x1, y1, z1 = min(x0 + 1, Nx - 1), min(y0 + 1, Ny - 1), min(z0 + 1, Nz - 1)
    dx, dy, dz = ix - x0, iy - y0, iz - z0
    v00 = (1 - dx) * grid[x0][y0][z0] + dx * grid[x1][y0][z0]
    v10 = (1 - dx) * grid[x0][y1][z0] + dx * grid[x1][y1][z0]
    v01 = (1 - dx) * grid[x0][y0][z1] + dx * grid[x1][y0][z1]
    v11 = (1 - dx) * grid[x0][y1][z1] + dx * grid[x1][y1][z1]
    v0 = (1 - dy) * v00 + dy * v10
    v1 = (1 - dy) * v01 + dy * v11
    return (1 - dz) * v0 + dz * v1

def trilinear_interpolate_vector(grid, x, y, z):
    """Trilinear interpolation for a 4D vector grid."""
    Nx, Ny, Nz, C = len(grid), len(grid[0]), len(grid[0][0]), len(grid[0][0][0])
    ix = x * (Nx - 1)
    iy = y * (Ny - 1)
    iz = z * (Nz - 1)
    x0, y0, z0 = int(math.floor(ix)), int(math.floor(iy)), int(math.floor(iz))
    x1, y1, z1 = min(x0 + 1, Nx - 1), min(y0 + 1, Ny - 1), min(z0 + 1, Nz - 1)
    dx, dy, dz = ix - x0, iy - y0, iz - z0
    def get_v(cx, cy, cz):
        return [grid[cx][cy][cz][c] for c in range(C)]
    v00 = [(1 - dx) * a + dx * b for a, b in zip(get_v(x0, y0, z0), get_v(x1, y0, z0))]
    v10 = [(1 - dx) * a + dx * b for a, b in zip(get_v(x0, y1, z0), get_v(x1, y1, z0))]
    v01 = [(1 - dx) * a + dx * b for a, b in zip(get_v(x0, y0, z1), get_v(x1, y0, z1))]
    v11 = [(1 - dx) * a + dx * b for a, b in zip(get_v(x0, y1, z1), get_v(x1, y1, z1))]
    v0 = [(1 - dy) * a + dy * b for a, b in zip(v00, v10)]
    v1 = [(1 - dy) * a + dy * b for a, b in zip(v01, v11)]
    return [(1 - dz) * a + dz * b for a, b in zip(v0, v1)]

def render_ray(ray_origin, ray_direction, near, far, V_sigma, V_feat, mlp_rgb, b, n_samples, scene_min, scene_max):
    """Render a single ray using the Fine Stage DVGO model."""
    if n_samples < 2:
        return [0.0, 0.0, 0.0]
    t_vals = [near + i * (far - near) / (n_samples - 1) for i in range(n_samples)]
    points = [[ray_origin[j] + ray_direction[j] * t for j in range(3)] for t in t_vals]
    def normalize(p):
        return [(p[j] - scene_min[j]) / (scene_max[j] - scene_min[j]) for j in range(3)]
    raw_densities = []
    features = []
    for p in points:
        nx, ny, nz = normalize(p)
        nx, ny, nz = max(0.0, min(1.0, nx)), max(0.0, min(1.0, ny)), max(0.0, min(1.0, nz))
        raw_densities.append(trilinear_interpolate_scalar(V_sigma, nx, ny, nz))
        features.append(trilinear_interpolate_vector(V_feat, nx, ny, nz))
    densities = [softplus(d, b) for d in raw_densities]
    colors = []
    for i in range(n_samples):
        pe_pts = positional_encoding(points[i][0]) + positional_encoding(points[i][1]) + positional_encoding(points[i][2])
        pe_dir = positional_encoding(ray_direction[0]) + positional_encoding(ray_direction[1]) + positional_encoding(ray_direction[2])
        mlp_input = features[i] + pe_pts + pe_dir
        colors.append(mlp_rgb(mlp_input))
    deltas = [t_vals[i+1] - t_vals[i] for i in range(n_samples - 1)]
    deltas.append(1e10)
    alphas = [1.0 - math.exp(-densities[i] * deltas[i]) for i in range(n_samples)]
    transmittances = [1.0]
    for i in range(1, n_samples):
        transmittances.append(transmittances[-1] * (1.0 - alphas[i-1]))
    T_next = transmittances[-1] * (1.0 - alphas[-1])
    final_color = [0.0, 0.0, 0.0]
    c_bg = [1.0, 1.0, 1.0]
    for i in range(n_samples):
        for c in range(3):
            final_color[c] += transmittances[i] * alphas[i] * colors[i][c]
    for c in range(3):
        final_color[c] += T_next * c_bg[c]
    return final_color
```

### Edge Cases and Pitfalls
*   **Initialization:** $V^{(\sigma, c)}$ must be initialized with zero raw density to prevent suboptimal geometry [S2, unofficial].
*   **Local Minima:** Dense grid modeling is more easily affected by local minima compared to MLP representations due to the lack of inductive smoothness bias [S1, unofficial].
*   **Memory:** High spatial resolution is required for fine details, leading to large memory consumption [S1, unofficial].
*   **Boundaries:** Points outside the defined storage domain must be handled (e.g., clamping or zero-padding) [G].

## Subtopics

### [SpikingNeRF-D](21738-spikingnerf-d.md)
Replaces the standard density MLP with explicit voxel grids for density and feature storage, using a spiking MLP (sMLP) to predict RGB colors. Chosen for hardware efficiency on neuromorphic accelerators.

## Operating characteristics
*   **Time Complexity:** Querying density is $O(1)$ via trilinear interpolation, significantly faster than MLP evaluation [S1, unofficial][S2, unofficial]. Color inference in the fine stage is $O(1)$ relative to grid size but involves a shallow MLP [S2, unofficial][S3]. Overall rendering is faster than fully implicit NeRFs [S2, unofficial].
*   **Memory Complexity:** Memory scales with the product of grid dimensions and feature channels, requiring high spatial resolution for fine details [S1, unofficial][S3]. Dense grids require substantial memory for high resolution [S1, unofficial][S2, unofficial].
*   **Performance:** DVGO is faster than completely implicit NeRF representations, making it suitable for real-time applications and active vision tasks like ActiveRMAP [S2, unofficial].
*   **Strengths:** Fast training and inference due to explicit density storage; dual-stage design allows fast convergence and high quality [S2, unofficial].
*   **Limitations:** High memory usage for fine details; optimization is more prone to local minima than MLPs [S1, unofficial].

## Background
DVGO (Direct Voxel Grid Optimization) was proposed as a super-fast radiance field method using a hybrid representation [S2, unofficial]. It builds on the idea of Factor Fields but uses dense 3D grids instead of sparse ones and a tiny MLP for projection [S1, unofficial]. It was selected for use in ActiveRMAP for its efficiency in computing volumetric information gain and its dual-stage design [S2, unofficial].

## Sources
[S1] Factor Fields: A Unified Framework for Neural Fields and Beyond, https://doi.org/10.48550/arxiv.2302.01226, fetched 2026-10-26 (unofficial)
[S2] ActiveRMAP: Radiance Field for Active Mapping And Planning, https://doi.org/10.48550/arxiv.2211.12656, fetched 2026-10-26 (unofficial)
[S3] NeRF Synthesis with Shading Guidance, https://link.springer.com/chapter/10.1007/978-981-99-9666-7_16, fetched 2026-10-26
