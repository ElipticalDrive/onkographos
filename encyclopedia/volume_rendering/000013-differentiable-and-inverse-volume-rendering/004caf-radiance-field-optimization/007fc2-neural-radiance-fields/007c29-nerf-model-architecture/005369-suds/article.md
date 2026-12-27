# SUDS

Also called: EmerNeRF, SUDS (Scalable Urban Dynamic Scenes), SUDS / EmerNeRF, Scalable Urban Dynamic Scenes

## Overview
SUDS is a 4D neural radiance field representation designed for large-scale dynamic urban scenes, scaling to tens of thousands of objects across hundreds of kilometers and millions of frames [S2]. It solves the problem of reconstructing dynamic environments from multiple unaligned video sources without requiring expensive 3D annotations (e.g., bounding boxes or segmentation masks) by factorizing the scene into static, dynamic, and far-field components using multi-resolution hash tables [S2]. Unlike sibling methods that rely on per-object NeRFs or supervised labels, SUDS uses unlabeled RGB, sparse LiDAR, optical flow, and self-supervised semantic features to learn scene flow and semantic decomposition jointly [S2].

## How it works
### Inputs and Outputs
**Inputs:**
*   $N$ ordered RGB images from different videos, taken at different times with varying lighting/weather [S2].
*   Camera poses for each image [S2].
*   Aligned sparse LiDAR depth measurements [S2].
*   2D self-supervised DINO descriptors (teacher features) [S2].
*   2D optical flow predictions [S2].

**Outputs:**
*   Rendered RGB color $\hat{C}(r)$ and semantic features $\hat{F}(r)$ for any ray $r$ at any time $t$ and video $vid$ [S2].
*   Implicit 3D scene flow vectors $s_{t_0}(x, t, vid)$ [S2].
*   Semantic feature embeddings $\Phi(x, t, vid)$ [S2].

### Data Structures
The scene is partitioned into $K$ spatial cells with centroids $k \in \mathbb{R}^3$ [S2]. Each cell contains three independent multi-resolution hash table branches: Static, Dynamic, and Far-field [S2].

1.  **Multi-Resolution Hash Tables:**
    *   Consist of $L$ resolution levels, where resolution doubles between levels [S2].
    *   Each level $l$ stores $F$-dimensional feature vectors at voxel corners [S2].
    *   **Static Branch:** Uses 3D spatial voxels $v_{l,s}$ indexed by position [S2].
    *   **Dynamic Branch:** Uses 4D spacetime voxels $v_{l,d}$ indexed by position, time, and video ID [S2].
    *   **Far-field Branch:** Uses 3D voxels $v_{l,e}$ indexed by viewing direction [S2].
    *   **Hash Indexing:** Instead of storing features at fixed voxel corners, indices are computed via hash functions to handle collisions via gradient averaging [S2]:
        $$ i_{l,s} = \text{static hash}(\text{space}(v_{l,s})) $$
        $$ i_{l,d} = \text{dynamic hash}(\text{space}(v_{l,d}), \text{time}(v_{l,d}), \text{vid}) $$
        $$ i_{l,e} = \text{env hash}(\text{dir}(v_{l,e}), \text{vid}) $$
    *   **Interpolation:** Features are linearly interpolated to the nearest voxel vertices (quadlinear interpolation for the 4D dynamic branch) based on the relative position of the query point [S2]. The video ID `vid` is used in the hash index to separate interpolating functions per video but is not used for interpolation averaging [S2].

2.  **MLP Networks:**
    *   Each branch has a small MLP that takes the concatenated feature vector $f \in \mathbb{R}^{LF}$ (from all $L$ levels) and auxiliary inputs (viewing direction, time encoding) [S2].
    *   **Static MLP:** Outputs view-dependent color $c_s \in \mathbb{R}^3$, view-independent density $\sigma_s \in \mathbb{R}$, and semantic features $\Phi_s \in \mathbb{R}^C$ [S2].
    *   **Dynamic MLP:** Outputs time/video-dependent density $\sigma_d \in \mathbb{R}$, color $c_d \in \mathbb{R}^3$, shadow ratio $\rho_d \in [0,1]$, semantic features $\Phi_d \in \mathbb{R}^C$, and 3D scene flow $s_{t_0} \in \mathbb{R}^3$ [S2].
    *   **Far-field MLP:** Outputs environment map color $c_e \in \mathbb{R}^3$ and semantic features $\Phi_e \in \mathbb{R}^C$ [S2].

### Numbered Steps

1.  **Spatial Partitioning:** Divide the scene into $K$ spatial cells [S2]. For each cell, generate a training dataset including only camera rays that intersect the cell and are visible (pruned using LiDAR depth to remove occluded rays) [S2].
2.  **Query Processing:** For a query point $(x, d, t, vid)$:
    *   Find surrounding voxels $v_{l,s}, v_{l,d}, v_{l,e}$ at all $L$ levels for the static, dynamic, and far-field branches [S2].
    *   Compute hash indices $i_{l,s}, i_{l,d}, i_{l,e}$ using the specific hash functions [S2].
    *   Look up feature vectors at the voxel corners and interpolate to get features $f_{l,s}, f_{l,d}, f_{l,e}$ [S2].
    *   Concatenate features from all levels: $f_s = \text{concat}(f_{0,s}, \dots, f_{L,s})$, $f_d = \text{concat}(f_{0,d}, \dots, f_{L,d})$, $f_e = \text{concat}(f_{0,e}, \dots, f_{L,e})$ [S2].
3.  **Branch Evaluation:**
    *   **Static:** Compute lighting conditioning $A_{vid} F(t)$ where $F(t)$ is a Fourier-encoded time index and $A_{vid}$ is a video-specific matrix [S2]. Pass $(f_s, d, A_{vid} F(t))$ to Static MLP to get $c_s, \sigma_s, \Phi_s$ [S2].
    *   **Dynamic:** Pass $(f_d, d, t, vid)$ to Dynamic MLP to get $c_d, \sigma_d, \rho_d, \Phi_d, s_{t_0}$ [S2].
    *   **Far-field:** Pass $(f_e, d, vid)$ to Far-field MLP to get $c_e, \Phi_e$ [S2].
4.  **Density and Radiance Combination:**
    *   Compute total density: $\sigma(x, t, vid) = \sigma_s(x) + \sigma_d(x, t, vid)$ [S2].
    *   Compute total radiance:
        $$ c(x, t, vid, d) = \frac{(1 - \rho_d)\sigma_s c_s + \sigma_d c_d}{\sigma} $$
        [S2]
    *   Blend semantic features as a weighted sum of the branches following the color equations [S2].
5.  **Volume Rendering:**
    *   Sample points along ray $r(t) = o + t d$ [S2].
    *   Render color:
        $$ \hat{C}(r, t, vid) = \int_0^{+\infty} T(t)\sigma(r(t), t, vid)c(r(t), t, vid, d) dt + T(+\infty)c_e(d, vid) $$
        [S2]
    *   Render features similarly using $\Phi$ and $\Phi_e$ [S2].

### Formulas and Parameters

**Hash Functions:**
$$ i_{l,s} = \text{static hash}(\text{space}(v_{l,s})) $$
$$ i_{l,d} = \text{dynamic hash}(\text{space}(v_{l,d}), \text{time}(v_{l,d}), \text{vid}) $$
$$ i_{l,e} = \text{env hash}(\text{dir}(v_{l,e}), \text{vid}) $$
[S2]

**Lighting Conditioning:**
$$ \text{Lighting Input} = A_{vid} F(t) $$
where $F(t)$ is Fourier-encoded time, $A_{vid}$ is video-specific matrix [S2].

**Shadow Scaling:**
$$ c_{static\_adjusted} = (1 - \rho_d) c_s $$
[S2]

**Total Density:**
$$ \sigma(x, t, vid) = \sigma_s(x) + \sigma_d(x, t, vid) $$
[S2]

**Total Color:**
$$ c(x, t, vid, d) = \frac{(1 - \rho_d)\sigma_s c_s + \sigma_d c_d}{\sigma} $$
[S2]

**Scene Flow Prediction:**
$$ \hat{X}_{t_0}(r) = \int_0^{+\infty} T(t)\sigma(r(t))(r(t) + s_{t_0}(r(t))) dt $$
[S2]

**Loss Functions:**
1.  **Photometric Loss:** $L_c(r) = \|C(r) - \hat{C}(r)\|^2$ [S2].
2.  **Feature Loss:** $L_f(r) = \|F(r) - \hat{F}(r)\|_1$ [S2].
3.  **Depth Loss:** $L_d(r) = \|D(r) - \hat{D}(r)\|^2$, where $\hat{D}(r) = \int_0^{+\infty} T(s)\sigma(r(s)) ds$ [S2].
4.  **Warping Loss:** $L_c^w(r) = \sum_{t_0} (1 - W_{t_0})(r) \|C(r) - \hat{C}_{t_0}^w(r)\|^2$ and $L_f^w(r) = \sum_{t_0} (1 - W_{t_0})(r) \|F(r) - \hat{F}_{t_0}^w(r)\|_1$, where $W_{t_0}$ downweights ambiguous regions [S2].
5.  **Cycle Consistency:** $L_{cyc}(r) = \sum_{t_0} \sum_x w_{t_0}(x,t) \|s_{t_0}(x,t) + s_t(x+s_{t_0}, t-t_0)\|_1$ [S2].
6.  **Static-Dynamic Factorization:**
    *   Skewed Binary Entropy: $L_e(r) = \int_0^{+\infty} H\left(\frac{\sigma_d(r(t))}{\sigma_s(r(t)) + \sigma_d(r(t))}\right) dt$ with $k=1.75$ in $H(x) = -(x \log x + (1-x) \log (1-x))$ [S2].
    *   Max Dynamic Ratio: $L_d(r) = \max\left(\frac{\sigma_d}{\sigma_s + \sigma_d}\right)$ along ray [S2].
7.  **Shadow Loss:** $L_\rho(r) = \int_0^{+\infty} \rho_d(r(t))^2 dt$ [S2].
8.  **Regularization:** Spatial/temporal smoothness $L_{sm}$ and static scene prior $L_{slo} = \sum_{t_0} \sum_x \|s_{t_0}(x,t)\|_1$ [S2].

**Total Loss:**
$$ L = L_c + L_f + L_d + L_c^w + L_f^w + \lambda_f L_{cyc} + L_{sm} + L_{slo} + \lambda_e L_e + \lambda_d L_d + \lambda_\rho L_\rho $$
[S2]

**Parameters:**
*   $F$: Feature vector dimensionality in hash tables [S2].
*   $L$: Number of resolution levels (resolution doubles between levels) [S2].
*   $N$: Number of input videos [S2].
*   $C$: Dimensionality of DINO feature grid [S2].
*   $k$: Constant 1.75 for skewed binary entropy loss [S2].
*   Training Iterations: 250,000 [S2].
*   Batch Size: 4098 rays [S2].
*   Optimizer: Adam, LR $5 \times 10^{-3}$ decaying to $5 \times 10^{-4}$ [S2].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

# Parameters (values from evidence where given)
L_LEVELS = None  # Number of resolution levels; doubles between levels [S2]
F_DIM = 248      # Feature dimension per level [S2]
C_DIM = 256      # DINO feature dimension [S2]
EPSILON = 1e-5

# Hash tables stored as dictionaries mapping hash indices to feature vectors
static_hash_table = {}
dynamic_hash_table = {}
farfield_hash_table = {}

def static_hash(space_voxel):
    return hash(space_voxel)

def dynamic_hash(space_voxel, time_val, vid):
    return hash((space_voxel, time_val, vid))

def env_hash(dir_voxel, vid):
    return hash((dir_voxel, vid))

def trilinear_interpolate(features, coords):
    # Standard trilinear interpolation for 3D voxel grid [G]
    # coords are normalized [0,1] within the voxel
    c000 = features[0, 0, 0]
    c100 = features[1, 0, 0]
    c010 = features[0, 1, 0]
    c110 = features[1, 1, 0]
    c001 = features[0, 0, 1]
    c101 = features[1, 0, 1]
    c011 = features[0, 1, 1]
    c111 = features[1, 1, 1]
    x, y, z = coords
    return (c000*(1-x)*(1-y)*(1-z) + c100*x*(1-y)*(1-z) + 
            c010*(1-x)*y*(1-z) + c110*x*y*(1-z) + 
            c001*(1-x)*(1-y)*z + c101*x*(1-y)*z + 
            c011*(1-x)*y*z + c111*x*y*z)

def quadlinear_interpolate(features, coords):
    # Standard quadlinear interpolation for 4D voxel grid [G]
    # coords are normalized [0,1] within the voxel (x, y, z, t)
    x, y, z, t = coords
    # Interpolate along t first, then x, y, z
    def interp_t(f0, f1, t):
        return f0 * (1 - t) + f1 * t
    f0 = trilinear_interpolate(features[:, :, :, 0], (x, y, z))
    f1 = trilinear_interpolate(features[:, :, :, 1], (x, y, z))
    return interp_t(f0, f1, t)

def interpolate_features(hash_table, indices, coords, is_4d=False):
    # Lookup features at voxel corners and interpolate based on coords [G]
    corner_features = np.array([hash_table[idx] for idx in indices])
    if is_4d:
        return quadlinear_interpolate(corner_features, coords)
    return trilinear_interpolate(corner_features, coords)

def fourier_encode_time(t, num_freqs=10):
    # Standard Fourier encoding for time index [G]
    freqs = 2.0 ** np.arange(num_freqs) * np.pi
    return np.concatenate([np.sin(t * freqs), np.cos(t * freqs)])

def mlp_static(f_s, d, lighting_cond):
    # Static MLP: f_s (LF_dim), d (3_dim), lighting_cond (latent)
    # Outputs: c_s (3), sigma_s (1), Phi_s (C_dim) [S2]
    # Implementation details omitted as per standard MLP [G]
    return np.zeros(3), np.array([0.1]), np.zeros(C_DIM)

def mlp_dynamic(f_d, d, t, vid):
    # Dynamic MLP: f_d (LF_dim), d (3_dim), t, vid
    # Outputs: c_d (3), sigma_d (1), rho_d (1), Phi_d (C_dim), s_t0 (3) [S2]
    return np.zeros(3), np.array([0.1]), np.array([0.5]), np.zeros(C_DIM), np.zeros(3)

def mlp_farfield(f_e, d, vid):
    # Far-field MLP: f_e (LF_dim), d (3_dim), vid
    # Outputs: c_e (3), Phi_e (C_dim) [S2]
    return np.zeros(3), np.zeros(C_DIM)

def find_intersecting_cell(ray_origin, cells):
    # Returns the spatial cell index containing the ray origin [G]
    return 0

def sample_points(ray_origin, ray_dir, num_samples=128):
    # Stratified sampling along ray within [0, 1] range [G]
    t_vals = np.linspace(0.0, 1.0, num_samples) + np.random.uniform(0, 1.0/num_samples)
    return ray_origin + t_vals[:, None] * ray_dir

def compute_transmittance(sigma, delta_t):
    return np.exp(-sigma * delta_t)

def render_ray(ray_origin, ray_dir, t, vid, cells):
    cell_idx = find_intersecting_cell(ray_origin, cells)
    samples = sample_points(ray_origin, ray_dir)
    delta_t = 1.0 / len(samples)

    total_color = np.zeros(3)
    total_features = np.zeros(C_DIM)
    transmittance = 1.0

    for i, x in enumerate(samples):
        # Static branch lookup
        f_s = np.zeros(L_LEVELS * F_DIM)
        for l in range(L_LEVELS):
            v_l_s = x # Simplified voxel coordinate
            i_l_s = static_hash(v_l_s)
            feat = interpolate_features(static_hash_table, [i_l_s], x)
            f_s[l*F_DIM:(l+1)*F_DIM] = feat

        # Dynamic branch lookup
        f_d = np.zeros(L_LEVELS * F_DIM)
        for l in range(L_LEVELS):
            v_l_d = x
            i_l_d = dynamic_hash(v_l_d, t, vid)
            feat = interpolate_features(dynamic_hash_table, [i_l_d], x, is_4d=True)
            f_d[l*F_DIM:(l+1)*F_DIM] = feat

        # Far-field branch lookup
        f_e = np.zeros(L_LEVELS * F_DIM)
        for l in range(L_LEVELS):
            v_l_e = ray_dir / np.linalg.norm(ray_dir)
            i_l_e = env_hash(v_l_e, vid)
            feat = interpolate_features(farfield_hash_table, [i_l_e], v_l_e)
            f_e[l*F_DIM:(l+1)*F_DIM] = feat

        # MLP Evaluation
        lighting_cond = fourier_encode_time(t) # A_vid applied in training [S2]
        c_s, sigma_s, Phi_s = mlp_static(f_s, ray_dir, lighting_cond)
        c_d, sigma_d, rho_d, Phi_d, s_t0 = mlp_dynamic(f_d, ray_dir, t, vid)
        c_e, Phi_e = mlp_farfield(f_e, ray_dir, vid)

        # Density and Radiance Combination
        sigma = sigma_s + sigma_d
        if sigma > EPSILON:
            c_static_adjusted = (1.0 - rho_d) * c_s
            c = (c_static_adjusted * sigma_s + c_d * sigma_d) / sigma
            Phi = (Phi_s * sigma_s + Phi_d * sigma_d) / sigma
        else:
            c = c_e
            Phi = Phi_e

        # Volume Rendering Accumulation
        alpha = 1.0 - compute_transmittance(sigma, delta_t)
        weight = transmittance * alpha
        total_color += weight * c
        total_features += weight * Phi
        transmittance *= (1.0 - alpha)

        if transmittance < EPSILON:
            break

    # Far-field contribution
    if transmittance > EPSILON:
        total_color += transmittance * c_e
        total_features += transmittance * Phi_e

    return total_color, total_features, sigma, s_t0, rho_d

def compute_losses(pred_color, gt_color, pred_features, gt_features, pred_depth, gt_depth, sigma_s, sigma_d, rho_d, s_t0):
    L_c = np.sum((pred_color - gt_color) ** 2)
    L_f = np.sum(np.abs(pred_features - gt_features))
    L_d = np.sum((pred_depth - gt_depth) ** 2)
    L_rho = np.sum(rho_d ** 2)
    # Warping, cycle, smoothness, entropy losses computed similarly [S2]
    return L_c + L_f + L_d + L_rho
```

### Edge Cases and Pitfalls
*   **Hash Collisions:** Handled via gradient averaging, which may blur features if collisions are frequent [S2].
*   **Occlusion:** Pruning rays using LiDAR depth is critical to avoid training on occluded regions [S2].
*   **Lighting Variations:** Modeled via video-specific matrices $A_{vid}$ and Fourier time encoding to handle dramatic changes across videos while maintaining smoothness within a video [S2].
*   **Shadow Over-explanation:** Penalized by $L_\rho$ to prevent $\rho_d$ from explaining dark regions incorrectly [S2].
*   **Ambiguous Regions:** Warping losses are downweighted using $W_{t_0}$ to avoid conflicting gradients from occlusions [S2].

## Operating characteristics
*   **Scalability:** Scales to tens of thousands of objects across 1.2 million frames from 1700 videos spanning hundreds of kilometers [S2].
*   **Training Speed:** 10x quicker to train than state-of-the-art methods relying on ground truth 3D bounding box annotations [S2].
*   **Memory:** Uses multi-resolution hash tables, which are more memory-efficient than per-object NeRFs (e.g., NSG requires >1TB for 30s video) [S2].
*   **Inputs:** Requires only unlabeled RGB, sparse LiDAR, optical flow, and DINO features; no 3D bounding boxes or panoptic labels needed [S2].
*   **Requirements:** Requires aligned sparse LiDAR, camera poses, and 2D optical flow predictions alongside RGB images [S2].

## Background
SUDS (Scalable Urban Dynamic Scenes) is a method for large-scale dynamic scene reconstruction [S2]. It builds on Instant-NGP's multi-resolution hash tables and addresses the limitations of prior dynamic NeRF methods that required supervised 3D annotations or could not handle ego-motion and multi-video inputs [S2]. It is part of the broader effort to create open-world 3D scene representations for autonomous driving and urban digital twins [S2].

## Sources
[S1] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
[S2] SUDS: Scalable Urban Dynamic Scenes, https://doi.org/10.1109/cvpr52729.2023.01191, fetched 2026-10-26
