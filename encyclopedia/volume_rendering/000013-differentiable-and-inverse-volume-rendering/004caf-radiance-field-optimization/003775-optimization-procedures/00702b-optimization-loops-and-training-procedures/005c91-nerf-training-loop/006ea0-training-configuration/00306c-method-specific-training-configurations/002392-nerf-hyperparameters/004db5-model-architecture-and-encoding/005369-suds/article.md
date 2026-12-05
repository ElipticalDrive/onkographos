# SUDS

Also called: EmerNeRF, SUDS (Scalable Urban Dynamic Scenes), SUDS / EmerNeRF, Scalable Urban Dynamic Scenes

## Overview
SUDS is a 4D radiance field representation designed for large-scale, dynamic urban environments, enabling free-viewpoint rendering, semantic decomposition, and 3D scene flow estimation across hundreds of kilometers and thousands of videos [S2]. It distinguishes itself from sibling methods by factorizing the scene into three distinct hash-table-based branches (static, dynamic, and far-field) and utilizing unlabeled auxiliary signals (sparse LiDAR, optical flow, and DINO descriptors) for supervision, thereby avoiding the need for expensive 3D bounding box or panoptic segmentation annotations [S2].

## How it works
### Inputs and Outputs
**Inputs:**
*   $N$ ordered RGB video sequences with associated camera poses [S2].
*   Aligned sparse LiDAR depth measurements [S2].
*   2D self-supervised DINO descriptors (teacher features) [S2].
*   2D optical flow predictions [S2].
*   Query tuple: $(\mathbf{x}, \mathbf{d}, t, \text{vid})$, where $\mathbf{x} \in \mathbb{R}^3$ is position, $\mathbf{d} \in \mathbb{R}^3$ is viewing direction, $t$ is frame index, and $\text{vid} \in \{1, \dots, N\}$ is the video ID [S2].

**Outputs:**
*   Radiance color $\mathbf{c} \in \mathbb{R}^3$ [S2].
*   Density $\sigma \in \mathbb{R}$ [S2].
*   Semantic features $\boldsymbol{\Phi} \in \mathbb{R}^C$ [S2].
*   3D scene flow vectors $\mathbf{s} \in \mathbb{R}^3$ (dynamic branch only) [S2].
*   Shadow ratio $\rho \in [0, 1]$ (dynamic branch only) [S2].

### Data Structures
The scene is partitioned into $K$ spatial cells with centroids $\mathbf{k} \in \mathbb{R}^3$ [S2]. Each cell maintains three independent multi-resolution hash table structures [S2]:

1.  **Static Branch:** Stores 3D spatial voxels $\mathbf{v}_{l,s}$ [S2]. Features are indexed by spatial position only [S2].
2.  **Dynamic Branch:** Stores 4D spacetime voxels $\mathbf{v}_{l,d}$ [S2]. Features are indexed by spatial position, time, and video ID [S2].
3.  **Far-field Branch:** Stores 3D voxels $\mathbf{v}_{l,e}$ indexed by normalized viewing direction [S2].

Each hash table consists of $L$ resolution levels, where resolution doubles between levels [S2]. At each level $l$, feature vectors of dimension $F$ are stored [S2]. Hash collisions are handled via gradient averaging [S2].

### Hash Indexing
For a query at level $l$, hash indices are computed as follows [S2]:

$$ i_{l,s} = \text{static\_hash}(\text{space}(\mathbf{v}_{l,s})) $$
$$ i_{l,d} = \text{dynamic\_hash}(\text{space}(\mathbf{v}_{l,d}), \text{time}(\mathbf{v}_{l,d}), \text{vid}) $$
$$ i_{l,e} = \text{env\_hash}(\text{dir}(\mathbf{v}_{l,e}), \text{vid}) $$

The video ID $\text{vid}$ is included in the dynamic and far-field hash functions to index separate interpolating functions for each video without linear memory growth [S2].

### Feature Interpolation
Features are retrieved from the voxel corners surrounding the query point [S2]:
*   **Static Branch:** Linear interpolation of features from 3D voxel corners [S2].
*   **Dynamic Branch:** Quadlinear interpolation of features from 4D voxel corners (3D space + time) [S2].
*   **Far-field Branch:** Linear interpolation of features from direction-indexed voxels to construct an environment map [S2].

The interpolated features from all $L$ levels are concatenated to form a feature vector $\mathbf{f} \in \mathbb{R}^{LF}$ [S2].

### Network Layout and Evaluation
The concatenated feature vector $\mathbf{f}$ is passed to branch-specific MLPs [S2]. Auxiliary inputs are concatenated as specified below [S2].

**1. Static Branch MLP:**
*   **Input:** $\mathbf{f}$ concatenated with lighting conditioning $\mathbf{A}_{\text{vid}} \mathbf{F}(t)$.
    *   $\mathbf{F}(t)$: Fourier-encoded time index [S2].
    *   $\mathbf{A}_{\text{vid}}$: Video-specific matrix [S2].
*   **Outputs:**
    *   View-dependent color $\mathbf{c}_s(\mathbf{x}, \mathbf{d}, \mathbf{A}_{\text{vid}} \mathbf{F}(t)) \in \mathbb{R}^3$ [S2].
    *   View-independent density $\sigma_s(\mathbf{x}) \in \mathbb{R}$ [S2].
    *   Semantic features $\boldsymbol{\Phi}_s(\mathbf{x}) \in \mathbb{R}^C$ [S2].

**2. Dynamic Branch MLP:**
*   **Input:** $\mathbf{f}$ (no explicit lighting conditioning matrix, as dynamics and lighting are handled via time/video indexing) [S2].
*   **Outputs:**
    *   Time/video-dependent density $\sigma_d(\mathbf{x}, t, \text{vid}) \in \mathbb{R}$ [S2].
    *   Time/video-dependent color $\mathbf{c}_d(\mathbf{x}, t, \text{vid}, \mathbf{d}) \in \mathbb{R}^3$ [S2].
    *   Shadow ratio $\rho_d(\mathbf{x}, t, \text{vid}) \in [0, 1]$ [S2].
    *   3D scene flow $\mathbf{s}_{t0}(\mathbf{x}, t, \text{vid}) \in \mathbb{R}^3$ with values in $[-1, 1]$ [S2].
    *   Semantic features $\boldsymbol{\Phi}_d(\mathbf{x}, t, \text{vid}) \in \mathbb{R}^C$ [S2].

**3. Far-field Branch MLP:**
*   **Input:** $\mathbf{f}$ [S2].
*   **Outputs:**
    *   Environment map color $\mathbf{c}_e(\mathbf{d}, \text{vid}) \in \mathbb{R}^3$ [S2].
    *   Semantic features $\boldsymbol{\Phi}_e(\mathbf{d}, \text{vid}) \in \mathbb{R}^C$ [S2].

### Rendering and Blending
Total density is the sum of static and dynamic densities [S2]:
$$ \sigma(\mathbf{x}, t, \text{vid}) = \sigma_s(\mathbf{x}) + \sigma_d(\mathbf{x}, t, \text{vid}) $$

Total radiance combines static and dynamic components, scaled by the shadow ratio $\rho_d$ [S2]:
$$ \mathbf{c}(\mathbf{x}, t, \text{vid}, \mathbf{d}) = \frac{(1 - \rho_d)\sigma_s \mathbf{c}_s + \sigma_d \mathbf{c}_d}{\sigma} $$

Semantic features are blended similarly using the density weights [S2].

Rendering along a ray $\mathbf{r}(t)$ involves volume rendering [S2]:
$$ \hat{\mathbf{C}}(\mathbf{r}, t, \text{vid}) = \int_0^{+\infty} T(t) \sigma(\mathbf{r}(t), t, \text{vid}) \mathbf{c}(\mathbf{r}(t), t, \text{vid}, \mathbf{d}) dt + T(+\infty) \mathbf{c}_e(\mathbf{d}, \text{vid}) $$
where transmittance $T(t) = \exp\left(-\int_0^t \sigma(\mathbf{r}(s), t, \text{vid}) ds\right)$ [S2].

### Training Procedure
1.  **Spatial Partitioning:** Split the scene into $K$ cells [S2]. Generate training datasets for each cell by including only camera rays intersecting the cell, pruned by LiDAR depth to ensure visibility [S2].
2.  **Sampling:** Sample 4098 rays per batch [S2]. Use proposal sampling similar to Mip-NeRF 360 [S2].
3.  **Optimization:** Train for 250,000 iterations using Adam optimizer [S2].
    *   Initial learning rate: $5 \times 10^{-3}$ [S2].
    *   Final learning rate: $5 \times 10^{-4}$ [S2].

### Loss Functions
The total loss is a weighted sum of reconstruction, warping, flow, and regularization terms [S2]:

**Reconstruction Losses:**
*   Photometric L2 loss: $\mathcal{L}_c(\mathbf{r}) = \|\mathbf{C}(\mathbf{r}) - \hat{\mathbf{C}}(\mathbf{r})\|^2$ [S2].
*   Feature L1 loss: $\mathcal{L}_f(\mathbf{r}) = \|\mathbf{F}(\mathbf{r}) - \hat{\mathbf{F}}(\mathbf{r})\|_1$ [S2].
*   Depth L2 loss: $\mathcal{L}_d(\mathbf{r}) = \|\mathbf{D}(\mathbf{r}) - \hat{\mathbf{D}}(\mathbf{r})\|^2$, where $\hat{\mathbf{D}}(\mathbf{r}) = \int_0^{+\infty} T(s)\sigma(\mathbf{r}(s)) ds$ [S2].

**Warping Losses:**
Samples are advected using predicted flow $\mathbf{s}_{t0}$ to adjacent frames $t+t_0$ ($t_0 \in [-1, 1]$) to get warped density $\sigma^w$, color $\mathbf{c}^w$, and features $\boldsymbol{\Phi}^w$ [S2]. These are rendered to $\hat{\mathbf{C}}^w$ and $\hat{\mathbf{F}}^w$ [S2]. Losses are downweighted by $W_{t0}(\mathbf{r})$ in ambiguous regions [S2]:
$$ \mathcal{L}_c^w(\mathbf{r}) = \sum_{t_0} (1 - W_{t0}(\mathbf{r})) \|\mathbf{C}(\mathbf{r}) - \hat{\mathbf{C}}_{t0}^w(\mathbf{r})\|^2 $$
$$ \mathcal{L}_f^w(\mathbf{r}) = \sum_{t_0} (1 - W_{t0}(\mathbf{r})) \|\mathbf{F}(\mathbf{r}) - \hat{\mathbf{F}}_{t0}^w(\mathbf{r})\|_1 $$

**Flow Losses:**
*   Optical flow consistency: Predict 3D position $\hat{\mathbf{X}}_{t0}(\mathbf{r}) = \int_0^{+\infty} T(t)\sigma(\mathbf{r}(t))(\mathbf{r}(t) + \mathbf{s}_{t0}(\mathbf{r}(t))) dt$ [S2]. Render to 2D and minimize distance to observed optical flow $\mathbf{O}$ [S2]:
    $$ \mathcal{L}_o(\mathbf{r}) = \sum_{t_0} \|\mathbf{X}(\mathbf{o}) - \hat{\mathbf{X}}_{t0}(\mathbf{r})\|_1 $$
*   Cycle consistency:
    $$ \mathcal{L}_{cyc}(\mathbf{r}) = \sum_{t_0} \sum_{\mathbf{x}} w_{t0}(\mathbf{x}, t) \|\mathbf{s}_{t0}(\mathbf{x}, t) + \mathbf{s}_t(\mathbf{x} + \mathbf{s}_{t0}, t - t_0)\|_1 $$
*   Smoothness $\mathcal{L}_{sm}$ and static scene prior $\mathcal{L}_{slo} = \sum_{t_0} \sum_{\mathbf{x}} \|\mathbf{s}_{t0}(\mathbf{x}, t)\|_1$ [S2].

**Static-Dynamic Factorization:**
*   Skewed binary entropy loss (favoring static explanations, $k=1.75$) [S2]:
    $$ \mathcal{L}_e(\mathbf{r}) = \int_0^{+\infty} H\left(\frac{\sigma_d(\mathbf{r}(t))}{\sigma_s(\mathbf{r}(t)) + \sigma_d(\mathbf{r}(t))}\right) dt $$
    where $H(x) = -(x \log x + (1-x) \log (1-x))$ [S2].
*   Max dynamic ratio penalty: $\mathcal{L}_d(\mathbf{r}) = \max \left( \frac{\sigma_d}{\sigma_s + \sigma_d} \right)$ along each ray [S2].

**Shadow Loss:**
*   Penalize squared magnitude of shadow ratio to prevent over-explaining dark regions [S2]:
    $$ \mathcal{L}_\rho(\mathbf{r}) = \int_0^{+\infty} \rho_d(\mathbf{r}(t))^2 dt $$

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def static_hash(space_coords):
    """Hashes spatial coordinates for static branch."""
    return hash(tuple(space_coords))

def dynamic_hash(space_coords, time_val, vid):
    """Hashes spatial, temporal, and video coordinates for dynamic branch."""
    return hash(tuple(space_coords) + (time_val, vid))

def env_hash(dir_coords, vid):
    """Hashes direction and video coordinates for far-field branch."""
    return hash(tuple(dir_coords) + (vid,))

def interpolate_features(features, indices, coords):
    """Linear or quadlinear interpolation from voxel corners."""
    # coords are normalized [0,1] within voxel
    # Returns interpolated feature vector
    return np.mean(features[indices], axis=0)

def fourier_encode_time(t, num_frequencies=4):
    """Fourier encoding of time index as specified in [S2]."""
    scales = 2.0 ** np.arange(num_frequencies)
    return np.concatenate([np.sin(scales * np.pi * t), np.cos(scales * np.pi * t)])

def compute_transmittance(sigma, dt):
    """Computes transmittance T(t) = exp(-int_0^t sigma ds)."""
    T = np.exp(-np.cumsum(sigma * dt))
    return np.concatenate([[1.0], T[:-1]])

def volume_render(T, sigma, color, dt):
    """Standard alpha compositing volume rendering."""
    alpha = 1.0 - np.exp(-sigma * dt)
    weights = alpha * T
    return np.sum(weights * color, axis=0)

def compute_expected_depth(T, sigma, z, dt):
    """Computes expected depth from transmittance and density."""
    alpha = 1.0 - np.exp(-sigma * dt)
    weights = alpha * T
    return np.sum(weights * z, axis=0) / (np.sum(weights, axis=0) + 1e-8)

def find_voxels(query, levels):
    """Finds surrounding voxels at L resolution levels."""
    # Returns list of voxel objects with .space, .time, .dir, .dt, .z attributes
    pass

def sample_ray(ray, sigma_total):
    """Samples points along ray r(t) with spacing dt."""
    # Returns array of positions, dt, and sampled sigma_total
    pass

def warp_and_render(ray, s_flow, model):
    """Advects samples using predicted flow to adjacent frames and renders."""
    # Advects positions: x' = x + s_flow * dt
    # Re-evaluates MLPs at warped positions
    # Renders warped color and features
    pass

def predict_3d_pos(ray, s_flow):
    """Predicts 3D position by integrating flow along ray."""
    # X_hat = int_0^inf T(t) sigma(r(t)) (r(t) + s_t0(r(t))) dt
    pass

def project_to_2d(X_3d, camera_matrix):
    """Projects 3D position to 2D image plane."""
    return camera_matrix @ X_3d

def cycle_consistency_loss(s_flow):
    """Enforces cycle consistency between forward and backward flow."""
    return np.sum(np.abs(s_flow + s_flow_shifted))

def skewed_entropy_loss(sigma_s, sigma_d, k=1.75):
    """Skewed binary entropy loss favoring static explanations."""
    ratio = sigma_d / (sigma_s + sigma_d + 1e-8)
    H = -(ratio * np.log(ratio + 1e-8) + (1 - ratio) * np.log(1 - ratio + 1e-8))
    return np.sum(H * k)

def max_dynamic_ratio_loss(sigma_s, sigma_d):
    """Penalizes maximum dynamic ratio along ray."""
    ratio = sigma_d / (sigma_s + sigma_d + 1e-8)
    return np.max(ratio)

def train_step(batch_rays, model, optimizer):
    """Single training step for SUDS."""
    optimizer.zero_grad()
    total_loss = 0.0

    for ray in batch_rays:
        x, d, t, vid = ray.query
        gt_c, gt_f, gt_d, gt_o = ray.targets

        # 1. Voxel Lookup & Hash Indexing
        static_voxels = find_voxels(x, levels=model.L)
        dynamic_voxels = find_voxels(x, t, vid, levels=model.L)
        env_voxels = find_voxels(d, vid, levels=model.L)

        static_indices = [static_hash(v.space) for v in static_voxels]
        dynamic_indices = [dynamic_hash(v.space, v.time, vid) for v in dynamic_voxels]
        env_indices = [env_hash(v.dir, vid) for v in env_voxels]

        # 2. Feature Interpolation
        static_feat = interpolate_features(model.static_table, static_indices, x)
        dynamic_feat = interpolate_features(model.dynamic_table, dynamic_indices, (x, t))
        env_feat = interpolate_features(model.env_table, env_indices, d)

        # Concatenate levels
        f_static = np.concatenate(static_feat)
        f_dynamic = np.concatenate(dynamic_feat)
        f_env = np.concatenate(env_feat)

        # 3. MLP Evaluation
        F_t = fourier_encode_time(t)
        lighting_cond = model.A_vid @ F_t

        c_s, sigma_s, Phi_s = model.static_mlp(f_static, lighting_cond)
        sigma_d, c_d, rho_d, s_flow, Phi_d = model.dynamic_mlp(f_dynamic)
        c_e, Phi_e = model.env_mlp(f_env)

        # 4. Blending
        sigma_total = sigma_s + sigma_d
        c_rendered = ((1 - rho_d) * sigma_s * c_s + sigma_d * c_d) / (sigma_total + 1e-8)
        Phi_rendered = (sigma_s * Phi_s + sigma_d * Phi_d) / (sigma_total + 1e-8)

        # 5. Volume Rendering
        samples = sample_ray(ray, sigma_total)
        T_trans = compute_transmittance(samples.sigma, samples.dt)
        c_final = volume_render(T_trans, samples.sigma, c_rendered, samples.dt)
        Phi_final = volume_render(T_trans, samples.sigma, Phi_rendered, samples.dt)
        d_final = compute_expected_depth(T_trans, samples.sigma, samples.z, samples.dt)

        # 6. Loss Calculation
        loss_c = np.sum((c_final - gt_c)**2)
        loss_f = np.sum(np.abs(Phi_final - gt_f))
        loss_d = np.sum((d_final - gt_d)**2)

        # Warping Losses
        c_warped, Phi_warped = warp_and_render(ray, s_flow, model)
        loss_cw = np.sum((1 - ray.weight) * (c_final - c_warped)**2)
        loss_fw = np.sum((1 - ray.weight) * np.abs(Phi_final - Phi_warped))

        # Flow Losses
        X_pred = predict_3d_pos(ray, s_flow)
        X_2d = project_to_2d(X_pred, ray.camera_matrix)
        loss_o = np.sum(np.abs(X_2d - gt_o))

        # Cycle & Factorization & Shadow
        loss_cyc = cycle_consistency_loss(s_flow)
        loss_e = skewed_entropy_loss(sigma_s, sigma_d)
        loss_d_ratio = max_dynamic_ratio_loss(sigma_s, sigma_d)
        loss_rho = np.sum(rho_d**2)

        ray_loss = loss_c + loss_f + loss_d + loss_cw + loss_fw + loss_o + loss_cyc + loss_e + loss_d_ratio + loss_rho
        total_loss += ray_loss

    total_loss.backward()
    optimizer.step()
    return total_loss
```

## Operating characteristics
*   **Scalability:** SUDS scales to tens of thousands of objects across 1.2 million frames from 1700 videos, covering geospatial footprints of hundreds of kilometers [S2].
*   **Training Speed:** SUDS is 10x quicker to train than state-of-the-art methods that rely on ground truth 3D bounding box annotations [S2].
*   **Memory:** Uses multi-resolution hash tables to manage memory efficiently, avoiding the linear memory growth associated with per-object NeRFs (e.g., NSG requires >1TB for 30s video) [S2].
*   **Strengths:** Handles ego-motion and multi-video representations; disentangles static background, dynamic objects, and far-field; uses unlabeled data for supervision [S2].
*   **Limitations:** Relies on the quality of auxiliary signals (LiDAR, optical flow, DINO); complex loss landscape with many regularization terms [S2].

## Background
SUDS (Scalable Urban Dynamic Scenes) was introduced to address the limitations of prior dynamic NeRF methods that required supervised 3D bounding boxes or panoptic labels, which are difficult to acquire for large-scale in-the-wild captures [S2]. It builds on the multi-resolution hash table concept from Instant-NGP [S2] and extends it to 4D dynamic scenes with semantic awareness via DINO distillation [S2]. The method enables tasks such as free-viewpoint synthesis, unsupervised 3D instance segmentation, and 3D cuboid detection [S2].

## Sources
[S1] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
[S2] SUDS: Scalable Urban Dynamic Scenes, https://doi.org/10.1109/cvpr52729.2023.01191, fetched 2026-10-26
