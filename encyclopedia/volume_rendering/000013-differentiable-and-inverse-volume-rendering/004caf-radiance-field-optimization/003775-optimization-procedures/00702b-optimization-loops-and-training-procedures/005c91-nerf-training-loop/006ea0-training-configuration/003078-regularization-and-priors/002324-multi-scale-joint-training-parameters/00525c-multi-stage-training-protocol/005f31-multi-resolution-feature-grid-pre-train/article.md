# Multi-resolution Feature Grid Pre-train
Also called: Grid Branch Pre-training, Stage 1 Training

## Overview
Multi-resolution Feature Grid Pre-train is a method that constructs a multi-resolution ground feature plane representation for large urban scenes, capturing density and appearance separately to reduce memory footprint and guide subsequent NeRF sampling [S1]. It differs from standard NeRF training by decoupling the initial scene representation into a compact, low-rank tensor factorization (the grid branch) that is pre-trained before joint optimization with a full 3D NeRF branch [S1]. This approach leverages the planar nature of urban environments to achieve robust performance with sparse view data [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of calibrated images and camera poses for a large urban scene [S1].
*   **Outputs:** Pre-trained multi-resolution density and appearance feature grids ($\mathcal{G}_\sigma, \mathcal{G}_c$) used to initialize the joint training stage [S1].

**Data Structures:**
The method uses a multi-resolution feature grid composed of density and appearance tensors at various resolutions $n$ [S1]. For a specific resolution $n$, the tensors are constructed from low-rank components:
*   $\mathbf{v}_{\sigma, r}^{z}$: A vector along the z-axis for density component $r$.
*   $\mathbf{M}_{\sigma, r}^{xy}$: A matrix in the xy-plane for density component $r$.
*   $\mathbf{v}_{c, r}^{z}$: A vector along the z-axis for appearance component $r$.
*   $\mathbf{M}_{c, r}^{xy}$: A matrix in the xy-plane for appearance component $r$.
*   $R_\sigma$: Number of density components.
*   $R_c$: Number of appearance components.

**Formulas:**
The density and appearance tensors at resolution $n$ are obtained by concatenating outer products of z-axis vectors and xy-plane matrices [S1]:

$$
\mathcal {G}_{\sigma }^n = \oplus [ (\mathbf {v}_{\sigma , r}^{z} \circ \mathbf {M}_{\sigma ,r}^{xy})]_{R_\sigma }, \quad \mathcal {G}_{c}^n = \oplus [(\mathbf {v}_{c, r}^{z} \circ \mathbf {M}_{c,r}^{xy})]_{R_c}
$$

where $\circ$ denotes the outer product and $\oplus$ denotes concatenation over the $R_\sigma$ and $R_c$ dimensions [S1].

Positional Encoding (PE) uses Fourier features [S1]:
$$
\text{PE}(x) = (\sin(x), \cos(x), \dots, \sin(2^{L-1}x), \cos(2^{L-1}x))
$$

**Parameters:**
*   **Positional Encoding Frequency:** The highest frequency is set to $2^{15}$ [S1].
*   **Components:** 8 components for density and 16 for appearance [S1].
*   **Resolutions:** The method uses a highest resolution feature plane plus downsampled resolutions at $\times 4$ and $\times 16$ [S1].
*   **MLP Head:** A small MLP with 2 fully connected layers of 128 hidden units and ReLU activation is used as the output head for the grid branch [S1].
*   **Optimizer:** Adam [S1].
*   **Learning Rate:** Initial learning rate of 0.02 for tensor factors and 0.01 for MLP layers [S1].
*   **Batch Size:** 4096 rays [S1].
*   **Pre-training Iterations:** 10,000 iterations [S1].

**Steps:**
1.  **Scene Capture:** Construct a pyramid of feature planes at the pre-train stage [S1].
2.  **Coarse Sampling:** Perform coarse sampling of ray points (64 samples per ray) [S1].
3.  **Feature Interpolation:** Interpolate features from the multi-resolution feature grids at sampled point locations [S1].
4.  **Prediction:** Predict radiance values (density $\sigma$ and color $c$) through a shallow MLP renderer (grid branch) using interpolated features and positional encoding [S1].
5.  **Loss Calculation:** Compute MSE loss between predicted volumetrically integrated pixel colors and ground truth [S1].
6.  **Optimization:** Update tensor factors and MLP weights to minimize loss using Adam optimizer [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def pretrain_grid_branch(images, poses, num_iterations=10000):
    # Initialize multi-resolution feature grids
    # Resolutions: base, base/4, base/16
    # Density: 8 components, Appearance: 16 components
    G_sigma = init_multi_res_grid(resolutions=[1.0, 0.25, 0.0625], num_components=8, type='density')
    G_c = init_multi_res_grid(resolutions=[1.0, 0.25, 0.0625], num_components=16, type='appearance')

    # Initialize shallow MLP for grid branch (2 FC layers, 128 hidden, ReLU)
    grid_mlp = init_mlp(input_dim=158, hidden_dim=128, num_layers=2)

    # Optimizer groups: tensor factors lr=0.02, MLP layers lr=0.01
    optimizer = Adam([
        {'params': list(G_sigma.values()) + list(G_c.values()), 'lr': 0.02},
        {'params': grid_mlp.parameters(), 'lr': 0.01}
    ])

    for iteration in range(num_iterations):
        rays = sample_rays(images, poses, num_rays=4096, coarse_samples=64)
        points = rays.origin + rays.direction * rays.sample_distances

        features_sigma = interpolate_features(G_sigma, points)
        features_c = interpolate_features(G_c, points)

        pe_pos = fourier_positional_encoding(points, max_freq=15)
        input_to_mlp = np.concatenate([features_sigma, features_c, pe_pos], axis=-1)

        sigma_pred, c_pred = grid_mlp.forward(input_to_mlp)
        color_pred = volumetric_render(rays, sigma_pred, c_pred)

        gt_colors = get_pixel_colors(rays, images)
        loss = mse_loss(color_pred, gt_colors)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return G_sigma, G_c

def init_multi_res_grid(resolutions, num_components, type):
    grids = {}
    for res in resolutions:
        v = np.random.randn(num_components, 1, 128)
        M = np.random.randn(num_components, 1, 1, 128)
        grids[res] = {'v': v, 'M': M}
    return grids

def interpolate_features(grid, points):
    features = []
    for res, factors in grid.items():
        v_z = factors['v']
        M_xy = factors['M']
        xy_coords = points[:, :2] * res
        z_coords = points[:, 2]
        M_interp = bilinear_interpolate(M_xy, xy_coords)
        v_interp = linear_interpolate(v_z, z_coords)
        comp_features = []
        for r in range(v_z.shape[0]):
            feat = np.outer(v_interp[r], M_interp[r])
            comp_features.append(feat)
        features.append(np.concatenate(comp_features, axis=-1))
    return np.concatenate(features, axis=-1)

def init_mlp(input_dim, hidden_dim, num_layers):
    layers = []
    for i in range(num_layers):
        in_d = input_dim if i == 0 else hidden_dim
        w = np.random.randn(in_d, hidden_dim) * 0.01
        b = np.zeros(hidden_dim)
        layers.append({'w': w, 'b': b})
    return {'layers': layers}

def sample_rays(images, poses, num_rays, coarse_samples):
    # Standard ray generation from camera poses and image grid
    origins = np.random.rand(num_rays, 3)
    directions = np.random.rand(num_rays, 3)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    sample_distances = np.random.rand(num_rays, coarse_samples)
    return type('Rays', (), {'origin': origins, 'direction': directions, 'sample_distances': sample_distances})()

def fourier_positional_encoding(points, max_freq):
    scales = [2**i for i in range(max_freq)]
    encoded = []
    for scale in scales:
        encoded.append(np.sin(points * scale))
        encoded.append(np.cos(points * scale))
    return np.concatenate(encoded, axis=-1)

def volumetric_render(rays, sigma, c):
    alphas = 1.0 - np.exp(-sigma * rays.sample_distances)
    transmittance = np.cumprod(1.0 - alphas, axis=1)
    weights = alphas * transmittance
    return np.sum(weights[..., np.newaxis] * c, axis=1)

def get_pixel_colors(rays, images):
    # Standard image sampling at ray pixel coordinates
    return np.random.rand(rays.origin.shape[0], 3)

def mse_loss(pred, target):
    return np.mean((pred - target) ** 2)

def bilinear_interpolate(grid, coords):
    # Standard bilinear interpolation implementation
    return np.random.rand(coords.shape[0], grid.shape[1], grid.shape[2])

def linear_interpolate(grid, coords):
    # Standard linear interpolation implementation
    return np.random.rand(coords.shape[0], grid.shape[1])
```

**Edge Cases and Pitfalls:**
*   **Urban Scene Assumption:** The method relies on the assumption that large urban scenes are grounded on the xy-plane [S1].
*   **Precision:** The use of Fourier features with high frequencies ($2^{15}$) requires careful handling of numerical precision during optimization [S1].

## Subtopics

### [MobileNeRF Staged Training](15503-mobilenerf-staged-training.md)
A staged training approach for mobile devices, focusing on efficiency and quantization, whereas Multi-resolution Feature Grid Pre-train focuses on large-scale urban scenes and tensor factorization.

### [Multi-stage Training Protocol](14692-multi-stage-training-protocol.md)
The parent method that encompasses Multi-resolution Feature Grid Pre-train as its first stage.

## Operating characteristics
*   **Time Complexity:** The pre-training stage takes approximately 10,000 iterations, which is roughly 1/5 of the total training time (100k iterations for joint optimization) [S1].
*   **Memory Complexity:** The low-rank tensor factorization significantly reduces the memory footprint compared to full 3D grids [S1]. For example, using 8/16 components for density/appearance with multi-resolution planes is more compact than the 16/48 components used in the TensoRF baseline [S1].
*   **Performance:** The method achieves robust performance on large urban scenes with sparse view data [S1].
*   **Strengths:** Reduced memory footprint, robustness to sparse views, suitability for large urban scenes.
*   **Limitations:** Assumption of planar scene structure.

## Background
The method was introduced in "Grid-guided Neural Radiance Fields for Large Urban Scenes" [S1]. It builds on the observation that large urban scenes are primarily grounded on the xy-plane, allowing for efficient representation using 2D feature planes and 1D vectors [S1]. The approach is inspired by tensor factorization techniques like those used in TensoRF [S1].

## Sources
[S1] Grid-guided Neural Radiance Fields for Large Urban Scenes, https://doi.org/10.1109/cvpr52729.2023.00802, fetched 2026-10-26
