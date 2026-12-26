# RING-NeRF

Also called: Distance-Aware Coarse-To-Fine, RING-NeRF pipeline, Residual Implicit Neural Grids

## Overview
RING-NeRF is a neural field architecture designed for robust 3D reconstruction in unconstrained environments, specifically addressing the challenges of varying observation distances and sparse viewpoints [S1, unofficial][S2]. It bridges robustness gaps by introducing two structural inductive biases: a continuous multi-scale representation of the scene and a strictly enforced invariance of the decoder’s latent space across spatial and scale domains [S1, unofficial][S2]. Unlike methods that require explicit LOD supervision or heavy volume-integrating computations, RING-NeRF decouples LOD from the decoder, allowing intrinsic continuous Level of Detail (LOD) adaptation and dynamic resolution extension without retraining [S1, unofficial][S2].

## How it works
### Inputs and Outputs
**Inputs:**
*   Camera pose (position and orientation) [S2].
*   Image pixel coordinates $(u, v)$ [S2].
*   Ground truth pixel color $C(r)$ for training [S2].

**Outputs:**
*   Rendered pixel color $\hat{C}(r)$ [S2].
*   Scene representation parameters (grid deviations $\delta_i$, MLP weights) [S2].

### Data Structures
**Unbounded Hierarchical 3D Grid:**
The scene is represented by a pyramid of $N$ latent feature grids [S2].
*   **Structure:** A list of grids $[\delta_0, \delta_1, \dots, \delta_{N-1}]$ [S2].
*   **Layout:** Each grid $\delta_i$ is a 3D tensor of size $R_i \times R_i \times R_i \times D$, where $D$ is the feature dimension (typically 8) [S2].
*   **Resolution:** The resolution grows exponentially. If $b$ is the base resolution of $\delta_0$ and $g$ is the growth factor, the resolution of grid $i$ is $R_i = b \cdot g^i$ [S1, unofficial][S2].
*   **Recursive Definition:** The effective mapping function $G_N$ at level $N$ is defined recursively:
    $$
    G_0 \leftarrow \delta_0
    $$
    $$
    G_N \leftarrow S(G_{N-1}) + \delta_N
    $$
    where $S$ is a subdivision scheme that increases the resolution of $G_{N-1}$ to match $G_N$ via tri-linear interpolation [S2].

**Scene Contraction:**
To handle unbounded scenes, 3D coordinates $\mathbf{x}$ are mapped to a bounded unit cube using an $L_\infty$ norm contraction function [S1, unofficial]:
$$
\text{contract}(\mathbf{x}) = 
\begin{cases} 
\mathbf{x} & \text{if } \|\mathbf{x}\|_\infty \le 1 \\
\frac{1}{\|\mathbf{x}\|_\infty} \left( 2 - \frac{1}{\|\mathbf{x}\|_\infty} \right) \mathbf{x} & \text{if } \|\mathbf{x}\|_\infty > 1 
\end{cases}
$$
This maps the infinite volume to a cube of size $[-1, 1]^3$ [S1, unofficial].

### Numbered Steps

1.  **Ray Casting and Cone Sampling:**
    For a given pixel, cast a ray. Instead of sampling points, sample cubes (cones) along the ray to account for the volume covered by the pixel at different distances [S1, unofficial][S2].

2.  **Distance-Aware Forward Mapping (LOD Calculation):**
    For each sample at position $\mathbf{x}$ (in contracted space) and distance $d$ from the camera:
    *   Compute the Jacobian determinant $\det(J(\mathbf{x}))$ of the contraction function at $\mathbf{x}$ [S1, unofficial].
    *   Calculate the continuous LOD $L$ using the formula derived from equating the cone volume in contracted space to the virtual grid cell volume [S1, unofficial][S2]:
        $$
        L = 
        \begin{cases} 
        -\frac{\log(dcb)}{\log(g)} & \text{if } \|\mathbf{x}\|_\infty \le 1 \\
        -\frac{\log(dcb) + 2\log(2 - \frac{1}{\|\mathbf{x}\|_\infty}) - 4\log(\|\mathbf{x}\|_\infty)}{\log(g)} & \text{if } \|\mathbf{x}\|_\infty > 1 
        \end{cases}
        $$
        where $c$ is the pixel size at distance 1 (dependent on image resolution and FOV), $b$ is the base grid resolution, and $g$ is the growth factor [S1, unofficial][S2].

3.  **Feature Aggregation (Weighted Sum):**
    Retrieve the latent feature $\mathbf{f}$ for the sample by interpolating the grid hierarchy based on the calculated LOD $L$ [S1, unofficial][S2].
    *   Let $N = \lfloor L \rfloor$ and $\alpha = L - N$ [S2].
    *   Interpolate the point in the cells of all grids $i \le N$ using tri-linear interpolation [S2].
    *   Sum the interpolated features. For the finest level $N$, weight the deviation $\delta_N$ by $\alpha$ to achieve continuous LOD [S2]:
        $$
        \mathbf{f} = \sum_{i=0}^{N-1} \text{Interpolate}(\delta_i, \mathbf{x}) + \alpha \cdot \text{Interpolate}(\delta_N, \mathbf{x})
        $$
    *   **Note:** Use summation, not concatenation, to maintain the LOD-invariant latent space [S2].

4.  **Normalization and Feature Expansion:**
    *   Pass $\mathbf{f}$ through a standard, non-learnable normalization layer (e.g., LayerNorm) to improve convergence stability [S2].
    *   Project the normalized feature into a higher-dimensional space using a Random Fourier Feature (RFF) mapping with a sinusoidal filter:
        $$
        \mathbf{f}_{rff} = \sin(W \mathbf{f}_{norm})
        $$
        where $W$ is a learnable linear matrix without bias [S1, unofficial].

5.  **Decoding Density and Color:**
    *   Pass $\mathbf{f}_{rff}$ through a linear layer to produce two outputs: density (or SDF) $\sigma$ and a single color feature $\mathbf{c}_{feat}$ [S1, unofficial][S2].
    *   If using SDF-based reconstruction, convert $\sigma$ to density using a NEUS-like approach before rendering [S1, unofficial][S2].

6.  **View Direction Encoding and Radiance Prediction:**
    *   Encode the viewing direction $\mathbf{d}$ using Spherical Harmonics (S.H.) [S1, unofficial][S2].
    *   Concatenate $\mathbf{c}_{feat}$ with the encoded direction [S2].
    *   Feed the concatenated vector into a 3-layer MLP to predict the final radiance (color) $\mathbf{c}$ [S1, unofficial][S2].

7.  **Volume Rendering:**
    Compute the pixel color $\hat{C}(r)$ using standard volumetric rendering [S2]:
    $$
    \hat{C}(r) = \sum_{i=0}^{N-1} T_i (1 - \exp(-\sigma_i \delta_i)) \mathbf{c}_i
    $$
    where $T_i = \exp(\sum_{j=0}^{i-1} \sigma_j \delta_j)$, $\sigma_i$ is density, $\mathbf{c}_i$ is color, and $\delta_i$ is the distance between samples [S2].

8.  **Optimization (Continuous Coarse-To-Fine):**
    *   Minimize the Mean Squared Error (MSE) loss: $||\hat{C}(r) - C(r)||_2$ [S2].
    *   **Coarse-To-Fine Schedule:** Clamp the maximum LOD $l$ used for optimization [S2]. Grids at level $l$ and above are set to zero and not optimized [S2]. The maximal LOD $l$ increases continuously with epoch $n$:
        $$
        l = l_0 + n_{ctf}^n
        $$
        where $l_0$ is the initial number of grids and $n_{ctf}$ is a hyperparameter controlling the speed of refinement [S2].
    *   **LOD Inductive Bias:** Gradients are backpropagated through the residual connections [S2]. Due to the pyramidal resolution of the hierarchical grid, a grid code at coarse levels influences a large scene volume and is thus supervised by more ray samples. Therefore, the gradient of a grid code increases as the level’s resolution decreases, and as long as the associated samples’ gradients are uniform [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def contract(x):
    """Contract 3D coordinates to unit cube using L-infinity norm."""
    norm_inf = max(abs(x[0]), abs(x[1]), abs(x[2]))
    if norm_inf <= 1.0:
        return x
    scale = 1.0 / norm_inf
    return (scale * (2.0 - scale)) * x

def get_lod(x_contracted, distance, c, b, g):
    """Calculate continuous LOD L based on distance and position."""
    norm_inf = max(abs(x_contracted[0]), abs(x_contracted[1]), abs(x_contracted[2]))
    if norm_inf <= 1.0:
        return -math.log(distance * c * b) / math.log(g)
    else:
        term1 = math.log(distance * c * b)
        term2 = 2.0 * math.log(2.0 - 1.0 / norm_inf)
        term3 = 4.0 * math.log(norm_inf)
        return -(term1 + term2 - term3) / math.log(g)

def trilinear_interpolate(grid, x_norm):
    """Standard 3D trilinear interpolation. grid is a 4D list/tensor [R, R, R, D]. x_norm in [0, 1]."""
    R = len(grid)
    D = len(grid[0][0][0])
    # Barycentric coordinates
    ix = int(math.floor(x_norm[0] * (R - 1)))
    iy = int(math.floor(x_norm[1] * (R - 1)))
    iz = int(math.floor(x_norm[2] * (R - 1)))
    fx = x_norm[0] * (R - 1) - ix
    fy = x_norm[1] * (R - 1) - iy
    fz = x_norm[2] * (R - 1) - iz
    
    # Clamp indices
    ix = max(0, min(ix, R - 2))
    iy = max(0, min(iy, R - 2))
    iz = max(0, min(iz, R - 2))
    
    # Interpolate
    def lerp(v0, v1, t):
        return [v0[k] * (1.0 - t) + v1[k] * t for k in range(D)]
    
    c00 = lerp(grid[ix][iy][iz], grid[ix+1][iy][iz], fx)
    c10 = lerp(grid[ix][iy+1][iz], grid[ix+1][iy+1][iz], fx)
    c01 = lerp(grid[ix][iy][iz+1], grid[ix+1][iy][iz+1], fx)
    c11 = lerp(grid[ix][iy+1][iz+1], grid[ix+1][iy+1][iz+1], fx)
    
    c0 = lerp(c00, c10, fy)
    c1 = lerp(c01, c11, fy)
    
    return lerp(c0, c1, fz)

def sample_rays(rays_o, rays_d, num_samples):
    """Standard NeRF sampling logic. Returns world coordinates and delta distances."""
    # [G] Implement standard NeRF sampling (e.g., linear spacing or stratified sampling)
    # Returns x_world: list of (..., N, 3) and delta: list of (..., N)
    pass

def spherical_harmonics_encoding(directions, degree=3):
    """Standard Spherical Harmonics encoding."""
    # [G] Implement SH encoding based on degree
    pass

class RINGNeRF:
    def __init__(self, base_res=16, growth_factor=2, feature_dim=8, num_grids=5):
        self.base_res = base_res
        self.growth_factor = growth_factor
        self.feature_dim = feature_dim
        self.num_grids = num_grids
        
        # Initialize grid deviations delta_i
        self.grids = [
            [[[[0.0 for _ in range(feature_dim)] for _ in range(base_res * growth_factor**i)] 
              for _ in range(base_res * growth_factor**i)] for _ in range(base_res * growth_factor**i)]
            for i in range(num_grids)
        ]
        
        # RFF Matrix W (learnable)
        self.rff_weights = [[0.0 for _ in range(feature_dim * 2)] for _ in range(feature_dim)]
        
        # Linear layer for density and color feature
        self.head_linear = [[0.0 for _ in range(feature_dim * 2)] for _ in range(2)]
        
        # 3-layer MLP for radiance (simplified)
        self.radiance_mlp = [
            [[0.0 for _ in range(64)] for _ in range(feature_dim * 2 + 27)],
            [[0.0 for _ in range(64)] for _ in range(64)],
            [[0.0 for _ in range(3)] for _ in range(64)]
        ]
        
        # Normalization layer parameters (mean, var)
        self.norm_mean = [0.0] * feature_dim
        self.norm_var = [1.0] * feature_dim

    def forward(self, rays_o, rays_d, image_res, fov):
        # 1. Sample points along rays
        x_world, delta = sample_rays(rays_o, rays_d, num_samples=128)
        
        # 2. Contract coordinates
        x_contracted = [contract(x) for x in x_world]
        
        # 3. Calculate distances and LOD
        distance = [math.sqrt(sum((x_world[i][j][k] - rays_o[i][k])**2 for k in range(3))) for i in range(len(x_world)) for j in range(len(x_world[0]))]
        c = 2.0 * math.tan(fov / 2.0) / image_res
        
        L = [get_lod(x_contracted[i], distance[i], c, self.base_res, self.growth_factor) for i in range(len(x_contracted))]
        
        # 4. Feature Aggregation
        features = []
        for i in range(len(x_contracted)):
            floor_L = int(math.floor(L[i]))
            alpha = L[i] - floor_L
            feat = [0.0] * self.feature_dim
            for g_idx in range(self.num_grids):
                if g_idx < floor_L:
                    feat = [feat[k] + trilinear_interpolate(self.grids[g_idx], x_contracted[i]) for k in range(self.feature_dim)]
                elif g_idx == floor_L:
                    feat = [feat[k] + alpha * trilinear_interpolate(self.grids[g_idx], x_contracted[i]) for k in range(self.feature_dim)]
            features.append(feat)
            
        # 5. Normalize and RFF
        features_norm = [[(features[i][k] - self.norm_mean[k]) / math.sqrt(self.norm_var[k] + 1e-8) for k in range(self.feature_dim)] for i in range(len(features))]
        features_rff = [[math.sin(sum(features_norm[i][k] * self.rff_weights[k][j] for k in range(self.feature_dim))) for j in range(self.feature_dim * 2)] for i in range(len(features_rff))]
        
        # 6. Decode Density and Color Feature
        head_out = [[sum(features_rff[i][k] * self.head_linear[j][k] for k in range(self.feature_dim * 2)) for j in range(2)] for i in range(len(features_rff))]
        sigma_raw = [head_out[i][0] for i in range(len(head_out))]
        color_feat = [[head_out[i][1]] for i in range(len(head_out))]
        
        # Convert SDF to Density (NEUS-like)
        sigma = [1.0 / (1.0 + math.exp(-sigma_raw[i])) for i in range(len(sigma_raw))]
        
        # 7. View Direction Encoding
        dir_encoded = spherical_harmonics_encoding(rays_d, degree=3)
        
        # Concatenate color feat and direction
        color_input = [[color_feat[i][0][0]] + dir_encoded[i] for i in range(len(color_feat))]
        
        # 8. Radiance Prediction
        radiance = [self.radiance_mlp[2][0][0] * color_input[i][0] + ... for i in range(len(color_input))] # Simplified MLP forward
        
        # 9. Volume Rendering
        alpha = [1.0 - math.exp(-sigma[i] * delta[i]) for i in range(len(sigma))]
        T = [math.exp(sum(-sigma[j] * delta[j] for j in range(i))) for i in range(len(sigma))]
        weights = [alpha[i] * T[i] for i in range(len(alpha))]
        colors = [sum(weights[i] * radiance[i] for i in range(len(weights)))]
        
        return colors
```

### Parameters
*   **Base Resolution ($b$):** Resolution of the coarsest grid $\delta_0$. Typical value: 16 [S2].
*   **Growth Factor ($g$):** Factor by which grid resolution increases per level. Typical value: 2 [S2].
*   **Feature Dimension ($D$):** Size of latent features in grids. Typical value: 8 [S2].
*   **Number of Grids ($N$):** Initial number of grids. Typical value: 9 (pyramid) [S2].
*   **Samples per Ray:** 128 [S2].
*   **Coarse-to-Fine Hyperparameters:**
    *   $l_0$: Initial number of grids optimized.
    *   $n_{ctf}$: Speed of coarse-to-fine process.
*   **No Appearance Embedding:** RING-NeRF does not use appearance embeddings in standard experiments [S2].

### Edge Cases and Pitfalls
*   **Aliasing:** Standard NeRF assumes constant distance, leading to aliasing when observation distance varies. RING-NeRF avoids this via distance-aware forward mapping and cone casting [S1, unofficial].
*   **Concatenation vs. Summation:** Using concatenation for multi-resolution features decreases performance in generalization to novel observation distances. Summation is required for the LOD-invariant latent space [S2].
*   **SDF Initialization:** SDF-based fields are sensitive to initialization. RING-NeRF's architecture helps mitigate this, but scene-specific initialization (sphere/inverted sphere) may still be beneficial for SDF variants [S1, unofficial].
*   **Dynamic Resolution:** Unlike vanilla NeRF or I-NGP, RING-NeRF allows dynamic resolution increase by adding grids to the hierarchy without retraining the decoder [S1, unofficial][S2].
*   **Novel View Rendering:** Discard samples not observed by any training view to remove unnecessary noise [S2].

## Operating characteristics
*   **Time Complexity:** Training time is comparable to mono-scale setups. RING-NeRF is the fastest anti-aliasing method in multi-scale evaluations [S1, unofficial].
*   **Memory Complexity:** Memory usage scales with the number of grids and their resolution. Dynamic resolution extension allows efficient memory use by only allocating necessary LODs [S1, unofficial].
*   **Performance:**
    *   On 360 Dataset Mono-Scale (Full Res): PSNR 28.09, SSIM 0.799, LPIPS 0.157. Training time: 0.45h on one Nvidia-A100 [S2].
    *   With Distance-Aware Coarse-To-Fine: PSNR 28.26, SSIM 0.803, LPIPS 0.155 [S2].
    *   Multi-Scale Generalization (Training on Full Res, Eval on Lower Res): Outperforms Zip-NeRF and PyNeRF in producing coherent anti-aliased images [S1, unofficial].
*   **Strengths:**
    *   Robust to varying observation distances [S1, unofficial].
    *   Intrinsic continuous LOD without explicit supervision.
    *   Dynamic resolution extensibility.
    *   Fast convergence with coarse-to-fine optimization.
*   **Limitations:**
    *   Requires careful tuning of coarse-to-fine schedule parameters ($l_0, n_{ctf}$).
    *   Complex LOD calculation involving Jacobian determinants [S1, unofficial].

## Background
RING-NeRF was introduced by D. Petit et al. in 2024 [S2]. It addresses limitations of standard NeRF in real-world robotic settings, such as varying observation distances and sparse viewpoints [S1, unofficial]. The architecture builds on grid-based NeRF models and incorporates inductive biases for continuous multi-scale representation and LOD-invariant latent spaces [S1, unofficial][S2]. It is used for embodied AI agents to build and maintain accurate 3D models for perception, navigation, and interaction [S1, unofficial].

## Sources
[S1] From reconstruction to reasoning : neural radiance fields for comprehensive 3D scene understanding, https://theses.hal.science/tel-05693528v1, fetched 2026-10-26 (unofficial)
[S2] RING-NeRF : Rethinking Inductive Biases for Versatile and Efficient Neural Fields, https://doi.org/10.1007/978-3-031-72761-0_9, fetched 2026-10-30
