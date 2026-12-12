# Hybrid View-dependent Color Modeling

Also called: Feature Voxel Grid + Shallow MLP

## Overview
Hybrid View-dependent Color Modeling predicts RGB color by combining a precomputed feature voxel grid with a shallow Multi-Layer Perceptron (MLP) [S1]. It solves the trade-off between the slow convergence of pure neural fields and the limited expressivity of static voxel grids [S1]. Unlike its sibling [NeRF with Per-Image Embeddings](2484-nerf-with-per-image-embeddings.md) which uses global latent codes, or [Volume Radiance Network](2576-volume-radiance-network.md) which may use deeper networks, this method explicitly separates view-independent diffuse color storage (in the grid) from view-dependent specular/color variation (in the MLP) [S1, S3].

## How it works
**Inputs:**
- View direction $\mathbf{v}$ [S1, S3].
- Feature grid $G$ of dimensions $D \times D \times D$ [S1, S3].
- 3D position $\mathbf{x}$ (used for grid lookup but not fed to the MLP for color prediction, following the parent architecture [G]).

**Outputs:**
- RGB color $\mathbf{c}$ [S1, S3].

**Data Structures:**
- **Feature Voxel Grid ($G$):** A 3D grid of dimensions $D$, where each voxel stores a feature vector $\mathbf{f}$ [S1, S3].
- **Shallow MLP:** A 2-layer MLP with 128 channels per layer [S1].

**Parameters:**
- Grid dimension $D$: 12 or 24 [S1].
- MLP layers: 2 [S1].
- MLP channels: 128 [S1].

**Steps:**
1. **Query Features:** Trilinearly interpolate the feature vector $\mathbf{f}$ from the voxel grid $G$ at position $\mathbf{x}$ [S1, S3].
2. **Concatenate View Direction:** Concatenate the interpolated feature vector $\mathbf{f}$ with the view direction $\mathbf{v}$ to form the input vector $\mathbf{z} = [\mathbf{f}; \mathbf{v}]$ [S3].
3. **MLP Forward Pass:** Pass $\mathbf{z}$ through the shallow MLP (2 layers, 128 channels) to produce a view-dependent residual or color adjustment [S1, S3].
4. **Combine:** Add the MLP output to the base color (if the grid stores base color directly) or output the final RGB if the MLP outputs the full color [S1, S3]. In the Direct Voxel Grid Optimization (DVGO) context, the grid stores features and the MLP predicts the final color based on features and view direction [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def hybrid_view_dependent_color(x, v, grid, mlp_weights):
    """
    Predicts color using hybrid view-dependent modeling.
    Args:
        x: 3D position (x, y, z)
        v: View direction (vx, vy, vz)
        grid: 3D feature tensor of shape (D, D, D, F)
        mlp_weights: Weights for the 2-layer MLP (128 channels)
    Returns:
        c: Predicted RGB color
    """
    # Helper: Trilinear interpolation
    def trilinear_interpolate(grid, x):
        ix, iy, iz = x * (grid.shape[0] - 1)
        x0, y0, z0 = int(ix), int(iy), int(iz)
        x1, y1, z1 = min(x0 + 1, grid.shape[0] - 1), min(y0 + 1, grid.shape[1] - 1), min(z0 + 1, grid.shape[2] - 1)
        dx, dy, dz = ix - x0, iy - y0, iz - z0
        v000 = grid[x0, y0, z0]
        v100 = grid[x1, y0, z0]
        v010 = grid[x0, y1, z0]
        v110 = grid[x1, y1, z0]
        v001 = grid[x0, y0, z1]
        v101 = grid[x1, y0, z1]
        v011 = grid[x0, y1, z1]
        v111 = grid[x1, y1, z1]
        c00 = v000 * (1 - dx) + v100 * dx
        c10 = v010 * (1 - dx) + v110 * dx
        c0 = c00 * (1 - dy) + c10 * dy
        c1 = v001 * (1 - dx) + v101 * dx
        c2 = v011 * (1 - dx) + v111 * dx
        c1 = c1 * (1 - dy) + c2 * dy
        return c0 * (1 - dz) + c1 * dz

    # Helper: Concatenate vectors
    def concatenate(a, b):
        return a + b

    # Helper: Linear layer
    def linear(x, W, b):
        return x @ W + b

    # Helper: ReLU
    def relu(x):
        return [max(0.0, val) for val in x]

    # Step 1: Query feature from voxel grid
    f = trilinear_interpolate(grid, x)

    # Step 2: Concatenate with view direction
    z = concatenate(f, v)

    # Step 3: Pass through shallow MLP
    h1 = relu(linear(z, mlp_weights['W1'], mlp_weights['b1']))
    c = linear(h1, mlp_weights['W2'], mlp_weights['b2'])

    return c
```

**Edge Cases and Pitfalls:**
- **Memory Usage:** Memory usage scales with $D^3$, so $D=24$ requires more memory than $D=12$ [S1].
- **Convergence:** Using only the voxel grid converges faster but degrades rendering quality, while using only the shallow MLP yields worse quality due to its shallow depth compared to deeper NeRF MLPs [S1].
- **Free Space Skipping:** In optimization, free space skipping thresholds $\tau^{(c)}$ and $\tau^{(f)}$ are used to manage memory and convergence [S1]. Setting both to non-zero values (e.g., $10^{-3}$ and $10^{-4}$) achieves the best quality and speed [S1].

## Subtopics

### [View-Independent SH Color (Degree 0)](9600-view-independent-sh-color-degree-0.md)
This method simplifies neural field color representation by restricting spherical harmonics (SH) to degree 0, thereby modeling color as purely view-independent. It reduces the computational overhead and memory usage associated with view-dependent shading in neural radiance fields. Choose this when view-dependent effects are negligible or when maximizing rendering speed and minimizing storage is critical. See [View-Independent SH Color (Degree 0)](9600-view-independent-sh-color-degree-0.md).

### [DCGO (Deep Convolutional Grid Optimization)](15557-dcgo-deep-convolutional-grid-optimization.md)
DCGO is a hybrid volume representation that extends Direct VoxGO (DVGO) by introducing space contraction and optimized ray sampling to handle unbounded or inward-facing scenes. It replaces linear depth sampling with a contracted coordinate system and a two-stage sampling strategy, allowing efficient rendering of scenes with infinite backgrounds or specific camera constraints. Choose this for unbounded scenes where standard voxel grids fail. See [DCGO (Deep Convolutional Grid Optimization)](15557-dcgo-deep-convolutional-grid-optimization.md).

### [Appearance Implicit Neural Representations](18460-appearance-implicit-neural-representations.md)
Appearance Implicit Neural Representations determine the color output for a sample point along a ray based on how appearance features are encoded relative to geometry. It is distinguished from its siblings by its architectural choice regarding the coupling of geometric and appearance features: it can either jointly encode color with geometry (coupled) or independently encode it (decoupled), a choice that directly impacts the convergence of depth estimation versus the fidelity of color rendering. Choose this when decoupling geometry and appearance improves training stability. See [Appearance Implicit Neural Representations](18460-appearance-implicit-neural-representations.md).

### Signed Residual Activation
Applies a signed residual to a per-primitive base color, entering inside the outer ReLU of the color equation to allow both darkening and brightening [S2, unofficial]. Formula: $\text{ReLU}(\text{base} + b_{SV})$. Positive-only restriction: $\text{ReLU}(\text{base} + b_{SV}) + \text{ReLU}(\rho)$ [S2, unofficial]. Signed residual improves LPIPS on 10/11 scenes and PSNR on 10/11 by 0.31 dB (Mip-NeRF 360) and 0.19 dB (Deep Blending) [S2, unofficial]. Positive-only makes optimization unreliable; seed spread across runs is an order of magnitude larger than signed (e.g., stump spread 0.0773 vs 0.0042) [S2, unofficial]. Used in the texture atlas baking pipeline for view-dependent color representation [S2, unofficial].

### Baking Neural Fields
A method that precomputes view-independent diffuse RGB color and view-dependent 4D feature vectors, storing them in a sparse voxel grid and texture atlas [S3]. Steps: 1. Accumulate diffuse colors and feature vectors along a ray [S3]. 2. Concatenate accumulated values with the view direction [S3]. 3. Pass concatenated values to a shallow MLP to produce a view-dependent residual [S3]. 4. Add the view-dependent residual to the diffuse color [S3]. Averages less than 90 MB per scene and renders in real-time (>30 fps on a laptop GPU for 800x800 images) [S3]. Image compression algorithms used to reduce storage size lead to relatively low-quality metrics [S3].

### View-Disparity Color Prediction
Uses view disparity $\delta v_i$, representing the difference between the relative viewing direction of the target view and input view $i$ [S4]. A smaller difference indicates higher similarity [S4]. This parameter is used to forecast blending weights for each input view's color, integrating analogous colors from adjacent views to facilitate prediction [S4].

### Sparse Neural Voxel Grid (SNeRG)
A model storing a precomputed NeRF on a sparse voxel grid, sometimes referred to as 'baking' [S5]. Layout: Sparse voxel grid storing precomputed diffuse color, density, and feature vectors [S5]. Steps: 1. During evaluation, an MLP produces specular color [S5]. 2. Combine specular color with alpha compositing of the specular color along the ray to yield final pixel color [S5]. Approximately 3000 times faster than the original NeRF implementation [S5].

### Attention-based Color Mapping
Disentangles color distribution from object identity (pseudo-semantics) using an attention mechanism to lookup semantic embeddings, allowing color manipulation and equivariance to color transformations [S6]. Steps: 1. Model a latent radiance field of keys K, where each key represents a semantic embedding at a specific spatial position [S6]. 2. Multiply keys K with a fixed set of queries Q (learned prototype embeddings for each semantic channel) [S6]. 3. Process the result through a softmax to produce a probability distribution across semantic channels [S6]. 4. Multiply the probability distribution with values V (color for each semantic channel) produced by a color network to get final RGB colors [S6]. The color mapping operator is linear w.r.t. colors, allowing application before or after rendering [S6].

## Operating characteristics
**Time and Memory Complexity:**
- Memory: Scales with $D^3$ for the feature grid [S1].
- Time: Faster than pure NeRF MLPs due to the shallow MLP and precomputed grid features [S1, S3, S5].

**Measured Performance:**
- Baseline ($D=12$, 2 layers, 128 ch): PSNR 35.54, 7.3 min training [S1].
- High-res ($D=24$, 2 layers, 128 ch): PSNR 35.90, 8.8 min training [S1].
- SNeRG: ~3000x faster than original NeRF [S5].
- Baking Neural Fields: <90 MB per scene, >30 fps on laptop GPU for 800x800 [S3].

**Scaling:**
- Larger $D$ and MLP channels improve quality at higher computational cost [S1].

**Strengths and Limitations:**
- Strengths: Fast convergence, compact storage, real-time rendering capability [S1, S3, S5].
- Limitations: Voxel grid-only degrades quality; MLP-only yields worse quality due to shallow depth [S1]. Image compression for storage can reduce quality [S3].

**When to Use:**
- Use when fast training and rendering are required, and view-dependent effects are moderate [S1, S3].
- Use when memory is constrained but higher quality than pure voxel grids is needed [S1].

**When Not to Use:**
- Avoid when very high-fidelity view-dependent effects (e.g., complex specularities) are required without sufficient MLP depth [S1].
- Avoid when unbounded scenes are present without space contraction (see DCGO) [S1].

## Background
Originated in Direct Voxel Grid Optimization (DVGO) [S1]. The method combines the efficiency of voxel-based representations with the flexibility of neural networks for view-dependent color [S1]. It addresses the limitations of pure MLP-based NeRFs (slow convergence) and pure voxel grids (limited expressivity) [S1]. Related approaches include NeRF-SH (spherical harmonics) and PlenOctrees [S3, S5]. The concept of "baking" neural fields into sparse voxel grids was popular between 2020 and 2022 [S5].

## Sources
[S1] Direct Voxel Grid Optimization: Super-fast Convergence for Radiance Fields Reconstruction, https://doi.org/10.1109/cvpr52688.2022.00538, fetched 2026-10-26
[S2] Bake It Till You Make It: Ultrafast Spatial Texture-Atlas Splatting, https://doi.org/10.48550/arXiv.2607.13808, fetched 2026-10-29 (unofficial)
[S3] Recent Advances and Trends in Learning‐Based 3D Representations, https://doi.org/10.1111/cgf.70530, fetched 2026-10-26
[S4] Rugularizing generalizable neural radiance field with limited-view images, https://link.springer.com/article/10.1007/s40747-024-01696-6, fetched 2026-10-29
[S5] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S6] Shape, Pose, and Appearance from a Single Image via Bootstrapped Radiance Field Inversion, https://doi.org/10.1109/cvpr52729.2023.00427, fetched 2026-10-26
