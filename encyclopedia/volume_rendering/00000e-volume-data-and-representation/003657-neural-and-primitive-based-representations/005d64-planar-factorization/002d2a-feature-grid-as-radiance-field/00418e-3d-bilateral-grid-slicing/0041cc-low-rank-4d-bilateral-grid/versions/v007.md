# Low-rank 4D Bilateral Grid

Also called: 4D Bilateral Grid, Low-rank 4D Bilateral Grid Slicing, CP-decomposed bilateral grid, Parafac Bilateral Grid

## Overview
The Low-rank 4D Bilateral Grid is a memory-efficient variant of the 3D Bilateral Grid Slicing method that extends color transformation to 3D spatial coordinates and a guidance dimension (typically grayscale intensity derived from RGB) [S1, S2, S4, unofficial]. It solves the problem of view-dependent color correction and appearance modeling in neural rendering by approximating a continuous function that maps 3D position $(x, y, z)$ and color guidance $w$ to affine transformation matrices [S2, S3, unofficial]. It sets itself apart from its parent, 3D Bilateral Grid Slicing, by operating in 4D space (3D spatial + 1D guidance) and using Canonical Polyadic (CP) decomposition to store the grid factors, significantly reducing memory usage and computation costs compared to a dense 4D grid [S1, S4, S5, unofficial].

## How it works
**Inputs:**
- 3D spatial coordinates $\mathbf{xyz} \in \mathbb{R}^3$ (normalized to $[-1, 1]$) [S1, S5, unofficial].
- Input RGB color values $\mathbf{rgb} \in \mathbb{R}^3$ [S5, unofficial].
- Grid dimensions: width $X$, height $Y$, depth $Z$, guidance $W$ [S3, S5, unofficial].
- CP decomposition rank $R$ [S1, S4, unofficial].
- Spatial bound $B$ (default 2.0) [S1, S5, unofficial].

**Outputs:**
- Affine transformation matrices $\mathbf{M} \in \mathbb{R}^{3 \times 4}$ for each input point, used to transform radiance colors [S3, S6, unofficial].

**Data Structures:**
The 4D grid is decomposed into $K=4$ factors (one for each dimension: $W, Z, Y, X$) [S1, S4, unofficial]. The grid is initialized as an identity tensor of shape $(12, W, Z, Y, X)$, where 12 corresponds to the flattened elements of a $3 \times 4$ affine matrix [S2, S3, S5, unofficial].

1.  **Initialization:**
    - Create an identity grid tensor $\mathbf{G}_{init}$ of shape $(12, W, Z, Y, X)$ [S6, unofficial]. Each cell contains the flattened identity affine matrix: $[1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]$ [S2, S5, unofficial].
    - Add small random Gaussian noise to avoid singularity during decomposition: $\mathbf{G}_{noisy} = \mathbf{G}_{init} + \mathcal{N}(0, \sigma^2)$, where $\sigma = \text{init\_noise\_scale}$ (default $10^{-6}$) [S1, S4, S6, unofficial].
    - Perform CP decomposition (Parafac) on $\mathbf{G}_{noisy}$ with rank $R$ to obtain factor matrices $\mathbf{A}_w, \mathbf{A}_z, \mathbf{A}_y, \mathbf{A}_x$ of shapes $(12, R), (R, W), (R, Z), (R, Y), (R, X)$ respectively [S2, S4, S6, unofficial]. Note: The first factor $\mathbf{A}_0$ has shape $(12, R)$, while subsequent factors have shape $(R, \text{grid\_size})$ [S4, unofficial].

2.  **Storage Layout:**
    - Factor 0 ($\mathbf{fac}_0$): Stored as a linear layer weight of shape $(12, R)$ [S1, S4, unofficial].
    - Factors $i > 0$ ($\mathbf{fac}_i$): Stored as trainable residual parameters $\mathbf{P}_i$ of shape $(1, R, \text{grid\_size}_i, 1)$, initialized with the transposed CP factor $\mathbf{A}_i$ stored in a buffer $\mathbf{B}_i$ of the same shape [S1, S4, S5, unofficial]. The actual factor used during inference is $\mathbf{F}_i = \mathbf{P}_i + \mathbf{B}_i$ [S4, S6, unofficial].

3.  **Guidance Calculation:**
    - Compute grayscale guidance $w$ from RGB [S1, unofficial].
    - If `learn_gray` is True: Use an MLP with `gray_mlp_depth` layers (default 2) and width `gray_mlp_width` (default 8). The MLP consists of Linear(3, width), followed by ReLU activations, ending with a scaled Tanh activation $\tanh(2.0 \cdot x)$ to bound output to $[-1, 1]$ [S4, unofficial].
    - If `learn_gray` is False: Use fixed BT.601 weights: $w = (R \cdot 0.299 + G \cdot 0.587 + B \cdot 0.114) \cdot 2.0 - 1.0$ [S2, S4, S5, unofficial].

4.  **Slicing (Forward Pass):**
    - Normalize spatial coordinates: $\mathbf{xyz}_{norm} = \mathbf{xyz} / B$ [S1, S5, unofficial].
    - Form 4D coordinates $\mathbf{xyzw} = [\mathbf{xyz}_{norm}, w]$ of shape $(N, 4)$ [S3, S4, unofficial].
    - Transpose to $(4, N)$ and stack with zeros to create sampling coordinates $\mathbf{coords}$ of shape $(4, 1, N, 2)$ for bilinear interpolation [S3, S4, S6, unofficial].
    - Initialize coefficient tensor $\mathbf{coef} = 1.0$ [S3, S6, unofficial].
    - Iterate through factors $i = 1$ to $K-1$ (corresponding to dimensions $W, Z, Y, X$):
        - Retrieve factor $\mathbf{F}_i = \mathbf{P}_i + \mathbf{B}_i$ [S4, S6, unofficial].
        - Sample using bilinear interpolation: $\mathbf{S}_i = \text{grid\_sample}(\mathbf{F}_i, \mathbf{coords}[i-1], \text{align\_corners=True}, \text{padding\_mode='border'})$ [S3, S4, S6, unofficial]. The result has shape $(1, R, 1, N)$.
        - Update coefficients: $\mathbf{coef} = \mathbf{coef} \cdot \mathbf{S}_i$ [S3, S4, S6, unofficial].
    - Squeeze and transpose $\mathbf{coef}$ from $(1, R, 1, N)$ to $(N, R)$ [S2, S4, S6, unofficial].
    - Apply Factor 0: $\mathbf{M}_{flat} = \mathbf{fac}_0(\mathbf{coef})$, resulting in shape $(N, 12)$ [S1, S4, S6, unofficial].
    - Reshape $\mathbf{M}_{flat}$ to $(..., 3, 4)$ to obtain the final affine matrices [S3, S4, S6, unofficial].
    - Apply color transformation: $\mathbf{rgb}_{out} = \mathbf{M} \cdot [R, G, B, 1]^T$ [S3, unofficial].

**Parameters:**
- `rank` ($R$): CP decomposition rank. Default 5 [S2, S4, S5, unofficial].
- `grid_X`, `grid_Y`, `grid_Z`: Spatial grid dimensions. Default 16 [S5, unofficial].
- `grid_W`: Guidance dimension size. Default 8 [S2, S4, S5, unofficial].
- `bound` ($B$): Spatial bound for normalization. Default 2.0 [S1, S5, unofficial].
- `learn_gray`: Boolean flag for learned vs. fixed grayscale conversion. Default True [S2, S5, unofficial].
- `gray_mlp_depth`: Depth of grayscale MLP. Default 2 [S4, unofficial].
- `gray_mlp_width`: Width of grayscale MLP. Default 8 [S4, unofficial].
- `init_noise_scale`: Noise scale for initialization. Default $10^{-6}$ [S2, S4, unofficial].

**Edge Cases and Pitfalls:**
- **Singularity:** Initializing with an exact identity grid causes CP decomposition to fail or produce singular matrices. Random noise is mandatory [S1, S4, S6, unofficial].
- **Boundary Handling:** Use `padding_mode='border'` in grid sampling to handle out-of-bounds coordinates gracefully [S3, S4, S6, unofficial].
- **Guidance Range:** The grayscale guidance must be in $[-1, 1]$ to match the normalized coordinate space [S3, S5, unofficial].

## Operating characteristics
- **Memory Complexity:** Not given in the sources.
- **Time Complexity:** Not given in the sources.
- **Strengths:** Low memory footprint, supports view-dependent color effects, differentiable end-to-end [S1, S4, unofficial].
- **Limitations:** Accuracy depends on rank $R$; higher rank increases memory and compute [S4, unofficial]. Requires careful initialization to avoid singularity [S4, unofficial].

## Background
The method originates from the application of bilateral grids for image processing extended to 3D spatial coordinates and low-rank factorization [S1, S2, S3, S4, unofficial]. It is used in appearance modeling for 3D Gaussian Splatting to handle view-dependent effects and color variations [S3, S4, S5, unofficial].

## Sources
[S1] nv-tlabs/Difix3D, https://github.com/nv-tlabs/Difix3D, fetched 2026-10-26 (unofficial)
[S2] nerfstudio-project/gsplat, https://github.com/nerfstudio-project/gsplat, fetched 2026-10-27 (unofficial)
[S3] yzslab/gaussian-splatting-lightning, https://github.com/yzslab/gaussian-splatting-lightning, fetched 2026-10-27 (unofficial)
[S4] InternRobotics/AnySplat, https://github.com/InternRobotics/AnySplat, fetched 2026-10-27 (unofficial)
[S5] SNU-ARC/GS-Scale, https://github.com/SNU-ARC/GS-Scale, fetched 2026-10-27 (unofficial)
[S6] meshroomHub/mrGSplat, https://github.com/meshroomHub/mrGSplat, fetched 2026-10-27 (unofficial)
