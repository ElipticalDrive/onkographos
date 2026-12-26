# K-planes

Also called: Explicit Radiance Fields in Space, Time, and Appearance, K-Planes: Interpretable Radiance Fields, hex-planes, k-planes factorization, tri-planes

## Overview
K-planes is a white-box, interpretable neural radiance field representation that factorizes a $d$-dimensional scene into $k = \binom{d}{2}$ orthogonal 2D feature planes [S2]. It solves the scalability and black-box nature of implicit NeRFs by using explicit planar grids combined with a linear or small MLP decoder, achieving high compression (e.g., 1000x over 4D grids) and fast training [S2]. Unlike sibling methods that add plane features, K-planes multiplies them via Hadamard product, enabling spatial localization and allowing a linear decoder to replace non-linear MLPs while maintaining competitive quality [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A continuous query point $\mathbf{q} \in \mathbb{R}^d$ (typically spatial coordinates $\mathbf{x}$, viewing direction $\mathbf{d}$, and/or time $t$) [S2].
*   **Output:** Density $\sigma(\mathbf{q})$ and view-dependent color $\mathbf{c}(\mathbf{q}, \mathbf{d})$ [S2].

**Data Structures:**
*   **Feature Planes ($\mathbf{P}$):** A set of $k = \binom{d}{2}$ 2D grids. For $d=3$ (static), $k=3$ (tri-planes: $xy, xz, yz$). For $d=4$ (dynamic), $k=6$ (hex-planes: $xy, xz, yz, xt, yt, zt$) [S2].
*   **Plane Layout:** Each plane $\mathbf{P}_c$ has shape $N \times N \times M$, where $N$ is the symmetric spatial and temporal resolution, and $M$ is the feature dimension [S2].
*   **Multiscale Copies:** Multiple copies of planes exist at different resolutions (e.g., 64, 128, 256, 512) to capture multi-scale spatial structure [S2].
*   **Appearance Codes:** Optional global appearance vectors $\mathbf{a}_t$ per training image/frame to handle varying illumination [S2].

**Parameters:**
*   $d$: Dimensionality of the scene space (typically 3 or 4) [S2].
*   $N$: Symmetric spatial and temporal resolution [S2].
*   $M$: Feature vector size [S2].
*   $S$: Number of multiscale resolutions [S2].

**Algorithm Steps:**

1.  **Preprocessing:** Normalize query coordinates $\mathbf{q}$ to $[0, N)$ [S2]. For forward-facing scenes, apply Normalized Device Coordinates (NDC) [S2]. For unbounded scenes, apply $\ell_\infty$ scene contraction [S2].
2.  **Projection:** For each plane $c \in \{1, \dots, k\}$, project $\mathbf{q}$ onto the 2D plane axes to obtain 2D coordinates $\pi_c(\mathbf{q})$ [S2].
3.  **Interpolation:** For each plane $c$ and each scale $s \in \{1, \dots, S\}$, retrieve the feature vector $\mathbf{f}(\mathbf{q})_{c,s}$ by bilinear interpolation from the plane grid $\mathbf{P}_{c,s}$ at coordinates $\pi_c(\mathbf{q})$ [S2]:
    $$ \mathbf{f}(\mathbf{q})_{c,s} = \psi(\mathbf{P}_{c,s}, \pi_c(\mathbf{q})) $$
    where $\psi$ denotes bilinear interpolation [S2].
4.  **Fusion (Hadamard Product):** Combine features from all $k$ planes for each scale $s$ using element-wise multiplication:
    $$ \mathbf{f}_s(\mathbf{q}) = \prod_{c \in C} \mathbf{f}(\mathbf{q})_{c,s} $$
    This produces a feature vector of length $M$ per scale [S2].
5.  **Concatenation:** Concatenate the feature vectors from all $S$ scales to form the final input feature vector $\mathbf{f}_{concat}(\mathbf{q})$ of length $S \times M$ [S2].
6.  **Decoding:** Decode $\mathbf{f}_{concat}(\mathbf{q})$ into density and color using one of two methods:
    *   **Linear Decoder (Explicit):**
        *   Density: $\sigma(\mathbf{q}) = \mathbf{f}_{concat}(\mathbf{q}) \cdot \mathbf{b}_\sigma$, where $\mathbf{b}_\sigma$ is a learned weight vector [S2].
        *   Color: $\mathbf{c}(\mathbf{q}, \mathbf{d}) = \mathbf{f}_{concat}(\mathbf{q}) \cdot \mathbf{B}(\mathbf{d})$, where $\mathbf{B}(\mathbf{d})$ is a learned view-dependent color basis [S2].
        *   If using **Appearance Codes**, pass $\mathbf{a}_t$ as an additional input to the decoder [S2].
        *   Apply exponential to $\sigma$ and sigmoid to $\mathbf{c}$ [S2].
    *   **MLP Decoder (Hybrid):**
        *   Use two small MLPs: $g_\sigma$ maps $\mathbf{f}_{concat}(\mathbf{q})$ to density $\sigma$ and intermediate features $\hat{\mathbf{f}}$; $g_{RGB}$ maps $\hat{\mathbf{f}}$ and embedded view direction $\gamma(\mathbf{d})$ to color $\mathbf{c}$ [S2]:
            $$ \sigma(\mathbf{q}) = g_\sigma(\mathbf{f}_{concat}(\mathbf{q})) $$
            $$ \mathbf{c}(\mathbf{q}, \mathbf{d}) = g_{RGB}(\hat{\mathbf{f}}(\mathbf{q}), \gamma(\mathbf{d})) $$
        *   Apply exponential to $\sigma$ and sigmoid to $\mathbf{c}$ [S2].
7.  **Rendering:** Perform standard volumetric rendering along rays using the computed $\sigma$ and $\mathbf{c}$ [S2].

**Regularization:**
*   **Spatial Total Variation:** $\mathcal{L}_{TV}(\mathbf{P}) = \frac{1}{|C|N^2} \sum_{c,i,j} (\|\mathbf{P}_c^{i,j} - \mathbf{P}_c^{i-1,j}\|_2^2 + \|\mathbf{P}_c^{i,j} - \mathbf{P}_c^{i,j-1}\|_2^2)$ encourages smooth gradients in space [S2].
*   **Temporal Smoothness:** $\mathcal{L}_{smooth}(\mathbf{P}) = \frac{1}{|C|N^2} \sum_{c,i,t} \|\mathbf{P}_c^{i,t-1} - 2\mathbf{P}_c^{i,t} + \mathbf{P}_c^{i,t+1}\|_2^2$ penalizes sharp acceleration over time on space-time planes [S2].
*   **Sparse Transients:** $\mathcal{L}_{sep}(\mathbf{P}) = \sum_{c \in \{xt, yt, zt\}} \|\mathbf{1} - \mathbf{P}_c\|_1$ initializes space-time planes to 1 and regularizes with L1 to keep static regions at 1 [S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def kplanes_forward(q, planes, appearance_code=None, decoder_type='linear', view_direction=None, 
                    b_sigma=None, B_RGB=None, mlp_sigma_fn=None, mlp_rgb_fn=None):
    """
    q: (d,) query point coordinates, normalized to [0, N)
    planes: list of lists, planes[s][c] is the grid for scale s and plane c
    appearance_code: (M,) optional global appearance vector
    decoder_type: 'linear' or 'mlp'
    view_direction: (3,) viewing direction for color decoding
    b_sigma: (M,) learned weight vector for density
    B_RGB: (M, 3) learned basis matrix for color
    mlp_sigma_fn: callable mapping (S*M + M_appear) -> (sigma, f_hat)
    mlp_rgb_fn: callable mapping (f_hat, view_dir) -> color
    """
    num_scales = len(planes)
    num_planes = len(planes[0])
    fused_scale_features = []

    for s in range(num_scales):
        scale_f = None
        for c in range(num_planes):
            grid = planes[s][c]
            # Project q onto the 2D plane axes based on plane index c
            coords = get_projection_coords(q, c)
            # Bilinear interpolation
            f_c = bilinear_interpolate(grid, coords)

            if scale_f is None:
                scale_f = f_c.copy()
            else:
                scale_f = scale_f * f_c # Hadamard product

        fused_scale_features.append(scale_f)

    # Concatenate over scales
    f_concat = np.concatenate(fused_scale_features, axis=0)

    # Add appearance code if present
    if appearance_code is not None:
        f_concat = np.concatenate([f_concat, appearance_code], axis=0)

    # Decode
    if decoder_type == 'linear':
        sigma = np.dot(f_concat, b_sigma)
        c = np.dot(f_concat, B_RGB)
        sigma = np.exp(sigma)
        c = np.clip(np.sigmoid(c), 0.0, 1.0)
    elif decoder_type == 'mlp':
        # In practice, mlp_sigma and mlp_rgb are small neural networks
        sigma, f_hat = mlp_sigma_fn(f_concat)
        c = mlp_rgb_fn(f_hat, view_direction)
        sigma = np.exp(sigma)
        c = np.clip(np.sigmoid(c), 0.0, 1.0)

    return sigma, c

def get_projection_coords(q, plane_idx):
    # Maps d-dimensional q to 2D based on plane index. Assumes d=4 for this example.
    # Standard ordering: 0:xy, 1:xz, 2:yz, 3:xt, 4:yt, 5:zt
    if plane_idx == 0: return (q[0], q[1])
    elif plane_idx == 1: return (q[0], q[2])
    elif plane_idx == 2: return (q[1], q[2])
    elif plane_idx == 3: return (q[0], q[3])
    elif plane_idx == 4: return (q[1], q[3])
    elif plane_idx == 5: return (q[2], q[3])
    else: raise ValueError(f"Unknown plane index {plane_idx}")

def bilinear_interpolate(grid, coords):
    u, v = coords
    u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
    u1, v1 = u0 + 1, v0 + 1
    N = grid.shape[0]
    # Clip to valid grid boundaries
    u0 = np.clip(u0, 0, N - 1)
    v0 = np.clip(v0, 0, N - 1)
    u1 = np.clip(u1, 0, N - 1)
    v1 = np.clip(v1, 0, N - 1)

    w_u = u - u0
    w_v = v - v0

    val_00 = grid[u0, v0, :]
    val_10 = grid[u1, v0, :]
    val_01 = grid[u0, v1, :]
    val_11 = grid[u1, v1, :]

    val_0 = val_00 * (1 - w_u) + val_10 * w_u
    val_1 = val_01 * (1 - w_u) + val_11 * w_u
    return val_0 * (1 - w_v) + val_1 * w_v
```

**Edge Cases and Pitfalls:**
*   **Static/Dynamic Separation:** Space-time planes ($xt, yt, zt$) should be initialized to 1 and regularized with $\mathcal{L}_{sep}$ to ensure static regions remain at 1, preventing leakage of static geometry into dynamic planes [S2].
*   **Computational Expense:** Evaluating MLPs at every sampled point along a ray is computationally expensive compared to pure explicit methods [S4, unofficial].
*   **Semi-Transparency:** The method struggles to accurately represent semi-transparent objects [S5, unofficial].

## Subtopics

### [TriPlane NeRF](6932-triplane-nerf.md)
TriPlane NeRF is an explicit-implicit scene representation that models a 3D scene using three axis-aligned orthogonal feature planes. It solves the scaling problems of voxel-based representations by maintaining efficiency and expressiveness while allowing for a small decoder network. Unlike Voxel NeRF, which requires large memory for high-resolution grids, TriPlane NeRF keeps the decoder small and uses explicit feature representation, enabling planes to be calculated with gradient-based optimization or produced by CNNs like StyleGAN or diffusion models. It builds on the planar factorization concept of [K-planes](3317-k-planes.md) by restricting the factorization to the three primary coordinate planes ($XY, XZ, YZ$) for static scenes [G].

### [4D Hybrid Planar-Grid Representation](18692-4d-hybrid-planar-grid-representation.md)
The 4D Hybrid Planar-Grid Representation is a neural field method for large-scale dynamic scene reconstruction that combines coarse-resolution multi-planar features with high-resolution hash grids to balance efficiency and accuracy. It addresses the scalability limits of dense 3D grids and the visual artifacts of pure hash grids by decomposing the 4D space into static and dynamic components, leveraging the smoothness of planar factorization for global structure and the precision of hash mapping for fine details. It builds on [K-planes](3317-k-planes.md) by extending planar factorization to 4D and incorporating hash grids, distinguishing itself from [TriPlane NeRF](6932-triplane-nerf.md) by explicitly separating temporal dynamics into dedicated dynamic planes and hash structures for large-scale driving scenarios.

### K-planes MLP Decoder
A hybrid model where k-planes features are decoded by small MLPs, similar to Instant-NGP and DVGO [S2]. Features are decoded by two small MLPs: $g_\sigma$ maps features $\mathbf{f}(\mathbf{q})$ into density $\sigma$ and additional features $\hat{\mathbf{f}}$; $g_{RGB}$ maps $\hat{\mathbf{f}}$ and embedded view direction $\gamma(\mathbf{d})$ into RGB color [S2]. Predicted density and color values are normalized via exponential and sigmoid, respectively [S2].

### Appearance Code Augmentation
An extension to handle scenes with varying appearance (e.g., changing illumination) by adding a global appearance code per frame to disentangle global appearance from scene geometry [S2]. The K-planes model (either the linear decoder or the MLP decoder) is augmented with a learned global appearance code for each frame [S2].

### MK-Planes
An extension of K-Planes from $\binom{d}{2}$ planes to $\binom{d}{2} + \alpha$ planes, where $\alpha$ is the number of interactable objects in dynamic scenes, further compressed to $3 + 3\alpha$ planes (MK-Planes*) by leveraging distinct region occupancy [S6, unofficial].

## Operating characteristics
*   **Time Complexity:** Training is significantly faster than fully implicit NeRFs (e.g., DyNeRF took 1 week on 8 GPUs; K-planes takes 4 hours on 1 GPU for dynamic scenes) [S5, unofficial]. Rendering requires evaluating MLPs (if hybrid) or linear basis (if explicit) at every sample point, which is more expensive than pure rasterization but faster than implicit MLPs per sample due to efficient grid lookup [S4, unofficial].
*   **Memory Complexity:** Achieves ~1000x compression over full 4D grids. A 4D volume represented by K-planes uses ~200 MB, whereas a direct representation requires >300 GB [S2]. Memory scales with $k \times N^2 \times M \times S$ [S2].
*   **Strengths:** White-box, interpretable, handles arbitrary dimensions ($d$), supports multiscale features, efficient compression, fast training [S2].
*   **Limitations:** Struggles with semi-transparent objects [S5, unofficial]. Rendering can be computationally expensive if MLP decoder is used [S4, unofficial].
*   **When to Use:** Static 3D volumes, 3D photo collections with varying appearances, and 4D dynamic videos [S2].
*   **When Not to Use:** Scenes with significant semi-transparent objects [S5, unofficial].

## Background
K-planes was introduced as the first white-box, interpretable model for radiance fields in arbitrary dimensions [S2]. It was developed to address the black-box nature of MLP-based NeRFs and the scalability issues of voxel-based methods [S2]. The method builds on planar factorization concepts, extending tri-plane representations (used in generative models like EG3D [S2]) to arbitrary dimensions and using multiplication instead of addition to enable linear decoding [S2]. It has been used for static 3D volumes, 3D photo collections with varying appearances, and 4D dynamic videos [S2]. Variants like HexPlane also emerged around the same time for dynamic scenes [S1].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] K-Planes: Explicit Radiance Fields in Space, Time, and Appearance, https://doi.org/10.1109/cvpr52729.2023.01201, fetched 2026-10-26
[S3] Dynamic Scene Reconstruction: Recent Advance in Real-time Rendering and Streaming, https://doi.org/10.48550/arXiv.2503.08166, fetched 2026-10-29 (unofficial)
[S4] On the Geometric Accuracy of Implicit and Primitive-based Representations Derived from View Rendering Constraints, https://doi.org/10.48550/arXiv.2509.10241, fetched 2026-10-30 (unofficial)
[S5] CVPR2023で登場したNeRF論文を紹介, https://engineers.ntt.com/entry/2023/09/14/102624, fetched 2026-10-30 (unofficial)
[S6] LiveScene: Language Embedding Interactive Radiance Fields for Physical Scene Rendering and Control, https://doi.org/10.48550/arXiv.2406.16038, fetched 2026-10-29 (unofficial)
