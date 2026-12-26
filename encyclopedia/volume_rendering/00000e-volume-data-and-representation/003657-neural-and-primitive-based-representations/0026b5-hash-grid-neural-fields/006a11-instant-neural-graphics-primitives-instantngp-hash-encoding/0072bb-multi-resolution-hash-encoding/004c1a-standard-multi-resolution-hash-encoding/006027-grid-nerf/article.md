# Grid-NeRF

Also called: Grid-guided NeRF, Grid-guided Neural Radiance Fields (GridNeRF), Two-branch model

## Overview
Grid-NeRF is a two-branch architecture for large-scale urban scene rendering that integrates grid-based and NeRF-based approaches under a joint learning scheme [S1]. It uses a compact factorized feature grid to coarsely capture the scene and complements it with a NeRF branch for high-frequency details [S1]. Unlike pure NeRF methods which suffer from underfitting and blurred renderings on large-scale scenes due to limited model capacity, or pure feature grid methods which display noisy artifacts, Grid-NeRF achieves photorealistic novel view renderings by leveraging the global continuity of NeRF and the explicit local representation of grids [S1].

## How it works
Grid-NeRF operates in two stages: a pre-training stage and a joint learning stage [S1]. The method builds on a factorized 3D feature grid representation rather than a standard 3D voxel grid [S1].

### Inputs and Outputs
*   **Inputs:** Camera poses, intrinsics, and a set of input images covering a large urban scene (e.g., $>2.7 \text{km}^2$) [S1].
*   **Outputs:** Volume density $\sigma$ and view-dependent color $\mathbf{c}$ for any 3D point $\mathbf{x}$ and viewing direction $\mathbf{d}$ [S1].

### Data Structures

#### 1. Factorized Feature Grid (Grid Branch)
To reduce memory complexity from $O(N^3)$ to $O(N^2)$, the 3D feature grid is factorized into 2D ground feature planes and a vertically shared feature vector [S1].
*   **Ground Feature Planes:** A set of 2D grids spanning the $xy$-plane (ground level) [S1]. Let the resolution be $H \times W$. Each cell stores a feature vector $\mathbf{f}_{xy} \in \mathbb{R}^{C_{grid}}$ [S1].
*   **Vertical Feature Vector:** A 1D vector $\mathbf{f}_z \in \mathbb{R}^{C_{grid}}$ shared across the $z$-axis [S1].
*   **Memory Complexity:** Reduced from $O(N^3)$ to $O(N^2)$ due to the factorization [S1].

#### 2. NeRF Branch (MLP)
*   **Coordinate Encoding:** Uses Fourier features (positional encoding) for global coordinates $\mathbf{x}$ [S1].
*   **Direction Encoding:** Uses Fourier features (positional encoding) for viewing direction $\mathbf{d}$ [S1].
*   **MLP:** A lightweight Multi-Layer Perceptron that takes the concatenated coordinate encodings, direction encodings, and grid features as input to predict density and color [S1].

### Algorithm Steps

#### Stage 1: Pre-training (Grid Branch)
1.  **Initialize:** Initialize the 2D ground feature planes and the vertical feature vector [S1].
2.  **Optimize Grid:** Optimize the feature grid parameters using stochastic gradient descent to minimize the reconstruction error of the input images [S1]. This stage coarsely captures scene geometry and appearance [S1].
    *   *Note:* The grid is pre-trained independently, then jointly optimized with the NeRF branch in the second stage [S1].

#### Stage 2: Joint Learning (Two-Branch Model)
The model consists of two branches that are optimized jointly [S1].

**Branch 1: Grid Branch (Fast Rendering)**
1.  **Query Grid:** For a 3D point $\mathbf{x} = (x, y, z)$, retrieve the ground feature $\mathbf{f}_{xy}$ from the 2D plane at $(x, y)$ and the vertical feature $\mathbf{f}_z$ [S1].
2.  **Combine:** Combine the ground feature $\mathbf{f}_{xy}$ and the vertically shared feature $\mathbf{f}_z$ to form the grid feature $\mathbf{F}_{grid}$ [S1].
3.  **Decode:** Pass $\mathbf{F}_{grid}$ through a small MLP to predict density $\sigma$ and color $\mathbf{c}$ [S1].

**Branch 2: NeRF Branch (High-Fidelity Rendering)**
1.  **Coordinate & Direction Encoding:** Encode the 3D coordinate $\mathbf{x}$ and viewing direction $\mathbf{d}$ using Fourier features (positional encoding) [S1].
2.  **Guidance Step 1 (Sampling):** Use the coarse feature grid from Stage 1 to guide the point sampling strategy [S1]. The grid provides a coarse occupancy or density estimate, allowing the NeRF branch to concentrate sampling around the scene surface, reducing the search space [S1].
3.  **Guidance Step 2 (Feature Injection):** Supply the NeRF's positional encodings with extra features from the grid [S1]. Specifically, the grid feature $\mathbf{F}_{grid}$ (retrieved at $\mathbf{x}$) is concatenated with the coordinate and direction encodings [S1].
4.  **Decode:** Pass the concatenated features $[\mathbf{F}_{coord}; \mathbf{F}_{grid}; \mathbf{F}_{dir}]$ through the lightweight MLP to predict $\sigma$ and $\mathbf{c}$ [S1].

**Joint Optimization:**
1.  **Loss:** Compute the photometric loss between rendered images and ground truth images for both branches [S1].
2.  **Update:** Optimize the parameters of the feature grid, the MLP weights simultaneously using gradients from the combined loss [S1]. This regularizes the grid, producing more accurate and natural rendering results [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def fourier_encoding(x, num_freqs=6):
    """Standard positional/Fourier encoding [G]."""
    scales = [2 ** i for i in range(num_freqs)]
    features = []
    for scale in scales:
        features.append(math.sin(x * scale))
        features.append(math.cos(x * scale))
    return features

def bilinear_interpolate(grid_2d, u, v):
    """Bilinear interpolation on a 2D feature grid [G]."""
    x0 = math.floor(u)
    y0 = math.floor(v)
    x1 = x0 + 1
    y1 = y0 + 1
    # Clamp to bounds
    x0 = max(0, min(x0, grid_2d.shape[1] - 1))
    y0 = max(0, min(y0, grid_2d.shape[0] - 1))
    x1 = max(0, min(x1, grid_2d.shape[1] - 1))
    y1 = max(0, min(y1, grid_2d.shape[0] - 1))
    fx = u - x0
    fy = v - y0
    f00 = grid_2d[y0, x0]
    f10 = grid_2d[y0, x1]
    f01 = grid_2d[y1, x0]
    f11 = grid_2d[y1, x1]
    top = f00 * (1 - fx) + f10 * fx
    bottom = f01 * (1 - fx) + f11 * fx
    return top * (1 - fy) + bottom * fy

def query_factorized_grid(x, y, z, ground_planes, vertical_vector, grid_res):
    """Retrieves feature from the factorized 2D ground plane grid [S1]."""
    # Assume x, y are normalized to [0, 1] before scaling [G]
    u = x * grid_res
    v = y * grid_res
    f_xy = bilinear_interpolate(ground_planes, u, v)
    # Combine with vertical vector (element-wise addition) [G]
    f_grid = [a + b for a, b in zip(f_xy, vertical_vector)]
    return f_grid

def mlp_forward(features, weights, biases):
    """Simple 2-layer MLP forward pass [G]."""
    # weights[0]: [in_dim, hidden_dim], biases[0]: [hidden_dim]
    # weights[1]: [hidden_dim, out_dim], biases[1]: [out_dim]
    hidden = [max(0.0, sum(f * w for f, w in zip(features, weights[0][i])) + biases[0][i]) for i in range(len(biases[0]))]
    output = [sum(h * w for h, w in zip(hidden, weights[1][i])) + biases[1][i] for i in range(len(biases[1]))]
    return output

def grid_nerf_forward(x, y, z, dx, dy, dz, 
                      ground_planes, vertical_vector, grid_res, 
                      mlp_weights, mlp_biases):
    """Forward pass for Grid-NeRF [S1]."""
    # 1. Grid Branch Feature
    f_grid = query_factorized_grid(x, y, z, ground_planes, vertical_vector, grid_res)
    
    # 2. Coordinate & Direction Encoding (Fourier features)
    f_coord = fourier_encoding(x) + fourier_encoding(y) + fourier_encoding(z)
    f_dir = fourier_encoding(dx) + fourier_encoding(dy) + fourier_encoding(dz)
    
    # 3. Concatenate Features
    combined = f_coord + f_grid + f_dir
    
    # 4. MLP Decode
    return mlp_forward(combined, mlp_weights, mlp_biases)

def render_ray(origin, direction, t_min, t_max, num_samples, 
               ground_planes, vertical_vector, grid_res, 
               mlp_weights, mlp_biases):
    """Renders a single ray using volumetric rendering [G]."""
    t_vals = [t_min + i * (t_max - t_min) / (num_samples - 1) for i in range(num_samples)]
    points = [(origin[0] + t * direction[0], origin[1] + t * direction[1], origin[2] + t * direction[2]) for t in t_vals]
    
    densities = []
    colors = []
    for pt in points:
        sigma, c = grid_nerf_forward(pt[0], pt[1], pt[2], 
                                     direction[0], direction[1], direction[2],
                                     ground_planes, vertical_vector, grid_res,
                                     mlp_weights, mlp_biases)
        densities.append(sigma)
        colors.append(c)
        
    # Volumetric rendering equation
    alphas = [1 - math.exp(-d * (t_max - t_min) / num_samples) for d in densities]
    weights = []
    transmittance = 1.0
    for i, a in enumerate(alphas):
        weights.append(transmittance * a)
        transmittance *= (1 - a)
    color = [sum(w * c[i] for w, c in zip(weights, colors)) for i in range(len(colors[0]))]
    return color
```

### Parameters
*   **Grid Resolution ($H, W$):** Determines the resolution of the 2D ground planes [S1].
*   **Feature Dimension ($C_{grid}$):** Dimension of the feature vectors in the grid planes and vertical vector [S1].
*   **Fourier Frequencies ($K$):** Number of frequency bands for positional encoding [G].
*   **MLP Architecture:** Lightweight network mapping concatenated features to density and color [S1].

### Edge Cases and Pitfalls
*   **Large Scale Memory:** While factorization reduces memory to $O(N^2)$, extremely large scenes may still require careful management of the ground plane resolution [S1].
*   **Vertical Ambiguity:** The factorization assumes vertical features are shared. If the scene has significant vertical variation not captured by the ground plane, accuracy may suffer [S1].
*   **Sampling Efficiency:** The guidance step relies on the quality of the pre-trained grid to effectively concentrate sampling around the scene surface [S1].

## Operating characteristics
*   **Memory Complexity:** Reduced from $O(N^3)$ to $O(N^2)$ due to the factorization of the 3D feature grid into 2D ground planes and a shared z-axis vector [S1].
*   **Performance:** On a large urban scene ($2.7 \text{km}^2$, 5k drone images), Grid-NeRF achieves a PSNR of 24.893 (Grid branch & NeRF branch) and 24.970, compared to NeRF-based PSNR of 20.508 and Feature Grid-based PSNR of 21.511 [S1].
*   **Strengths:** Photorealistic novel view renderings with fine details on large-scale scenes; faster rendering speed with the grid branch alone; natural rendering results without noisy artifacts [S1].
*   **Limitations:** Slower rendering speed with the NeRF branch compared to the grid branch; requires joint optimization which may be complex to implement [S1].
*   **When to use:** Large urban scene reconstruction and rendering where high fidelity and large scale are required [S1].
*   **When not to use:** Small-scale scenes where standard NeRF or simpler grid methods are sufficient [S1].

## Background
Grid-NeRF was proposed in 2023 by researchers from CUHK, MPI Informatics, Zhejiang University, and Adobe Research [S1]. It addresses the limitations of purely MLP-based NeRF methods (underfitting, blurred renderings) and feature grid-based methods (noisy artifacts) on large-scale urban scenes [S1]. The method builds on the idea of using a compact multi-resolution ground feature plane to coarsely capture the scene and complementing it with a NeRF branch for high-frequency details [S1]. It is used for large urban scene rendering, specifically scenes spanning over $2.7 \text{km}^2$ ground areas captured by over 5k drone images [S1].

## Sources
[S1] Grid-guided Neural Radiance Fields for Large Urban Scenes, https://doi.org/10.1109/cvpr52729.2023.00802, fetched 2026-10-26
[S2] NeRF的基础及后续扩展, https://pengsida.net/files/NeRF_Tutorial.pdf, fetched 2026-10-30 (unofficial)
