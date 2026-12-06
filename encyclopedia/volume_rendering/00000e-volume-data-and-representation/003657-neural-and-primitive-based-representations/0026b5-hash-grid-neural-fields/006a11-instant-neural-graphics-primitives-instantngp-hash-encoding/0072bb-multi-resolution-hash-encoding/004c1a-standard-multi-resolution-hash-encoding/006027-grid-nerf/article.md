# Grid-NeRF

Also called: Grid-guided NeRF, Grid-guided Neural Radiance Fields (GridNeRF), Two-branch model

## Overview
Grid-NeRF is a two-branch architecture designed to render large-scale urban scenes by combining a compact multi-resolution feature grid with a Neural Radiance Field (NeRF) [S1]. It solves the problem of limited model capacity in pure NeRF methods (which cause blurring) and noisy artifacts in pure feature grid methods when applied to massive scenes [S1]. Unlike its siblings, Grid-NeRF uses the grid to guide NeRF’s sampling and provide geometric priors, while NeRF regularizes the grid through joint optimization [S1].

## How it works
Grid-NeRF employs a unified scene representation consisting of two parallel branches: a **Grid Branch** and a **NeRF Branch**, optimized jointly [S1].

### Inputs and Outputs
*   **Inputs:** 3D coordinates $\mathbf{x} = (x, y, z)$, viewing direction $\mathbf{d}$, and camera parameters.
*   **Outputs:** Volume density $\sigma$ and view-dependent color $\mathbf{c}$ for volume rendering [S1].

### Data Structures

#### 1. Factorized Feature Grid (Grid Branch)
To reduce memory complexity from $O(N^3)$ to $O(N^2)$, the 3D feature grid is factorized into 2D ground feature planes and a shared vertical vector [S1].
*   **2D Ground Feature Planes:** A set of feature planes spanning the $xy$-plane (ground level), capturing essential urban layout semantics [S1].
*   **Shared Z-Axis Vector:** A vertically shared feature vector along the $z$-axis, allowing the model to generalize height information without storing full 3D voxels [S1].

#### 2. NeRF Branch
*   **Lightweight MLP:** A small Multi-Layer Perceptron that maps global coordinates and combined features to density and color [S1].
*   **Positional Encoding:** Standard Fourier feature positional encoding for input coordinates [S1].

### Algorithm Steps

1.  **Pre-training Stage:**
    *   Initialize the scene using only the factorized feature grid [S1].
    *   Optimize the grid features to coarsely capture scene geometry and appearance [S1].

2.  **Guidance Stage (Grid $\rightarrow$ NeRF):**
    *   **Sampling Guidance:** Use the coarse feature grid to guide NeRF’s point sampling. The grid identifies high-density or geometrically significant regions, causing NeRF to concentrate samples around the scene surface rather than uniformly [S1].
    *   **Feature Augmentation:** At each sampled position $\mathbf{x}$, retrieve features from the factorized grid (interpolating from the 2D planes and z-vector). Concatenate these grid features with the positional encoding of $\mathbf{x}$ [S1].

3.  **Joint Learning Stage:**
    *   **NeRF Forward Pass:** Feed the augmented features (positional encoding + grid features) into the lightweight MLP to predict density $\sigma$ and color $\mathbf{c}$ [S1].
    *   **Grid Optimization:** Backpropagate gradients from the NeRF branch’s loss (photometric error) to update the factorized feature grid [S1]. This regularizes the grid, removing noisy artifacts and producing more natural rendering results [S1].
    *   **Iterate:** Alternate or jointly optimize the NeRF MLP weights and the Grid features until convergence [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def get_grid_features(x, y, z, ground_planes, z_vector, grid_resolution):
    """
    Retrieve features from the factorized 3D grid.
    ground_planes: 2D array of features for the xy-plane.
    z_vector: 1D array of features for the z-axis.
    grid_resolution: The resolution of the ground planes (NxN).
    """
    # Normalize coordinates to [0, 1] relative to scene bounds
    # Note: Exact bounds are scene-dependent; assume normalized inputs for simplicity
    u_x = x * grid_resolution
    u_y = y * grid_resolution
    u_z = z * grid_resolution # Used to index z_vector
    
    # Interpolate 2D ground plane features
    # Assuming bilinear interpolation for the ground plane
    ix = math.floor(u_x)
    iy = math.floor(u_y)
    fx = u_x - ix
    fy = u_y - iy
    
    # Get 4 neighbors in ground plane
    p00 = ground_planes[ix % grid_resolution, iy % grid_resolution]
    p10 = ground_planes[(ix + 1) % grid_resolution, iy % grid_resolution]
    p01 = ground_planes[ix % grid_resolution, (iy + 1) % grid_resolution]
    p11 = ground_planes[(ix + 1) % grid_resolution, (iy + 1) % grid_resolution]
    
    # Bilinear interpolation
    w00 = (1 - fx) * (1 - fy)
    w10 = fx * (1 - fy)
    w01 = (1 - fx) * fy
    w11 = fx * fy
    
    ground_feat = w00 * p00 + w10 * p10 + w01 * p01 + w11 * p11
    
    # Retrieve z-axis feature (linear interpolation or direct lookup)
    iz = math.floor(u_z)
    fz = u_z - iz
    z_feat = z_vector[iz % len(z_vector)] # Simplified: direct lookup or linear interp
    
    # Combine features
    # [G] The exact combination method (concatenation vs addition) is not specified, 
    # but concatenation is standard for MLP inputs.
    combined_features = ground_feat + z_feat # [G] Assumed addition or concatenation
    
    return combined_features

def grid_nerf_forward(x, y, z, d, ground_planes, z_vector, mlp_weights, grid_resolution):
    """
    Forward pass for Grid-NeRF.
    """
    # 1. Get Grid Features
    grid_feat = get_grid_features(x, y, z, ground_planes, z_vector, grid_resolution)
    
    # 2. Positional Encoding (Standard NeRF)
    # [G] Placeholder for standard Fourier feature mapping function
    pos_enc = positional_encoding(x, y, z)
    
    # 3. Combine Features
    # [G] Concatenate positional encoding and grid features
    input_features = pos_enc + grid_feat # [G] Assumed addition or concatenation
    
    # 4. MLP Forward Pass
    # [G] Placeholder for MLP forward pass with given weights
    sigma, color = mlp_forward(input_features, d, mlp_weights)
    
    return sigma, color

def train_grid_nerf(scene_data, initial_ground_planes, initial_z_vector, mlp_weights):
    """
    Joint training loop for Grid-NeRF.
    """
    optimizer_grid = Optimizer(initial_ground_planes, initial_z_vector)
    optimizer_mlp = Optimizer(mlp_weights)
    
    for epoch in range(num_epochs):
        for ray in scene_data.rays:
            # Sample points along ray guided by grid density
            # [G] Specific sampling strategy (e.g., uniform vs. importance) guided by grid
            points = sample_points_along_ray(ray, grid_density_estimator)
            
            sigmas = []
            colors = []
            
            for p in points:
                sigma, color = grid_nerf_forward(
                    p.x, p.y, p.z, 
                    ray.direction, 
                    initial_ground_planes, 
                    initial_z_vector, 
                    mlp_weights, 
                    grid_resolution
                )
                sigmas.append(sigma)
                colors.append(color)
            
            # Volume Rendering
            rendered_color = volume_render(points, sigmas, colors, ray.background_color)
            
            # Loss Calculation
            loss = mse_loss(rendered_color, ray.gt_color)
            
            # Backpropagation
            # Gradients flow to both MLP and Grid
            loss.backward()
            
        optimizer_grid.step()
        optimizer_mlp.step()
        optimizer_grid.zero_grad()
        optimizer_mlp.zero_grad()
```

### Parameters
*   **Grid Resolution:** Determines the size of the 2D ground planes. Higher resolution captures more detail but increases memory [S1].
*   **MLP Size:** "Light-weight" or "small" MLP. Exact layer sizes are not specified, but it is significantly smaller than standard NeRF MLPs due to the prior provided by the grid [S1].
*   **Sampling Strategy:** Guided by the coarse feature grid to concentrate around surfaces [S1].

### Edge Cases and Pitfalls
*   **Large Scale:** Standard NeRF underfits; pure grids produce noise. Grid-NeRF mitigates both [S1].
*   **Memory:** The factorization reduces memory from $O(N^3)$ to $O(N^2)$, making large scenes feasible [S1].

## Subtopics

### Factorized Feature Grid
A compact representation of 3D space using 2D ground planes and a shared z-axis vector, reducing memory complexity [S1].

### Guided Sampling
Using the coarse grid to direct NeRF sampling towards geometrically relevant regions, improving efficiency [S1].

### Joint Optimization
Simultaneously updating the grid and NeRF MLP to regularize the grid and refine details [S1].

## Operating characteristics
*   **Memory Complexity:** Reduced from $O(N^3)$ to $O(N^2)$ due to the factorization of the 3D feature grid into 2D ground planes and a shared z-axis vector [S1].
*   **Performance:** On a large urban scene (2.7 km², 5k drone images), Grid-NeRF achieves a PSNR of 24.893 (Grid branch & NeRF branch) and 24.970, compared to NeRF-based PSNR of 20.508 and Feature Grid-based PSNR of 21.511 [S1].
*   **Strengths:** Photorealistic novel view renderings with fine details on large-scale scenes; avoids blurring (NeRF weakness) and noisy artifacts (Grid weakness) [S1].
*   **Limitations:** Requires joint optimization of two branches, potentially increasing training complexity; rendering speed depends on the branch used (Grid is faster, NeRF is slower but smoother) [S1].
*   **When to Use:** Large urban scene reconstruction (e.g., >2.7 km²) where standard NeRF fails due to capacity limits and pure grids fail due to noise [S1].

## Background
Grid-NeRF was proposed by researchers from CUHK, Max Planck Institute for Informatics, Zhejiang University, and Adobe Research [S1]. It was published in CVPR 2023 [S1]. The method addresses the limitations of purely MLP-based NeRFs (underfitting on large scenes) and feature grid-based methods (noisy artifacts on large scenes) by combining them into a two-branch model [S1].

## Sources
[S1] Grid-guided Neural Radiance Fields for Large Urban Scenes, https://doi.org/10.1109/cvpr52729.2023.00802, fetched 2026-10-26
[S2] NeRF的基础及后续扩展, https://pengsida.net/files/NeRF_Tutorial.pdf, fetched 2026-10-30 (unofficial)
