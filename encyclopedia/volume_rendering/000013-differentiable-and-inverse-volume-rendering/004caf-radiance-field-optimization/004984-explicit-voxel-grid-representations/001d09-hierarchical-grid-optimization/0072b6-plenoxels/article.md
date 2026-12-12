# Plenoxels

Also called: Radiance Fields without Neural Networks, Yu et al. 2022, plenoptic voxels

## Overview
Plenoxels is an explicit voxel-based radiance field representation that replaces the multilayer perceptron (MLP) used in NeRF with a sparse 3D grid storing volumetric density and spherical harmonic (SH) coefficients for direction-dependent color [S1, S2, S6]. It solves the problem of slow training and inference in neural radiance fields by enabling direct data access and analytical evaluation, achieving reconstruction quality comparable to NeRF++ and JaxNeRF while reducing training time by two orders of magnitude [S1, S2][S19, unofficial]. It sets itself apart from sibling methods like [PlenOctree Optimization](1291-plenoctree-optimization.md) by using a regular grid with trilinear interpolation rather than a hierarchical tree structure, and from [Sparse Voxel Grid Optimization](2568-sparse-voxel-grid-optimization.md) by strictly avoiding any neural network decoding, relying solely on SH evaluation [S1, S3][S16, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $N$ input images with known camera poses (intrinsics and extrinsics). Optional: a depth prior from a foundation model (e.g., VGGT) for pre-pruning [S3].
*   **Outputs:** A rendered image for a novel viewpoint, and optimized voxel grid parameters (density and SH coefficients).

**Data Structures:**
The scene is represented by two sparse voxel grids: $V^D$ for density and $V^{SH}$ for color [S3].
*   **Grid Layout:** A 3D array of voxels. Each occupied voxel stores:
    *   One scalar density value $\sigma$ [S2][S15, unofficial].
    *   Spherical Harmonic coefficients for RGB. For degree $L=2$, there are 9 coefficients per channel (R, G, B), totaling 27 coefficients per voxel [S17, unofficial].
    *   Total storage per voxel: 28 floats (1 density + 27 SH) [S2][S15, unofficial].
*   **Sparsity:** The grid is sparse; only occupied voxels are stored in a data array, indexed by a dense 3D index array or hash map [S17, unofficial].
*   **Coordinate System:** The grid is typically defined in normalized device coordinates or a bounded bounding box (e.g., $[-1, 1]^3$) [S15, S17, unofficial].

**Numbered Steps:**

1.  **Initialization:** Initialize the voxel grid $V^D$ and $V^{SH}$ at a base resolution (e.g., $128^3$ for synthetic scenes, $512 \times 512 \times 128$ for LLFF) [S8]. If a depth prior is available, use it to prune empty voxels before training [S3].
2.  **Ray Generation:** For each pixel in the target image, generate a camera ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$, where $\mathbf{o}$ is the camera origin and $\mathbf{d}$ is the normalized direction vector [S15, unofficial].
3.  **Ray Marching:** Sample points along the ray within the grid bounds. For each sample point $\mathbf{x}_i$:
    *   **Density Sampling:** Retrieve density $\sigma(\mathbf{x}_i)$ by trilinearly interpolating the 8 neighboring voxels in $V^D$, followed by a ReLU activation to ensure non-negativity [S3]:
        $$ \sigma(\mathbf{x}) = \text{ReLU}(\text{interp}(\mathbf{x}, V^D)) $$
    *   **Color Sampling:** Retrieve SH coefficients $\mathbf{k}(\mathbf{x}_i)$ by trilinearly interpolating the 8 neighboring voxels in $V^{SH}$ [S3]. Compute the color $\mathbf{c}_i$ by evaluating the SH basis functions $\mathbf{Y}$ at the view direction $\mathbf{d}$ and applying a sigmoid activation [S8, S12]:
        $$ \mathbf{c}(\mathbf{d}; \mathbf{k}(\mathbf{x})) = \text{Sigmoid}\left( \sum_{\ell=0}^{\ell_{\max}} \sum_{m=-\ell}^{\ell} k_{\ell}^m(\mathbf{x}) Y_{\ell}^m(\mathbf{d}) \right) $$
        where $\text{Sigmoid}(x) = (1 + \exp(-x))^{-1}$ [S8].
4.  **Volume Rendering:** Accumulate color using the standard volume rendering equation [S4][S17, unofficial]:
    $$ \hat{C}(\mathbf{r}) = \sum_{i=1}^{N} T_i (1 - \exp(-\sigma_i \delta_i)) \mathbf{c}_i $$
    where $T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right)$ is the transmittance, $\delta_i$ is the distance between samples, $\sigma_i$ is the density, and $\mathbf{c}_i$ is the color at sample $i$.
5.  **Loss Computation:** Compute the Mean Squared Error (MSE) loss between the rendered color $\hat{C}(\mathbf{r})$ and the ground truth image color $C(\mathbf{r})$ [S3]:
    $$ \mathcal{L}_{\text{MSE}} = \frac{1}{|\mathcal{R}|} \sum_{\mathbf{r} \in \mathcal{R}} \| C(\mathbf{r}) - \hat{C}(\mathbf{r}) \|_2^2 $$
6.  **Regularization:** Apply Total Variation (TV) loss to both density and SH grids to smooth geometry and appearance [S3, S7]:
    $$ \mathcal{L}_{\text{TV}}(V^D) = \frac{1}{|V|} \sum_{\mathbf{v} \in V} \sqrt{\Delta_x^2(\mathbf{v}) + \Delta_y^2(\mathbf{v}) + \Delta_z^2(\mathbf{v})} $$
    $$ \mathcal{L}_{\text{TV}}(V^{SH}) = \frac{1}{|V|} \sum_{\mathbf{v} \in V} \sum_{d \in [D]} \sqrt{\Delta_x^2(\mathbf{v}, d) + \Delta_y^2(\mathbf{v}, d) + \Delta_z^2(\mathbf{v}, d)} $$
    where $\Delta_x(\mathbf{v})$ is the difference between voxel $\mathbf{v}$ and its neighbor in the x-direction [S3].
7.  **Optimization:** Update voxel parameters using gradient descent (e.g., Adam) [S17, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def evaluate_sh(direction, coeffs):
    """
    Evaluate Spherical Harmonics of degree 2 for a given direction.
    direction: (3,) array [x, y, z]
    coeffs: (27,) array [k_r0, k_r1, ..., k_b2]
    Returns: (3,) array [R, G, B]
    """
    x, y, z = direction
    # Pre-compute SH basis functions for degree 2
    # Y0
    y0 = 0.28209479177387814
    # Y1
    y1z = z * 0.488602511902919923
    # Y2
    y2z2 = z**2 * 0.94617469575756008 - 0.315391565252520045
    y2x = -0.488602511902919978 * x
    y2y = -0.488602511902919978 * y
    y2xz = -1.09254843059207896 * z * x
    y2yz = -1.09254843059207896 * z * y
    y2x2y2 = 0.546274215296039478 * (x**2 - y**2)
    y2xy = 0.546274215296039478 * (2 * x * y)
    
    basis = np.array([
        y0, y1z, y2x, y2y, y2z2, y2xz, y2yz, y2x2y2, y2xy
    ])
    
    # Reshape coeffs to (3 channels, 9 coefficients)
    coeffs_ch = coeffs.reshape(3, 9)
    
    # Dot product for each channel
    rgb = np.dot(coeffs_ch, basis)
    
    # Apply Sigmoid
    rgb = 1.0 / (1.0 + np.exp(-rgb))
    return rgb

def trilinear_interpolate(grid, pos, grid_size, bounds_min, bounds_max):
    """
    Trilinear interpolation of a 3D grid.
    grid: flattened array of voxel values
    pos: (3,) continuous position in world space
    grid_size: (3,) integer dimensions of the grid
    bounds_min: (3,) min world coordinate
    bounds_max: (3,) max world coordinate
    """
    # Map world pos to grid coordinates [0, grid_size-1]
    # Assuming bounds map to [0, grid_size-1]
    norm_pos = (pos - bounds_min) / (bounds_max - bounds_min) * (grid_size - 1)
    
    # Clamp to valid range
    norm_pos = np.clip(norm_pos, 0, grid_size - 1 - 1e-6)
    
    # Get integer coordinates
    ix = np.floor(norm_pos[0]).astype(int)
    iy = np.floor(norm_pos[1]).astype(int)
    iz = np.floor(norm_pos[2]).astype(int)
    
    # Fractional offsets
    fx = norm_pos[0] - ix
    fy = norm_pos[1] - iy
    fz = norm_pos[2] - iz
    
    # Indices of 8 neighbors
    # c000 is (ix, iy, iz), c111 is (ix+1, iy+1, iz+1)
    # Assuming grid is flattened in Z, Y, X order or similar standard layout
    # Here we assume a helper to get value at (x,y,z)
    def get_val(x, y, z):
        # Handle boundary checks if necessary, assuming padding or clamping
        x = np.clip(x, 0, grid_size[0]-1)
        y = np.clip(y, 0, grid_size[1]-1)
        z = np.clip(z, 0, grid_size[2]-1)
        # Index calculation depends on memory layout. 
        # Standard row-major: idx = x + y*W + z*W*H
        # Note: The prompt notes imply a specific layout, but standard trilinear is generic.
        # We assume a function `grid_get` handles the sparse lookup or dense indexing.
        return grid_get(x, y, z)

    v000 = get_val(ix, iy, iz)
    v100 = get_val(ix+1, iy, iz)
    v010 = get_val(ix, iy+1, iz)
    v110 = get_val(ix+1, iy+1, iz)
    v001 = get_val(ix, iy, iz+1)
    v101 = get_val(ix+1, iy, iz+1)
    v011 = get_val(ix, iy+1, iz+1)
    v111 = get_val(ix+1, iy+1, iz+1)
    
    # Interpolate X
    c00 = v000 * (1-fx) + v100 * fx
    c10 = v010 * (1-fx) + v110 * fx
    c01 = v001 * (1-fx) + v101 * fx
    c11 = v011 * (1-fx) + v111 * fx
    
    # Interpolate Y
    c0 = c00 * (1-fy) + c10 * fy
    c1 = c01 * (1-fy) + c11 * fy
    
    # Interpolate Z
    return c0 * (1-fz) + c1 * fz

def render_ray(ray_origin, ray_direction, grid_density, grid_sh, grid_size, bounds, num_samples):
    """
    Render a single ray using Plenoxels.
    """
    # Calculate tmin, tmax for ray-box intersection
    # ... (standard slab method) ...
    t_min, t_max = ray_box_intersection(ray_origin, ray_direction, bounds)
    
    if t_max < t_min:
        return np.array([0.0, 0.0, 0.0]), 0.0
        
    t_vals = np.linspace(t_min, t_max, num_samples + 1)
    # Add a small epsilon to avoid sampling exactly at boundaries if needed
    t_vals = t_vals[:-1] # Sample points
    
    # Sample positions
    positions = ray_origin + ray_direction * t_vals.reshape(-1, 1)
    
    # Sample densities and colors
    densities = np.zeros(num_samples)
    colors = np.zeros((num_samples, 3))
    
    for i in range(num_samples):
        pos = positions[i]
        # Interpolate density
        densities[i] = np.maximum(0, trilinear_interpolate(grid_density, pos, grid_size, bounds, bounds))
        
        # Interpolate SH coefficients
        sh_coeffs = trilinear_interpolate(grid_sh, pos, grid_size, bounds, bounds)
        # Evaluate SH
        colors[i] = evaluate_sh(ray_direction, sh_coeffs)
        
    # Volume Rendering
    # Compute delta distances
    deltas = np.diff(t_vals)
    deltas = np.append(deltas, 1e10) # Last sample extends to infinity
    
    # Compute transmittance
    # alpha = 1 - exp(-sigma * delta)
    alphas = 1 - np.exp(-densities * deltas)
    
    # T_i = exp(-sum_{j=1}^{i-1} sigma_j * delta_j)
    # Cumulative product of (1 - alpha)
    transmittances = np.ones(num_samples)
    for i in range(1, num_samples):
        transmittances[i] = transmittances[i-1] * (1 - alphas[i-1])
        
    # Weight = T_i * alpha_i
    weights = transmittances * alphas
    
    # Color = sum(Weight_i * Color_i)
    final_color = np.sum(weights[:, np.newaxis] * colors, axis=0)
    
    # Alpha = sum(Weight_i)
    final_alpha = np.sum(weights)
    
    return final_color, final_alpha

def train_plenoxels(images, poses, grid_size, bounds, num_epochs, lr):
    """
    Main training loop.
    """
    # Initialize grids
    grid_density = np.zeros(np.prod(grid_size))
    grid_sh = np.zeros(np.prod(grid_size) * 27) # 27 coeffs per voxel
    
    # Optional: Pre-pruning with depth prior
    # ...
    
    for epoch in range(num_epochs):
        total_loss = 0
        for img, pose in zip(images, poses):
            # Generate rays for this image
            rays = generate_rays(img.shape, pose)
            
            rendered_colors = []
            for ray in rays:
                color, _ = render_ray(ray.origin, ray.direction, grid_density, grid_sh, grid_size, bounds, 100)
                rendered_colors.append(color)
            
            rendered_image = np.array(rendered_colors).reshape(img.shape)
            
            # Compute Loss
            loss = np.mean((rendered_image - img)**2)
            
            # Compute gradients and update grids
            # ... (Backpropagation through trilinear interpolation and SH evaluation) ...
            
            total_loss += loss
            
        print(f"Epoch {epoch}, Loss: {total_loss}")
```

**Parameters:**
*   **Grid Resolution:** $128 \times 128 \times 128$ for NeRF-Synthetic and TanksAndTemple; $512 \times 512 \times 128$ for LLFF [S8].
*   **SH Degree:** 2 (9 coefficients per channel) [S17, unofficial].
*   **Ray Marching Steps:** 100 samples per ray [S15, unofficial].
*   **Training Time:** ~10-11 minutes on a single GPU for bounded scenes [S9][S17, unofficial].

**Edge Cases and Pitfalls:**
*   **Memory Usage:** Memory scales cubically with resolution. High-resolution details require dense grids, leading to large memory footprints, making it unworkable for very large-scale or unbounded scenes without sparsity optimizations [S6, S8, S10].
*   **Overfitting:** Can suffer from overfitting to training views, especially with sparse inputs. Near-camera floaters can occur due to gradient imbalance [S3, S9].
*   **Clamping:** Color accumulation uses clamping (e.g., `fmaxf(color + 0.5, 0)`) which affects gradient computation [S13, unofficial].
*   **Bank Conflicts:** In GPU implementations, accessing SH coefficients can cause bank conflicts if not carefully managed [S13, unofficial].

## Subtopics

### [Plenoxels Optimization Configuration](929-plenoxels-optimization-configuration.md)
This method defines the hyperparameter configuration and training protocol for optimizing the voxel opacity ($\sigma$) and spherical harmonic (SH) coefficients in Plenoxels. It solves the problem of selecting appropriate gradient-based optimizers and learning rate schedules to maximize reconstruction quality (PSNR, SSIM) while maintaining robustness. It sets itself apart from sibling methods like [Coarse-to-Fine Optimization with Pruning](1153-coarse-to-fine-optimization-with-pruning.md) by focusing on the specific numerical stability of optimizing explicit grid parameters without hierarchical pruning during the initial phase, and differs from [HDR-Plenoxels](12123-hdr-plenoxels.md) by targeting standard dynamic range scenes.

### [Coarse-to-Fine Optimization with Pruning](1153-coarse-to-fine-optimization-with-pruning.md)
Coarse-to-Fine Optimization with Pruning is a hierarchical training strategy for explicit voxel-based radiance field representations that achieves high-resolution results by iteratively refining a voxel grid while removing empty space. It solves the memory and optimization difficulty of training large, dense voxel grids by starting with a coarse grid, pruning unoccupied voxels, and subdividing the remaining structure. It distinguishes itself from static grid methods by dynamically adapting the grid topology and from neural implicit methods by maintaining an explicit, cache-friendly data structure.

### [HDR-Plenoxels](12123-hdr-plenoxels.md)
HDR-Plenoxels is a voxel-based volume rendering method that reconstructs 3D High Dynamic Range (HDR) radiance fields, scene geometry, and varying camera settings from multi-view Low Dynamic Range (LDR) images. It extends Plenoxels by introducing a differentiable tone-mapping module that models the in-camera imaging pipeline (ISP), including white balance and Camera Response Functions (CRF), allowing for self-calibration and controllable rendering. Unlike NeRF, which uses implicit neural networks, HDR-Plenoxels uses explicit sparse voxel grids with spherical harmonics, achieving rendering speeds two orders of magnitude faster than NeRF.

### Plenoxels Inference Acceleration
This variant accelerates inference by applying standard early termination on ray marching, stopping when accumulated transmittance is lower than 1% [S21]. It accesses SH coefficients using a data pointer to the first dimension and a fixed stride to prefetch memory addresses for the rest of the dimensions, speeding up the trilinear interpolation kernel [S21]. The sampling step is doubled to decrease overall sample points [S21]. SH coefficients and density information are stored in a sparse 3D array with a full-scale mask, with SH coefficients of each point stored in contiguous memory space [S21]. Unlike the original Plenoxels which uses one CUDA warp (32 threads) per ray with each thread processing one SH coefficient dimension for memory coalescing, this method simplifies to launching one kernel per ray, as the original coalescing incurred large computational cost exceeding its benefits [S21].

## Operating characteristics
*   **Time Complexity:** Training is significantly faster than NeRF, typically taking minutes (e.g., 10-11 minutes) compared to hours or days [S9][S17, S19, unofficial]. Rendering speed is also high, achieving real-time or near real-time performance (e.g., 15 fps) on unoptimized implementations [S17, unofficial].
*   **Memory Complexity:** Memory usage scales with the volume of the grid ($O(N^3)$). For a $128^3$ grid, memory usage is manageable (~2.85 GB for some configurations [S10]), but for higher resolutions or larger scenes, it becomes prohibitive [S6, S8].
*   **Performance:** On Intel Core i7-7700HQ and GTX 1060 at 1024x768 resolution, single-threaded CPU rendering took ~7.8s, while OpenMP (4 threads) took ~1.4s [S15, unofficial].
*   **Strengths:** Extremely fast training and rendering; no neural network inference overhead; simple data structure; good quality for bounded scenes [S1, S2][S16, unofficial].
*   **Limitations:** High memory consumption for high-resolution scenes; struggles with unbounded or very large-scale scenes; sensitive to sparse views without regularization [S6, S8, S9].
*   **When to Use:** Suitable for bounded scenes with moderate resolution requirements where training speed is critical [S1][S17, unofficial].
*   **When Not to Use:** Unsuitable for large-scale, unbounded scenes or applications with strict memory constraints requiring very high resolution [S6, S8].

## Background
Plenoxels was introduced by Fridovich-Keil, Yu, and colleagues at UC Berkeley in 2022 [S19, unofficial]. It was published as "Plenoxels: Radiance Fields without Neural Networks" at CVPR 2022 [S17, unofficial]. The method demonstrated that the primary contribution of NeRF models is the volumetric rendering of new views given point-wise densities and color, rather than the MLPs themselves [S1]. It builds on the idea of explicit voxel representations, similar to TensoRF but without tensor decomposition or MLP decoding [S1][S5, unofficial]. It has been validated on synthetic and real-world scenes, specifically the Blender and LLFF datasets in a 4-view setting [S1][S19, unofficial].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] RGB-D Mapping and Tracking in a Plenoxel Radiance Field, https://doi.org/10.1109/wacv57701.2024.00331, fetched 2026-10-26
[S3] F2Plenoxels: fast voxel radiance fields without neural networks for few-shot view synthesis, https://doi.org/10.1007/s44443-026-00491-2, fetched 2026-10-26
[S4] PeRFception: Perception using Radiance Fields, https://doi.org/10.48550/arxiv.2208.11537, fetched 2026-10-26
[S5] Factor Fields: A Unified Framework for Neural Fields and Beyond, https://doi.org/10.48550/arxiv.2302.01226, fetched 2026-10-26 (unofficial)
[S6] Optimization of 3D Gaussian Splatting for Accurate Image Reconstruction, https://doi.org/10.59232/dst-v4i2p101, fetched 2026-10-26
[S7] NeRF-QA: Neural Radiance Fields Quality Assessment Database, https://doi.org/10.1109/qomex58391.2023.10178625, fetched 2026-10-26
[S8] One Is All: Bridging the Gap between Neural Radiance Fields Architectures with Progressive Volume Distillation, https://doi.org/10.1609/aaai.v37i1.25135, fetched 2026-10-26
[S9] ScanNeRF: a Scalable Benchmark for Neural Radiance Fields, https://doi.org/10.1109/wacv56688.2023.00088, fetched 2026-10-26
[S10] ADVANCEMENTS IN RADIANCE FIELD TECHNIQUES FOR VOLUMETRIC VIDEO GENERATION: A TECHNICAL OVERVIEW, https://hal.science/hal-05049100v1, fetched 2026-10-26
[S11] Review of Key Technologies and Application Scenarios of Neural Rendering, https://doi.org/10.54254/2755-2721/2026.36116, fetched 2026-10-26
[S12] Progressive Volume Distillation with Active Learning for Efficient NeRF Architecture Conversion, https://doi.org/10.1007/s11263-026-02815-1, fetched 2026-10-26
[S13] sxyu/svox2, https://github.com/sxyu/svox2, fetched 2026-10-27 (unofficial)
[S14] DanJbk/Plenoxels, https://github.com/DanJbk/Plenoxels, fetched 2026-10-27 (unofficial)
[S15] RevelcoS/Plenoxels, https://github.com/RevelcoS/Plenoxels, fetched 2026-10-27 (unofficial)
[S16] Neural Rendering — Technologies & Tricks, https://www.chengjianglong.com/ml/3D-Neural_Rendering_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S17] CVPR 2022 Open Access Repository, https://openaccess.thecvf.com/content/CVPR2022/html/Fridovich-Keil_Plenoxels_Radiance_Fields_Without_Neural_Networks_CVPR_2022_paper.html, fetched 2026-10-27 (unofficial)
[S18] Plenoxels convert 2D images into navigable, photorealistic 3D ..., https://cdss.berkeley.edu/news/plenoxels-convert-2d-images-navigable-photorealistic-3d-worlds-minutes, fetched 2026-10-27 (unofficial)
[S19] What Is a Radiance Field? A Complete Guide, https://radiancefields.com/what-is-a-radiance-field, fetched 2026-10-29 (unofficial)
[S20] NeRF的基础及后续扩展, https://pengsida.net/files/NeRF_Tutorial.pdf, fetched 2026-10-30 (unofficial)
[S21] Compact Real-Time Radiance Fields with Neural Codebook, https://doi.org/10.1109/icme55011.2023.00374, fetched 2026-10-26
