# Sparse Radiance Field (SRF) Representation


## Overview
A Sparse Radiance Field (SRF) is a voxel-grid-based representation of a 3D scene that encodes density and view-dependent radiance colors into a sparse data structure, serving as an efficient alternative to dense neural radiance fields (NeRFs) [S1]. Unlike dense grid methods, SRF stores only non-empty voxels in Coordinate Format (COO), enabling faster optimization and rendering while maintaining high visual fidelity, particularly for large-scale datasets like SPARF [S1]. It differs from siblings like [KiloNeRF](8942-kilonerf.md) by using explicit sparse voxel storage rather than quantized hash grids, and from [AdaNeRF](6195-adanerf.md) by relying on fixed-resolution sparse grids rather than adaptive subdivision.

## How it works
**Inputs:**
*   Posed multi-view images of a scene or object.
*   Camera intrinsics and extrinsics.
*   Target voxel resolution $H$.

**Outputs:**
*   A Sparse Radiance Field $X_{non-empty}$, represented as a set of $M$ tuples containing 3D coordinates and feature vectors.

**Data Structures:**
The SRF is defined as a voxel grid of dimension $1 + d$, where $d$ is the dimension of radiance colors and 1 is for density [S1].
*   **Grid Dimensions:** The full grid size is $H \times H \times H$ in spatial dimensions, with $1+d$ channels per voxel [S1].
*   **Feature Vector ($f_m$):** Each non-empty voxel $m$ stores a feature vector $f_m \in \mathbb{R}^{d+1}$. This vector consists of:
    *   Density $\alpha_{i,j,k} \in \mathbb{R}$ [S1].
    *   Radiance colors $\rho_{i,j,k} \in \mathbb{R}^d$ [S1].
*   **Coordinate Format (COO):** The sparse representation is a set of $M$ tuples:
    $$ X_{non-empty} = \{(c_m, f_m)\}_{m=1}^M $$
    where $c_m = (i, j, k)$ are positive integer coordinates ($i,j,k \in \mathbb{Z}^+$) and $f_m$ is the feature vector [S1]. The ordering of tuples is arbitrary [S1].

**Parameters:**
*   **Resolution ($H$):** The grid size in each dimension. Typical values used in SPARF are $H \in \{32, 128, 512\}$ [S1].
*   **Radiance Dimension ($d$):**
    *   For view-dependent SRF using 4 spherical harmonics (SH) factors per RGB channel: $d = 3 \times 4 = 12$ [S1].
    *   For fixed RGB colors (no view dependence): $d = 3 \times 1 = 3$ [S1].
    *   Note: Using 4 SH components reduces optimization space by 40% and time by 10% compared to 9 SH components, while maintaining similar PSNR [S1]. Using raw RGB reduces PSNR by ~1 dB but saves 80% space and 20% time [S1].

**Algorithm Steps:**
1.  **Initialization:** Initialize a dense grid of size $H^3 \times (1+d)$ with zeros or small random values [G].
2.  **Optimization:** Optimize the grid values using differentiable volume rendering against input images. This step effectively "encodes" the NeRF MLP into sparse voxels [S1].
    *   *Note:* The optimization process typically uses Plenoxels-style adaptation to scale up for large datasets [S1].
3.  **Sparsification (Pruning):** After optimization, identify non-empty voxels. A voxel is considered "non-empty" if its density $\alpha_{i,j,k}$ exceeds a threshold or contributes significantly to rendering [G].
4.  **COO Conversion:** Extract the coordinates $c_m$ and feature vectors $f_m$ of all non-empty voxels to form the final sparse representation [S1].
5.  **Rendering:** To render a ray, traverse the sparse voxel grid. For each intersection with a non-empty voxel, sample the density $\alpha$ and radiance $\rho$ from the COO list. Perform standard volume rendering integration [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_srf(ray_origin, ray_direction, sparse_voxels, H, d):
    """
    Renders a single ray using a Sparse Radiance Field.
    
    Args:
        ray_origin: (3,) float, origin of the ray.
        ray_direction: (3,) float, normalized direction of the ray.
        sparse_voxels: List of tuples (coord, features).
                       coord: (3,) int, voxel indices (i, j, k).
                       features: (d+1,) float, [density, r, g, b, ...].
        H: int, grid resolution.
        d: int, dimension of radiance colors.
        
    Returns:
        color: (3,) float, rendered color.
        depth: float, accumulated depth.
        alpha: float, accumulated alpha.
    """
    # 1. Convert sparse voxels to a dense grid for fast lookup (optional optimization)
    # Or use a spatial hash / k-d tree for sparse traversal.
    # Here we assume a dense lookup for clarity, but COO implies sparse storage.
    # A more efficient implementation would map (i,j,k) to features directly.
    
    # Initialize rendering variables
    t_min = 0.0
    t_max = 100.0 # Far plane, depends on scene bounds
    num_samples = 128 # Standard NeRF sampling steps
    dt = (t_max - t_min) / num_samples
    
    accumulated_alpha = 0.0
    accumulated_color = np.zeros(3)
    accumulated_depth = 0.0
    
    # 2. Sample points along the ray
    for i in range(num_samples):
        t = t_min + (i + 0.5) * dt
        point = ray_origin + t * ray_direction
        
        # 3. Convert point to voxel coordinates
        # Assuming voxel grid is centered at origin with size H
        # Adjust based on actual scene bounding box
        voxel_coord = point_to_voxel_index(point, H)
        
        # 4. Look up features in sparse structure
        # In COO, this requires a search. For implementation, 
        # a hash map from (i,j,k) to features is efficient.
        features = sparse_voxels.lookup(voxel_coord)
        
        if features is None:
            # Empty voxel, density is 0
            density = 0.0
            radiance = np.zeros(3)
        else:
            density = features[0]
            radiance = features[1:] # Assuming first element is density
            
        # 5. Volume rendering step
        # Convert density to alpha (sigma * dt)
        # Note: Density in SRF is often already sigma or needs scaling.
        # Assuming density is sigma (volume density)
        alpha = 1.0 - np.exp(-density * dt)
        
        weight = alpha * (1.0 - accumulated_alpha)
        
        accumulated_color += weight * radiance
        accumulated_depth += weight * t
        accumulated_alpha += weight
        
        if accumulated_alpha > 0.999:
            break
            
    return accumulated_color, accumulated_depth, accumulated_alpha

def point_to_voxel_index(point, H):
    """
    Converts a 3D point in world space to voxel indices.
    Assumes voxel grid spans [-1, 1] in each dimension.
    """
    # Normalize point to [-1, 1]
    normalized = point / 1.0 # Assuming unit cube
    # Map to [0, H-1]
    voxel_idx = (normalized + 1.0) * (H - 1.0) / 2.0
    return np.round(voxel_idx).astype(int)
```

**Edge Cases and Pitfalls:**
*   **Low-Density Voxels:** Non-empty voxels may have low densities that do not affect volume rendering but contain random colors, which can confuse the network during training [S1].
*   **Vanishing Gradients:** High sparsity (~99%) and misalignment between input and output SRF coordinates (caused by sparse convolutional strides and pruning) can lead to vanishing gradients [S1].
*   **Precision:** Small errors in predicting densities or radiance colors can result in large distortions in rendered images [S1].

## Operating characteristics
*   **Time Complexity:** Rendering is $O(M)$ where $M$ is the number of non-empty voxels intersected by rays, but lookup overhead depends on the sparse data structure implementation (hash map vs. sorted list). Training is faster than dense NeRFs due to smaller effective parameter count [S1].
*   **Memory Complexity:** $O(M \times (d+1))$, where $M \ll H^3$. This is significantly more memory-efficient than dense grids for sparse scenes [S1].
*   **Performance:** SPARF dataset uses resolutions $H \in \{32, 128, 512\}$ [S1]. Using 4 SH components reduces optimization time by 10% compared to 9 SH components [S1]. Using raw RGB reduces time by 20% but lowers PSNR by ~1 dB [S1].
*   **Strengths:** Efficient optimization and rendering for large-scale datasets; straightforward mesh extraction via Marching Cubes [S1].
*   **Limitations:** High sparsity can cause vanishing gradients; requires careful handling of low-density voxels [S1].

## Background
The Sparse Radiance Field (SRF) representation was introduced in the context of the SPARF dataset, a large-scale collection of 3D sparse radiance fields [S1]. It builds on the idea of encoding NeRF MLPs into sparse voxel grids, similar to Plenoxels [S1]. The SPARF dataset contains one million SRFs across multiple resolutions (32, 128, 512) and 13 different classes, aimed at facilitating large-scale learning of 3D shapes from few input images [S1]. The representation allows for efficient optimization and rendering, addressing the computational bottlenecks of dense NeRFs [S1].

## Sources
[S1] SPARF: Large-Scale Learning of 3D Sparse Radiance Fields from Few Input Images, https://doi.org/10.1109/iccvw60793.2023.00315, fetched 2026-10-26
[S2] ICCV 2023 Open Access Repository, https://openaccess.thecvf.com/content/ICCV2023W/AI3DCC/html/Hamdi_SPARF_Large-Scale_Learning_of_3D_Sparse_Radiance_Fields_from_Few_ICCVW_2023_paper.html, fetched 2026-10-29 (unofficial)
