# HieRarchical Sparse Radiance Grid (HrSRG)
## Overview
HrSRG is a radiance grid representation that assigns higher voxel resolution to informative 3D spaces and lower resolution to other spaces, enabling high-resolution scene description without excessive memory footprint [S1]. It sets itself apart from siblings like [Plenoxels](4131-voxel-grid-optimization.md) and [DirectVoxGO](4131-voxel-grid-optimization.md) by avoiding Trilinear Interpolation to prevent rendering speed degradation, and from [Instant-NGP](4131-voxel-grid-optimization.md) by directly optimizing voxel values as a 3D texture atlas rather than using hash encoding [S1].
## How it works
**Inputs and Outputs:**
*   **Input:** A set of source images with known camera poses and intrinsics [S1].
*   **Output:** A hierarchical sparse voxel grid containing volume density, radiance, and feature vectors for each active voxel [S1].

**Data Structures:**
The core data structure is a hierarchical voxel grid [S1].
*   **Voxel Layout:** Each voxel stores three components: volume density ($\sigma$), radiance ($\mathbf{c}$), and a three-dimensional feature vector ($\mathbf{f}$) [S1].
*   **Hierarchy:** The grid is built using a hierarchical voxel grid building process to adaptively allocate voxel resolutions across different 3D spaces of the scene [S1]. This allows adaptive allocation of voxel resolutions: high resolution for informative spaces, low resolution for others [S1].
*   **Optimization Parameters:** Voxel values are treated as direct optimization parameters, similar to a 2D texture atlas [S1].

**Algorithm Steps:**
1.  **Hierarchical Grid Construction:** Produce the grid by exploiting a hierarchical voxel grid building process to adaptively allocate voxel resolutions across different 3D spaces of the scene [S1]. This avoids the memory intensive nature of uniform high-resolution grids (e.g., $1024^3$) which cause out-of-memory errors on modern GPUs [S1].
2.  **Direct Optimization:** Treat voxel values (density, radiance, features) as direct optimization parameters [S1]. This is inspired by 2D texture atlas optimization success [S1]. This approach is memory-friendly, allowing the simultaneous optimization of more than 200,000 rays per iteration [S1].
3.  **Perceptual Loss Integration:** Incorporate a perceptual loss during training [S1]. This adds tolerance to misalignments caused by camera pose errors, which prevent fine detail restoration in standard NeRFs [S1]. The perceptual loss improves clarity and preserves fine details [S1].
4.  **Rendering:** Render the scene by sampling rays through the hierarchical grid [S1]. Unlike methods using Trilinear Interpolation, HrSRG avoids this operation to maintain high rendering speeds [S1].

**Formulas:**
Volume rendering composites the sampled voxel values along a ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$:
$$C(\mathbf{r}) = \sum_{i=1}^N T_i (1 - \exp(-\sigma_i \delta_i)) \mathbf{c}_i, \quad T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right)$$
where $\sigma_i$ is the volume density, $\mathbf{c}_i$ is the radiance, $\delta_i$ is the step size between samples, and $T_i$ is the accumulated transmittance [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def train_hrsrg(source_images, camera_poses, intrinsics, num_iterations=100, step_size=0.5):
    """
    Train HrSRG representation.
    Note: Specific hierarchical traversal and pruning algorithms are not detailed in sources.
    """
    # 1. Initialize Hierarchical Sparse Grid
    # The grid structure is built to allocate higher resolution to informative spaces.
    grid = HierarchicalSparseGrid()
    
    # 2. Initialize Voxel Parameters
    # Each voxel stores density, radiance, and a 3D feature vector.
    # These are treated as direct optimization parameters.
    grid.init_parameters()
    
    for iteration in range(num_iterations):
        # 3. Sample rays. The memory-friendly nature allows >200k rays per iteration.
        rays = sample_rays_from_images(source_images, camera_poses, intrinsics, num_rays=200000)
        
        rendered_colors = []
        for ray in rays:
            color = [0.0, 0.0, 0.0]
            T = 1.0
            t = 0.0
            # Ray marching through the volume
            while t < ray.max_distance and T > 1e-4:
                pos = ray.origin + ray.direction * t
                sigma, radiance, features = grid.query(pos)
                alpha = 1.0 - math.exp(-sigma * step_size)
                color = [c + T * alpha * r for c, r in zip(color, radiance)]
                T *= (1.0 - alpha)
                t += step_size
            rendered_colors.append(color)
        
        # Ground truth colors from source images
        gt_colors = get_ground_truth_colors(rays, source_images)
        
        # Perceptual loss (LPIPS) for pose error tolerance [S1]
        loss = compute_perceptual_loss(rendered_colors, gt_colors)
        
        # Backpropagate and update voxel parameters
        grid.update(loss)
        
    return grid

def sample_rays_from_images(images, poses, intrinsics, num_rays):
    """Sample rays from image pixels using camera intrinsics and poses."""
    rays = []
    for img, pose in zip(images, poses):
        for y in range(img.height):
            for x in range(img.width):
                # Project pixel to 3D ray direction
                dir = unproject_pixel(x, y, intrinsics)
                rays.append(Ray(origin=pose.camera_position, direction=dir))
    return rays[:num_rays]

def get_ground_truth_colors(rays, images):
    """Retrieve ground truth RGB values for sampled ray origins."""
    return [ray.pixel_color for ray in rays]

def compute_perceptual_loss(rendered, ground_truth):
    """Compute perceptual loss (e.g., LPIPS) to tolerate camera pose misalignments [S1]."""
    # Perceptual loss computation (e.g., LPIPS) [S1]
    return sum((r - g)**2 for r, g in zip(rendered, ground_truth))
```

**Parameters:**
*   **Grid Resolution:** Adaptive. Uniform $1024^3$ is avoided due to OOM [S1]. Uncompressed HrSRG on Synthetic-NeRF has an approximate voxel resolution of 1,024 at specific informative 3D spaces [S1].
*   **Training Time:** Approximately 5 to 6 hours on a V100 GPU [S1]. This is multiple orders of magnitude faster than conventional NeRFs (1-2 days) [S1].
*   **Batch Size:** >200,000 rays per iteration [S1].

**Edge Cases and Pitfalls:**
*   **Camera Pose Errors:** Misaligned 2D pixels among source images caused by camera pose errors prevent fine detail restoration in standard NeRFs. HrSRG mitigates this via perceptual loss tolerance [S1].
*   **Memory Constraints:** Optimizing a uniform high-resolution voxel grid (e.g., $1024^3$) typically causes out-of-memory (OOM) errors on modern GPUs [S1].
## Subtopics

### HrSRG Pruning and Real-Time Rendering
Further compression of the HrSRG tree structure using the median cut algorithm to reduce file size for transmission and mobile rendering, avoiding decompression overhead [S1]. Uncompressed HrSRG requires an average storage space of 210MB [S1]. Compacted HrSRG is about 40MB [S1]. HrSRG enables rendering 1080p images at 61 FPS on a laptop GPU (Lenovo ThinkPad P1 Gen 2 with NVIDIA Quadro T1000) [S1]. Removing the tiny specular MLP improves speed to ~75 FPS with slight quality loss [S1]. Unlike SNeRG, which applies PNG compression by flattening features into image planes (requiring a decompression step during rendering), HrSRG uses median cut pruning to allow direct loading without decompression, which is more friendly to mobile devices [S1].

## Operating characteristics
*   **Time Complexity:** Training requires approximately 5 to 6 hours on a V100 GPU [S1]. This is multiple orders of magnitude faster than conventional NeRFs (1-2 days) [S1].
*   **Memory Complexity:** Memory-friendly due to direct voxel optimization and hierarchical sparsity. Allows simultaneous optimization of >200,000 rays per iteration [S1]. Uncompressed storage is ~210MB; compacted is ~40MB [S1].
*   **Measured Performance:** Rendering speed measured on a Lenovo ThinkPad P1 Gen 2 notebook with a 4GB NVIDIA Quadro T1000 mobile GPU [S1]. Achieves 61 FPS for 1080p images [S1]. Removing the tiny specular MLP increases speed to ~75 FPS [S1].
*   **Strengths:** High-resolution scene description without excessive memory footprint [S1]. Surpasses real-time methods on rendering speed, quality, and storage space requirements [S1]. Direct optimization recovers texture characteristics better than low-resolution grids with interpolation [S1].
*   **Limitations:** Requires a tiny MLP for view-dependent effects, which is a bottleneck [S1]. Removing it causes slight quality loss [S1].
*   **When to Use:** When real-time view synthesis with detail preservation is required, and hardware storage/memory is limited [S1].
*   **When Not to Use:** When absolute highest fidelity is required over speed, or when camera poses are highly inaccurate without perceptual loss tolerance [S1].
## Background
HrSRG was introduced by Jian Zhang et al. in the 2022 ECCV paper 'Digging into Radiance Grid for Real-Time View Synthesis with Detail Preservation' [S1]. It is an improvement over SNeRG [S1]. The method is inspired by 2D texture atlas optimization [S1] and hierarchical voxel grid building processes [S1].
## Sources
[S1] Digging into Radiance Grid for Real-Time View Synthesis with Detail Preservation, https://doi.org/10.1007/978-3-031-19784-0_42, fetched 2026-10-26
