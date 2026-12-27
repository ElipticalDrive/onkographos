# Tiled 2D Gaussian Splatting Rasterization

Also called: 3D Gaussian Splatting Rasterization, Tile-based Gaussian Rasterization, Tiled Rendering of 3DGS, 3DGS Rasterization, Gaussian Rasterization (GPU)

## Overview
Tiled 2D Gaussian Splatting Rasterization is a GPU-optimized, differentiable rendering method for 3D Gaussian Splatting that partitions the image plane into macro-tiles to enable parallel, memory-efficient alpha blending [S1, S8, unofficial]. It solves the performance bottleneck of sorting millions of splats globally by assigning each tile to a CUDA thread block, which cooperatively fetches depth-sorted Gaussians and composites them per-pixel [S1, S8, unofficial]. It sets itself apart from its parent [3D Gaussian Splatting Rendering (CPU-Sorted, Instanced)](2058-3d-gaussian-splatting-rendering-cpu-sorted-instanced.md) by moving the sorting and blending entirely to the GPU, enabling real-time frame rates for training and inference [S10, unofficial][S11].

## How it works
**Inputs and Outputs:**
*   **Inputs:** 3D Gaussian parameters (means $\mathbf{x}$, opacities $\alpha$, scales $\mathbf{s}$, rotations $\mathbf{r}$), spherical harmonics coefficients (or precomputed colors), camera matrices (view $V$, projection $P$), image dimensions $(W, H)$, and field-of-view tangents ($\tan \phi_x, \tan \phi_y$) [S4, S9, S10, unofficial].
*   **Outputs:** Rendered RGB image, auxiliary maps (depth, normals, opacity), and gradients for training [S5, S10, unofficial].

**Data Structures:**
The method relies on three primary state buffers allocated on the GPU [S7, S8, unofficial]:
1.  **GeometryState:** Per-Gaussian buffers.
    *   `depths`: float, size $P$.
    *   `means2D`: float2, size $P$.
    *   `cov3D`: float, size $P \times 6$.
    *   `conic_opacity`: float4, size $P$.
    *   `rgb`: float, size $P \times 3$.
    *   `tiles_touched`: uint32_t, size $P$.
    *   `point_offsets`: uint32_t, size $P$.
2.  **BinningState:** Sorting buffers.
    *   `point_list_keys`: uint64_t, size $P$.
    *   `point_list`: uint32_t, size $P$.
3.  **ImageState:** Per-pixel/tile buffers.
    *   `accum_alpha`: float, size $W \times H$.
    *   `ranges`: uint2, size $N_{tiles}$.

**Steps:**

1.  **Preprocessing & Projection:**
    For each Gaussian $i$:
    *   Transform mean $\mathbf{x}_i$ to camera space: $\mathbf{x}'_i = V \mathbf{x}_i$ [S9, unofficial].
    *   Compute 3D covariance $\Sigma_i$ from scales and rotations [S4, S9, unofficial].
    *   Project to 2D screen space using the camera projection function [S9, unofficial].
    *   Compute the 2D conic matrix (inverse covariance) $\mathbf{C}_i = (\Sigma'_{2D})^{-1}$ [S9, unofficial].
    *   Calculate the bounding radius $r_i = \lceil 3 \sqrt{\lambda_{\max}} \rceil$ where $\lambda_{\max}$ is the largest eigenvalue of $\Sigma'_{2D}$ [S1, unofficial].
    *   Compute screen-space color $\mathbf{c}_i$ by evaluating Spherical Harmonics [S4, S9, unofficial].

2.  **Tile Binning:**
    *   Determine the tile grid: $N_{tiles} = \lceil W / T_x \rceil \times \lceil H / T_y \rceil$, where $T_x, T_y$ are tile dimensions (typically 16x16 or 32x32) [S1, S9, unofficial].
    *   For each Gaussian, compute the axis-aligned bounding box (AABB) in tile coordinates [S9, unofficial].
    *   Assign the Gaussian to all overlapping tiles [S8, unofficial]. Generate a 64-bit key for each Gaussian-tile pair: `key = (tile_id << 32) | depth_id`, where `depth_id` is the view-space depth $z_i$ [S8, unofficial][S11].
    *   Store pairs in `point_list_keys` and `point_list` [S8, unofficial].

3.  **Sorting:**
    *   Perform a device-side radix sort on `point_list_keys` to group Gaussians by tile and sort them front-to-back (increasing depth) [S1, S8, unofficial].
    *   Compute cumulative tile hits to determine `point_offsets`, marking the start of each tile's Gaussian list in the sorted array [S3, unofficial].
    *   Scan the sorted keys to populate `ranges` in `ImageState`, storing the start and end indices for each tile [S8, unofficial].

4.  **Rasterization (Alpha Blending):**
    *   Launch a CUDA kernel where each thread block $(bx, by)$ is assigned to one tile [S1, unofficial].
    *   Each thread $i$ in the block corresponds to a pixel $(u, v)$ within the tile [S2, unofficial].
    *   Threads cooperatively iterate through the sorted Gaussian list for their tile [S1, unofficial].
    *   For each Gaussian $j$ overlapping pixel $(u, v)$, compute the squared Mahalanobis distance:
        $$ dist\_sq = \mathbf{d}^T \mathbf{C}_j \mathbf{d} = a \cdot du^2 + 2b \cdot du \cdot dv + c \cdot dv^2 $$
        where $\mathbf{d} = [u - u_j, v - v_j]^T$ and $\mathbf{C}_j = \begin{bmatrix} a & b \\ b & c \end{bmatrix}$ [S9, unofficial].
    *   Compute opacity contribution:
        $$ \alpha_j = \sigma(o_j) \exp(-\frac{1}{2} dist\_sq) $$
        where $\sigma$ is the sigmoid function and $o_j$ is the log-opacity [S10, unofficial].
    *   Accumulate color using alpha blending:
        $$ C(u, v) = \sum_{j=1}^{N} \mathbf{c}_j \alpha_j \prod_{k=1}^{j-1} (1 - \alpha_k) $$
        [S1, S10, unofficial].
    *   Early termination: If the accumulated transmittance $\prod (1-\alpha_k)$ drops below a designated threshold, stop processing further Gaussians for that pixel [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import math

def tiled_gaussian_rasterization(
    means3D: torch.Tensor,      # [P, 3]
    opacities: torch.Tensor,    # [P]
    scales: torch.Tensor,       # [P, 3]
    rotations: torch.Tensor,    # [P, 4]
    shs: torch.Tensor,          # [P, K, 3] or None
    viewmatrix: torch.Tensor,   # [4, 4]
    projmatrix: torch.Tensor,   # [4, 4]
    focal_x: float,
    focal_y: float,
    tan_fovx: float,
    tan_fovy: float,
    image_height: int,
    image_width: int,
    tile_size: int = 16,
    bg_color: torch.Tensor = torch.tensor([0.0, 0.0, 0.0])
):
    P = means3D.shape[0]
    device = means3D.device
    
    # 1. Precompute 2D Covariance and Conics
    means_cam = (viewmatrix[:3, :3] @ means3D.T + viewmatrix[:3, 3:4]).T
    # Compute 3D covariance from scales and rotations [S4, S9, unofficial]
    R = quaternion_to_rotation_matrix(rotations)
    S = torch.diag_embed(torch.exp(scales))
    Sigma_3D = torch.bmm(R, torch.bmm(S, S.transpose(1, 2)) @ R.transpose(1, 2))
    # Project to 2D using camera projection function [S9, unofficial]
    J = compute_projection_jacobian(projmatrix, means_cam)
    Sigma_2D = torch.bmm(J, torch.bmm(Sigma_3D, J.transpose(1, 2)))
    # Compute conic C = inv(Sigma_2D)
    conics = torch.inverse(Sigma_2D)
    
    # 2. Binning
    # Not given in the sources: compute bounding boxes in tile coordinates.
    # Not given in the sources: assign Gaussians to overlapping tiles.
    # Not given in the sources: generate keys: (tile_id << 32) | depth.
    # Not given in the sources: store pairs in point_list_keys and point_list.
    
    # 3. Sorting
    # Not given in the sources: sort keys and values.
    # Not given in the sources: compute ranges for each tile.
    
    # 4. Rasterization Kernel Launch
    # Block: (tile_size, tile_size)
    # Grid: (ceil(W/tile_size), ceil(H/tile_size))
    out_image = torch.zeros(3, image_height, image_width, device=device)
    out_alpha = torch.zeros(1, image_height, image_width, device=device)
    
    # Inside Kernel:
    # tile_id = blockIdx.x + blockIdx.y * gridDim.x
    # pixel_u = threadIdx.x + blockIdx.x * tile_size
    # pixel_v = threadIdx.y + blockIdx.y * tile_size
    # if pixel_u >= W or pixel_v >= H: return
    # start_idx = ranges[tile_id].x
    # end_idx = ranges[tile_id].y
    # acc_alpha = 1.0
    # acc_color = bg_color[:, pixel_v, pixel_u]
    # for k in range(start_idx, end_idx):
    #     g_idx = sorted_indices[k]
    #     if g_idx >= P: break
    #     dist_sq = compute_mahalanobis(means2D[g_idx], pixel_u, pixel_v, conics[g_idx])
    #     alpha = torch.sigmoid(opacities[g_idx]) * torch.exp(-0.5 * dist_sq)
    #     if alpha < 1e-4: continue
    #     color = shs[g_idx] if shs is not None else precomputed_colors[g_idx]
    #     acc_color += color * alpha * acc_alpha
    #     acc_alpha *= (1.0 - alpha)
    #     if acc_alpha < 1e-4: break
    # out_image[:, pixel_v, pixel_u] = acc_color
    # out_alpha[:, pixel_v, pixel_u] = 1.0 - acc_alpha
    
    return out_image, out_alpha
```

## Subtopics

### [Non-Tiled 2D Gaussian Splatting with Transmittance Culling](2067-non-tiled-2d-gaussian-splatting-with-transmittance-culling.md)
Iterates over Gaussians rather than tiles, using AABBs and transmittance-based early ray termination. Sets itself apart by avoiding tile-based sorting overhead, making it suitable for sparse scenes or when early stopping yields better performance.

### [Gaussian Splat Projection and Sorting](3369-gaussian-splat-projection-and-sorting.md)
A GPU compute shader pass that projects splats, culls invisible ones, computes lighting, and prepares sorting keys. Sets itself apart by handling geometric projection and key generation, whereas the parent handles pixel-level rasterization within tiles.

### [Spirula Renderer](6909-spirula-renderer.md)
A GPU-accelerated renderer implemented as a native Vulkan bridge called via Python's `ctypes`. Sets itself apart by explicitly excluding CUDA, PyTorch, and OpenGL paths, making it suitable for cross-platform Vulkan applications.

### [Depth Rendering with Constant Opacity](7462-depth-rendering-with-constant-opacity.md)
A specialized pass that forces uniform opacity and color to extract clean depth maps. Sets itself apart by driving depth accumulation strictly by geometric distance, eliminating shading and opacity-induced depth bias.

### [Tile-based Rasterization with Radix Sort](7921-tile-based-rasterization-with-radix-sort.md)
A GPU-parallel algorithm that resolves depth ordering using a single global radix sort operation. Sets itself apart by enforcing consistent depth ordering within local tile regions rather than per-ray, avoiding sequential processing bottlenecks.

### [Gaussian Splatting Rendering with Camera Pose Override](7971-gaussian-splatting-rendering-with-camera-pose-override.md)
Modifies the pipeline to allow an external tensor to override the camera pose during rendering. Sets itself apart by injecting a custom world-to-camera transformation, enabling differentiable rendering with respect to the camera pose without retraining.

### [Load Balancing for Pixel-parallel Splatting](8373-load-balancing-for-pixel-parallel-splatting.md)
Addresses uneven computational load across pixel threads by dynamically adjusting the number of splats rendered per pixel. Sets itself apart by explicitly optimizing splat counts to balance GPU thread utilization rather than relying solely on spatial partitioning.

### [Half-cosine Squared Splatting](9915-half-cosine-squared-splatting.md)
Replaces the standard Gaussian decay with a half-cosine squared radial basis function. Sets itself apart by using a bounded decay profile that accelerates training and reduces memory footprint by providing higher opacity per primitive.

### [HSPT Cut and Gaussian Loading Optimization](10300-hspt-cut-and-gaussian-loading-optimization.md)
Optimizes hierarchical 3DGS by storing properties in a continuous GPU buffer and transferring Gaussians via a single copy operation into a Structure of Arrays layout. Sets itself apart by reducing PCIe bus traffic and kernel launch overhead.

### [Tight Quad Rasterization with Eigenvalue Decomposition](10699-tight-quad-rasterization-with-eigenvalue-decomposition.md)
Renders Gaussians as tightly fitted, non-axis-aligned quads to minimize overdraw. Sets itself apart by computing a rotated rectangle that incorporates the splat's alpha value for tighter fits, improving mobile performance.

### [DP-GES Rendering](12576-dp-ges-rendering.md)
A sort-free method combining 2D surfels with semi-transparent boundaries and 3D Gaussians. Sets itself apart by using a two-stage pipeline: depth peeling to extract surfel layers, then splatting Gaussians modulated by transmittance, mitigating aliasing and popping artifacts.

### [Per-fragment Voxel-Cell Mask Injection](12613-per-fragment-voxel-cell-mask-injection.md)
Carves cube-shaped holes by injecting a Signed Distance Field evaluation into the fragment shader at runtime. Sets itself apart by operating at the fragment level to produce clean edges without deleting whole splats or forking the renderer.

### [Thread-efficient Partial Rendering](13363-thread-efficient-partial-rendering.md)
Reduces computational overhead in multi-view training by assigning multiple GPU blocks to a single tile. Sets itself apart by maintaining single-view training pixel counts while maximizing parallelization, avoiding idle threads from naive binary masking.

### [3D Gaussian Splatting Rasterization (GPU)](13469-3d-gaussian-splatting-rasterization-gpu.md)
A differentiable rasterization method that sorts Gaussians by tile and depth to perform alpha blending in parallel per tile. Sets itself apart by implementing the specific sorting, binning, and tile-based parallel rendering kernels required for the standard 3DGS forward and backward passes, often exposed as a `torch.autograd.Function`.

### [vtkPointGaussianMapper](14148-vtkpointgaussianmapper.md)
Renders point clouds as simple points or anisotropic 3D Gaussian splats without requiring vertex cells. Sets itself apart from GPU-parallel tile-based rasterization by operating in object-order on CPU-side data structures and projecting Gaussians via a vertex shader.

### [Feature 3DGS Rendering](15900-feature-3dgs-rendering.md)
Renders high-dimensional semantic feature maps alongside RGB images using 3D Gaussians. Sets itself apart from NeRF-based feature field methods by using an explicit representation that avoids interference between the radiance and feature fields.

### [3D Gaussian Splatting (glTF KHR_gaussian_splatting)](16403-3d-gaussian-splatting-gltf-khr-gaussian-splatting.md)
Defines the rendering pipeline for 3D Gaussian splats stored in glTF assets via the `KHR_gaussian_splatting` extension. Sets itself apart from general rasterization implementations by enforcing a strict data layout and transformation constraints defined by the glTF standard.

### [Softmax-GS Rendering Algorithm](17684-softmax-gs-rendering-algorithm.md)
Employs a softmax-based competition mechanism to handle overlapping Gaussians. Sets itself apart from standard depth-sorted accumulation by treating overlapping splats as a competitive blending process, providing order-invariance and smooth transitions at Gaussian boundaries.

### [XPR-3DGS](17685-xpr-3dgs.md)
Implements 3D Gaussian Splatting within the XPR framework. Sets itself apart from traditional C++/CUDA implementations by providing a high-level, Python-based implementation that requires significantly fewer lines of code.

### [Stochastic Solid Volume Rendering](17691-stochastic-solid-volume-rendering.md)
Reformulates 3D Gaussian Splatting rasterization using a vacancy function to improve geometric fidelity. Sets itself apart from standard rasterization by reducing holes and blurred boundaries in depth maps through a vacancy function.

### [Mip-Splatting Rasterization Pipeline](17970-mip-splatting-rasterization-pipeline.md)
Integrates view-dependent scaling to handle aliasing and resolution changes. Sets itself apart from standard tiled rasterization by using a `kernel_size` parameter to adjust the Gaussian projection scale.

### [SimpleRenderer (CPU Gaussian Splatting)](19078-simplerenderer-cpu-gaussian-splatting.md)
Approximates Gaussian Splatting using a painter's algorithm on the CPU. Sets itself apart from CUDA-based tile-based rasterization by using a simplified 2D ellipse approximation and non-differentiable alpha blending for visualization on small-scale point clouds.

### [Custom Shadow Mapping for Satellite Imagery](19452-custom-shadow-mapping-for-satellite-imagery.md)
Casts geometrically consistent shadows by comparing elevation renders from a satellite camera and a "sun camera." Sets itself apart from NeRF-based shadowing by relying solely on rasterization and elevation comparison rather than volumetric ray marching.

### [Bounded Execution of Rasterization](20070-bounded-execution-of-rasterization.md)
Partitions the image into non-overlapping leaves to bound peak memory usage. Sets itself apart from the parent method by explicitly separating the rasterization and projection backward passes to reduce the mean working set.

### [CoherentRaster Rasterization Pipeline](23406-coherentraster-rasterization-pipeline.md)
Designed for efficient 3D Gaussian Splatting on light field displays. Sets itself apart from standard tiled variants by employing Cross-view Coherent Attribute Reuse to eliminate redundant projection computations and View-coherent Remapping to enable coalesced memory accesses.

### [Rasterizing Depth for Gaussian Splats](23407-rasterizing-depth-for-gaussian-splats.md)
Computes a spatially varying depth within the projected 2D Gaussian, rather than using a constant depth per Gaussian splat. Sets itself apart from standard Gaussian Splatting by deriving a rasterized formula for efficient evaluation of spatially varying depths to capture shape details.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** $O(P + W \cdot H)$ for storing geometry, binning, and image buffers [S7, S8, unofficial].
*   **Performance:** Enables real-time rendering for scenes with millions of Gaussians on modern GPUs [S1, unofficial].
*   **Strengths:** High parallelism, differentiable, efficient memory usage via tiling.
*   **Limitations:** Restricted to pinhole cameras; sorting overhead can be significant for very sparse scenes; memory usage scales with image resolution [S12].

## Background
Introduced as the core rasterization pipeline for 3D Gaussian Splatting [S1, S10, unofficial]. It was developed to enable real-time differentiable rendering of 3D Gaussian primitives, overcoming the slowness of volume rendering and the lack of differentiability in standard rasterization [S5, unofficial].

## Sources
[S1] 3D Gaussian Splatting Rasterization: A Survey, https://doi.org/10.20944/preprints202607.0776.v2, fetched 2026-10-26 (unofficial)
[S2] Efficient multi-view training for 3D Gaussian Splatting, https://doi.org/10.48550/arxiv.2506.12727, fetched 2026-10-26 (unofficial)
[S3] OpenSplat – 3D gaussian splatting in C++ with CPU and GPU support, https://github.com/pierotofy/OpenSplat, fetched 2026-10-26 (unofficial)
[S4] Ingyu-Jeong/EGGS, https://github.com/Ingyu-Jeong/EGGS, fetched 2026-10-26 (unofficial)
[S5] GAP-LAB-CUHK-SZ/gaustudio, https://github.com/GAP-LAB-CUHK-SZ/gaustudio, fetched 2026-10-26 (unofficial)
[S6] yulunwu0108/Perturbed-Gaussian-Ensemble, https://github.com/yulunwu0108/Perturbed-Gaussian-Ensemble, fetched 2026-10-26 (unofficial)
[S7] Lewis-Stuart-11/3DGS-to-PC, https://github.com/Lewis-Stuart-11/3DGS-to-PC, fetched 2026-10-27 (unofficial)
[S8] XiaoBin2001/Improved-GS, https://github.com/XiaoBin2001/Improved-GS, fetched 2026-10-27 (unofficial)
[S9] sascha-kirch/splaty, https://github.com/sascha-kirch/splaty, fetched 2026-10-27 (unofficial)
[S10] SplattingAvatar, https://arxiv.org/abs/2403.05087, fetched 2026-10-27 (unofficial)
[S11] CoherentRaster: Efficient 3D Gaussian Splatting for Light Field Displays, https://doi.org/10.1145/3799902.3811217, fetched 2026-11-08
[S12] GRay: Ray Tracing 3D Gaussians Near the Speed of Splats, https://doi.org/10.1145/3804496, fetched 2026-10-29
[S13] Explore: Gaussian splatting, OpenUSD, AI world generation, volumetric video — study, https://github.com/sceneview/sceneview/issues/4023, fetched 2026-10-27 (unofficial)
[S14] AdR-Gaussian: Accelerating Gaussian Splatting with Adaptive Radius, https://doi.org/10.1145/3680528.3687675, fetched 2026-10-26
[S15] TraGraph-GS: Trajectory Graph-based Gaussian Splatting for Arbitrary Large-Scale Scene Rendering., https://doi.org/10.1109/tpami.2026.3709368, fetched 2026-10-26
[S16] GGRt: Towards Pose-Free Generalizable 3D Gaussian Splatting in Real-Time, https://doi.org/10.1007/978-3-031-73209-6_19, fetched 2026-10-29
[S17] From Splats to Silicon: Rethinking Computational Efficiency of 3DGS, https://arxiv.org/abs/2609.06157, fetched 2026-10-29 (unofficial)
[S18] FlashGS: Efficient 3D Gaussian Splatting for Large-scale and High-resolution Rendering, https://doi.org/10.1109/cvpr52734.2025.02482, fetched 2026-10-26
