# SVRaster

Also called: SVRasterization, Sparse Voxel Representation (SVRaster), Sparse Voxels Rasterization

## Overview
SVRaster is a real-time, high-fidelity novel-view synthesis framework that renders adaptive sparse voxels using a custom rasterizer, avoiding neural networks or 3D Gaussians [S1, S4]. It solves the popping artifacts inherent in Gaussian Splatting by partitioning 3D space into disjoint voxels and sorting them via ray direction-dependent Morton ordering [S1, S4]. Unlike previous neural-free voxel models, it improves PSNR by over 4 dB and achieves more than 10× FPS speedup [S1]. It builds on [Sparse Voxel Octree Representation](2340-sparse-voxel-octree-representation.md) by storing voxels in a flat array and adapting resolution per view.

## How it works
**Inputs and Outputs:**
*   **Input:** Multi-view images, camera poses, and an adaptive sparse voxel representation defined by an octree layout [S1, S4].
*   **Output:** Rendered RGB images, depth maps, and normals [S3].

**Data Structures:**
Voxels are stored in a compact, flat 1D array without parent-child pointers or advanced tree structures; only leaf nodes are kept [S1][S2, unofficial]. Each voxel is identified by an index $v = \{i, j, k\} \in [0, \dots, 2^{L-1}]^3$ and an octree level $l \in [1, L]$ [S1, S3]. Internally, the grid index is mapped to a Morton code using bit interleaving for efficient spatial indexing [S1][S2, unofficial].

Each voxel stores:
1.  **Geometry ($v_{geo}$):** Densities $\sigma_{ijk}$ at its eight corners, stored as $v_{geo} \in \mathbb{R}^{2\times2\times2}$ [S2, unofficial][S3]. Corners are shared among adjacent voxels to ensure a continuous density field [S1, S3].
2.  **Appearance ($v_{sh}$):** Spherical Harmonic (SH) coefficients for view-dependent color [S3]. The degree-0 (DC) component $v_{sh0}$ is stored at voxel vertices and interpolated like density to provide gradients for camera optimization; higher-order SH terms remain per-voxel (constant inside the voxel) [S2, unofficial].

**Parameters:**
*   $L$: Maximum level of detail, set to 16, defining a maximum grid resolution of $(2^{16})^3 = 65536^3$ [S1, S4]. This is a representational limit, not a dense allocation [S4].
*   $w_s$: Octree/Map size in world space [S2, unofficial].
*   $w_c$: Octree/Map center in world space ($\mathbb{R}^3$) [S2, unofficial].
*   $K$: Number of sample points inside the ray-voxel intersection segment [S3].

**Voxel Size and Center Calculation:**
Given level $l$ and index $v$, the voxel size $v_s$ and center $v_c$ are calculated as [S2, unofficial][S3]:
$$ v_s = w_s \cdot 2^{-l} $$
$$ v_c = w_c - 0.5 \cdot w_s + (v + 0.5) \cdot v_s $$

**Rendering Steps:**

1.  **Projection and Tiling:** Project voxel corners into image space and assign each voxel to the image tiles it covers [S4].
2.  **Sorting:** Sort voxels within each tile using ray direction-dependent Morton ordering [S4]. The Morton order is remapped based on the signs of the viewing ray's direction components (8 cases in 3D) to ensure correct depth order and avoid popping artifacts [S4].
3.  **Preprocessing:** For each voxel in the tile, preprocess density, color, and normal data [S4].
4.  **Ray-Voxel Intersection:** For each pixel ray, determine the intersection segment length $\Delta t$ with the voxel [S3].
5.  **Sampling and Alpha Computation:** Evenly sample $K$ points $q_k$ inside the intersection segment [S1, S3]. Compute the alpha contribution $\alpha$ using trilinear interpolation of corner densities and an exponential-linear activation [S1, S3]:
    $$ \alpha = 1 - \exp\left(-\frac{\Delta t}{K} \sum_{k=1}^K \text{interp}(v_{geo}, q_k)\right) $$
    Where $\text{interp}(v_{geo}, q_k) = \sum_{i,j,k \in \{0,1\}} w_{ijk}(q_k) \sigma_{ijk}$ [S2, unofficial].
    The exponential-linear activation ensures non-negative density [S1]:
    $$ \text{exp\_linear}(x) = \begin{cases} x & \text{if } x > 1.1 \\ \exp\left(\frac{x}{1.1} - 1 + \ln 1.1\right) & \text{otherwise} \end{cases} $$
6.  **Color Computation:** The view-dependent color $c_i$ for the voxel is approximated as constant inside the voxel for efficiency [S1, S4]. For the DC component, use $\text{SH}_0(p) = \text{interp}(v_{sh0}, p)$ [S2, unofficial].
7.  **Compositing:** Composite voxels front-to-back using alpha blending [S1, S4]:
    $$ C = \sum_{i=1}^N T_i \cdot \alpha_i \cdot c_i, \quad T_i = \prod_{j=1}^{i-1} (1 - \alpha_j) $$
    Where $C$ is the final pixel color, $\alpha_i$ is the alpha of the $i$-th voxel, and $c_i$ is its color [S1, S3].
8.  **Normal Calculation (Optional):** Compute normal $n$ at the voxel center $q_c$ using the analytical gradient of the density field [S3]:
    $$ n = \text{normalize}(\nabla_q \text{interp}(v_{geo}, q_c)) $$

**Adaptive Octree Control (Training):**
*   **Pruning:** Remove voxels with the least blending weight $T\alpha$ [S3].
*   **Subdivision:** Accumulate $\alpha$-weighted priority based on loss gradients. Subdivide voxels with high priority to the next level [S3]. Subdivision is suppressed if training views sample the voxel too sparsely [S4].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def exponential_linear(x):
    """Exponential-linear activation for non-negative density."""
    if x > 1.1:
        return x
    else:
        return math.exp(x / 1.1 - 1 + math.log(1.1))

def trilinear_interpolate(voxel_geo, local_pos):
    """
    Interpolate density from 8 corners of a voxel.
    voxel_geo: array of 8 density values [0..1, 0..1, 0..1]
    local_pos: (x, y, z) in [0, 1]
    """
    x, y, z = local_pos
    w000 = (1-x)*(1-y)*(1-z)
    w100 = x*(1-y)*(1-z)
    w010 = (1-x)*y*(1-z)
    w110 = x*y*(1-z)
    w001 = (1-x)*(1-y)*z
    w101 = x*(1-y)*z
    w011 = (1-x)*y*z
    w111 = x*y*z
    return (w000 * voxel_geo[0] + w100 * voxel_geo[1] +
            w010 * voxel_geo[2] + w110 * voxel_geo[3] +
            w001 * voxel_geo[4] + w101 * voxel_geo[5] +
            w011 * voxel_geo[6] + w111 * voxel_geo[7])

def intersect_ray_box(origin, direction, bbox_min, bbox_max):
    """
    Standard AABB intersection. Returns (t_near, t_far).
    """
    t_min = (bbox_min[0] - origin[0]) / direction[0] if direction[0] != 0 else float('inf')
    t_max = (bbox_max[0] - origin[0]) / direction[0] if direction[0] != 0 else float('-inf')
    if t_min > t_max: t_min, t_max = t_max, t_min
    
    for i in range(1, 3):
        if direction[i] != 0:
            t1 = (bbox_min[i] - origin[i]) / direction[i]
            t2 = (bbox_max[i] - origin[i]) / direction[i]
            if t1 > t2: t1, t2 = t2, t1
            t_min = max(t_min, t1)
            t_max = min(t_max, t2)
        else:
            if origin[i] < bbox_min[i] or origin[i] > bbox_max[i]:
                return float('-inf'), float('-inf')
                
    return t_min, t_max

def render_voxel_tile(tile_voxels, ray_origin, ray_direction, K):
    """
    Render a tile of voxels for a single ray.
    tile_voxels: List of voxel objects, already sorted by Morton order.
    """
    T = 1.0
    C = [0.0, 0.0, 0.0]
    
    for voxel in tile_voxels:
        t_near, t_far = intersect_ray_box(ray_origin, ray_direction, voxel.bbox_min, voxel.bbox_max)
        
        if t_far < 0 or t_near > t_far:
            continue
            
        delta_t = t_far - t_near
        if delta_t <= 0:
            continue
            
        alpha_sum = 0.0
        for k in range(K):
            t_sample = t_near + (k + 0.5) * (delta_t / K)
            sample_pos_world = ray_origin + t_sample * ray_direction
            local_pos = [(sample_pos_world[i] - voxel.center[i]) / voxel.size for i in range(3)]
            local_pos = [max(0.0, min(1.0, p)) for p in local_pos]
            
            raw_density = trilinear_interpolate(voxel.geo, local_pos)
            density = exponential_linear(raw_density)
            alpha_sum += density
            
        avg_density = alpha_sum / K
        alpha = 1.0 - math.exp(-delta_t * avg_density)
        
        if alpha < 1e-6:
            continue
            
        c_i = voxel.color
        contribution = T * alpha * c_i
        C = [C[d] + contribution[d] for d in range(3)]
        T = T * (1.0 - alpha)
        
        if T < 1e-6:
            break
            
    return C
```

**Edge Cases and Pitfalls:**
*   **Popping Artifacts:** Incorrect sorting (e.g., by center or nearest corner) can place smaller voxels behind larger ones incorrectly [S4].
*   **Exposure Variation:** On datasets with varying exposure (e.g., Tanks&Temples), SVRaster may show brightness boundaries and floaters, with lower PSNR and FPS than 3DGS [S4].
*   **Memory:** Uniform high-resolution grids (e.g., $1024^3$) can run out of memory on standard GPUs (e.g., 24 GB), whereas adaptive sparse voxels manage memory efficiently [S4].
*   **Model Size:** SVRaster uses more GPU memory and produces larger models than 3DGS [S4].

## Operating characteristics
*   **Time Complexity:** Rendering is rasterization-based, offering real-time frame rates [S1, S4]. SVRaster achieves 121 FPS on a 3090 Ti, comparable to 3DGS (131 FPS) [S4].
*   **Memory Complexity:** Adaptive allocation keeps GPU memory bounded [S2, unofficial]. A uniform $1024^3$ grid runs out of memory on a 24 GB GPU, while adaptive SVRaster fits [S4].
*   **Performance:** On Mip-NeRF360, SVRaster achieves LPIPS 0.219 vs 0.257 for 3DGS, and PSNR 27.33 vs 27.45 dB [S4]. On Bonsai/Bicycle, adaptive SVRaster achieves LPIPS 0.200 and PSNR 28.01 at 171 FPS, vs 0.326/25.37 for uniform $512^3$ at 190 FPS [S4].
*   **Strengths:** Avoids popping artifacts, compatible with mesh extraction (Marching Cubes), high fidelity, neural-free [S1, S4].
*   **Limitations:** Sensitive to exposure variation, larger model size than 3DGS, more GPU memory usage than 3DGS [S4].

## Background
SVRaster was introduced by Sun, Choe, Loop, Ma, and Wang at NVIDIA at CVPR 2025 [S5, unofficial]. It extends the voxel approach with adaptive multi-level voxels and a custom rasterizer, building on earlier neural-free voxel models like Plenoxels [S1][S5, unofficial]. It is compatible with Volume Fusion, Voxel Pooling, and Marching Cubes for mesh extraction and 2D foundation feature fusion [S1][S5, unofficial].

## Sources
[S1] Sparse Voxels Rasterization: Real-time High-fidelity Radiance Field Rendering, https://doi.org/10.1109/cvpr52734.2025.01509, fetched 2026-10-26
[S2] SpaRV: Sparse Radiance Voxels for Scalable Geometrically Consistent LiDAR-Visual Mapping and Rendering, https://doi.org/10.48550/arxiv.2610.25665, fetched 2026-10-26 (unofficial)
[S3] GeoSVR: Taming Sparse Voxels for Geometrically Accurate Surface Reconstruction, https://doi.org/10.52202/085713-3629, fetched 2026-10-26
[S4] Sparse Voxels Rasterization: Real-time High-fidelity ..., https://www.alphaxiv.org/abs/2412.04459, fetched 2026-10-29
[S5] What Is a Radiance Field? A Complete Guide, https://radiancefields.com/what-is-a-radiance-field, fetched 2026-10-29 (unofficial)
