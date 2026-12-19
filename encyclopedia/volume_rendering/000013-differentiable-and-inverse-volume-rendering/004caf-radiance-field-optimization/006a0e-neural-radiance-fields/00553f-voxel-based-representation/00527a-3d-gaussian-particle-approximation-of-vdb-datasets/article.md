# 3D Gaussian Particle Approximation of VDB Datasets

Also called: Gaussian Particle Approximation, Gaussian Particle Rendering, VDB to Gaussian Conversion

## Overview
This method converts OpenVDB volumetric datasets into a set of non-overlapping 3D Gaussian particles to enable memory-efficient, lossy representation with Level of Detail (LOD) support [S1, unofficial]. It solves the problem of rendering large, sparse volumetric data in real-time by replacing hierarchical grid traversal with hardware-accelerated ray tracing of Gaussian primitives [S1, unofficial]. Unlike sibling methods that often use overlapping Gaussians or neural networks, this approach strictly maps non-overlapping OpenVDB leaf nodes to axis-aligned Gaussian ellipsoids or spheres, allowing compatibility with standard Gaussian mixture rendering pipelines while preserving the ability to apply transfer functions [S1, unofficial].

## How it works

### Inputs and Outputs
*   **Input:** An OpenVDB grid containing volumetric scalar fields or level-set signed distance fields [S1, unofficial].
*   **Output:** A rendered image $\hat{C}(\mathbf{r})$ for a given camera ray $\mathbf{r}$, and a GPU-resident data structure of Gaussian particles [S1, unofficial].

### Data Structures

**Gaussian Model**
A parent class containing device-side pointers to contiguous arrays allocated via `cudaMalloc` [S1, unofficial]. Each array stores properties for $N$ Gaussians:
1.  **Opacity ($\alpha$):** Scalar array. For volumes, this reflects the average scalar value of the voxel region [S1, unofficial]. For level sets, this is uniform [S1, unofficial].
2.  **Position ($\boldsymbol{\mu}$):** Array of 3D vectors in world space coordinates, derived from the centroid of the voxel region or bounding box [S1, unofficial].
3.  **Covariance ($\boldsymbol{\Sigma}$):** Array of diagonal vectors (3 floats) for ellipsoids or scalars (1 float) for spheres, representing the spatial extent in each axis [S1, unofficial].

**Acceleration Structures (OptiX)**
1.  **Geometry Acceleration Structure (GAS):** Built on the GPU using a CUDA device-side array of Axis-Aligned Bounding Boxes (AABBs) [S1, unofficial]. Each AABB encloses a single Gaussian particle, defined by its minimum and maximum coordinates in OpenVDB Index Space [S1, unofficial].
    *   Build Flags: `OPTIX_BUILD_FLAG_ALLOW_COMPACTION`, `OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES` [S1, unofficial].
2.  **Instance Acceleration Structure (IAS):** Stores the GAS instance with the OpenVDB Grid transform [S1, unofficial]. Visibility masks are set for all Gaussians to be visible for primary and continuation rays [S1, unofficial].

**HitGroupRecord**
A structure initialized for Gaussian particles rendering that specifies the shaders associated with the Gaussian primitive [S1, unofficial]. It contains a pointer to the `GaussianModel` object [S1, unofficial].

### Algorithm Steps

1.  **Data Generation (CPU):**
    *   Retrieve all leaf nodes from the OpenVDB Grid Tree using the OpenVDB API [S1, unofficial].
    *   For each leaf node (or cluster based on LOD), derive Gaussian properties:
        *   **Position:** Centroid of the voxel region [S1, unofficial].
        *   **Opacity:** Average scalar value of the active voxels in the region [S1, unofficial].
        *   **Covariance:** Diagonal vector of the 3x3 covariance matrix representing the spatial extent of the active voxels [S1, unofficial].
    *   *LOD Logic:*
        *   **Low LOD:** Each leaf node becomes a single Gaussian [S1, unofficial].
        *   **Medium LOD:** Dense leaf nodes merge into $4\times4\times4$ groups; sparse into $2\times2\times2$ groups [S1, unofficial].
        *   **High LOD:** Sparse leaf nodes contribute one Gaussian per active voxel; dense leaf nodes merge into $2\times2\times2$ blocks [S1, unofficial].
    *   *Note:* Tiled leaf nodes (homogeneous regions) are excluded from Gaussian creation as their value is stored in the parent node's value mask [S1, unofficial].

2.  **Data Transfer (CPU to GPU):**
    *   Copy all Gaussian properties (opacity, world position, covariance) to contiguous device-side buffers using `cudaMalloc` and `cudaMemcpy` [S1, unofficial].
    *   Store device pointers in a `GaussianModel` object added to the OptiX Shader Binding Table (SBT) [S1, unofficial].

3.  **Acceleration Structure Build (GPU):**
    *   Build the GAS using the array of AABBs derived from the Gaussian extents [S1, unofficial].
    *   Build the IAS linking the GAS to the OpenVDB grid transform [S1, unofficial].

4.  **Ray Tracing Loop (GPU, OptiX):**
    *   Shoot primary rays from the camera using the `__raygen__` program [S1, unofficial].
    *   **Intersection Test (`__intersection__`):**
        *   Use the primitive index to retrieve the Gaussian AABB [S1, unofficial].
        *   Perform ray-box intersection with the world AABB [S1, unofficial].
        *   If intersected, retrieve the Gaussian's center $\boldsymbol{\mu}$ and inverse covariance $\boldsymbol{\Sigma}^{-1}$ [S1, unofficial].
        *   Transform the ray into the Gaussian's local space [S1, unofficial].
        *   Solve the quadratic equation for the ellipsoid/sphere intersection to find entry ($t_0$) and exit ($t_1$) distances [S1, unofficial].
        *   Store $t_0$ and $t_1$ in the payload and exit early [S1, unofficial].
    *   **Ray Marching and Density Evaluation (`__closesthit__`):**
        *   Step along the ray within $[t_0, t_1]$ using a predefined step size $\Delta t$ based on the distance between entry and exit points [S1, unofficial].
        *   For each sample point $\mathbf{x}_k$:
            *   Compute difference $\boldsymbol{\delta} = \mathbf{x}_k - \boldsymbol{\mu}$ [S1, unofficial].
            *   Compute squared Mahalanobis distance $D^2 = \boldsymbol{\delta}^\top \boldsymbol{\Sigma}^{-1} \boldsymbol{\delta}$ [S1, unofficial].
            *   Evaluate density $\rho_k = \exp(-D^2/2)$ [S1, unofficial].
            *   Compute volume factor $V_f = 1/\det(\boldsymbol{\Sigma})$ [S1, unofficial].
            *   Calculate absorption $A_k = \rho_k \cdot \Delta t \cdot V_f$ [S1, unofficial].
            *   Update color: $C \leftarrow C + T_k \cdot c(\sigma_k) \cdot A_k$ [S1, unofficial].
            *   Update transmittance: $T_{k+1} = T_k \cdot \exp(-A_k)$ [S1, unofficial].
            *   Where $c(\sigma_k)$ is the scattering color derived from opacity via a transfer function (colormap lookup) [S1, unofficial].
    *   **Ray Continuation:**
        *   Advance ray origin: $\mathbf{o}_{new} = \mathbf{o} + \mathbf{d} \cdot (t_1 - t_0)$ [S1, unofficial].
        *   Recursively trace the next ray segment using `optixTrace` with `RAY_TYPE_RADIANCE` [S1, unofficial].
    *   **Termination:**
        *   Stop if transmittance falls below a threshold or `recursion_depth` exceeds `max_depth` (e.g., 10) [S1, unofficial].
        *   Final color: $C_{final} = C + T_{final} \cdot \text{background}$ [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_gaussians(vdb_grid, lod_mode):
    gaussians = []
    for leaf in vdb_grid.get_leaf_nodes():
        if leaf.is_tiled(): continue
        if lod_mode == "Low":
            gaussians.append(make_gaussian(leaf, leaf.get_centroid(), leaf.get_avg_scalar(), leaf.get_extent()))
        elif lod_mode == "Medium":
            clusters = cluster_voxels(leaf, dense_size=4, sparse_size=2)
            for c in clusters: gaussians.append(make_gaussian(c, c.centroid, c.avg_scalar, c.extent))
        elif lod_mode == "High":
            if leaf.is_sparse():
                for v in leaf.active_voxels(): gaussians.append(make_gaussian(v, v.centroid, v.scalar, v.extent))
            else:
                clusters = cluster_voxels(leaf, dense_size=2, sparse_size=2)
                for c in clusters: gaussians.append(make_gaussian(c, c.centroid, c.avg_scalar, c.extent))
    return gaussians

def make_gaussian(source, pos, opacity, cov_diag):
    inv_cov = [1.0/c for c in cov_diag]
    det = cov_diag[0] * cov_diag[1] * cov_diag[2]
    return {'pos': pos, 'opacity': opacity, 'cov_diag': cov_diag, 'inv_cov': inv_cov, 'det': det}

def cluster_voxels(leaf, dense_size, sparse_size):
    clusters = []
    voxels = leaf.get_active_voxels()
    size = sparse_size if leaf.is_sparse() else dense_size
    for i in range(0, len(voxels), size**3):
        group = voxels[i:i+size**3]
        if len(group) == 0: continue
        centroid = sum(v.coords for v in group) / len(group)
        avg_scalar = sum(v.scalar for v in group) / len(group)
        extent = [max(v.coords[j] for v in group) - min(v.coords[j] for v in group) for j in range(3)]
        clusters.append(type('Cluster', (), {'centroid': centroid, 'avg_scalar': avg_scalar, 'extent': extent})())
    return clusters

def intersect_aabb(origin, direction, aabb):
    t_min = (aabb.min - origin) / direction
    t_max = (aabb.max - origin) / direction
    t0 = max(min(t_min), min(t_max))
    t1 = min(max(t_min), max(t_max))
    return (t0, t1) if t0 <= t1 else (None, None)

def intersect_ellipsoid(origin, direction, g):
    p = origin - g['pos']
    a = sum(d*d/c for d, c in zip(direction, g['cov_diag']))
    b = 2.0 * sum(p[i]*direction[i]/g['cov_diag'][i] for i in range(3))
    c = sum(p[i]*p[i]/g['cov_diag'][i] for i in range(3)) - 1.0
    disc = b*b - 4*a*c
    if disc < 0: return None, None
    sqrt_disc = disc**0.5
    t0 = (-b - sqrt_disc) / (2*a)
    t1 = (-b + sqrt_disc) / (2*a)
    return (t0, t1) if t1 >= 0 else (None, None)

def ray_trace_gaussians(ray_origin, ray_dir, gaussians, ias, max_depth=10, threshold=1e-4):
    color = [0.0, 0.0, 0.0]
    transmittance = 1.0
    depth = 0
    current_o = ray_origin
    current_d = ray_dir
    background_color = [0.0, 0.0, 0.0]

    while depth < max_depth:
        t0, t1 = intersect_aabb(current_o, current_d, ias)
        if t0 is None: break
        for g in gaussians_in_aabb(t0, t1, ias):
            t_entry, t_exit = intersect_ellipsoid(current_o, current_d, g)
            if t_entry is not None:
                step_size = (t_exit - t_entry) / 4.0
                t = t_entry
                while t < t_exit:
                    x_k = current_o + current_d * t
                    delta = [x_k[i] - g['pos'][i] for i in range(3)]
                    D2 = sum(delta[i]*g['inv_cov'][i]*delta[i] for i in range(3))
                    density = exp(-D2 / 2.0)
                    volume_factor = 1.0 / g['det']
                    absorption = density * step_size * volume_factor
                    scattering_color = lookup_transfer_function(g['opacity'])
                    color = [color[i] + transmittance * scattering_color[i] * absorption for i in range(3)]
                    transmittance *= exp(-absorption)
                    t += step_size
                    if transmittance < threshold: break
                current_o = [current_o[i] + current_d[i] * t_exit for i in range(3)]
                depth += 1
                break
            else:
                break
        else:
            break
    return [color[i] + transmittance * background_color[i] for i in range(3)]
```

### Parameters
*   **Grid Layout:** The '5-4-3' variant is used for explanations and samples [S1, unofficial]. Top-level ('5-level') nodes are $25\times25\times25$ (32,768 children) [S1, unofficial]. Intermediate ('4-level') nodes are $24\times24\times24$ (4,096 children) [S1, unofficial]. Leaf ('3-level') nodes contain 512 voxels ($23\times23\times23$ relative to parent) [S1, unofficial].
*   **Masks:** Child mask (1 bit per child, marks active sub-tree) and Value mask (1 bit per child, marks 'Tile' status) [S1, unofficial].
*   **Ray Type:** `RAY_TYPE_RADIANCE` for purely forward-ray-marching [S1, unofficial].

### Edge Cases and Pitfalls
*   **Non-overlapping Constraint:** The implementation uses non-overlapping Gaussians because OpenVDB leaf nodes are strictly non-overlapping [S1, unofficial]. This limits the model to three overarching refinement levels and introduces lossiness [S1, unofficial].
*   **NanoVDB Incompatibility:** NanoVDB does not support device-side traversal of the Grid Tree or device-side iterators/accessors [S1, unofficial]. This creates a bottleneck for random access required in ray-BVH or ray-particle intersections [S1, unofficial]. Therefore, NanoVDB cannot be used for 3D Gaussian generation or rendering in this pipeline; OpenVDB must be used for generation [S1, unofficial].
*   **OptiX Register Constraint:** Propagating state via recursive `optixTrace` calls is limited by OptiX’s 8-payload register constraint, causing sub-optimal accumulation and inconsistent resetting of payload values [S1, unofficial].
*   **Transfer Functions:** Color is not baked into the Gaussian primitives; instead, scattering color $c(\sigma_k)$ is derived from opacity via transfer function colormap lookups during the radiance accumulation step [S1, unofficial].

## Operating characteristics

*   **Time Complexity:** Rendering performance is consistently above 150 FPS for tested datasets (bunny_cloud, explosion, fire, utahteapot, venusstatue, dragon) across all LODs, even with millions of Gaussians [S1, unofficial].
*   **Memory Complexity:**
    *   **High LOD:** Dragon dataset uses 546MB and 23.3M Gaussians [S1, unofficial].
    *   **Low LOD:** Dragon dataset uses 174.4MB and 7.4M Gaussians [S1, unofficial].
    *   Storage includes global position (3 floats), covariance (1 float for spheres, 3 for ellipsoids), and opacity (1 float) [S1, unofficial].
*   **Strengths:** Real-time performance via hardware-accelerated ray tracing (OptiX); memory efficiency through sparse VDB representation and LOD; support for transfer functions [S1, unofficial].
*   **Limitations:** Lossy representation due to non-overlapping constraint; inability to use NanoVDB for generation; register constraints in recursive tracing [S1, unofficial].
*   **When to use:** Scientific visualization (SciVis) applications requiring real-time rendering of large, sparse volumetric datasets [S1, unofficial].
*   **When not to use:** Applications requiring photorealistic rendering with shadow/scattering rays or precise surface reconstruction, as the renderer is strictly forward-ray-marching for scientific visualization and uses a lossy non-overlapping constraint [S1, unofficial].

## Background

*   **Origin:** The method was introduced in the paper "3D Gaussian Particle Approximation of VDB Datasets: A Study for Scientific Visualization" [S1, unofficial].
*   **History:** It builds on the popularity of 3D Gaussian approximation in stereoscopic image-to-3D scene conversion (Gaussian Splatting) [12] and earlier SciVis work by Jang et al. [11] [S1, unofficial]. It integrates OpenVDB for memory compaction and OptiX for hardware acceleration [S1, unofficial].
*   **Usage:** Used in NVIDIA OptiX-based rendering pipelines for SciVis [S1, unofficial].

## Sources

[S1] 3D Gaussian Particle Approximation of VDB Datasets: A Study for Scientific Visualization, https://www.emergentmind.com/papers/2504.04857, fetched 2026-10-29 (unofficial)
