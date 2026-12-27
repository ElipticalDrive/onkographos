# Empty-space skipping

Also called: ESS, Early Ray Termination (ERT), Empty Region Skipping, Empty Space Rendering, Empty space culling

## Overview
Empty-space skipping is an acceleration technique for volume rendering that reduces computational cost by avoiding the evaluation of samples in regions of the volume that are transparent or contain no relevant data [S1, S2, S3, S4, S5, unofficial][S6][S7, S8, S9, unofficial][S10][S11, book][S12, S13, S14, S15, S16, S17, unofficial][S18][S19, S20, unofficial]. It solves the problem of wasted computation when ray marching through large empty regions, which is a primary bottleneck in direct volume rendering (DVR) [S5, S7, unofficial]. Unlike [Early Stop](1790-early-stop.md) which terminates rays based on accumulated opacity, empty-space skipping uses auxiliary data structures (e.g., octrees, occupancy grids, bounding volumes) to predict empty regions *before* or *during* sampling, allowing the ray to "jump" over them [S2, S3, S4, S8, S9, unofficial]. It differs from [Bounding Volume Culling](1239-bounding-volume-culling.md) by operating on the internal density distribution of the volume rather than just the external bounding box, and from [Russian Roulette](1371-russian-roulette.md) by being a deterministic culling method rather than a probabilistic one [S1, S5, unofficial].

## How it works
Empty-space skipping relies on an auxiliary data structure that encodes the occupancy or density bounds of volume regions [S2, S8, S9, unofficial]. The specific implementation varies by structure (see Subtopics), but the general algorithmic flow for a ray marching loop is as follows [S12, unofficial].

### Inputs and Outputs
*   **Inputs:**
    *   Ray origin $\mathbf{o}$ and direction $\mathbf{d}$ (normalized) [S4, S5, unofficial].
    *   Volume dataset $V$ (scalar field) [S4, unofficial].
    *   Transfer function $TF$ mapping scalar values to color/opacity [S4, unofficial].
    *   Acceleration structure $A$ (e.g., Octree, Occupancy Grid, Bounding Hull) [S12, unofficial].
    *   Sampling parameters: step size $\Delta$, maximum steps $N_{max}$ [S4, unofficial].
*   **Outputs:**
    *   Accumulated color $C_{acc}$ and opacity $\alpha_{acc}$ [S1, unofficial].

### Data Structures
The acceleration structure $A$ varies. Common layouts include:
1.  **Octree/Min-Max:** Each node stores $(min\_val, max\_val)$ for the scalar range in its bounding box [S8, S9, unofficial].
2.  **Occupancy Grid:** A 3D texture or grid where each voxel is a binary flag (occupied/empty) based on a density threshold [S4, S5, unofficial][S18].
3.  **Bounding Hull:** A set of primitives (triangles/quads) enclosing the non-empty volume [S3, unofficial].
4.  **Distance Map:** A texture storing the distance to the nearest non-empty voxel for each voxel [S4, unofficial].

### Algorithm Steps
1.  **Initialization:**
    *   Initialize $C_{acc} = (0,0,0,0)$, $\alpha_{acc} = 0$ [S4, unofficial].
    *   Determine ray entry point. If using a bounding hull, intersect ray with hull to find start $t_{start}$ [S3, unofficial]. If using a grid, start at near plane or use coherence to estimate start [S10].
    *   Calculate step vector: $\mathbf{s} = \text{normalize}(\mathbf{d}) \cdot \text{ray\_length} / (N_{max} - 1)$ [S4, unofficial].

2.  **Ray Marching Loop:**
    While $\alpha_{acc} < \alpha_{thresh}$ and $t < t_{end}$:
    a.  **Query Acceleration Structure:**
        *   Determine the current region of the ray based on position $\mathbf{p} = \mathbf{o} + t \cdot \mathbf{d}$ [S4, unofficial].
        *   If using **Min-Max/Octree**: Check if the current node's $max\_val$ is below the opacity threshold defined by $TF$ [S8, S9, unofficial]. If so, the region is empty. Jump to the next node boundary or skip a fixed number of steps [S8, S9, unofficial].
        *   If using **Occupancy Grid/Distance Map**: Sample the grid at $\mathbf{p}$ [S4, S5, unofficial]. If the value indicates empty space, calculate a skip distance [S4, unofficial][S6]. For distance maps, the skip distance is proportional to the stored distance value [S4, unofficial]. For occupancy grids, skip samples located in empty regions identified during marching [S5, unofficial].
        *   If using **Bounding Hull**: If the ray is inside the hull, proceed. If outside, skip until re-entry or exit [S3, unofficial].
    b.  **Update Position:**
        *   If empty space is detected, advance $t$ by the skip distance $\Delta_{skip}$. $\Delta_{skip}$ is typically a multiple of $\Delta$ (e.g., $6\Delta$) or derived from the structure [S6][S4, unofficial].
        *   If non-empty space is detected, advance $t$ by $\Delta$ [S4, unofficial].
    c.  **Sample Volume:**
        *   Evaluate $V$ at $\mathbf{p}$ [S4, unofficial].
        *   Compute sample color $C_{sample}$ and opacity $\alpha_{sample}$ using $TF$ [S4, unofficial].
    d.  **Composite:**
        *   Update accumulated values using front-to-back compositing:
            $$ C_{acc} = C_{acc} + C_{sample} \cdot \alpha_{sample} \cdot (1 - \alpha_{acc}) $$
            $$ \alpha_{acc} = \alpha_{acc} + \alpha_{sample} \cdot (1 - \alpha_{acc}) $$
    e.  **Early Termination Check:**
        *   If $\alpha_{acc} > \alpha_{thresh}$ (e.g., 0.98) or transmittance $T = 1 - \alpha_{acc} < T_{thresh}$ (e.g., $10^{-4}$), break loop [S1, S5, unofficial].

### Pseudocode (Generic Block ESS with Distance Map)
This pseudocode implements the Block Empty Space Skipping variant using a distance map, as detailed in [S4, unofficial]. It is self-contained and valid Python.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def ray_march_with_ess(ray_origin, ray_dir, volume_data, volume_size, distance_map, 
                       distance_map_size, tf_data, tf_size, sampling_factor, ess_type, dithering_mode=1):
    """
    ray_origin: tuple of 3 floats
    ray_dir: tuple of 3 floats (normalized)
    volume_data: 3D list or array of floats
    volume_size: tuple of 3 ints (dimensions)
    distance_map: 3D list or array of floats
    distance_map_size: tuple of 3 ints
    tf_data: 2D list or array of vec4
    tf_size: tuple of 2 ints
    sampling_factor: float
    ess_type: int (1=Block, 2=Chebyshev)
    dithering_mode: int (1=procedural, 2=noise texture)
    """
    # 1. Initialize parameters
    dim_max = max(volume_size)
    ray_length = math.sqrt(sum(d*d for d in ray_dir))
    n_steps = math.ceil(dim_max * ray_length * sampling_factor)
    if n_steps < 1:
        n_steps = 1
    step_vector = tuple(d / (n_steps - 1) for d in ray_dir)
    
    # Distance map parameters
    dim_dist = distance_map_size
    block_size = tuple(math.ceil(volume_size[i] / dim_dist[i]) for i in range(3))
    volume_to_dist_map = tuple(volume_size[i] / (block_size[i] * dim_dist[i]) for i in range(3))
    step_dist_texel = tuple(step_vector[i] * volume_size[i] / block_size[i] for i in range(3))
    step_dist_texel_inv = tuple(1.0 / step_dist_texel[i] for i in range(3))
    
    # Dithering (procedural hash [G])
    random_val = math.modf(math.sin(12.9898) * 43758.5453)[0]
    
    # 2. Ray Marching Loop
    out_color = [0.0, 0.0, 0.0, 0.0]
    i = 0
    i_min = 0
    
    while i < n_steps:
        # Calculate sampling position
        sampling_pos = tuple(ray_origin[j] + (i + random_val) * step_vector[j] for j in range(3))
        
        # Map to distance map coordinates
        pos_dist_map = tuple(volume_to_dist_map[j] * sampling_pos[j] for j in range(3))
        u = tuple(pos_dist_map[j] * dim_dist[j] for j in range(3))
        u_i = tuple(max(0, min(dim_dist[j] - 1, math.floor(u[j]))) for j in range(3))
        
        # Fetch distance/occupancy value
        dist = distance_map[u_i[0]][u_i[1]][u_i[2]]
        
        # Calculate fractional offset
        r = tuple(max(-1.0, min(0.0, u_i[j] - u[j])) for j in range(3))
        
        # Calculate step delta
        i_delta_xyz = []
        for j in range(3):
            step_val = 1.0 if step_dist_texel_inv[j] > 0 else 0.0
            if ess_type == 1: # Block ESS
                val = (step_val + r[j]) * step_dist_texel_inv[j]
            else: # Chebyshev ESS
                sign_v = 1.0 if step_dist_texel_inv[j] > 0 else -1.0
                val = (step_val + sign_v * dist + r[j]) * step_dist_texel_inv[j]
            i_delta_xyz.append(val)
            
        i_delta = max(1, math.ceil(min(i_delta_xyz)))
        
        # Handle backtracking if dist is 0
        if dist == 0:
            i_delta_backwards = -math.ceil(sampling_factor)
            i = max(i + i_delta_backwards, i_min)
            if i < 0: 
                i = 0
            continue
            
        # Update loop index
        i += i_delta
        
        # Check bounds
        if i >= n_steps:
            break
            
        # Sample Volume
        voxel_value = get_volume_intensity(sampling_pos, volume_data, volume_size)
        
        # Transfer Function
        color = texture_lookup(tf_data, tf_size, voxel_value)
        
        # Gamma correction
        color[3] = color[3] ** 2.2
        
        # Lighting (simplified)
        # gradient = get_gradient(...)
        # normal = normalize(-gradient[:3])
        # diffuse = max(0.0, dot(normal, light_dir))
        # color[:3] = tuple(c * (1.0 + diffuse) for c in color[:3])
        
        # Composite
        color[3] = min(1.0, max(0.0, 1.0 * (1.0 - (1.0 - color[3]) ** (1.0 / sampling_factor))))
        color[:3] = tuple(c * color[3] for c in color[:3])
        out_color[:3] = [out_color[j] + (1.0 - out_color[3]) * color[j] for j in range(3)]
        out_color[3] = out_color[3] + color[3] * (1.0 - out_color[3])
        
        # Early Ray Termination
        if out_color[3] > 0.98:
            out_color[3] = 1.0
            break
            
    return out_color

def get_volume_intensity(pos, volume_data, volume_size):
    idx = tuple(max(0, min(volume_size[j]-1, int(pos[j] * volume_size[j]))) for j in range(3))
    return volume_data[idx[0]][idx[1]][idx[2]]

def texture_lookup(tf_data, tf_size, value):
    idx = tuple(max(0, min(tf_size[j]-1, int(value * tf_size[j]))) for j in range(2))
    return tf_data[idx[0]][idx[1]]
```

### Parameters
*   **$\alpha_{thresh}$**: Opacity threshold for early termination. Typical value: $0.98$ [S4, unofficial].
*   **$T_{thresh}$**: Transmittance threshold for early termination. Typical value: $10^{-4}$ [S5, unofficial].
*   **$\alpha_{thre}$**: Opacity threshold for considering a region "empty" in occupancy grids. Typical value: $10^{-2}$ [S5, unofficial].
*   **$n$**: Multiple of normal step size for empty space skipping. Typical value: $6$ [S6].
*   **$essType$**: Integer flag selecting ESS variant (1=Block, 2=Chebyshev) [S4, unofficial].

### Edge Cases and Pitfalls
*   **Degenerate Rays:** Rays with infinite length, NaN components, or length $> \sqrt{3}$ should be terminated immediately to prevent performance regressions [S4, unofficial].
*   **Backtracking:** When empty space is detected but the distance map indicates 0 (or minimal distance), the algorithm may need to backtrack to the last occupied step to avoid skipping over valid data [S4, unofficial].
*   **Transfer Function Dependency:** Empty space is defined by the transfer function [S1, S20, unofficial]. A region empty for one TF may be opaque for another [S1, S20, unofficial]. Static structures may require reconstruction if TF changes significantly [S1, S20, unofficial].
*   **Load Imbalance:** In parallel rendering, tiles with less volume coverage calculate fewer steps, causing load imbalance [S15, unofficial].
*   **Intermediate Pass Overhead:** In some GPU implementations, an intermediate pass is required to check for empty space and update Z-values, which cannot be discarded even if Early Ray Termination is active, because the alpha channel is used for ERT flags [S8, unofficial].

## Subtopics

### [Ray Marcher with Macrocell Empty Space Skipping](1009-ray-marcher-with-macrocell-empty-space-skipping.md)
Divides a volume into coarse macrocells with precomputed boolean occupancy flags. It sets itself apart from sibling methods like [Empty Space Skipping with Orthogonal BSP Tree](1054-empty-space-skipping-with-orthogonal-bsp-tree.md) and [Empty Space Skipping with Octree](1610-empty-space-skipping-with-octree.md) by using a fixed, uniform grid hierarchy rather than a dynamic tree structure. Choose it for simplicity and when operating on precomputed boolean flags derived from transfer-function-dependent densities.

### [Empty Space Skipping with Orthogonal BSP Tree](1054-empty-space-skipping-with-orthogonal-bsp-tree.md)
Partitions a volume into sub-volumes based on voxel properties and reorganizes them into an orthogonal Binary Space Partitioning (BSP) tree. It sets itself apart from sibling methods like [Empty Space Skipping with Octree](1610-empty-space-skipping-with-octree.md) by using an orthogonal BSP tree to handle arbitrary slicing plane orientations inherent in 3D texture rendering. Choose it for dynamic view-dependent culling in texture-based rendering.

### [Empty Space Skipping with Octree](1610-empty-space-skipping-with-octree.md)
Skips empty regions using an octree spatial data structure to reduce reconstruction samples. It differs from sibling methods like [Brick Classification and Empty Space Skipping](2830-brick-classification-and-empty-space-skipping.md) by storing conservative min/max scalar ranges at every node of a recursive tree. Choose it for hierarchical culling of semi-transparent volumes.

### [Spatial Skipping (Occupancy Grid)](1614-spatial-skipping-occupancy-grid.md)
Improves uniform sampling by identifying empty regions and skipping them, creating a transmittance estimator based on the ratio of occupied steps. Choose it for simplicity and low memory overhead in neural radiance fields.

### [Brick Classification and Empty Space Skipping](2830-brick-classification-and-empty-space-skipping.md)
Categorizes volume bricks into skipped (empty), early-terminated (saturated), or sampled states. It distinguishes itself from sibling methods by maintaining a shared, per-brick classification table on both host and GPU memory, enabling ray-guided feedback. Choose it for GPU-friendly feedback-driven optimization.

### [Free Space Skipping](4656-free-space-skipping.md)
Avoids computing expensive view-dependent color models for points in transparent or low-density regions by querying a hierarchy of density representations. Choose it for view-dependent color models.

### [Parallel Tree-Construction for Empty-Space Skipping](5037-parallel-tree-construction-for-empty-space-skipping.md)
Enables run-time re-construction of acceleration data structures for empty-space skipping, primarily to accommodate dynamic changes in the transfer function. Choose it for dynamic transfer functions.

### [Transfer-Function Independent Empty-Space Skipping](5038-transfer-function-independent-empty-space-skipping.md)
Stores visibility information in the acceleration structure independent of the transfer function, avoiding reconstruction after TF changes. Choose it for real-time TF adjustments without structural overhead.

### [Homogeneity Acceleration](5754-homogeneity-acceleration.md)
Extends empty-space skipping by approximating the contribution of uniform, non-empty regions instead of sampling them voxel-by-voxel. Choose it for reducing samples in homogeneous areas.

### TF-Adaptive Empty-Space Skip
A raymarch acceleration technique that skips volume cells provably contributing zero opacity by checking if the cell's stored max deviation is below a cutoff derived from live contrast/trim uniforms [S20, unofficial]. It declares a binding (the max pyramid) in the fragment shader and consults it coarse-to-fine (level 1, then level 0) before paying for a full-res sample [S20, unofficial]. When a skip occurs, it lands back on the fixed step grid defined by $t_{min} + jitter + k \cdot stepLength$ to ensure bit-identical results [S20, unofficial]. The cutoff is calculated as $cutoff = (deadband - 0.05)$, where $deadband$ is derived from $applyContrastWindow$; if cell max deviation $< cutoff$, the cell is skipped [S20, unofficial]. A pitfall is that in dense cosmic-web structures (volume-inside pose), the coarse+fine pyramid check rarely proves a cell empty, adding two $textureLoad$+slab-test pairs per step with no skip payoff, causing a net regression (+47% volume, +65% scalar-volume per-layer) [S20, unofficial].

## Operating characteristics
*   **Time Complexity:** Depends on the acceleration structure [S7, S5, unofficial]. Hierarchical methods like octrees reduce lookups compared to uniform grids [S7, unofficial]. Occupancy grids provide fast lookups but may increase memory bandwidth usage [S5, unofficial].
*   **Memory Complexity:** Additional memory for the acceleration structure [S9, S8, S4, unofficial]. Octrees require $O(N)$ nodes in worst case but typically less [S9, unofficial]. Occupancy grids require $O(N/8^3)$ or similar reduction depending on block size [S8, unofficial]. Distance maps require $O(N)$ storage [S4, unofficial].
*   **Measured Performance:** In [S8, unofficial], RC-β (with empty-space skipping) achieved 23.4 fps vs 4.8 fps (RC) for a Head dataset. In [S18], ESS increased rendering speed of a single shared MLP model from 1345 ms to 133 ms (approx. 10x speedup) with 5 MB storage overhead. In [S17, unofficial], BB-coefficients provided 2.3x to 5x performance gain.
*   **Strengths:** Significant speedup for sparse volumes; reduces memory bandwidth pressure by skipping texture fetches; compatible with GPU early-z tests [S8, unofficial].
*   **Limitations:** Overhead of structure traversal; structure construction time; sensitivity to transfer function changes (unless TF-independent); load imbalance in parallel rendering [S15, unofficial].
*   **When to Use:** Sparse volumes, large datasets with significant empty space, interactive applications requiring high frame rates [S15, unofficial][S18].
*   **When Not to Use:** Dense volumes with little empty space (overhead dominates); dynamic volumes requiring frequent structure updates (unless parallel construction is used); scenes with high load imbalance [S15, unofficial].

## Background
Empty-space skipping originated as a fundamental optimization in direct volume rendering to address the high computational cost of evaluating hundreds to thousands of samples per ray [S7, unofficial]. Early methods used bounding boxes to skip space before the first and after the last non-empty sample [S7, unofficial]. The technique evolved to use hierarchical structures like octrees [S9, unofficial] and min-max bricks [S8, unofficial] to skip internal empty regions. It has been widely used in GPU-based volume raycasting, including works by Klein et al. [S10] and Lee and Shin [S10], and is a core component of modern neural rendering accelerators like NerfAcc [S5, unofficial].

## Sources
[S1] GPU-Based Volume Ray-Casting with Advanced Illumination, https://doi.org/10.2312/egt.20091069, fetched 2026-10-26 (unofficial)
[S2] GPU volume rendering, http://www.slideserve.com/hilliard/volume-rendering-using-graphics-hardware, fetched 2026-10-26 (unofficial)
[S3] Volume Raycasting mit OpenCL, https://arxiv.org/abs/1609.01317v1, fetched 2026-10-26 (unofficial)
[S4] CalamityMichL/DVR_ESS_PDM, https://github.com/CalamityMichL/DVR_ESS_PDM, fetched 2026-10-26 (unofficial)
[S5] NerfAcc: A General NeRF Acceleration Toolbox, https://doi.org/10.48550/arxiv.2210.04847, fetched 2026-10-26 (unofficial)
[S6] Exploratory Performance Analysis and Tuning of Parallel Interactive Volume Visualization on Large Displays, https://doi.org/10.2312/eurovisshort.20151118, fetched 2026-10-26
[S7] Skalierbares Webbasiertes Volume Rendering großer biomedizinischer Datensätze, https://doi.org/10.34726/hss.2023.106203, fetched 2026-10-26 (unofficial)
[S8] [PDF] Acceleration Techniques for GPU-based Volume Rendering, https://www.cs.cit.tum.de/fileadmin/w00cfj/cg/Research/Publications/2003/Acceleration_Techniques_for_GPU-based_Volume_Rendering/vis03-rc.pdf, fetched 2026-10-26 (unofficial)
[S9] Volume Ray Casting Techniques and Applications using ..., https://halogenica.net/bin/graphics/volume-rendering-using-gpgpu/Thesis.pdf, fetched 2026-10-27 (unofficial)
[S10] Volume Visualization: A Technical Overview with a Focus on ..., https://pmc.ncbi.nlm.nih.gov/articles/PMC3138940/, fetched 2026-10-27
[S11] PDF Direct Volume Rendering, https://www.sci.utah.edu/~stevec/classes/cs5630/dvr.pdf, fetched 2026-10-27 (book)
[S12] PDF Direct Volume Rendering - KTH, https://www.kth.se/social/files/565e35dff27654457fb84363/08_VolumeRendering.pdf, fetched 2026-10-27 (unofficial)
[S13] PDF Volume Rendering - Isenberg, https://tobias.isenberg.cc/graphics/uploads/Class/07-volume-rendering.pdf, fetched 2026-10-28 (unofficial)
[S14] The Principles and Practice of Computed Tomography Volume Rendering, https://www.flyriver.com/g/ct-volume-rendering, fetched 2026-10-28 (unofficial)
[S15] Multi-core and Many-core Shared-memory Parallel Raycasting Volume Rendering Optimization and Tuning, https://digital.library.unt.edu/ark:/67531/metadc829701/?q=empty space skipping volume rendering, fetched 2026-10-28 (unofficial)
[S16] Qwen version of Ct Volume Rendering, https://www.flyriver.com/q/ct-volume-rendering, fetched 2026-10-29 (unofficial)
[S17] PDF GPU Isosurface Raycasting of Volume Datasets Based On Box-Splines, https://minho-kim-uos.github.io/papers/birs13.pdf, fetched 2026-10-29 (unofficial)
[S18] Representing Volumetric Videos as Dynamic MLP Maps, https://arxiv.org/abs/2304.06717, fetched 2026-10-29
[S19] Faster Neural Radiance Fields Inference — Chris Choy, https://chrischoy.org/posts/nerfs/, fetched 2026-10-29 (unofficial)
[S20] feat(volumes): raymarch acceleration — GPU pyramids, TF-adaptive skipping, cone LOD, https://github.com/rulkens/skymap/pull/556, fetched 2026-10-28 (unofficial)
