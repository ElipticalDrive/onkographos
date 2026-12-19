# Sparse Voxelization with Hierarchical LoD

Also called: Fabre et al. voxelization, Fast Voxelization and Level of Detail for Microgeometry Rendering

## Overview
Sparse Voxelization with Hierarchical LoD is a voxelization pipeline designed for high-frequency sparse geometric objects, such as fibers, hair, and thin planes, which processes volumetric data into multiple Levels of Detail (LoD) while preserving appearance information by separating geometric/directional data from material properties [S1]. It sets itself apart from standard voxelization by explicitly handling microgeometry through subsampling and directional histogram fitting (SGGX), avoiding the artifacts common in fixed-resolution grids when representing thin structures [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D primitive collection (triangle mesh or spline collection) and a target resolution for the voxel grid [S1].
*   **Output:** A hierarchical sparse voxel structure (blocks/levels) containing aggregated directional data (SGGX distributions) and material properties [S1].

**Data Structures:**
The method uses a hierarchical block structure [S1].
1.  **Node Data (Per Sample/Initial Node):**
    *   Translation $p=(x,y,z) \in \mathbb{R}^3$ [S1].
    *   Normal $n=(n_x,n_y,n_z) \in \mathbb{R}^3$ with $\|n\|=1$ [S1].
    *   Tangent $t=(t_x,t_y,t_z) \in \mathbb{R}^3$ with $\|t\|=1$ [S1].
    *   Properties ID: 32-bit integer $id \in \mathbb{Z}^{32}$ [S1].
2.  **Per Sample Data Structure:**
    *   2nd level index: integer (4 bytes) [S1].
    *   3rd level index: integer (4 bytes) [S1].
    *   Tangent data: u-integer (3x1 bytes) [S1].
    *   Normal data: u-integer (3x1 bytes) [S1].
    *   Material ID: u-integer (4 bytes) [S1].

**Parameters:**
*   $B(b_{min}, b_{max})$: Global bounding box of the input model [S1].
*   $\delta$: Maximum generation radius (e.g., max yarn radius, max triangle edge length) [S1].
*   $Resolution$: Target resolution. The paper defines a global resolution derived from per-axis resolutions $Resolution_i$ as $Resolution = \sqrt[3]{\prod_{i=1}^3 Resolution_i}$ [S1].
*   $S_{block}$: Block size [S1].

**Numbered Steps:**

1.  **Bounding Box and Coordinate Transformation:**
    Compute the global bounding box $B(b_{min}, b_{max})$ and maximum generation radius $\delta$ [S1]. Transform node data from global space to normalized coordinates in range $[0, Resolution)$ [S1]:
    $$ P_{normalized} = \frac{P - b_{min}}{b_{max} - b_{min}} $$
    $$ P_{volume} = P_{normalized} * Resolution $$
    [S1]

2.  **First-Level Block Generation and Pruning:**
    Run a parallel GPU kernel to generate maximum nodes for first-level blocks [S1]. Identify and discard empty blocks by checking control nodes using a distance function [S1]. Compute the block position $P_{block}$ and relative position $P_{relative}$:
    $$ P_{block} = S_{block} * I_{block} $$
    $$ P_{relative} = \frac{P_{volume} - P_{block}}{S_{block}} $$
    [S1]
    Compute the distance metric $D$ to determine if a node can generate samples within the block:
    $$ Q = P_{relative} - \frac{2}{2} $$
    $$ D = \| \max(Q, 0) \| + \min(\max(Q_x, Q_y, Q_z), 0) $$
    [S1]
    Discard nodes where $D \ge \delta^2$ [S1]. This ensures nodes outside the block but within generation radius $\delta$ are considered, while those too far are ignored [S1].

3.  **Masking and Stencil Generation:**
    Initialize a CPU flat array with space for the number of nodes per block and an extra counter [S1]. Use a kernel to write the number of valid nodes and their IDs for each block [S1]. Copy the mask to CPU to identify empty first-level blocks and generate an axis-aligned stencil for volumetric path tracing [S1].

4.  **Sparse Data Sampling (Subsampling):**
    For non-empty blocks, run three kernels: prepare initial nodes to interpolate (reorder/duplicate/generate data), subsample the data, and generate voxel nodes from new samples [S1]. For splines (Catmull-Rom), define the spline from 4 points and generate additional samples using linear spline interpolation [S1]. For triangles, generate additional points on the surface using barycentric coordinates [S1]. Distribute samples equally based on kernel indices (not random) [S1]. For triangles, weight sample count by relative area to the largest triangle in the model [S1].

5.  **Sample Gathering:**
    Move samples to a grid-like structure [S1]. Save only the last sample generated at each voxel asynchronously to avoid implicit ordering of draw calls [S1]. Order samples by second-level block ID [S1]. Use a kernel to detect vector positions where the ID changes to determine block start positions and sample counts [S1].

6.  **Directional Data Aggregation:**
    Compute a distribution histogram for directional data (normals/tangents) at every voxel with density $> 0$ [S1]. Fit each computed histogram to an SGGX function [18] to encode the distribution using 6 values, enabling easy sampling and aggregation [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sparse_voxelization_hierarchical_lod(primitives, resolution, block_size, max_gen_radius):
    # 1. Bounding Box and Transformation
    b_min = [float('inf')] * 3
    b_max = [float('-inf')] * 3
    for node in primitives.nodes:
        for i in range(3):
            if node.p[i] < b_min[i]: b_min[i] = node.p[i]
            if node.p[i] > b_max[i]: b_max[i] = node.p[i]
            
    for node in primitives.nodes:
        node.p_normalized = [(node.p[i] - b_min[i]) / (b_max[i] - b_min[i]) for i in range(3)]
        node.p_volume = [p * resolution for p in node.p_normalized]

    # 2. First-Level Block Generation
    blocks = {}
    for node in primitives.nodes:
        i_block = [int(p // block_size) for p in node.p_volume]
        block_key = tuple(i_block)
        
        if block_key not in blocks:
            blocks[block_key] = []
        
        p_block = [block_size * idx for idx in i_block]
        p_relative = [(node.p_volume[i] - p_block[i]) / block_size for i in range(3)]
        q = [p_relative[i] - 1.0 for i in range(3)] # 2/2 = 1
        q_max = [max(v, 0.0) for v in q]
        q_min = min(max(q[0], q[1], q[2]), 0.0)
        d = math.sqrt(sum(v**2 for v in q_max)) + q_min
        
        if d < max_gen_radius ** 2:
            blocks[block_key].append(node)

    # 3. Masking
    empty_blocks = [k for k, v in blocks.items() if len(v) == 0]
    # Sources do not specify the exact stencil generation algorithm [G]
    stencil = [] 

    # 4. Sampling and 5. Gathering
    for block_key, nodes in blocks.items():
        if len(nodes) == 0:
            continue
            
        # Sources do not specify the exact node preparation algorithm [G]
        prepared_nodes = nodes 
        
        samples = []
        for node in prepared_nodes:
            if node.type == 'spline':
                # Catmull-Rom: define from 4 points, linear interpolation
                spline_points = [node.p] # Placeholder for 4-point spline definition
                sub_samples = []
                for t in range(10): # Kernel indices
                    sub_samples.append({'p': spline_points[0], 'type': 'spline'})
                samples.extend(sub_samples)
            elif node.type == 'triangle':
                # Barycentric sampling
                area_weight = node.area / max_area_in_model
                num_samples = int(base_samples * area_weight)
                sub_samples = []
                for _ in range(num_samples):
                    sub_samples.append({'p': node.p, 'type': 'triangle'})
                samples.extend(sub_samples)
        
        # Gather samples to grid
        voxel_grid = {}
        for sample in samples:
            voxel_id = tuple([int(p // block_size) for p in sample['p']])
            voxel_grid[voxel_id] = sample # Overwrites, keeping last

        # Order by second-level block ID
        ordered_samples = sorted(voxel_grid.values(), key=lambda s: voxel_grid.index(s) if s in voxel_grid else 0)
        
        # Detect block boundaries
        block_boundaries = []
        for i in range(1, len(ordered_samples)):
            if voxel_grid[ordered_samples[i]] != voxel_grid[ordered_samples[i-1]]:
                block_boundaries.append(i)
        
        # 6. Directional Aggregation
        for i, boundary in enumerate(block_boundaries):
            start = block_boundaries[i-1] if i > 0 else 0
            block_samples = ordered_samples[start:boundary]
            if len(block_samples) == 0:
                continue
            # Sources do not specify the exact histogram computation algorithm [G]
            hist = []
            # Sources do not specify the exact SGGX fitting algorithm [G]
            sggx_params = []
            # Sources do not specify the exact leaf node storage algorithm [G]
            leaf_node = {'voxel_id': block_samples[0]['voxel_id'], 'sggx': sggx_params, 'material_id': block_samples[0].material_id}

    return stencil, voxel_grid
```

**Edge Cases and Pitfalls:**
*   **Implicit Ordering:** Previous algorithms suffered from implicit ordering of draw calls [S1]. This method avoids this by ordering nodes in the GPU and saving only the last sample per voxel [S1].
*   **Memory Usage:** Memory requirements scale with the number of samples generated, not just voxel resolution, preventing waste in empty voxels [S1].
*   **Sampling Bias:** Random sampling is not feasible on GPU; equally distributed samples based on kernel indices are used instead [S1].

## Operating characteristics
*   **Time Complexity:** Dominated by the parallel GPU kernels for sampling and histogram fitting [S1]. The subsampling step depends on the sparsity and resolution; higher output resolutions require more sub-samples for sparse inputs [S1].
*   **Memory Complexity:** Scales with the number of valid samples and voxels, not the full volume grid [S1]. Empty voxels do not consume memory [S1].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Resolution scales dramatically without wasting memory in empty voxels [S1].
*   **Strengths:** Efficiently handles high-frequency sparse details (fibers, hair) without rasterization artifacts [S1]. Preserves appearance information via SGGX fitting [S1].
*   **Limitations:** Requires careful tuning of $\delta$ and subsampling rates [G]. SGGX fitting adds computational overhead per voxel [S1].
*   **When to Use:** Microgeometry rendering, fibers, hair, thin planes [S1].
*   **When Not to Use:** Dense, volumetric media where simple density fields suffice, or when hardware lacks efficient parallel histogram fitting capabilities [G].

## Background
The method was introduced by Javier Fabre et al. in "Fast Voxelization and Level of Detail for Microgeometry Rendering" [S1]. It addresses the complexity of aggregating fine sparse details into coarser blocks, a task that usually implies rasterization and fixed-size memory allocation for sub-block grids [S1]. The approach leverages SGGX functions [18] for directional data representation and correlates media [51, 52] for density occupation [S1].

## Sources
[S1] Fast Voxelization and Level of Detail for Microgeometry Rendering, https://doi.org/10.48550/arxiv.2604.13191, fetched 2026-10-26
