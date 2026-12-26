# AMR and Hierarchical Data Rendering

Also called: AlloVolume CUDA AMR Ray-casting Renderer

## Overview
AMR and Hierarchical Data Rendering refers to direct volume ray casting techniques designed to visualize Adaptive Mesh Refinement (AMR) datasets, which consist of nested grids of varying resolution rather than a single uniform voxel grid [S1, S3, S4, unofficial]. It addresses the challenge of rendering hierarchical data structures directly or via preprocessing, with approaches that either preserve the AMR hierarchy or resample it onto a uniform grid at the finest resolution [S4, unofficial].

## How it works
### Inputs and Outputs
*   **Input**: An AMR dataset consisting of a hierarchy of blocks (e.g., octree leaves), where each block defines a rectangular region of space with a specific resolution (grid dimensions) and data values [S3, S4, unofficial].
*   **Output**: A 2D image (frame buffer) containing the composited color and opacity for each pixel [G].

### Data Structures
1.  **AMR Hierarchy (Octree/KD-Tree)**: Nodes represent spatial regions [G]. Leaf nodes contain the actual scalar field data (voxels) and grid dimensions ($N_x, N_y, N_z$) [G]. Internal nodes define the bounding box and contain pointers to child nodes [G]. Some implementations (like AlloVolume) use a KD-Tree for fast ray-block intersection [S1, unofficial].
2.  **Transfer Function**: Maps scalar values to color $\mathbf{c}$ and opacity $\alpha$ [G]. Can be defined via layers (e.g., Gaussian ticks) [S1, unofficial].

### Algorithm: Direct Ray Casting with Hierarchical Traversal
This approach traverses the AMR hierarchy directly during ray marching [G].
1.  **Ray Initialization**: For each pixel, define ray $r(t) = \mathbf{o} + t\mathbf{d}$ [G]. Intersect with the global AMR bounding box to get $t_{near}$ and $t_{far}$ [G].
2.  **Hierarchical Traversal**:
    *   Start at the root of the AMR tree [G].
    *   For the current ray segment, determine which blocks the ray intersects [G].
    *   If the ray intersects a leaf block:
        *   Determine the entry and exit parameters $t_{in}$ and $t_{out}$ within that block [G].
        *   Map these world-space parameters to local grid coordinates $(u, v, w)$ [G].
        *   Sample the data in the leaf block. An adaptive approach decreases sample distance in finer resolution blocks [S4, unofficial].
        *   Perform compositing for the samples within this block [G].
    *   If the ray intersects an internal node but no leaf nodes are immediately relevant (or for optimization), skip to the next intersecting block [G].
    *   Continue until $t > t_{far}$ or early termination occurs (e.g., accumulated opacity $\alpha_{acc} \ge 1.0$) [G].

### Algorithm: Hardware-Accelerated via Homogenization (Grid Homogenization)
1.  **Preprocessing**: Identify all leaf blocks in the AMR hierarchy [G]. Ensure blocks are non-overlapping and cover the domain of interest [G].
2.  **Texture Upload**: Upload each uniform block as a stack of axis-aligned 2D textures [S3, unofficial]. Store the spatial extent (bounding box) and resolution of each block in a metadata structure accessible to the shader [G].
3.  **Rendering (Back-to-Front)**: Render the textures into the frame buffer in back-to-front order using the OpenGL compositing operator (e.g., `GL_ONE, GL_ONE_MINUS_SRC_ALPHA`) [S3, unofficial]. This implicitly composites the partial images [S3, unofficial].
4.  **Pitfalls**: Image quality may be lower than software-only renderers due to limited frame buffer precision (typically 8 bits per pixel and color channel) and the amount of texture slices composited [S3, unofficial]. Switching to 3D textures and view-orthogonal slices improves quality only slightly [S3, unofficial].

### Algorithm: Uniform Grid Resampling
1.  **Resampling**: Resample the entire AMR hierarchy onto a single uniform grid at the finest resolution present in the dataset [S4, unofficial].
2.  **Subdivision**: Evenly subdivide the resulting uniform grid into partitions [S4, unofficial].
3.  **Parallel Rendering**: Render each partition in parallel on a separate processor [S4, unofficial].
4.  **Compositing**: Combine partial images using binary-swap composition [S4, unofficial].

### Parameters
*   **Blending Coefficient**: Used in specific implementations (e.g., AlloVolume) for pre-integration or specific blending modes. Default: $10^9$ [S1, unofficial].
*   **Step Size Multiplier**: Controls the density of samples relative to the grid resolution [G].
*   **Raycasting Method**: Options include `BasicBlending`, `AdaptiveRKF` (Runge-Kutta-Fehlberg), and `PreIntegration` [S1, unofficial].
*   **Internal Format**: Data type for volume values (Float32, UInt16, UInt8) [S1, unofficial].
*   **Transfer Function**: Domain: e.g., min $10^{-3}$, max $10^8$ [S1, unofficial]. Scale: Linear or Logarithmic [S1, unofficial]. Layers: e.g., 16 Gaussian layers [S1, unofficial].
*   **Resolution**: Default viewport resolution is 960x640, though configuration files may specify 600x400 per projector [S1, unofficial].

### Pseudocode: Hierarchical Ray Casting (Conceptual)

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_aabb_intersection(origin, direction, bbox_min, bbox_max):
    """Returns (t_near, t_far) for ray intersection with an axis-aligned bounding box."""
    t_min = -float('inf')
    t_max = float('inf')
    for i in range(3):
        if direction[i] == 0:
            if origin[i] < bbox_min[i] or origin[i] > bbox_max[i]:
                return float('inf'), float('-inf')
        else:
            t1 = (bbox_min[i] - origin[i]) / direction[i]
            t2 = (bbox_max[i] - origin[i]) / direction[i]
            if t1 > t2: t1, t2 = t2, t1
            t_min = max(t_min, t1)
            t_max = min(t_max, t2)
    if t_max < t_min:
        return float('inf'), float('-inf')
    t_near = max(t_min, 0.0)
    t_far = t_max
    return t_near, t_far

def render_amr_volume(ray_origin, ray_direction, amr_tree, transfer_function):
    """Renders a volume using direct ray casting on an AMR hierarchy."""
    acc_color = [0.0, 0.0, 0.0]
    acc_opacity = 0.0
    
    # Intersect with global bounding box
    t_near, t_far = ray_aabb_intersection(ray_origin, ray_direction, amr_tree.global_bbox_min, amr_tree.global_bbox_max)
    if t_near > t_far:
        return (0.0, 0.0, 0.0, 0.0)
        
    t = t_near
    # Traverse tree to find intersecting leaf blocks in front-to-back order
    # In practice, this uses a KD-Tree or Octree traversal algorithm
    intersecting_blocks = amr_tree.get_intersecting_blocks(ray_origin, ray_direction, t_near, t_far)
    
    blocks_with_t = []
    for block in intersecting_blocks:
        t_in, t_out = ray_aabb_intersection(ray_origin, ray_direction, block.bbox_min, block.bbox_max)
        if t_in <= t_out:
            blocks_with_t.append((t_in, t_out, block))
    blocks_with_t.sort(key=lambda x: x[0])

    for t_in, t_out, block in blocks_with_t:
        if acc_opacity >= 1.0:
            break
            
        current_t = max(t, t_in)
        # Determine step size based on block resolution
        voxel_size = block.get_voxel_size()
        step = voxel_size 
        
        while current_t < t_out and acc_opacity < 1.0:
            pos = [ray_origin[i] + current_t * ray_direction[i] for i in range(3)]
            # Sample data at pos using trilinear interpolation within block's local grid [G]
            val = block.sample(pos)
            color, alpha = transfer_function(val)
            
            # Front-to-back compositing
            weight = (1.0 - acc_opacity) * alpha
            acc_color = [acc_color[i] + weight * color[i] for i in range(3)]
            acc_opacity = acc_opacity + weight * alpha
            
            current_t += step
            
        t = max(t, t_out)
    return (acc_color[0], acc_color[1], acc_color[2], acc_opacity)
```

## Subtopics

### [Multiresolution Volume Rendering](3541-multiresolution-volume-rendering.md)
Exploits hierarchical data structures (wavelets/Laplacian pyramids) for adaptive integration and early termination. Sets itself apart by using lower-resolution data for ray segments where accuracy requirements are lower or occlusion is high, reducing voxel computations. Choose when scene complexity varies significantly across the volume.

### [Hardware-Accelerated AMR Volume Rendering via Homogenization](10503-hardware-accelerated-amr-volume-rendering-via-homogenization.md)
Converts the hierarchical, multi-resolution structure into a set of non-overlapping Cartesian grid patches of constant resolution. Sets itself apart by enabling standard hardware-accelerated DVR without resampling data. Choose when interactive frame rates on graphics workstations are required.

### [Distributed AMR Volume Rendering with Cost-Range Decomposition](10508-distributed-amr-volume-rendering-with-cost-range-decompositi.md)
A framework for remote, interactive volume rendering of AMR data. Sets itself apart by prioritizing computational load balance over memory efficiency using a view-dependent cost interval splitting strategy rather than static spatial partitioning. Choose for distributed rendering across multiple processing nodes.

### [Cluster Hierarchy-based Volume Rendering](10972-cluster-hierarchy-based-volume-rendering.md)
Renders multi-variate volume data by mapping hierarchical clusters of feature vectors to transfer function parameters. Sets itself apart by decoupling classification/clustering logic (CPU) from the rendering loop (GPU) using a mask-based post-classification approach. Choose for interactive exploration of multi-variate datasets.

### [In-Core Volume Rendering](11164-in-core-volume-rendering.md)
Compiles rendering code directly into the simulation application (e.g., Srend) for real-time visualization. Sets itself apart by generating images in real-time during the simulation, avoiding high data I/O overhead and latency in post-processing. Choose for computational fluid dynamics simulations requiring in-situ visualization.

### [MPI Parallelization for Volume Rendering](21064-mpi-parallelization-for-volume-rendering.md)
Parallelizes direct volume ray casting by decomposing the AMR data structure (specifically the AMRKDTree) across multiple MPI processes. Sets itself apart by distributing the spatial data domain itself rather than parallelizing ray traversal within a single process. Choose for large-scale parallel rendering on clusters.

### Spherical Volume Rendering with Adaptive Ray Casting
A method for expressing ocean scalar fields in a 3D digital Earth environment [S2, abstract only, unofficial]. Sets itself apart by using a minimum bounding volume based on spherical mosaic as proxy geometry and adaptive sampling based on heterogeneous depth distribution. Choose for oceanographic and planetary scalar field visualization.

### Hardware-Accelerated AMR Rendering
Renders uniform blocks of AMR data on graphics workstations by uploading data as a stack of axis-aligned 2D textures rendered back-to-front [S3, unofficial]. Sets itself apart by implicitly compositing partial images during rendering using OpenGL compositing operators. Choose for hardware-accelerated rendering of AMR blocks on workstations.

### Uniform Grid Resampling Volume Rendering
A parallel approach for structured AMR data that resamples the hierarchy onto a uniform grid at the finest resolution [S4, unofficial]. Sets itself apart by evenly subdividing the resulting grid and rendering each part in parallel on separate processors with binary-swap composition. Choose when uniform grid rendering is preferred over direct hierarchy traversal.

## Operating characteristics
*   **Time Complexity**: Depends on the traversal strategy. Direct traversal is $O(N \cdot L)$ where $N$ is the number of rays and $L$ is the average number of blocks intersected [G]. Homogenization or resampling approaches scale with the total number of voxels at the finest resolution or the number of patches [G].
*   **Memory Complexity**: Direct traversal requires storing the AMR hierarchy and data for active blocks. Homogenization may require significant memory if the entire domain is resampled to the finest resolution [S4, unofficial].
*   **Performance**: Hardware-accelerated homogenization is cited as the most computationally efficient way to render AMR hierarchies for interactive frame rates [S4, unofficial].
*   **Strengths**: Handles multi-scale data naturally; efficient for datasets with large variations in feature size [G].
*   **Limitations**: Frame buffer precision limits in hardware-accelerated variants [S3, unofficial].
*   **When to use**: When data is inherently hierarchical (CFD simulations, climate models) and a uniform grid would waste memory or compute on coarse regions [G].
*   **When not to use**: When the dataset is already uniform or the overhead of hierarchy traversal outweighs the benefits of adaptive sampling [G].

## Background
AMR (Adaptive Mesh Refinement) is a technique used in computational fluid dynamics and other simulation fields to increase resolution in areas of interest while maintaining coarse resolution elsewhere [G]. Rendering such data became a challenge as standard volume rendering techniques assumed uniform grids [G]. Early work by Ma described resampling AMR to a uniform grid or distributing blocks among processors [S4, unofficial]. Weber et al. described interactive, hardware-accelerated approaches [S4, unofficial]. AlloVolume, developed by Donghao Ren at UCSB's AlloSphere Research Group, is a specific CUDA-based application supporting full-surround stereo rendering for AMR datasets, utilizing KD-trees and adaptive Runge-Kutta-Fehlberg methods [S1, unofficial].

## Sources
[S1] donghaoren/AlloVolume, https://github.com/donghaoren/AlloVolume, fetched 2026-10-26 (unofficial)
[S2] Fast volume rendering using a shear-warp factorisation ... - ResearchGate, https://www.researchgate.net/publication/243763776_Fast_volume_rendering_using_a_shear-warp_factorisation_of_the_viewing_transform, fetched 2026-10-27 (abstract only, unofficial)
[S3] Volume Visualization of AMR Data, https://graphics.cs.ucdavis.edu/~okreylos/Research/AMRVis/MainPage.html, fetched 2026-10-26 (unofficial)
[S4] Visualization Tools for Adaptive Mesh Refinement Data, https://digital.library.unt.edu/ark:/67531/metadc894061/, fetched 2026-10-26 (unofficial)
