# Octree-based Volume Rendering

Also called: Chamberlain's algorithm, LaMar's algorithm, Octal tree structure for volume rendering, Octree Approach (Baseline), Octree on a GPU, Octree-based Volume Rendering with Adaptive Sampling, Weiler's smoothing

## Overview
Octree-based volume rendering accelerates the visualization of volumetric data by using a hierarchical octree structure to skip invisible voxels and reduce sampling in uniform areas [S2, unofficial][S3]. It solves the problem that only a small percentage of voxels contribute to the final image, while the rest remain invisible [S2, unofficial]. It is distinguished from its siblings, such as [GigaVoxels Ray Traversal and Rendering](4144-gigavoxels-ray-traversal-and-rendering.md) and [Sparse Voxel Grid Raycasting with Occupancy Grid](4152-sparse-voxel-grid-raycasting-with-occupancy-grid.md), by its explicit use of a one-to-one mapping of bricks to octree nodes for culling and spatial subdivision, often relying on rasterization of sliced cuboids rather than pure ray marching [S3].

## How it works
**Inputs and Outputs:**
*   **Input:** Volumetric data (scalar or multi-channel), transfer function (mapping scalar values to RGBA) [S2, unofficial], and camera parameters including position, orientation, and field-of-view [S1, unofficial].
*   **Output:** 2D image with accumulated color and opacity.

**Data Structures:**
*   **Octree:** A hierarchical tree where each parent node contains 0 or 8 children [Parent]. Each node corresponds to a cuboid part of the voxel volume [S2, unofficial].
*   **Node Metadata:** Each node stores a `visibility_ratio` variable describing the ratio of visible data to the total amount of data in the cube [S2, unofficial].
    *   At the leaf level, a node represents one cell that is either completely filled or empty [S2, unofficial].
    *   For higher levels, `visibility_ratio` is calculated by averaging the ratios of its 8 children [S2, unofficial].
*   **Transfer Function:** Defines opacity $\alpha$ and color $C$ for scalar values [S2, unofficial]. A cell is considered completely empty only if its eight angular values are completely transparent after applying the transfer function [S2, unofficial].

**Algorithm Steps:**

1.  **Preprocessing (Octree Construction):**
    *   Perform octree subdivision of the volumetric data [S1, unofficial].
    *   Calculate the `visibility_ratio` for each node. This calculation depends on the transfer function and must be recalculated whenever the transfer function changes [S2, unofficial][S3].
    *   [G] Initialize root node ratio based on the average of its children or direct evaluation if leaf.

2.  **Traversal Setup:**
    *   For multi-channel rendering, the octree is traversed separately for each channel to guarantee all required subtrees remain cache resident [S3].
    *   Start traversal at the third level of the octree (not the root) to optimize performance [S3].
    *   Resume traversal from the parent node of the last visited sample's node to avoid restarting from the root for each sample [S3].

3.  **Node Selection and Culling:**
    *   Compute the projected size of each octree node on the fly [S1, unofficial].
    *   **Chamberlain's Criterion:** If the projected size is smaller than a predefined threshold, consider the node sufficiently accurate to approximate all nodes below it [S1, unofficial].
    *   **LaMar's Criterion:** Use two criteria: distance (similar to Chamberlain) and field-of-view [S1, unofficial]. Discard nodes that do not intersect the view frustum. Select nodes whose projected angle is less than half the field-of-view angle [S1, unofficial].
    *   [G] If a node is culled, skip its children.

4.  **Adaptive Sampling:**
    *   Perform adaptive sampling along the ray: take a large step between selection points when the beam passes through uniform areas [S2, unofficial].
    *   If there is a large difference in values between two neighboring selection points, select an additional point between them [S2, unofficial].
    *   This reduces sample size in areas where opacity makes a small contribution or where the volume is uniform [S2, unofficial].

5.  **Rendering (Rasterization and Blending):**
    *   While a node is to be drawn, slice the cuboid box corresponding to this node [S2, unofficial].
    *   Rasterize the slices [S2, unofficial].
    *   During traversal, sort children of a node in front-to-back order [S2, unofficial].
    *   Blend the rasterized slices into the previously drawn slices [S2, unofficial].
    *   **Interpolation:** For trilinear interpolation, define a cell as a cube whose eight corners are adjacent to voxel values. The intensity value for each position inside the cell is defined as a trilinear interpolation of angular values [S2, unofficial].

6.  **Smoothing (Optional):**
    *   Apply Weiler's smoothing extension to reduce discontinuity artifacts at LOD boundaries caused by inconsistencies of the view-plane at different levels of detail [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_octree_volume(volume_data, transfer_function, camera, octree):
    # Preprocessing: compute visibility ratios if transfer function changed
    if transfer_function_changed:
        compute_visibility_ratios(octree, transfer_function)
        transfer_function_changed = False

    # Initialize image buffer
    image = [0.0] * (camera.width * camera.height * 4)
    
    # Start traversal from level 3 or parent of last visited node
    start_node = get_start_node(octree, camera, last_visited_node)
    
    for channel in range(num_channels):
        traverse_node(start_node, camera, transfer_function, channel, image)
        
    return image

def compute_visibility_ratios(node, transfer_function):
    # A cell is empty only if its eight angular values are completely transparent
    if 'corners' in node:
        transparent = all(transfer_function(val).alpha == 0.0 for val in node['corners'])
        node['visibility_ratio'] = 0.0 if transparent else 1.0
    else:
        for child in node['children']:
            compute_visibility_ratios(child, transfer_function)
        node['visibility_ratio'] = sum(child['visibility_ratio'] for child in node['children']) / 8.0

def get_start_node(octree, camera, last_visited_node):
    # Optimization: start at level 3 or resume from parent of last visited node
    if last_visited_node is not None and 'parent' in last_visited_node:
        return last_visited_node['parent']
    return octree['children'][0]  # Simplified: assume level 3 root for brevity

def is_node_visible(node, camera, transfer_function):
    # Discard nodes that do not intersect the view frustum
    if not intersects_frustum(node['bounding_box'], camera):
        return False
    # Empty space skipping
    if node['visibility_ratio'] == 0.0:
        return False
    return True

def compute_projected_size(node, camera):
    # Compute projected size on screen
    return node['bounding_box'].screen_area(camera)

def has_high_variance(node, transfer_function):
    # Check if there is a large difference in values between neighboring selection points
    return max(node['values']) - min(node['values']) > variance_threshold

def sort_children_front_to_back(node, camera):
    # Sort children by distance to camera
    return sorted(node['children'], key=lambda c: vector_length(c['center'] - camera['position']))

def render_node_approximation(node, camera, transfer_function, channel, image):
    # Approximate node with single sample or average
    sample_val = sum(node['values']) / len(node['values'])
    color, alpha = transfer_function(sample_val)
    blend_pixel(image, camera.screen_coords(node['center']), color, alpha)

def render_node_slice(node, camera, transfer_function, channel, image):
    # Slice the cuboid box corresponding to this node
    slices = slice_cuboid(node['bounding_box'], camera)
    for slice in slices:
        # Rasterize slice using trilinear interpolation
        rasterized = rasterize_slice(slice, node['voxel_data'], transfer_function)
        blend_into_image(rasterized, image, camera)

def intersects_frustum(box, camera):
    # Standard frustum-box intersection test
    return box.intersects(camera.frustum)

def slice_cuboid(box, camera):
    # Generate slices of the cuboid along the view direction
    return generate_slices(box, camera.view_direction)

def rasterize_slice(slice, voxel_data, transfer_function):
    # Rasterize slice with trilinear interpolation
    # For trilinear interpolation, define a cell as a cube whose eight corners are adjacent to voxel values.
    # The intensity value for each position inside the cell is defined as a trilinear interpolation of angular values.
    return interpolate_and_rasterize(slice, voxel_data, transfer_function)

def blend_into_image(rasterized, image, camera):
    # Blend rasterized slices into the image buffer
    for pixel in rasterized:
        blend_pixel(image, pixel.screen_pos, pixel.color, pixel.alpha)
```

**Parameters:**
*   **Threshold:** Predefined threshold for projected size to trigger approximation [S1, unofficial]. Not given in the sources.
*   **Field-of-View Angle:** Half the field-of-view angle is used as a criterion in LaMar's algorithm [S1, unofficial]. Not given in the sources.
*   **Optimization Goal:** Determine the optimal ratio of octree parameters based on the rasterization phase and the compromise between the number of rasterization operations and data throughput [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Transfer Function Dependency:** The octree structure depends on the transfer function. It must be recalculated when the transfer function changes [S2, unofficial][S3].
*   **LOD Artifacts:** Substantial visual artifacts appear at the boundaries of different levels of detail due to inconsistencies of the view-plane at different levels of detail [S1, unofficial]. Weiler's smoothing can mitigate this [S1, unofficial].
*   **Memory Overhead:** Rendering high-resolution regions requires entire subtrees to be resident in cache, increasing memory overhead, especially for anisotropic volumes or 2D downsampling (overhead ratio 1/3 vs 1/7) [S3].
*   **Main Memory Limit:** Inability to reduce the volumetric data size in main memory limits the ability to render datasets larger than main memory size [S1, unofficial].
*   **Multi-Channel Cost:** Suffers higher computational cost and memory footprint in multi-channel scenarios due to per-channel tree traversal and subtree residency requirements [S3].

## Subtopics

### [Octree-based Volume Rendering with Wavelet Leaves](6683-octree-based-volume-rendering-with-wavelet-leaves.md)
This method renders volumetric data by combining an octree for spatial subdivision with a multi-resolution wavelet representation stored in leaf nodes. It solves the problem of rendering large-scale datasets (gigabytes) on distributed clusters with limited per-node texture memory by enabling early termination of traversal in empty space and progressive refinement of detail. It is distinguished from its sibling [Octree-based Volume Rendering](1131-octree-based-volume-rendering.md) by the specific use of 3D non-standard Haar wavelets in leaves to support incremental loading and frustum-clipping-based memory management.

### [Hierarchical Volume Rendering for Cloud Surface](9989-hierarchical-volume-rendering-for-cloud-surface.md)
This method renders cloud surfaces in regimes where the diffusion approximation is invalid, specifically at cloud edges where single scattering and low-order multiple scattering break directional independence. It solves this by using hierarchical volume rendering with opacities $\rho(X)\sigma_t$ and voxel colors $I_0(X)$, selecting view-dependent octree cubes based on projected area-weighted approximation errors. It is distinguished from standard octree volume rendering by its specific use of least-squares approximations for color and opacity combined with a hardware cell-projection compositing step, differing from [Octree-based Volume Rendering with Wavelet Leaves](6683-octree-based-volume-rendering-with-wavelet-leaves.md) in its approximation basis.

### [Octree-based Volume Rendering with Delta/Residual Tracking](18398-octree-based-volume-rendering-with-delta-residual-tracking.md)
This method replaces traditional volume meshes and volume stacks with an octree encoding volume topology and extra data, enabling direct traversal and shading during ray marching. It differs from stack-based volume shading by evaluating all volume shaders in the current leaf node simultaneously at each step, eliminating the need to maintain and update a volume stack during traversal.

### PlenOctree Rendering
PlenOctree rendering converts a trained NeRF-SH model into a sparse octree representation for real-time rendering [S4, unofficial]. For each ray, it determines ray-voxel intersections in the octree structure, producing a sequence of segments between voxel boundaries with constant density and color, of lengths $\{\delta_i\}$ [S4, unofficial]. It applies NeRF's volume rendering model:
$$ C(r) = \sum_{i=0}^N T_i (1 - \exp(-\sigma_i \delta_i)) c_i $$
where $T_i = \exp(-\sum_{j=0}^{i-1} \sigma_j \delta_j)$ [S4, unofficial]. At test-time, it employs early-stopping by stopping rendering when the accumulated transmittance $T_i$ is less than $\gamma = 0.01$ [S4, unofficial].

## Operating characteristics
*   **Time Complexity:** Depends on the sparsity of the volume and the transfer function. The optimized version skips data not visible after applying the transfer function, whereas the non-optimized version processes all voxels [S2, unofficial].
*   **Memory Complexity:** Requires storing the octree structure and the volumetric data. For dense volumes, the overhead of traversing a tree cannot be compensated by skipping over empty space [S3]. Multi-channel scenarios increase memory footprint due to per-channel traversal [S3].
*   **Measured Performance:** On an Intel Core 2 CPU E8400 3.0 GHz and GeForce 8800 GTX with $512^3$ size scenes, the non-optimized version averaged 9 frames per second, while the optimized version achieved 80 frames per second [S2, unofficial].
*   **Strengths:** Eliminates rasterization as the bottleneck by skipping invisible data [S2, unofficial]. Effective for sparse volumes [S3].
*   **Limitations:** High memory overhead for high-resolution regions and multi-channel data [S3]. Visual artifacts at LOD boundaries [S1, unofficial]. Limited by main memory size for very large datasets [S1, unofficial].
*   **When to Use:** When the volume is sparse or has large uniform regions, and interactive frame rates are required [S2, unofficial][S3].
*   **When Not to Use:** For dense volumes where tree traversal overhead is not compensated by empty space skipping [S3], or when the transfer function changes frequently, requiring constant octree recalculation [S2, unofficial].

## Background
The octree spatial hierarchy was first proposed by Chamberlain et al. for rendering surface (polygonal) geometry [S1, unofficial]. LaMar et al. developed a similar technique for volume rendering, improving upon Chamberlain's algorithm with distance and field-of-view criteria [S1, unofficial]. Weiler et al. proposed an extension to smooth discontinuity artifacts at LOD boundaries [S1, unofficial]. The method has been implemented on GPUs to accelerate calculations, with software models developed to ensure effective interactive work with the GPU [S2, unofficial].

## Sources
[S1] A system for real-time rendering of compressed time-varying volume data, https://doi.org/10.7939/r3041m, fetched 2026-10-26 (unofficial)
[S2] Optimized volume rendering using octree on a GPU, https://ir.lib.vntu.edu.ua/bitstream/123456789/30555/1/%d0%a2%d0%b5%d0%b7%d0%b8_%d0%9c%d0%9a%d0%9c%d0%9c_2020-53-54.pdf, fetched 2026-10-26 (unofficial)
[S3] Residency Octree: A Hybrid Approach for Scalable Web ..., https://pmc.ncbi.nlm.nih.gov/articles/PMC10840607/, fetched 2026-10-29
[S4] PlenOctrees For Real-time Rendering of Neural Radiance Fields (NeRFs), http://alexyu.net/plenoctrees/, fetched 2026-10-28 (unofficial)
