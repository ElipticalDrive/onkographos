# Adaptive Out-of-Core Single-Pass GPU Raycasting

Also called: A single-pass GPU ray casting framework for interactive out-of-core rendering, Adaptive out-of-core technique, Gobbetti 2008 Framework, Single-pass GPU ray casting framework

## Overview
An out-of-core, full volume rendering technique that uses a KD-restart algorithm for stackless ray casting on consumer-level GPU hardware, achieving real-time performance [S1, unofficial][S2]. It decomposes a volumetric dataset into small cubical bricks organized into an octree structure maintained out-of-core, using an adaptive loader to update a view- and transfer function-dependent working set of bricks on GPU memory by asynchronously fetching data [S2]. Unlike separate rendering of blocks which is prone to rendering artifacts at block boundaries and does not easily allow optical models with viewing rays changing direction (refracting volumes) or non-local effects (global illumination), this method is based on a full-volume GPU ray-casting approach with a fragment shader performing the entire volume traversal in a single pass [S2]. Unlike flat multiresolution blocking techniques where the number of blocks is constant and performance depends on individual blocks being within a small range of sizes, this method relies on rapidly traversing an octree structure and adapts sampling density as the ray passes through different blocks [S2].

## How it works
**Inputs:**
*   Massive scalar volumetric dataset (e.g., multi-gigabyte CT data) [S2].
*   Transfer function defining opacity and color mapping [S2].
*   Camera parameters (view and projection matrices) [S2].
*   Screen resolution (e.g., 1024 × 1024) [S2].

**Outputs:**
*   Rendered image (frame buffer) with accumulated color and opacity [S2].
*   Updated depth buffer [S2].

**Data Structures:**

1.  **Out-of-Core Octree:**
    *   Organizes bricks into a coarse octree structure [S2].
    *   **Leaves:** Store original volume data [S2].
    *   **Inner Nodes:** Store a filtered representation of children [S2].
    *   **Node Metadata:** Each node stores the range of values [S2]. Optionally stores precomputed gradients [S2].
    *   **Brick Layout:** Cubical bricks made self-contained for neighbor access by replicating neighboring samples. One layer is replicated for linear interpolation support. Two layers are replicated if central differences are used to compute gradients at rendering time [S2].

2.  **Working Set (In-Core):**
    *   A subset of the out-of-core octree currently loaded into GPU memory [S2].
    *   Maintained incrementally by an adaptive loader on the CPU [S2].
    *   Refined based on view-dependence and transfer function [S2].

3.  **Spatial Index Texture:**
    *   A small 3D texture encoding the view-dependent octree structure of the current working set [S1, unofficial][S2].
    *   **Inner Nodes:** Contain pointers to children [S2].
    *   **Leaves:** Refer to volume data nodes stored in the memory pool (pointing to 2D textures) [S2].
    *   This structure is not a multiresolution data representation but simply spatially organizes the leaves of the current view-dependent representation into an octree with neighbor pointers [S2].

4.  **Data Textures:**
    *   2D textures encoding all data blocks (bricks) currently in the working set [S1, unofficial][S2].

**Algorithm Steps:**

1.  **Decomposition:** Decompose the original volumetric model into small cubical bricks [S2]. Organize these bricks into a coarse octree structure maintained out-of-core [S2]. Store original data at leaves and filtered representations at inner nodes [S2]. Store value ranges and optionally precomputed gradients for each node [S2]. Replicate neighboring samples to make blocks self-contained (1 layer for linear interpolation, 2 layers for central difference gradients) [S2].

2.  **Adaptive Loading (CPU):**
    *   Initialize a sorted set of visible non-empty nodes with the octree root [S2].
    *   At each frame, perform incremental refinement of the working set [S1, unofficial][S2].
    *   Refine nodes based on priorities (e.g., decreasing projected screen-space size of voxels) [S2].
    *   Stop refinement when:
        *   The dataset is adequately refined (voxels are too small in screenspace) [S1, unofficial].
        *   All in-core data is used [S1, unofficial].
        *   The dataset size equals the GPU cache size [S1, unofficial].
    *   Asynchronously fetch data from the out-of-core octree to update the working set on CPU and GPU memory [S2].
    *   Use feedback from the renderer (visibility information) to avoid refinement and data loading of occluded zones [S2].

3.  **Indexing (CPU/GPU):**
    *   At each frame, encode a compact indexing structure in a small 3D spatial index texture [S1, unofficial][S2].
    *   Encode all data blocks of the working set into 2D textures [S1, unofficial][S2].

4.  **Ray Casting (GPU, Single Pass):**
    *   For each pixel, cast a ray through the volume [S2].
    *   Use the **KD-restart algorithm** (stackless) to traverse the octree encoded in the spatial index texture [S1, unofficial][S2]. This algorithm is an efficient stackless ray traversal method for kd-trees extended to GPUs [S2].
    *   Compute neighbor information on-the-fly to reduce costly texture memory accesses [S2].
    *   Enumerate non-empty bricks in front-to-back order [S2].
    *   Adapt sampling density to the brick resolution as the ray passes through different blocks [S2].
    *   Compute the volume rendering integral using front-to-back compositing:
        $$C_{out} = C_{in} + c \cdot \alpha \cdot (1 - A_{in})$$
        $$A_{out} = A_{in} + \alpha \cdot (1 - A_{in})$$
        where $C_{in}, A_{in}$ are the accumulated color and opacity before the step, $c, \alpha$ are the sampled color and opacity at the current position, and $C_{out}, A_{out}$ are the updated values [S2].
    *   **Termination Conditions:** Stop raycasting as soon as:
        *   The accumulated opacity exceeds a threshold (e.g., 0.99) [S1, unofficial][S2].
        *   No blocks remain or only empty blocks remain [S1, unofficial].
    *   Update both the frame buffer and depth buffer during raycasting [S2].

5.  **Occlusion Handling:**
    *   Use screen space subdivision (N parts) to handle occlusion [S1, unofficial].
    *   Interleave occlusion queries with render queries [S1, unofficial].
    *   Wait N+1 frames for visibility information [S1, unofficial].
    *   Refine the working set only on visible voxels [S1, unofficial].
    *   Use an occlusion query mechanism designed to reduce GPU stalls [S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def initialize_out_of_core_octree(dataset, brick_size):
    # Decompose dataset into cubical bricks
    bricks = []
    for i in range(0, dataset.width, brick_size):
        for j in range(0, dataset.height, brick_size):
            for k in range(0, dataset.depth, brick_size):
                bricks.append(dataset.slice(i, j, k, brick_size))
    
    # Build coarse octree from bricks
    octree = Octree()
    octree.root = Node()
    # Populate octree structure...
    for node in octree.traverse():
        node.value_range = (min(node.data), max(node.data))
        node.gradients = compute_gradients(node.data)
        node.data = pad_with_neighbors(node.data, layers=2)
    return octree

def compute_gradients(data):
    # Central differences require 2 layers of padding
    return central_difference(data)

def pad_with_neighbors(data, layers):
    # Replicate boundary samples to make brick self-contained
    return np.pad(data, layers, mode='edge')

def adaptive_loader(octree, camera, transfer_function, working_set, visibility_mask, gpu_cache_size):
    if not working_set:
        working_set.add(octree.root)
    
    # Sort by projected screen-space size
    candidates = sorted([n for n in working_set if not is_occluded(n, visibility_mask)], 
                        key=lambda n: n.projected_screen_size, reverse=True)
    
    while len(working_set) < gpu_cache_size and candidates:
        node = candidates.pop(0)
        if node.is_adequately_refined():
            continue
        if node.children_all_in_working_set():
            continue
            
        for child in node.children:
            if not is_occluded(child, visibility_mask):
                working_set.add(child)
                candidates.append(child)
                
        fetch_data_async(working_set)
    return working_set

def encode_working_set(working_set):
    # Create 3D spatial index texture
    index_texture = create_3d_texture()
    data_textures = []
    
    for node in working_set:
        if node.is_leaf:
            tex = create_2d_texture(node.data)
            data_textures.append(tex)
            index_texture.set_leaf_pointer(node.id, tex.id)
        else:
            index_texture.set_child_pointers(node.id, [c.id for c in node.children])
    return index_texture, data_textures

def stackless_gpu_ray_casting(index_texture, data_textures, camera, transfer_function, width, height):
    # Fragment shader loop over pixels
    for y in range(height):
        for x in range(width):
            ray = camera.cast_ray(x, y)
            accumulated_color = vec3(0.0)
            accumulated_opacity = 0.0
            current_node = index_texture.root
            
            while accumulated_opacity < 0.99 and current_node is not None:
                bbox = compute_bounding_box(current_node)
                t_min, t_max = ray.intersect_bbox(bbox)
                
                if t_max < ray.t_min or t_min > ray.t_max:
                    # KD-restart traversal logic: compute next node based on ray direction and octree structure
                    current_node = get_next_node_in_traversal(current_node, index_texture)
                    continue
                    
                step_size = get_step_size(current_node)
                data_tex = data_textures[current_node.id] if current_node.is_leaf else get_filtered_texture(current_node)
                
                t = t_min
                while t < t_max:
                    sample_pos = ray.origin + ray.direction * t
                    color, alpha = sample_volume(data_tex, sample_pos, transfer_function)
                    # Front-to-back compositing
                    accumulated_color += color * alpha * (1.0 - accumulated_opacity)
                    accumulated_opacity += alpha * (1.0 - accumulated_opacity)
                    t += step_size
                    if accumulated_opacity >= 0.99:
                        break
                current_node = get_next_node_in_traversal(current_node, index_texture)
            update_frame_and_depth_buffer(x, y, accumulated_color, accumulated_opacity)
    return accumulated_color

def main():
    octree = initialize_out_of_core_octree(dataset, brick_size)
    working_set = set()
    visibility_mask = get_initial_visibility()
    
    for frame in range(num_frames):
        working_set = adaptive_loader(octree, camera, transfer_function, working_set, visibility_mask, gpu_cache_size)
        index_texture, data_textures = encode_working_set(working_set)
        image = stackless_gpu_ray_casting(index_texture, data_textures, camera, transfer_function, width, height)
        visibility_mask = update_visibility_mask(image, visibility_mask)
        display(image)
```

**Parameters:**
*   Opacity stop threshold: 0.99 [S1, unofficial][S2].
*   Screen space subdivision parts (N): Not given in the sources.
*   Hardware: NVIDIA 8800 Ultra graphics board [S2].
*   Resolution: 1024 × 1024 window size [S2].
*   Dataset size: 2 Gvoxels, 16bit [S2].

**Edge Cases and Pitfalls:**
*   **GPU Stalls:** Occlusion queries must be designed to reduce GPU stalls [S2].
*   **Branching:** The KD-restart algorithm is stackless because looping/branching was not well supported on GPUs in 2008 [S1, unofficial].
*   **Block Boundaries:** Separate rendering of blocks is prone to artifacts; this method avoids this by using a full-volume single-pass approach [S2].
*   **Visibility Feedback:** Visibility information is only available after full raycasting, requiring a delay (N+1 frames) to feed back into the loader [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** The working set size is limited by the GPU cache size [S1, unofficial]. The spatial index texture is small [S1, unofficial][S2].
*   **Measured Performance:** Interactive exploration of multi-gigabyte CT datasets (2 Gvoxels, 16bit) is achieved on a desktop PC with a NVIDIA 8800 Ultra graphics board using a 1024 × 1024 window size [S2].
*   **Scaling:** Performance scales with the ability to rapidly traverse the octree structure and adapt sampling density [S2].
*   **Strengths:**
    *   Full-volume rendering without block boundary artifacts [S2].
    *   Supports optical models with viewing rays changing direction (refracting volumes) and non-local effects (global illumination) [S2].
    *   Adapts sampling density to brick resolution [S2].
    *   Reduces texture memory accesses by computing neighbor information on-the-fly [S2].
    *   Avoids loading occluded data [S2].
*   **Limitations:**
    *   Requires asynchronous CPU-GPU communication for adaptive loading [S2].
    *   Occlusion feedback has a latency of N+1 frames [S1, unofficial].
    *   Relies on the regular structure of octrees to reduce memory accesses [S2].
*   **When to use:** Interactive exploration of multi-gigabyte CT datasets [S2].
*   **When not to use:** When real-time feedback on occlusion is critical without latency [S1, unofficial].

## Background
*   **Origin:** The method was presented by Gobbetti et al. in 2008 [S1, unofficial][S2].
*   **Paper:** "A single-pass GPU ray casting framework for interactive out-of-core rendering of massive volumetric datasets" [S2].
*   **History:** It was one of the first GPU-based real-time volume rendering techniques through ray casting on normal consumer-level hardware [S1, unofficial]. It builds on stackless ray traversal methods for kd-trees [7,16] extended to GPUs [S2].
*   **Usage:** Used for interactive exploration of multi-gigabyte CT datasets [S2].

## Sources
[S1] Rendering Large Volumetric, https://forceflow.be/wp-content/uploads/2012/02/vr_overview.pdf, fetched 2026-10-24 (unofficial)
[S2] A single-pass GPU ray casting framework for interactive out-of-core rendering of massive volumetric datasets, https://www.crs4.it/vic/data/papers/cgi2008-movr.pdf, fetched 2026-10-29
