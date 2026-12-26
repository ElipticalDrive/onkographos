# Dynamic Loading and Progressive Update

Also called: Chargement dynamique et mise à jour progressive, City-on-Web LOD & Dynamic Loading

## Overview
Dynamic Loading and Progressive Update is a strategy for visualizing massive volumetric scenes by adaptively loading data based on viewpoint position, bounding memory usage to visible data and the required "useful resolution" [S1, unofficial][S2]. It differs from static LOD systems by dynamically computing visibility and resolution requirements per frame based on the current viewpoint, avoiding the storage overhead of precomputed full-resolution hierarchies for extremely large 3D volumes [S1, unofficial][S2].

## How it works
The method manages the lifecycle of volumetric data blocks (bricks) and their hierarchical structure (e.g., N3-tree) to balance visual quality with memory constraints [S1, unofficial].

**Inputs and Outputs:**
*   **Input:** Camera position, camera field of view (FOV), scene bounds, data variation frequency, and the current state of the loaded data structure [S1, unofficial].
*   **Output:** A set of loaded data blocks at appropriate LODs, updated tree structure, and rendered image [S1, unofficial].

**Data Structures:**
1.  **Brick:** A multi-resolution volume block [S1, unofficial]. Size varies from $16\text{ KB}$ to $1\text{ MB}$ depending on resolution and compression [S1, unofficial].
2.  **N3-tree:** A hierarchical structure where the leaf supports the brick [S1, unofficial]. Nodes support subdivision and merging [S1, unofficial].
3.  **LOD Bounds:** For each brick, a lower bound ($LOD_{min}$) and an upper bound ($LOD_{max}$) are defined [S1, unofficial]. These are determined by global scene bounds and data variation frequency [S1, unofficial].

**Steps:**
1.  **Determine Useful Resolution:** Calculate the required resolution for visible data based on the viewpoint position and the data's variation frequency [S1, unofficial]. High-variation data requires higher resolution than constant data [S1, unofficial].
2.  **Select LOD for Bricks:** For each visible brick, determine its LOD level [S1, unofficial]. If the useful resolution requires finer detail than the brick's current LOD, select a higher LOD [S1, unofficial].
3.  **Update Tree Structure:** If the useful LOD is coarser than the $LOD_{max}$ of all bricks under a tree node, merge the bricks to move up the hierarchy [S1, unofficial]. If the useful LOD is finer than the $LOD_{min}$ of a brick, subdivide the brick into $N$ children and update the tree leaf [S1, unofficial].
4.  **Load Data Incrementally:** Load the required bricks at the selected LODs [S1, unofficial]. Do not reload all data at once to maintain navigation fluidity [S1, unofficial]. Loading large bricks takes $60\text{ }\mu\text{s}$ to $4\text{ ms}$ [S1, unofficial]. Updating sparse tree nodes individually incurs high transfer latency costs [S1, unofficial].
5.  **Manage Update Frequency:** Control the frequency of brick and tree updates by respecting the defined $LOD_{min}$ and $LOD_{max}$ bounds to minimize the average update cost [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def update_scene(camera, scene_bounds, data_variation, tree):
    # 1. Determine useful LOD based on viewpoint and data variation [G]
    useful_lod = compute_useful_lod(camera, data_variation)
    # 2. Iterate through visible bricks in the tree [G]
    visible_bricks = get_visible_bricks(tree, camera)
    for brick in visible_bricks:
        lod_min = brick.lod_min
        lod_max = brick.lod_max
        # 3. Check LOD bounds and trigger structural updates [S1, unofficial]
        if useful_lod < lod_min:
            # Useful resolution is finer than minimum allowed LOD
            try_subdivide_brick(brick, tree)
        elif useful_lod > lod_max:
            # Useful resolution is coarser than maximum allowed LOD
            try_merge_with_siblings(brick, tree)
        else:
            # Load or keep brick at the useful LOD level [S1, unofficial]
            if brick.current_lod != useful_lod:
                # Fetch brick data from storage at useful_lod [G]
                brick.current_lod = useful_lod
    return tree

def compute_useful_lod(camera, data_variation):
    distance = camera.distance_to_scene_center()
    variation_factor = data_variation.get_complexity_factor()
    base_lod = camera.focal_length / distance
    return int(base_lod * variation_factor)

def get_visible_bricks(tree, camera):
    """Returns bricks whose bounding boxes intersect the camera frustum [G]."""
    visible = []
    for node in tree.traverse():
        if node.is_leaf and node.bounding_box.intersects(camera.frustum):
            visible.append(node.brick)
    return visible

def try_subdivide_brick(brick, tree):
    """Subdivides the brick into N children if it is at its maximum LOD [S1, unofficial].
    N is not given in the sources [G]."""
    if brick.current_lod == brick.lod_max:
        tree.subdivide_node(brick.parent)

def try_merge_with_siblings(brick, tree):
    """Merges the brick with its siblings if all are at or above their maximum LOD [S1, unofficial]."""
    siblings = tree.get_siblings(brick.parent)
    if all(s.brick.current_lod >= s.brick.lod_max for s in siblings):
        tree.merge_nodes(siblings)
```

**Parameters:**
*   **LOD Bounds ($LOD_{min}, LOD_{max}$):** Defined per brick [S1, unofficial]. Determined by global scene bounds and data variation frequency [S1, unofficial].
*   **Peak VRAM Target:** ~1100 MB for web-based rendering of large scenes [S2].
*   **Minimum Frame Rate:** 10 Hz, required to maintain refresh frequency during heavy loads [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Loading Latency:** Loading large bricks ($16\text{ KB}$ to $1\text{ MB}$) takes $60\text{ }\mu\text{s}$ to $4\text{ ms}$ [S1, unofficial].
*   **Tree Update Cost:** Updating sparse tree nodes individually incurs high transfer latency costs [S1, unofficial].

## Subtopics

### [Dynamic Loading Strategy](13106-dynamic-loading-strategy.md)
A strategy to determine the level-of-detail (LOD) and specific data blocks to load, reducing VRAM usage by projecting block regions onto the camera plane to determine visibility. It sets itself apart from static LOD systems by dynamically computing visibility and resolution requirements per frame based on the current viewpoint, avoiding the storage overhead of precomputed full-resolution hierarchies for extremely large 3D volumes.

### [Time-Sliced Loading](4586-time-sliced-loading.md)
A strategy to maintain real-time frame rates (minimum 10Hz) during heavy data loads by spreading necessary loading operations across multiple frames, limiting the time available for loading in each frame. It solves the problem of sudden camera movements or entering unvisited zones causing too much data to become visible simultaneously, which would otherwise exceed the time available per image for real-time refresh. It differs from sibling strategies by explicitly capping the computational budget per frame for data transfer and processing.

### Progressive Wavelet Refinement
A rendering technique where data is loaded and displayed incrementally by wavelet detail levels to provide immediate visual feedback while refining resolution over time [S3]. It loads the lowest detail level first, then switches to lower levels (higher resolution) triggered by a timer [S3]. Unlike LaMar et al., this method keeps the wavelet level constant within each tile [S3].

### Adaptive View-Dependent Point Cloud Reload
A method that tracks camera parameter changes via a timestamp [S4, unofficial]. If the elapsed time exceeds `WVS_RELOAD_DELAY[0]` and bit 0 of `currentCameraParameterRequest` is unset, it requests a 1/4 resolution point cloud update and sets bit 0 [S4, unofficial]. If the elapsed time exceeds `WVS_RELOAD_DELAY[1]` and bit 1 is unset, it requests a full-resolution update and sets bits 0 and 1 [S4, unofficial]. Pitfalls include rapid camera movement causing repeated full-resolution requests, mitigated by bitmask flags and timestamp checks [S4, unofficial].

## Operating characteristics
*   **Memory Usage:** Peak VRAM usage is kept around 1100 MB for web-based rendering of large scenes [S2].
*   **Performance:** LOD3 yields PSNR 23.72, SSIM 0.660, LPIPS 0.306, VRAM 132.1 MB, and DISK 40.2 MB [S2]. LOD2 yields PSNR 24.23, SSIM 0.682, LPIPS 0.297, VRAM 841.6 MB, and DISK 201.7 MB [S2]. LOD1 yields PSNR 24.73, SSIM 0.736, LPIPS 0.192, VRAM 3970.2 MB, and DISK 1259.6 MB [S2].
*   **Loading Time:** Loading large bricks takes $60\text{ }\mu\text{s}$ to $4\text{ ms}$ [S1, unofficial].
*   **Strengths:** Reduces VRAM usage for distant blocks and enables real-time neural rendering of large-scale scenes on web platforms [S2].
*   **Limitations:** High transfer latency for sparse tree node updates and potential for frame rate drops during heavy loads [S1, unofficial][S2].
*   **When to Use:** When rendering massive scenes with limited memory resources (e.g., web-based rendering) and when viewpoint-dependent resolution is critical [S1, unofficial][S2].
*   **When Not to Use:** Not given in the sources.

## Background
The strategy was developed to enable visualization of massive scenes through dynamic and adaptive loading, bounding memory usage to visible data and required resolution [S1, unofficial]. The "City-on-Web" approach [S2] refined this for web-based neural rendering, balancing training time and quality. Progressive wavelet refinement was introduced in [S3] for incremental loading by wavelet detail levels. The adaptive point cloud reload mechanism is documented in [S4, unofficial].

## Sources
[S1] Représentation et algorithmes pour l'exploration interactive de volumes procéduraux étendus et détaillés, https://inria.hal.science/inria-00598406v1, fetched 2026-10-26 (unofficial)
[S2] City-on-Web: Real-Time Neural Rendering of Large-Scale Scenes on the Web, https://doi.org/10.1007/978-3-031-72970-6_22, fetched 2026-10-26
[S3] Giga-Scale Multiresolution Volume Rendering on Distributed Display Clusters, https://doi.org/10.1007/978-3-642-19641-6_10, fetched 2026-10-26
[S4] larsxschneider/iVoxel, https://github.com/larsxschneider/iVoxel, fetched 2026-10-27 (unofficial)
