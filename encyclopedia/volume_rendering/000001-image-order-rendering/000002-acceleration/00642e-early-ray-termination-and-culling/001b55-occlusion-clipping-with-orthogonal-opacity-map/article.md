# Occlusion Clipping with Orthogonal Opacity Map

Also called: Empty Space Skipping and Occlusion Clipping, Occlusion Culling and Clipping, Opacity Culling and Clipping, Orthogonal Opacity Map Occlusion Clipping, Orthogonal Opacity Map Occlusion Culling

## Overview
Occlusion Clipping with Orthogonal Opacity Map is an acceleration technique for texture-based volume rendering that skips or reduces the rendering of sub-volumes (bricks) that are hidden behind opaque surfaces [S2]. It solves the problem of inefficient per-voxel occlusion testing in object-order rendering by operating at the sub-volume level, projecting the accumulated opacity of the rendered frame onto a 2D map to cull fully occluded bricks and clip partially occluded ones [S2]. Unlike [Early Ray Termination via Depth Buffer](4716-early-ray-termination-via-depth-buffer.md) which tests occlusion per-ray or per-voxel, this method tests occlusion at the coarse sub-volume granularity, making it particularly effective for datasets with many non-empty voxels and significant internal occlusion [S2].

## How it works
The method operates in a front-to-back rendering loop, maintaining an **Orthogonal Opacity Map** that tracks the accumulated opacity of the scene [S2]. It alternates between rendering sub-volumes and updating this map [S2].

### Inputs and Outputs
*   **Input:** 3D volume dataset partitioned into axis-aligned sub-volumes (bricks); viewing parameters (camera position, orientation, projection type) [S2].
*   **Output:** Final rendered image; updated Orthogonal Opacity Map [S2].

### Data Structures
1.  **Orthogonal Opacity Map:** A 2D array of floating-point values [S2].
    *   **Layout:** Dimensions $W_{map} \times H_{map}$.
    *   **Content:** Each pixel $(u, v)$ stores the minimum opacity value of the corresponding region in the frame buffer [S2]. The map is orthogonal to the major axis of the dataset most parallel to the viewing direction [S2].
    *   **Initialization:** All values set to 0.0 (transparent) [G].
2.  **Sub-volume Bounding Box:** Axis-aligned box defined by min/max coordinates in dataset space [G].
3.  **Performance History:** A circular buffer of slots storing performance metrics for different update counts $k$ (used in adaptive mode) [S2].

### Parameters
*   **Opacity Threshold ($\alpha_{thresh}$):** Typically 95% of the maximum possible opacity [S2].
*   **Desired Updates ($k$):** Initial number of opacity map updates per frame [S2]. Default empirically determined value is 9 [S2].
*   **DeltaVoxels ($D_v$):** Number of voxels rendered between map updates. Calculated as:
    $$ D_v = \left\lfloor \frac{V_{total}}{k + 1} \right\rfloor $$
    where $V_{total}$ is the total number of voxels in non-empty sub-volumes [S2].
*   **Adaptation Constant ($c$):** Weight for the performance function [S2]. Value 0.02 for tested datasets [S2].
*   **Adaptation Window Half-width ($hw$):** Typically 3 [S2].
*   **Polling Interval ($n$):** Number of frames between performance polls [S2]. Typically 10 [S2].

### Formulas
*   **Voxel Update Interval:** $D_v = \lfloor V_{total} / (k + 1) \rfloor$ [S2].
*   **Projected Slice Distance:** $d' = d(l_1 + l_2)/l_1$, where $d$ is the distance between adjacent voxels, $l_1$ is the distance from the camera to the slice, and $l_2$ is the slice thickness [S2]. This results in a constant distance $d'$ across the whole slice parallel to the opacity map [S2].
*   **Performance Metric:** $p = v - c \cdot k$, where $v$ is the percentage of voxels culled and clipped, and $k$ is the actual number of map updates [S2].

### Steps
1.  **Initialization:**
    *   Set Opacity Map to invalid (all zeros) [S2].
    *   Set voxel counter $C_v = 0$.
    *   Set desired updates $k$ (initially 9) [S2].
2.  **Rendering Loop (per sub-volume):**
    *   **Check Update Condition:** If $C_v \ge D_v$ and the Opacity Map is invalid or needs update:
        *   Update the Opacity Map from the current frame buffer (see *Opacity Map Creation*) [S2].
        *   Reset $C_v = 0$.
    *   **Culling Test:**
        *   Project the front and back faces of the sub-volume's bounding box onto the Opacity Map [S2].
        *   For perspective projection, apply scaling and translation; for parallel projection, apply only translation [S2].
        *   Let $R_p$ be the union of the projected rectangles [S2].
        *   Check if all pixels in $R_p$ have opacity $> \alpha_{thresh}$ [S2].
        *   If yes, **Cull** the sub-volume (skip rendering) [S2].
        *   If no, proceed to Clipping.
    *   **Clipping Test:**
        *   Identify transparent pixels in $R_p$ (opacity $\le \alpha_{thresh}$) [S2].
        *   Include any part of $R_p$ falling outside the map borders as visible [S2].
        *   Compute bounding rectangle $R_v$ of all visible regions [S2].
        *   Back-project $R_v$ to the front face ($R_{vpf}$) and back face ($R_{vpb}$) of the sub-volume in 3D space [S2].
        *   Compute union $R_{vp} = R_{vpf} \cup R_{vpb}$ [S2].
        *   If $R_{vp}$ is empty, **Cull** the sub-volume [S2].
        *   Otherwise, create a new, smaller bounding box for the sub-volume using $R_{vp}$ as the front and back face constraints [S2].
    *   **Render:**
        *   Render the (possibly clipped) sub-volume [S2].
        *   Increment $C_v$ by the number of voxels rendered [S2].
3.  **Opacity Map Creation:**
    *   Project the current frame buffer onto the object-aligned plane orthogonal to the major dataset axis [S2].
    *   Downsample the result to the low resolution of the Opacity Map [S2].
    *   Each pixel in the map stores the **minimum** opacity of the corresponding frame buffer region [S2].
    *   Mark the map as valid.
4.  **Adaptive Update Count (Optional):**
    *   Every $n$ frames (e.g., $n=10$), poll performance using a window of $2hw+1$ slots centered at $k$ [S2].
    *   Calculate performance metric $p = v - c \cdot k_{actual}$, where $v$ is the percentage of voxels culled/clipped [S2].
    *   Adjust $k$ based on the best-performing slot in the history window [S2].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_volume_with_occlusion_clipping(volume_data, camera, sub_volumes):
    # 1. Initialization
    map_width, map_height = 256, 256  # Typical low resolution [G]
    opacity_map = [[0.0] * map_width for _ in range(map_height)]
    opacity_map_valid = False
    
    # Count total voxels in non-empty boxes [G]
    total_non_empty_voxels = sum(len(sv.voxels) for sv in sub_volumes)
    k = 9  # Initial desired updates [S2]
    delta_voxels = total_non_empty_voxels // (k + 1)
    
    voxel_counter = 0
    rendered_image = [[0.0] * 1024 for _ in range(1024)]  # Placeholder for image size [G]
    
    # Performance history for adaptive k [S2]
    hw = 3
    history_slots = [None] * (2 * hw + 1)
    slot_ages = [0] * (2 * hw + 1)
    c = 0.02
    n_poll = 10
    frame_count = 0
    
    # Sort sub-volumes front-to-back based on camera distance [G]
    sorted_sub_volumes = sorted(sub_volumes, key=lambda sv: sv.distance_to_camera)
    
    for sub_vol in sorted_sub_volumes:
        # Check if we need to update the opacity map
        if voxel_counter >= delta_voxels:
            if not opacity_map_valid:
                opacity_map = update_opacity_map(rendered_image, map_width, map_height)
                opacity_map_valid = True
            voxel_counter = 0
            
        # Culling and Clipping
        projected_rect = project_bounding_box(sub_vol.bbox, camera, map_width, map_height)
        
        # Check for full occlusion
        is_fully_occluded = True
        visible_regions = []
        
        for u, v in projected_rect.pixels:
            if u < 0 or u >= map_width or v < 0 or v >= map_height:
                # Outside map border is visible [S2]
                visible_regions.append((u, v))
                is_fully_occluded = False
            elif opacity_map[v][u] <= 0.95:  # Threshold [S2]
                visible_regions.append((u, v))
                is_fully_occluded = False
        
        if is_fully_occluded:
            continue  # Cull sub-volume
            
        # Clipping
        if visible_regions:
            # Compute bounding rect of visible regions
            min_u = min(u for u, v in visible_regions)
            max_u = max(u for u, v in visible_regions)
            min_v = min(v for u, v in visible_regions)
            max_v = max(v for u, v in visible_regions)
            r_v = (min_u, min_v, max_u, max_v)
            
            # Back-project to 3D faces
            r_vpf, r_vpb = back_project(r_v, sub_vol.bbox, camera)
            r_vp = union(r_vpf, r_vpb)
            
            if not r_vp:
                continue  # Cull sub-volume
            
            # Create clipped bounding box
            clipped_bbox = create_clipped_bbox(sub_vol.bbox, r_vp)
            render_sub_volume(sub_vol, clipped_bbox, camera, rendered_image)
        else:
            render_sub_volume(sub_vol, sub_vol.bbox, camera, rendered_image)
            
        voxel_counter += len(sub_vol.voxels)
        
        # Adaptive update logic
        frame_count += 1
        if frame_count % n_poll == 0:
            k = adaptive_update_k(k, hw, history_slots, slot_ages, c, voxel_counter, total_non_empty_voxels)
            delta_voxels = total_non_empty_voxels // (k + 1)
            
    return rendered_image

def update_opacity_map(frame_buffer, map_w, map_h):
    # Project frame buffer to orthogonal plane and downsample
    # Each pixel stores the minimum opacity of the corresponding region [S2]
    opacity_map = [[0.0] * map_w for _ in range(map_h)]
    for u in range(map_w):
        for v in range(map_h):
            # Compute min opacity over the downsampled region
            min_op = 1.0
            for fu in range(u * map_w // map_w, (u + 1) * map_w // map_w):
                for fv in range(v * map_h // map_h, (v + 1) * map_h // map_h):
                    if 0 <= fu < len(frame_buffer[0]) and 0 <= fv < len(frame_buffer):
                        min_op = min(min_op, frame_buffer[fv][fu].opacity)
            opacity_map[v][u] = min_op
    return opacity_map

def adaptive_update_k(current_k, hw, history_slots, slot_ages, c, voxels_culled, total_voxels):
    # Poll oldest slot [S2]
    oldest_idx = slot_ages.index(max(slot_ages))
    slot_ages[oldest_idx] = 0
    
    # Age other slots [S2]
    for i in range(len(slot_ages)):
        if i != oldest_idx:
            slot_ages[i] += 1
            
    # Check if all slots are valid (age < n_poll) [S2]
    if all(age < n_poll for age in slot_ages):
        # Find best slot
        best_idx = max(range(len(history_slots)), key=lambda i: history_slots[i].value if history_slots[i] else -1)
        new_k = current_k - hw + best_idx
        # Shift history [S2]
        history_slots = shift_history(history_slots, best_idx)
        return new_k
    return current_k

def project_bounding_box(bbox, camera, map_w, map_h):
    # Projects axis-aligned box faces onto the 2D opacity map.
    # For perspective: scale and translate; for parallel: translate only [S2].
    # Returns a list of (u, v) pixel coordinates covering the projection.
    # Not given in the sources.
    pass

def back_project(r_v, bbox, camera):
    # Back-projects 2D bounding rect r_v to 3D front and back faces of bbox.
    # Returns two 2D rects r_vpf and r_vpb.
    # Not given in the sources.
    pass

def union(r1, r2):
    # Returns the union of two 2D bounding rectangles.
    # Not given in the sources.
    pass

def create_clipped_bbox(bbox, r_vp):
    # Creates a new axis-aligned box using r_vp as constraints on front/back faces.
    # Not given in the sources.
    pass

def shift_history(history, best_idx):
    # Shifts the circular buffer so best_idx becomes the center.
    # Not given in the sources.
    pass

def render_sub_volume(sub_vol, bbox, camera, image):
    # Renders the sub-volume geometry into the image buffer.
    # Not given in the sources.
    pass
```

### Edge Cases and Pitfalls
*   **Precision:** The opacity map is downsampled, which trades accuracy of occlusion detection for efficiency on GPU [S2].
*   **Boundaries:** Projected rectangles may fall outside the opacity map borders; these areas are treated as visible [S2].
*   **Monotonicity:** Opacity values in the map increase monotonically within a frame, ensuring that once a region is occluded, it remains so for subsequent sub-volumes in the same frame [S2].
*   **CPU/GPU Transfer:** The method requires transferring the opacity map from GPU to CPU for culling decisions, which can be a bottleneck [S2].

## Subtopics

### [Orthogonal Opacity Map Creation](991-orthogonal-opacity-map-creation.md)
This method creates a 2D opacity map on a plane orthogonal to a major axis by projecting the rendered frame buffer onto that plane and downsampling the result. It solves the problem of efficiently generating a low-resolution occlusion mask for volume rendering culling, minimizing data transfer costs between graphics and main memory while preserving sufficient occlusion information. It differs from hierarchical approaches by using a fixed-resolution, multi-pass averaging strategy rather than a tree structure. See [Orthogonal Opacity Map Creation](991-orthogonal-opacity-map-creation.md).

### [Hidden Volume Removal using Hierarchical Occlusion Maps](2624-hidden-volume-removal-using-hierarchical-occlusion-maps.md)
Hidden Volume Removal (HVR) using Hierarchical Occlusion Maps (HOMs) is an optimization that eliminates a large fraction of cells and octree nodes within the opacity range, particularly effective for isosurface visualization. It compensates for the lack of early ray termination in object-order rendering by dynamically computing hierarchical occlusion maps to cull voxels within occluded bricks from the rendering pipeline. Unlike its sibling [Occlusion Clipping with Orthogonal Opacity Map](990-occlusion-clipping-with-orthogonal-opacity-map.md), which uses a single orthogonal plane, HVR maintains a multi-level hierarchy of opacity maps to efficiently skip hidden nodes in the min-max octree. See [Hidden Volume Removal using Hierarchical Occlusion Maps](2624-hidden-volume-removal-using-hierarchical-occlusion-maps.md).

### [Occlusion Culling for Point Splatting](4321-occlusion-culling-for-point-splatting.md)
Occlusion culling for point splatting is a technique to save time by culling points that are occluded by opaque volume material in front of their footprint. It builds on [Occlusion Clipping with Orthogonal Opacity Map](990-occlusion-clipping-with-orthogonal-opacity-map.md) by operating directly on the splatted point primitives rather than voxel sub-volumes [G]. It distinguishes itself from its siblings by using screen-space opacity accumulation (Mueller) or hierarchical spatial structures (Lee) to determine visibility, whereas [Hidden Volume Removal using Hierarchical Occlusion Maps](2624-hidden-volume-removal-using-hierarchical-occlusion-maps.md) and [Fine-Scale Occlusion Map Culling](13697-fine-scale-occlusion-map-culling.md) operate on voxel hierarchies or finer-scale maps [G]. See [Occlusion Culling for Point Splatting](4321-occlusion-culling-for-point-splatting.md).

### [Fine-Scale Occlusion Map Culling](13697-fine-scale-occlusion-map-culling.md)
Fine-Scale Occlusion Map Culling is a visibility culling technique that determines voxel rasterization eligibility using an occlusion map where each pixel represents the average of all pixels within a box-neighborhood footprint. It performs occlusion culling on a finer scale than the box-basis of an octree decomposition, offering an alternative that does not reduce the volume’s frequency content by ways of averaging. See [Fine-Scale Occlusion Map Culling](13697-fine-scale-occlusion-map-culling.md).

### Adaptive Number of Updates
An adaptive system to adjust the number of opacity map updates ($k$) per frame based on performance history to balance rendering speed and occlusion detection overhead [S2]. It polls performance every $n$ frames (e.g., $n=10$) using a window of $2hw+1$ slots centered at $k$ [S2]. The performance function is $p = v - c \cdot k$, where $v$ is the percentage of voxels culled/clipped and $c=0.02$ [S2]. It selects the best-performing $k$ and shifts the window accordingly [S2].

### Hierarchical Occlusion Maps
A technique storing the volume as a set of bricks rendered in conjunction with a dynamically computed hierarchical occlusion map to quickly cull voxels within occluded bricks [S3, book]. It tags regions of high opacity and culls octree nodes falling within fully opaque regions, subdividing nodes that do not [S3, book]. The maps are continuously updated during rendering [S3, book].

## Operating characteristics
*   **Time Complexity:** Culling is $O(1)$ per sub-volume after map projection [G]. Map update is $O(W_{map} \cdot H_{map})$ [G]. Adaptive adjustment is $O(1)$ per frame [G].
*   **Memory Complexity:** $O(W_{map} \cdot H_{map})$ for the opacity map [G].
*   **Measured Performance:** On average, 50-60% of non-empty voxels are excluded from rendering [S2]. The average speedup factor for ESS+CC vs conventional is 3.3x [S2]. For the 'Knee' dataset, ESS+CC achieves a speedup of 4.7x over Basic, with 63.8% of voxels skipped [S2].
*   **Strengths:** Effective for datasets with many non-empty voxels and significant occlusion [S2]. Coarse granularity is efficient for texture-based rendering where primitives contain thousands of voxels [S2].
*   **Limitations:** Requires CPU involvement and data transfer across the AGP bus, limiting performance [S2]. Low-resolution map trades accuracy for speed [S2]. Less effective than Empty Space Skipping (ESS) when there is a large amount of empty voxels [S2].
*   **When to Use:** When rendering texture-based volumes with high occlusion and many non-empty voxels [S2].
*   **When Not to Use:** When the volume is mostly empty (use ESS instead) or when GPU-CPU transfer bandwidth is severely constrained [S2].

## Background
The concept of occlusion culling was introduced by Greene et al. [GKM93] using hierarchical z-buffer visibility with an object-space octree and image-space z-pyramid [S1]. Zhang et al. [ZMHH97] proposed hierarchical occlusion maps (HOMs) for opaque geometry [S1]. Li et al. [LMK03] introduced occlusion clipping for texture-based volume rendering, extending these concepts to semi-transparent volumes by using an orthogonal opacity map [S2]. Gao et al. [GHSK03] proposed visibility culling in parallel rendering using pre-computed plenoptic opacity functions per brick [S1]. Temporal occlusion coherence was used for time-varying rendering [S1]. The method is related to hardware occlusion queries used for opaque surfaces [S2].

## Sources
[S1] State-of-the-Art in GPU-Based Large-Scale Volume Visualization, https://vcg.seas.harvard.edu/publications/20150513-stateof-the-art-in-gpu-based-large-scale-volume-visualization/paper, fetched 2026-10-24
[S2] PDF Empty Space Skipping and Occlusion Clipping for Texture-based Volume ..., https://www3.cs.stonybrook.edu/~mueller/papers/OcclusionClipping.pdf, fetched 2026-10-26
[S3] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
