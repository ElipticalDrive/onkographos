# Adaptive Sampling in Volume Rendering

Also called: Adaptive Sampling Strategy, Adaptive Sampling with Bricking

## Overview
Adaptive Sampling in Volume Rendering is a technique where the fragment shader enumerates non-empty leaves in front-to-back order and chooses a step size matching local voxel density [S1]. It adapts sampling density to brick resolution [S1]. It sets itself apart from siblings like [Adaptive Sampling (Sparse Grid)](1656-adaptive-sampling-sparse-grid.md) by explicitly tying step sizes to octree levels and using a 2D transfer function indexed by these levels, rather than relying solely on per-ray density estimates or sparse grid structures [S1, Parent].

## How it works
**Inputs and Outputs:**
*   **Input:** A ray defined by origin and direction; an octree-based volume representation where leaves correspond to bricks; an isovalue (for isosurface rendering) or a transfer function (for semitransparent rendering); a transparency threshold (default 0.99) [S1].
*   **Output:** Final color and opacity for the pixel; fragment depth [S1].

**Data Structures:**
*   **Octree/Bricks:** The volume is stored as an octree where each leaf node represents a brick (sub-volume) [S1]. Each leaf has an associated octree level $L$ [S1].
*   **2D Transfer Function:** A precomputed texture indexed by the sampled scalar value and using the octree level for the second dimension to adjust opacity and color weighting [S1].

**Numbered Steps:**
1.  **Traversal:** Perform stackless traversal of the octree to enumerate all non-empty leaves pierced by the ray in front-to-back order [S1].
2.  **Entry/Exit Determination:** Determine the entry and exit points of the ray within the current brick during the traversal process [S1].
3.  **Step Size Selection:** For each leaf entered, choose a step size that matches the local voxel density [S1]. The step size is discretely associated with the octree level $L$ of the current leaf [S1].
4.  **Sampling and Accumulation:**
    *   **Isosurface Rendering:** Sample along the ray within the brick to find intervals that bracket the selected isovalue [S1].
    *   **Semitransparent Direct Volume Rendering:** Implement a Phong illumination model with boundary enhancement and view-dependent transparency [S1].
    *   **Transfer Function Lookup:** Use the compact precomputed 2D transfer function [S1]. The octree level is used for the second dimension to adjust opacity and color weighting [S1].
5.  **Termination Check:** When the ray exits the block, check the current accumulated opacity [S1]. If it exceeds the threshold (0.99), terminate the ray and update the fragment depth [S1].

**Formulas:**
*   **Transfer Function Indexing:** $TF(v, L) \rightarrow (\alpha, c)$, where $v$ is the interpolated volume value and $L$ is the integer octree level of the current brick [S1].
*   **Termination Condition:** If $A_{accumulated} > T_{thresh}$ (where $T_{thresh} = 0.99$), stop [S1].

**Parameters:**
*   **Transparency Threshold:** 0.99 (used in tests) [S1].
*   **Transfer Function:** Compact precomputed 2D texture [S1].

**Edge Cases and Pitfalls:**
*   **Precision:** Step sizes are discrete and tied to octree levels [S1].
*   **Boundaries:** Entry and exit points must be accurately computed during traversal to ensure correct sampling bounds within each brick [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def adaptive_volume_rendering(ray_origin, ray_direction, octree, transfer_function, isovalue, threshold=0.99):
    # [G] Standard vector type
    accumulated_color = [0.0, 0.0, 0.0]
    accumulated_opacity = 0.0
    ray_t = 0.0
    
    # Enumerate non-empty leaves in front-to-back order [S1]
    leaves = octree.traverse_front_to_back(ray_origin, ray_direction)
    
    for leaf in leaves:
        # Determine entry and exit points within the brick [S1]
        t_start, t_end = leaf.get_entry_exit(ray_origin, ray_direction)
        
        # Skip if ray does not intersect or is behind current position
        if t_end <= ray_t:
            continue
            
        # Get octree level for this leaf [S1]
        level = leaf.level
        
        # Step size is discretely associated with the octree level [S1]
        # [G] Standard mapping: step size scales inversely with resolution level
        step_size = base_step / (2 ** level)
        
        # Sample within the brick [S1]
        t = t_start
        while t < t_end:
            # Compute absolute position along the ray
            pos = ray_origin + ray_direction * t
            value = octree.sample(pos)
            
            # Transfer function lookup: uses octree level for the second dimension [S1]
            alpha, color = transfer_function.lookup(value, level)
            
            # Front-to-back compositing [G]
            accumulated_color[0] += alpha * color[0] * (1.0 - accumulated_opacity)
            accumulated_color[1] += alpha * color[1] * (1.0 - accumulated_opacity)
            accumulated_color[2] += alpha * color[2] * (1.0 - accumulated_opacity)
            accumulated_opacity += alpha * (1.0 - accumulated_opacity)
            
            # Advance along ray
            t += step_size
            
            # Termination check per sample for efficiency [G]
            if accumulated_opacity > threshold:
                return accumulated_color, t
                
        # When the ray exits the block, check accumulated opacity [S1]
        if accumulated_opacity > threshold:
            return accumulated_color, t_end
            
        # Update ray_t to exit point of current brick
        ray_t = t_end
        
    return accumulated_color, ray_t
```

## Subtopics

### [Voxel-Space Coherency Sampling](14505-voxel-space-coherency-sampling.md)
An image-space optimization that exploits object-space coherency between voxels to avoid redundant sampling in uniform regions. It distinguishes itself by explicitly using a volume pyramid to detect variation rather than relying solely on per-ray density estimates.

## Operating characteristics
*   **Time Complexity:** Proportional to the number of non-empty leaves intersected by the ray [S1]. Adaptive sampling reduces the number of samples in empty or uniform regions [S1].
*   **Memory Complexity:** Depends on the octree structure and the size of the 2D transfer function [S1]. The transfer function is compact and precomputed [S1].
*   **Performance:** Enables fully adaptive GPU ray casting with empty space skipping and adaptive sampling [S1].
*   **Strengths:** Interactive performance due to reduced sampling in low-frequency regions; supports interactive modification of isovalue and transfer function [S1].
*   **Limitations:** Step sizes are discrete; requires an octree structure [S1].

## Background
This method is part of a single-pass GPU ray casting framework for interactive out-of-core rendering, described in a 2008 paper by the authors of [S1]. It builds on stackless traversal techniques to allow fragment shaders to efficiently enumerate non-empty leaves [S1].

## Sources
[S1] A single-pass GPU ray casting framework for interactive out-of-core ..., https://www.crs4.it/vic/data/papers/cgi2008-movr.pdf, fetched 2026-10-29
