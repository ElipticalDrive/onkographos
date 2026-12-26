# Multi-object volume rendering with ghosting

Also called: Direct multi-object volume visualization, Ghosting, Multi-Pass Rendering Implementation, VolumeShop multi-object rendering

## Overview
Multi-object volume rendering with ghosting is a technique for visualizing inter-penetrating volumetric objects by decomposing a scalar field into three distinct logical objects: **Selection** (the primary focus), **Ghost** (the original position of the selection), and **Background** (the occluding environment) [S1]. It solves the problem of spatial ambiguity in complex, overlapping structures by allowing independent control of appearance and spatial transformation for each object [S1]. Unlike standard volume rendering, it distinguishes itself by using a three-pass rendering strategy with depth-buffer-based occlusion culling to efficiently handle intersections and apply "ghosting" (selective opacity reduction) or "cutaways" (complete suppression) to the background, preserving edge cues and spatial context [S1]. It builds on [Ghosting and Cutaway Techniques](8497-ghosting-and-cutaway-techniques.md) and relates to [Feature Halos](799-feature-halos.md), [Context-Preserving Volume Rendering](801-context-preserving-volume-rendering.md), [Exact Projection Full Opacity](1882-exact-projection-full-opacity.md), [Cutaways and Ghosting](6479-cutaways-and-ghosting.md), [Cutaways](8474-cutaways.md), [Visual Conventions](9605-visual-conventions.md), [Shell Method for Volume Rendering](10496-shell-method-for-volume-rendering.md), and [Strobe Silhouettes](17582-strobe-silhouettes.md).

## How it works
### Inputs and Outputs
**Inputs:**
*   $f_V$: Scalar-valued volumetric function defined for every point $p$ in space (e.g., CT values) [S1].
*   $f_S$: Selection function defined for every point $p$ in space, with values in $[0, 1]$, where $0$ means 'not selected' and $1$ means 'fully selected' [S1].
*   $T$: Transformation applied to the selection object (move, rotate, scale) [S1].
*   $c_S, \alpha_S$: Color and opacity transfer functions for the selection, based on $f_V(T(p))$ [S1].
*   $c_G, \alpha_G$: Color and opacity transfer functions for the ghost, based on $f_V(p)$ [S1].
*   $c_B, \alpha_B$: Color and opacity transfer functions for the background, based on $f_V(p)$ [S1].
*   Ghosting factor: User-defined value controlling the degree of ghosting, ranging from no ghosting (opacity not reduced) to full cutaway (occluding structures suppressed) [S1].
*   Optional: Depth map of opaque geometry intersections [S1].

**Outputs:**
*   Final color and opacity image with three logical objects composited, respecting intersections and ghosting/cutaway rules [S1].

### Data Structures
*   **Bricked Memory Layout:** Data volumes and selection volumes are stored in a bricked memory layout using reference counting [S1].
*   **Subdivision:** Volumes are subdivided into small cubes accessed via an index data structure [S1].
*   **Redundancy Handling:** Redundant bricks are stored only once [S1].
*   **Copy-on-Write:** Used for handling modifications to shared bricks, particularly for the sparse selection volume, to avoid corrupting other references [S1].
*   **Meta Information:** Min-max octrees, bounding boxes, and transformations are stored for both volumes and updated on modification to allow quick extraction of tight bounding volumes [S1].
*   **Depth Textures:** Two depth maps are generated for the ghost and selection bounding volumes, and optionally one for opaque geometry [S1].

### Mathematical Formulation
The method defines three fuzzy selection sets ($SS, SG, SB$) and three volume sets ($VS, VG, VB$) based on membership functions $\mu$ [S1]:

$$
\begin{aligned}
\mu_{SS}(p) &= f_S(T(p)) \\
\mu_{SG}(p) &= f_S(p) \\
\mu_{SB}(p) &= 1 - f_S(p)
\end{aligned}
$$

$$
\begin{aligned}
\mu_{VS}(p) &= \alpha_S(f_V(T(p))) \\
\mu_{VG}(p) &= \alpha_G(f_V(p)) \\
\mu_{VB}(p) &= \alpha_B(f_V(p))
\end{aligned}
$$

The final object sets ($S, G, B$) are the intersections of the corresponding selection and volume sets [S1]:

$$
\begin{aligned}
S &= SS \cap VS \\
G &= SG \cap VG \\
B &= SB \cap VB
\end{aligned}
$$

The final opacity $\alpha(p)$ at point $p$ is defined as the grade of membership in the union of all object sets [S1]:

$$
\alpha(p) = \mu_{S \cup G \cup B}(p)
$$

### Rendering Steps
The implementation uses three volume rendering passes with increasing complexity to avoid the computational overhead of single-pass multi-object compositing and dynamic branching [S1].

**Preprocessing:**
1.  Extract bounding volumes for background, ghost, and selection by traversing hierarchical data structures [S1].
2.  Render the bounding volumes of the ghost and selection into separate depth textures with depth test set to `LESS` [S1].
3.  Filter these depth maps with a large kernel to enable smooth cutaways [S1].
4.  (Optional) If opaque geometry intersections are present, generate an additional depth map before the background pass and blend geometry color contributions into the frame buffer [S1].

**Pass 1: Background**
1.  Set depth test to `LESS` and render the bounds of the background object into the depth buffer [S1].
2.  Disable depth buffer writes.
3.  Set depth test to `GREATER`. This skips empty space up to the first intersection with the background bounding volume (early-z culling) [S1].
4.  Render view-aligned slices in back-to-front order [S1].
5.  In the fragment program, shade the background object [S1].

**Pass 2: Ghost**
1.  Clear the depth buffer [S1].
2.  Render the bounding volume of the ghost object with depth test set to `GREATER` [S1].
3.  Disable depth buffer writes.
4.  Set depth test to `LESS` [S1].
5.  In the fragment program:
    *   Perform shading for both background and ghost objects [S1].
    *   Discard fragments whose depth value is greater than or equal to the corresponding value in the **selection depth map** (effectively cutting out regions containing the selection from the background/ghost view) [S1].
    *   If cutaways are enabled, modulate the background opacity by the user-defined **ghosting factor** for fragments whose depth value is greater than or equal to the corresponding value in the **ghost depth map** [S1].

**Pass 3: Selection**
1.  Render the selection bounds into the cleared depth buffer with depth test set to `GREATER` [S1].
2.  Disable depth buffer writes.
3.  Set depth test to `LESS` [S1].
4.  Pass two sets of texture coordinates to the fragment program:
    *   Unmodified coordinates for background and ghost data access [S1].
    *   Transformed coordinates (using $T$) for selection data access [S1].
5.  In the fragment program:
    *   Perform shading for background, selection, and ghost objects [S1].
    *   Handle intersections (background/selection and ghost/selection) using intersection transfer functions [S1].
    *   For cutaways, modulate the background's opacity if the fragment's depth value is greater than or equal to the corresponding values in the ghost or selection depth maps [S1].

**Visual Conventions:**
*   Display auxiliary geometry (boxes, arrows, fans) as 3D objects with correct intersection handling or as overlays [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def raycast_ghosting(ray_origin, ray_direction, near_plane, far_plane, step_size, 
                     volume_fV, selection_fS, transform_T,
                     tf_S, tf_G, tf_B, ghosting_factor,
                     depth_map_selection, depth_map_ghost):
    """
    CPU raycasting implementation of the multi-object ghosting method.
    Implements front-to-back compositing with depth-map occlusion culling.
    Maps the three-pass GPU logic to a unified ray traversal for clarity.
    """
    # Initialize compositing state
    alpha_out = 0.0
    color_out = [0.0, 0.0, 0.0]
    t = near_plane
    
    # Precompute inverse direction for robust stepping
    inv_dir = [1.0 / d if d != 0.0 else float('inf') for d in ray_direction]

    while t <= far_plane and alpha_out < 1.0:
        # Compute current point
        p = [ray_origin[i] + ray_direction[i] * t for i in range(3)]
        
        # Depth map occlusion check (simulating GPU depth test with actual ray depth t)
        # Use a safe depth lookup; default to infinity if out of bounds
        sel_depth = depth_map_selection.get(tuple(p[:2]), float('inf'))
        ghost_depth = depth_map_ghost.get(tuple(p[:2]), float('inf'))
        
        # Apply ghosting/cutaway to background if ray is behind selection or ghost depth
        is_occluded_by_selection = t >= sel_depth
        is_occluded_by_ghost = t >= ghost_depth
        
        # Compute membership functions
        fV_val = volume_fV(p)
        fS_val = selection_fS(p)
        p_T = transform_T(p)
        fV_T_val = volume_fV(p_T)
        fS_T_val = selection_fS(p_T)
        
        mu_SS = fS_T_val
        mu_SG = fS_val
        mu_SB = 1.0 - fS_val
        
        mu_VS = tf_S.alpha(fV_T_val)
        mu_VG = tf_G.alpha(fV_val)
        mu_VB = tf_B.alpha(fV_val)
        
        # Object opacities (intersections of selection and volume sets)
        alpha_S = mu_SS * mu_VS
        alpha_G = mu_SG * mu_VG
        alpha_B = mu_SB * mu_VB
        
        # Apply ghosting factor to background opacity when occluded
        if is_occluded_by_selection or is_occluded_by_ghost:
            alpha_B *= ghosting_factor
            
        # Front-to-back compositing with pre-multiplied alpha
        alpha_step = alpha_S + alpha_G + alpha_B
        if alpha_step > 0.0:
            c_S = tf_S.color(fV_T_val)
            c_G = tf_G.color(fV_val)
            c_B = tf_B.color(fV_val)
            
            # Pre-multiply colors by their opacities
            c_S = [c_S[i] * alpha_S for i in range(3)]
            c_G = [c_G[i] * alpha_G for i in range(3)]
            c_B = [c_B[i] * alpha_B for i in range(3)]
            
            # Composite
            color_out = [
                color_out[i] + c_S[i] + c_G[i] + c_B[i]
                for i in range(3)
            ]
            alpha_out += alpha_step * (1.0 - alpha_out)
            
        t += step_size
        
    # Un-premultiply alpha
    if alpha_out > 0.0:
        color_out = [c / alpha_out for c in color_out]
        
    return color_out, alpha_out
```

### Edge Cases and Pitfalls
*   **Shared Bricks:** Modifications to shared bricks in the bricked memory layout require copy-on-write to avoid corrupting other references to the same data [S1].
*   **Performance Scaling:** Performance depends heavily on the size of the selection [S1].
*   **Non-Intersecting Selections:** If the selection does not intersect the background or ghost (checked via bounding box test), a simplified fragment program can be executed in the selection pass [S1].
*   **Ghosting vs. Cutaway:** Ghosting preserves edge cues by reducing opacity, while cutaways remove occluding regions completely [S1].
*   **Time Complexity:** The method uses three rendering passes [S1].
*   **Performance Scaling:** Performance depends on selection size [S1].

## Operating characteristics
*   **Time Complexity:** The method uses three rendering passes [S1]. Performance depends on selection size [S1]. If the selection is small, performance is close to conventional slice-based rendering due to early-z culling [S1].
*   **Memory Complexity:** Uses a bricked memory layout with reference counting and copy-on-write, which is efficient for sparse selection volumes [S1]. Requires storage for two additional depth textures (ghost and selection) and their filtered versions [S1].
*   **Measured Performance:** Not given in the sources.
*   **Strengths:** Efficient handling of inter-penetrating objects; preserves spatial context through ghosting; allows smooth control between ghosting and cutaway; leverages hardware early-z culling for performance [S1].
*   **Limitations:** Performance degrades with large selection sizes; requires careful management of depth maps for smooth cutaways; complex fragment program logic in the selection pass [S1].
*   **When to use:** When visualizing inter-penetrating volumetric objects where spatial context and edge cues of occluding structures are important [S1].
*   **When not to use:** When hardware does not support efficient depth buffering and early-z culling, or when simple visualization of non-intersecting objects is sufficient [S1].

## Background
*   **Origin:** The method was introduced in the VolumeShop system, an interactive system for direct volume illustration [S1].
*   **History:** Developed as part of the VolumeShop project, which aimed to provide illustrative enhancement methods and selective illustration techniques for volumetric data [S1].
*   **Usage:** Used in medical visualization and scientific data exploration where understanding the spatial relationship between overlapping structures is critical [S1].

## Sources
[S1] VolumeShop: An Interactive System for Direct Volume Illustration, https://doi.org/10.1109/vis.2005.135, fetched 2026-10-26
