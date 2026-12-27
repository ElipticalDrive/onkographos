# Vicinity Shading

Also called: Occlusion Volume Shading

## Overview
Vicinity shading is a pre-computed volumetric ambient occlusion technique that modulates illumination based on the presence of occluders in the immediate neighborhood of a voxel [S1, S5, unofficial]. It solves the problem of adding soft self-shadows and depth cues to volume visualizations without the high cost of full global illumination [S2]. Unlike its sibling [Incremental Local Ambient Occlusion](1089-incremental-local-ambient-occlusion.md), which updates occlusion incrementally per frame to allow interaction, vicinity shading computes a static occlusion volume in a preprocessing stage, making it faster for static scenes but requiring recomputation if rendering parameters change [S2][S3, unofficial].

## How it works
**Inputs:**
*   A 3D volume dataset (voxel grid).
*   A set of discrete viewing directions $\mathcal{D}$, typically derived from the vertices of an icosahedron (12, 42, or 162 directions) [S2].
*   A maximum distance parameter $d_{max}$ (typical value: 64 voxels) [S2].
*   A distance function $\rho(d)$ [S2].
*   Thresholds `low` and `high` for obscurance modulation [S2].

**Outputs:**
*   A 3D texture (shading volume) storing the pre-computed obscurance (vicinity shading) values for each voxel [S2][S5, unofficial].

**Data Structures:**
*   **Volume Grid:** 3D array of voxel densities or opacities.
*   **Shading Texture:** 3D texture where each texel stores the computed obscurance value $O(p)$ for the corresponding voxel [S2][S5, unofficial].
*   **Stack:** Used during ray traversal to store unoccluded voxels in decreasing order of density [S2].

**Algorithm Steps:**

1.  **Direction Generation:** Center the volume dataset in a sphere. Generate $n_d$ directions by connecting the center of the volume to the vertices of a recursively subdivided icosahedron [S2].
2.  **Ray Sweeping:** For each direction $\omega \in \mathcal{D}$, sweep through the volume using Bresenham's line algorithm. This is equivalent to casting parallel rays covering all voxels in that direction [S2].
3.  **Visibility Testing & Stack Processing:** For each ray, process voxels $v_i$ sequentially. Maintain a stack of previously visited, unoccluded voxels sorted by density in decreasing order [S2].
    *   For the current voxel $v_i$, check if it occludes the voxel $v_s$ on the top of the stack.
    *   **Occlusion Condition:** Voxel $v_i$ occludes $v_{s}$ if the density (or opacity) of $v_i$ is greater than that of $v_s$ [S2].
    *   If $v_s$ is occluded, remove it from the stack and repeat the check with the new top of the stack ($v_{s-1}$) [S2].
    *   If $v_s$ is unoccluded, stop processing the rest of the stack for this ray, as $v_s$ has the lowest density and thus the highest visibility [S2].
    *   Push $v_i$ onto the stack if it is not occluded by any existing stack element [S2].
4.  **Obscurance Calculation:** For each voxel $p$, compute the obscurance $O(p)$ by integrating the distance function $\rho$ over the hemisphere of directions $\Omega$ [S2]:
    $$ O(p) = \frac{1}{\pi} \int_{\Omega} \rho(d(p, \boldsymbol{\omega})) \cos \theta \, d\boldsymbol{\omega} $$
    Where:
    *   $d(p, \boldsymbol{\omega})$ is the distance to the first occluding voxel in direction $\boldsymbol{\omega}$.
    *   $\theta$ is the angle between the surface normal at $p$ and direction $\boldsymbol{\omega}$ [S2].
    *   $\rho(d)$ is a monotonically increasing function bounded by 1, defined as:
        $$ \rho(d) = \begin{cases} 0 & d < 0 \\ \text{function}(d/d_{max}) & 0 \le d \le d_{max} \\ 1 & d > d_{max} \end{cases} $$
    *   Candidate functions for $\rho(d)$ include:
        *   Linear (Vicinity Shading): $\rho(d) = d/d_{max}$ [S2].
        *   Exponential: $\rho(d) = 1 - e^{-d/d_{max}}$ [S2].
        *   Square root: $\rho(d) = \sqrt{d/d_{max}}$ [S2].
        *   All-or-nothing (Ambient Occlusion): $\rho(d) = 0$ for $d < d_{max}$ (implies binary occlusion) [S2].
5.  **Modulation:** Apply thresholds `low` and `high` to the computed obscurance $O(p)$:
    *   If $O(p) < \text{low}$, set $O(p) = 0$ (black).
    *   If $\text{low} \le O(p) \le \text{high}$, keep $O(p)$ linearly distributed.
    *   If $O(p) > \text{high}$, set $O(p) = 1$ (unobscured) [S2].
6.  **Storage:** Store the final modulated obscurance values in a separate 3D texture volume [S2][S5, unofficial].

**Rendering:**
During display, extract isosurfaces from the volume and texture-map them using the shading texture. Render with a specular headlight to combine view-independent shading (from the texture) with view-dependent specular highlights [S5, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_vicinity_shading(volume, directions, d_max, rho_func, low, high):
    """
    volume: 3D array of voxel densities.
    directions: list of 3D vectors (unit length).
    d_max: maximum distance for occlusion consideration.
    rho_func: function mapping normalized distance [0,1] to [0,1].
    low, high: thresholds for obscurance modulation.
    returns: 3D texture of obscurance values.
    """
    shading_volume = zeros_like(volume)
    n_voxels = volume.shape[0] * volume.shape[1] * volume.shape[2]
    
    # Precompute ray origins and steps for each direction using Bresenham's algorithm
    # This generates a list of voxel indices for each direction sweep
    ray_paths = []
    for direction in directions:
        # Generate all parallel rays covering the volume for this direction
        # Implementation detail: Bresenham's 3D line algorithm from each entry point
        rays_for_direction = generate_bresenham_rays(volume.shape, direction)
        ray_paths.append(rays_for_direction)
        
    for dir_idx, direction in enumerate(directions):
        rays = ray_paths[dir_idx]
        
        for ray in rays:
            # ray is a list of voxel indices [v_0, v_1, ..., v_k]
            stack = [] # Stack of (voxel_index, density)
            
            for voxel_idx in ray:
                current_density = volume[voxel_idx]
                
                # Check if current voxel occludes any voxels in the stack
                # Stack is ordered by decreasing density. 
                # We pop from the top if the current voxel is denser.
                while stack:
                    top_voxel_idx, top_density = stack[-1]
                    if current_density > top_density:
                        # Current voxel occludes the top of the stack
                        stack.pop()
                    else:
                        # Top of stack is not occluded by current voxel
                        # Since stack is sorted by density, no lower density voxel 
                        # in the stack will be occluded by current voxel either.
                        break
                
                # If stack is not empty, the top element is the nearest unoccluded voxel
                # Calculate distance to this occluder
                if stack:
                    nearest_occluder_idx, _ = stack[-1]
                    dist = distance(voxel_idx, nearest_occluder_idx)
                    # Normalize distance
                    norm_dist = min(dist / d_max, 1.0)
                    obscurance_contribution = rho_func(norm_dist)
                else:
                    # No occluder found in this direction within d_max (or stack empty)
                    obscurance_contribution = 1.0 # Fully open
                
                # Accumulate obscurance for the current voxel
                # Note: The integral is approximated by summing contributions over directions
                # In practice, this is often done by averaging or summing and normalizing
                # Here we assume a simple accumulation per direction
                shading_volume[voxel_idx] += obscurance_contribution
                
                # Push current voxel to stack if it's not occluded by anything above it
                # Actually, the stack logic above handles "nearest occluder".
                # We need to push the current voxel to be a potential occluder for future voxels in the ray
                # But only if it is "visible" from the start of the ray? 
                # The source says: "store the previously visited and yet unoccluded voxels"
                # The stack logic in the source implies we keep voxels that haven't been occluded BY PREVIOUS voxels.
                # However, the standard vicinity shading algorithm usually just finds the nearest occluder.
                # Let's refine the stack usage based on source:
                # "For each voxel vi in the ray, check if it occludes the voxel vs on the top of the stack."
                # "If vs is occluded, remove it... If vs is unoccluded, stop processing the rest of the stack."
                # This implies the stack holds candidates for "nearest occluder" for FUTURE voxels?
                # No, it holds voxels that are "unoccluded" so far.
                # If current voxel vi is denser than vs, vs is occluded by vi.
                # So vs is removed.
                # Then vi is pushed to the stack? Yes, because vi might occlude future voxels.
                
                stack.append((voxel_idx, current_density))
                
    # Normalize and apply thresholds
    n_dirs = len(directions)
    for i in range(volume.shape[0]):
        for j in range(volume.shape[1]):
            for k in range(volume.shape[2]):
                val = shading_volume[i, j, k] / n_dirs
                if val < low:
                    val = 0.0
                elif val > high:
                    val = 1.0
                shading_volume[i, j, k] = val
                
    return shading_volume
```

**Edge Cases and Pitfalls:**
*   **Recomputation:** The occlusion volume must be recomputed whenever rendering parameters (such as transfer functions or isovalue) are modified [S2][S3, unofficial].
*   **No Color Bleeding:** The basic vicinity shading method does not support color bleeding (indirect illumination) [S2][S3, S5, unofficial]. Extensions can multiply obscurance by occluding voxel color, but this is not part of the core definition [S2].
*   **Discrete Sampling:** Discrete sampling of directions is computationally expensive and can lead to artifacts if too few directions are used [S1, unofficial].
*   **Precision:** The visibility test relies on density comparisons. Precision issues in density values may affect occlusion detection [S2].

## Operating characteristics
*   **Time Complexity:** Proportional to the number of voxels times the number of directions ($N_{voxels} \times n_d$) [S2]. The cost is independent of $d_{max}$ because in the worst case (densities in decreasing order), all voxels in a ray are pushed to and popped from the stack, costing proportional to the number of voxels in a ray [S2].
*   **Memory Complexity:** Requires storage for the volume data and the shading texture (3D texture) [S2][S5, unofficial].
*   **Performance:** On an Intel Core2 Quad Q6600 at 2.40GHz with 2GB RAM:
    *   Aneurism (256^3): 0:36 (12 dirs), 1:56 (42 dirs), 6:56 (162 dirs) [S2].
    *   CT-body (256x256x415): 1:14 (12 dirs), 4:09 (42 dirs), 15:02 (162 dirs) [S2].
*   **Strengths:** Fast pre-computation; view-independent shading; improves visual quality with simple implementation [S2][S4, unofficial].
*   **Limitations:** Does not support color bleeding; requires recomputation for parameter changes; discrete sampling can be expensive [S1, unofficial][S2][S3, S5, unofficial].
*   **When to use:** When static, high-quality soft shadows are needed for volume isosurfaces and interactive recomputation is not required [S2][S5, unofficial].
*   **When not to use:** When dynamic lighting, color bleeding, or interactive parameter changes are required [S2][S3, S5, unofficial].

## Background
Vicinity shading was proposed by Stewart in 2003 [S2][S3, S5, unofficial]. It is a particular case of the obscurances model, which was previously proposed by Zhukov [S1, unofficial]. Obscurances were introduced as a fast photorealistic approximation to indirect illumination, simplifying the integral by focusing on the neighborhood of a point [S2]. Landis later detailed how ambient occlusion (a simplified version of obscurances) could be used to add realism to models [S2]. Vicinity shading adapts this concept to volume data by computing occlusion based on neighboring voxels and storing it in a 3D texture [S2][S3, S5, unofficial].

## Sources
[S1] Enhanced perception in volume visualization, https://doi.org/10.5821/dissertation-2117-94929, fetched 2026-10-26 (unofficial)
[S2] Obscurance-based Volume Rendering Framework, https://doi.org/10.2312/vg/vg-pbg08/113-120, fetched 2026-10-26
[S3] Advanced illumination and view-selection techniques for volume rendering and its application to medical imaging, http://hdl.handle.net/10803/371154, fetched 2026-10-27 (unofficial)
[S4] Presentation on the noa voxel game engine, made and presented in-engine (2015), http://andyhall.github.io/noa-lt/, fetched 2026-10-26 (unofficial)
[S5] Log, https://kevinbeason.com/scs/log/2005/index01.html, fetched 2026-10-29 (unofficial)
