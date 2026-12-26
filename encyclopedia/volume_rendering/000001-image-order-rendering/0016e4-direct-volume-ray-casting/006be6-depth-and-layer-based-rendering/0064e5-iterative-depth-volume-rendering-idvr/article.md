# Iterative Depth Volume Rendering (IDVR)

Also called: IDVR (Iterative Depth Volume Rendering) with Skip-Step Optimization, IDVR design

## Overview
Iterative Depth Volume Rendering (IDVR) is an interactive volume rendering technique designed to expose deeper internal structures of a volume by removing the data in front of a clipping surface [S1]. Unlike surface-based visualization which is limited to field data on or near the surface, IDVR allows observation of data inside the volume, including subcortical regions and white matter [S1]. It sets itself apart from its siblings by using an iterative search for the closest valid voxel along view rays to determine depth and opacity, rather than relying on pre-computed depth buffers or layered images [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volume texture ($T_V$) containing voxel data, a clipping surface definition, and a skip-step parameter $i$ [S1].
*   **Output:** A rendered image where the volume in front of the clipping surface is removed, exposing deeper structures while retaining anatomical context [S1].

**Data Structures:**
*   **Volume Texture ($T_V$):** A 3D texture containing the voxel data [S1].
*   **Clipping Surface:** Defines the boundary in front of which data is removed [S1]. The surface may be automatically aligned when the brain moves relative to the observer [S1].

**Algorithm Steps:**
1.  **Ray Casting:** For each pixel in the output image, cast a view ray into the volume [S1].
2.  **Iterative Search for PV (Point of View/Projection):** Iterate over texels along the ray path to find the closest valid voxel ($V$) or depth voxel ($V_d$) [S1].
3.  **Skip-Step Optimization:** Skip every $i$-th texel during the iteration; skipped texels are not tested as candidates for $V$ or $V_d$ [S1].
    *   $i=1$: High Accuracy (no skipping).
    *   $i=2$: Balanced (skip every 2nd texel).
    *   $i=3$: Low Accuracy (skip every 3rd texel) [S1].
4.  **Lighting/Alpha Evaluation:** For each candidate voxel found, evaluate its lighting/alpha value ($l_a$) [S1].
5.  **Selection:** Select the voxel with the highest $l_a$ as the closest valid voxel [S1]. The iteration **cannot** be early-terminated because there is always the possibility of finding a closer $V$ or $V_d$ with a higher $l_a$ [S1].
6.  **Rendering:** Render the selected voxel and the anatomical regions in front of the clipping surface using blending to intuitively display the overlap of anatomical regions and volume change data [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_idvr(ray_origin, ray_direction, volume_bounds, volume_resolution, skip_step, T_V):
    """
    Renders a single ray using Iterative Depth Volume Rendering.
    volume_bounds: object with .min and .max attributes (3D vectors)
    volume_resolution: tuple/list of 3 integers (width, height, depth)
    T_V: 3D array/texture containing voxel data
    """
    # [G] Standard ray-AABB intersection to find entry/exit t
    t_min = -float('inf')
    t_max = float('inf')
    for axis in range(3):
        if ray_direction[axis] == 0:
            if not (volume_bounds.min[axis] <= ray_origin[axis] <= volume_bounds.max[axis]):
                return None, -float('inf')
        else:
            t1 = (volume_bounds.min[axis] - ray_origin[axis]) / ray_direction[axis]
            t2 = (volume_bounds.max[axis] - ray_origin[axis]) / ray_direction[axis]
            t_min = max(t_min, min(t1, t2))
            t_max = min(t_max, max(t1, t2))
    if t_max < t_min:
        return None, -float('inf')

    # [G] Step size derived from volume resolution (assumes unit cell size)
    dt = 1.0 / max(volume_resolution)
    
    best_pos = None
    best_la = -float('inf')
    
    t = t_min
    step_idx = 0
    while t <= t_max:
        pos = ray_origin + t * ray_direction
        # Skip every i-th texel as per [S1]
        if step_idx % skip_step != 0:
            # [G] Nearest-neighbor volume sampling
            ix = int(pos[0])
            iy = int(pos[1])
            iz = int(pos[2])
            ix = max(0, min(ix, volume_resolution[0] - 1))
            iy = max(0, min(iy, volume_resolution[1] - 1))
            iz = max(0, min(iz, volume_resolution[2] - 1))
            
            # [G] Standard 3D array lookup
            voxel_val = T_V[iz, iy, ix]
            
            if voxel_val > 0.0:
                la = voxel_val # [G] Simplified transfer function mapping
                if la > best_la:
                    best_la = la
                    best_pos = pos
        t += dt
        step_idx += 1
        
    return best_pos, best_la
```

**Parameters:**
*   **Skip-step ($i$):** Controls the accuracy vs. performance trade-off.
    *   $i=1$: High Accuracy. No visual artifacts.
    *   $i=2$: Balanced. Nearly no visual artifacts.
    *   $i=3$: Low Accuracy. Noticeable artifacts (loose wrong depth values) but better performance. Artifacts do not disturb overall depth perception [S1].

**Edge Cases and Pitfalls:**
*   **Visual Artifacts:** When $i=3$, loose wrong depth values may appear [S1].
*   **Performance Limitation:** The iteration cannot be early-terminated, which limits performance, especially in stereo mode [S1].
*   **Resolution Dependency:** The skip-step optimization assumes the texture resolution is sufficiently large [S1].

## Operating characteristics
**Time and Memory Complexity:**
*   **Time Complexity:** Linear with respect to the number of texels along the ray, reduced by a factor of $i$ due to skipping [S1]. The inability to early-terminate means the full segment must be scanned [S1].
*   **Memory Complexity:** Not given in the sources.

**Measured Performance:**
*   **Nvidia GeForce GTX 480 (mono view, 1400x1050):**
    *   $i=1$: 55 fps
    *   $i=2$: 11 fps
    *   $i=3$: 18 fps [S1]
*   **Nvidia Quadro 6000 (stereo view, 1400x1050):**
    *   $i=1$: 4 fps
    *   $i=2$: 3 fps
    *   $i=3$: 10 fps [S1]

**Strengths and Limitations:**
*   **Strengths:** Allows observation of internal structures (subcortical regions, white matter) which surface-based visualization misses [S1]. Provides good spatial perception and anatomical localization through blending of colors [S1]. Interactive frame rates are achievable with $i=2$ or $i=3$ [S1].
*   **Limitations:** Performance is limited by the non-terminating iteration [S1]. Stereo rendering yields lower frame rates than mono rendering on comparable hardware [S1]. Visual artifacts may occur with $i=3$ [S1].

**When to Use:**
*   When internal volume data needs to be visualized in the context of a clipping surface [S1].
*   When interactive performance is required and some visual artifacts are acceptable ($i=3$) or balanced accuracy is needed ($i=2$) [S1].

**When Not to Use:**
*   When high accuracy is required without any artifacts ($i=1$ is too slow for stereo) [S1].

## Background
**Origin:**
*   The method was introduced by Hänel et al. in 2014 [S1].
*   It was developed for the interactive 3D visualization of structural changes in the brain of a person with corticobasal syndrome (CBS) [S1].

**History and Development:**
*   The work was funded by the Helmholtz Portfolio Theme “Supercomputing and Modeling for the Human Brain” and partially by the “Human Brain Project” as part of the FET Flagship Programme [S1].
*   The implementation is based on a common volume renderer, with performance improvements sought through the skip-step parameter [S1].

**Applications:**
*   Neurodegenerative disease studies, specifically for observing tissue atrophy in the cortex, subcortical regions, and white matter [S1].
*   Virtual reality environments for neurological and psychiatric disorders [S1].

## Sources
[S1] Interactive 3D visualization of structural changes in the brain of a person with corticobasal syndrome., https://archive.org/details/pubmed-PMC4017140, fetched 2026-10-28
