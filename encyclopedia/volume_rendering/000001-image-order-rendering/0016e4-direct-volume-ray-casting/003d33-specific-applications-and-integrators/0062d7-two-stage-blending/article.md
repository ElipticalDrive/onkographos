# Two-Stage Blending

Also called: Image Blending, Per-Point Blending

## Overview
Two-Stage Blending synthesizes a final image by compositing a volume-rendered raw image with an auxiliary anchor image using a per-pixel blending map [S1]. It addresses visual artifacts, specifically stretching artifacts that occur during side-view rendering, by integrating 2D priors into the 3D volume representation [S1]. Unlike standard Direct Volume Ray Casting, which uses a single front-to-back accumulation equation, this method decouples volumetric integration from the final pixel composition to allow external correction [S1].

## How it works
The method operates in two distinct phases: volumetric rendering of raw data and post-process blending with an anchor source [S1].

**Inputs and Outputs:**
*   **Inputs:** Volume dataset, transfer function, anchor image (typically a 2D projection or texture-mesh projection), and camera parameters [S1].
*   **Outputs:** Final blended image $I_v$, intermediate raw volume image $I_{raw}$, and blending map $I_{map}$ [S1].

**Data Structures:**
*   **Volume Grid:** 3D texture or voxel grid storing a Signed Distance Field (SDF) [S1].
*   **Blending Map:** 2D image storing a scalar weight $b(X) \in [0, 1]$ per pixel [S1].
*   **Anchor Image:** 2D image storing color values $c_{uv}(X)$ [S1].

**Steps:**

1.  **Volume Rendering (Raw Stage):**
    For each pixel $X$ in the target resolution, cast a ray $r(t) = o + td$ through the volume grid [S1]. Sample 6 points along an empirical interval surrounding the ray's intersection point with the geometry [S1]. Compute the integral color $C(r)$ and blending weight $B(r)$ for the ray [S1]. Store the accumulated color as $I_{raw}$ and the weight as $I_{map}$ [S1].

2.  **Anchor Image Preparation:**
    Warp the anchor image from its source viewpoint to the current rendering view to obtain $\hat{I}_{anchor}$ [S1].

3.  **Per-Pixel Blending:**
    For each pixel $X$, retrieve the raw color $c(X)$ from $I_{raw}$, the anchor color $c_{uv}(X)$ from $\hat{I}_{anchor}$, and the weight $b(X)$ from $I_{map}$ [S1]. Compute the blended color using:
    $$c_b(X) = c(X) \cdot (1 - b(X)) + c_{uv}(X) \cdot b(X)$$
    [S1]

4.  **Final Composition:**
    Construct the final image $I_v$ by applying the blending operation component-wise across the image:
    $$I_v = I_{raw} \cdot (1 - I_{map}) + \hat{I}_{anchor} \cdot I_{map}$$
    [S1]

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def two_stage_blending(volume_sdf, anchor_image, camera_params):
    """
    Renders a volume and blends it with an anchor image.
    
    Args:
        volume_sdf: 3D array of SDF values.
        anchor_image: 2D array of RGB tuples (warped to current view).
        camera_params: Camera view/projection matrices.
        
    Returns:
        final_image: 2D array of RGB tuples.
    """
    height, width = len(anchor_image), len(anchor_image[0])
    I_raw = [[(0.0, 0.0, 0.0) for _ in range(width)] for _ in range(height)]
    I_map = [[0.0 for _ in range(width)] for _ in range(height)]

    for y in range(height):
        for x in range(width):
            # [G] Standard camera projection to generate ray origin and direction
            ray_o, ray_d = compute_ray(camera_params, x, y)
            
            # [G] Find intersection with SDF surface to determine sampling interval
            t_start, t_end = find_sdf_intersection(ray_o, ray_d, volume_sdf)
            # [G] Empirically expand interval around intersection [S1]
            t_start -= 0.2
            t_end += 0.2

            accumulated_color = [0.0, 0.0, 0.0]
            current_alpha = 1.0
            accumulated_opacity = 0.0

            # Sample 6 points along the ray interval [S1]
            for i in range(6):
                t = t_start + (t_end - t_start) * i / 5.0
                # Compute 3D coordinate
                pos = [ray_o[j] + ray_d[j] * t for j in range(3)]
                # [G] Sample SDF value at pos, clamp to grid bounds
                sdf_val = sample_sdf(volume_sdf, pos)
                # [G] Map SDF to color and opacity
                color, opacity = transfer_func(sdf_val)

                contribution = [color[j] * opacity * current_alpha for j in range(3)]
                accumulated_color = [accumulated_color[j] + contribution[j] for j in range(3)]
                accumulated_opacity += opacity * current_alpha
                current_alpha *= (1.0 - opacity)
                if accumulated_opacity > 0.99:
                    break

            I_raw[y][x] = tuple(accumulated_color)
            # Blending weight b(X) is derived from volume rendering metrics [S1]
            I_map[y][x] = min(accumulated_opacity, 1.0)

    # Step 2: Anchor image is assumed pre-warped to current view
    I_anchor_warped = anchor_image

    # Step 3 & 4: Per-Pixel Blending and Final Composition
    final_image = [[(0.0, 0.0, 0.0) for _ in range(width)] for _ in range(height)]
    for y in range(height):
        for x in range(width):
            c_raw = I_raw[y][x]
            c_uv = I_anchor_warped[y][x]
            b = I_map[y][x]
            # c_b(X) = c(X) * (1 - b(X)) + c_uv(X) * b(X)
            blended = tuple(c_raw[j] * (1.0 - b) + c_uv[j] * b for j in range(3))
            final_image[y][x] = blended

    return final_image
```

**Parameters:**
*   **Blending Weight ($b(X)$):** Scalar in $[0, 1]$ controlling the contribution of the anchor image versus the volume rendering [S1].
*   **Sampling Rate:** 6 samples per ray [S1].
*   **Anchor View:** The viewpoint of the source anchor image, which is warped to the target view [S1].

**Edge Cases and Pitfalls:**
*   **Misalignment:** Incorrect warping of the anchor image causes blending artifacts [S1].
*   **Weight Estimation:** Inaccurate $b(X)$ values cause over-reliance on the anchor or retention of volume artifacts [S1].
*   **Boundary Handling:** At volume or image edges, weights may be undefined [G]. Handle by clamping weights or using edge-aware filtering [G].

## Subtopics

### Extended Blending Scheme for IBFV
A generalized blending equation used in Image-Based Flow Visualization (IBFV) that replaces the affine combination of advected and injected values with a generic linear combination [S2]. It allows independent blending of multiple materials with different exponential decay lengths and supports dye advection by adding material on top of existing material [S2]. The formula is $\rho(x,t) = W(x,t) \circ \rho(x(t - \Delta t),t - \Delta t) + V(x,t) \circ I(x,t)$, where $\rho$ is the property field, $W$ and $V$ are space-variant and time-dependent weights, $\circ$ is component-wise multiplication, and $I$ is the injection texture [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Alleviates stretching artifacts from side views and integrates 2D priors into 3D rendering [S1].
*   **Limitations:** Dependent on anchor image quality and alignment; may introduce 2D artifacts if the anchor is noisy [S1].
*   **When to Use:** Side-view rendering with stretching artifacts or when integrating 2D texture/mesh information [S1].
*   **When Not to Use:** When high-fidelity 3D geometry is required without 2D priors or when the anchor is unavailable [S1].

## Background
The blending technique was adapted from Image-Based Flow Visualization (IBFV) [S2] and applied to neural radiance field generation [S1]. The extended blending scheme for IBFV was introduced by Weinkove et al. (2004) to unify noise and dye advection [S2]. The method for human radiance field generation (HumanGen) was proposed by Chen et al. (2023) to alleviate stretching artifacts from side views by blending with a frontal anchor image [S1].

## Sources
[S1] HumanGen: Generating Human Radiance Fields with Explicit Priors, https://doi.org/10.1109/cvpr52729.2023.01207, fetched 2026-10-29
[S2] Real-Time Advection and Volumetric Illumination for the Visualization of 3D Unsteady Flow, https://doi.org/10.2312/vissym/eurovis05/013-020, fetched 2026-10-30
