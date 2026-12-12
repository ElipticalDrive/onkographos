# Iso-Surface Ray-Casting

Also called: Shaded iso-surface rendering

## Overview
Iso-Surface Ray-Casting is a hardware-accelerated technique for rendering illuminated isosurfaces within the GPU-based ray-casting framework [S1, S2, unofficial]. It solves the problem of efficiently shading opaque surfaces by performing a back-to-front traversal to identify the closest intersection with a scalar threshold, followed by gradient-based lighting [S1, S2, unofficial]. It sets itself apart from standard volume ray-casting by terminating rays at the first surface hit (opacity 1) rather than accumulating transmittance, and from surface extraction methods by avoiding explicit mesh generation [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** 3D scalar volume texture $V$, 3D gradient texture $G$, scalar threshold $\phi_{\text{iso}}$, ray origin $\mathbf{o}$, ray direction $\mathbf{d}$, step size $s$, and number of steps per pass $M$ [S2, unofficial].
*   **Output:** Final color $\mathbf{C}$ with opacity 1 for the closest surface intersection, or background color if no surface is hit [S1, S2, unofficial].

**Data Structures:**
*   **3D Texture $V$:** Stores scalar field values $\phi(\mathbf{x})$ [S2, unofficial].
*   **3D Texture $G$:** Stores gradient vectors $\nabla \phi(\mathbf{x})$ [S2, unofficial].
*   **Temporary Variable $r_{\text{hit}}$:** Stores the 3D position of the closest hit. Initialized to a sentinel value indicating "no hit" [S2, unofficial].
*   **Z-Buffer:** Used for early ray termination via hardware depth testing [S1, unofficial].

**Steps:**
1.  **Ray Setup (Passes 1-2):** Determine ray origins and directions. Render front and back faces of the volume bounding box to compute ray parameters in texture space [S1, unofficial].
2.  **Traversal Passes (Passes 3 to N):**
    *   Perform $M$ steps along the ray per pass [S2, unofficial].
    *   Traverse **back-to-front** within each pass (from the far end of the segment to the near end) [S2, unofficial].
    *   For each step $i$ from $M-1$ down to $0$:
        *   Compute sample position $\mathbf{x}_i = \mathbf{o} + \mathbf{d} \cdot t_i$, where $t_i$ is the parameter along the ray [G].
        *   Fetch scalar value $\phi = V(\mathbf{x}_i)$ [S2, unofficial].
        *   If $\phi \ge \phi_{\text{iso}}$:
            *   Store current position $\mathbf{x}_i$ in $r_{\text{hit}}$ [S2, unofficial].
            *   Continue traversal (back-to-front order ensures the first hit encountered is the closest to the viewer) [S2, unofficial].
3.  **Z-Buffer Termination:**
    *   Render front faces of the volume bounding box [S1, unofficial].
    *   Issue raster positions with each vertex [S1, unofficial].
    *   Read accumulated opacity [S1, unofficial].
    *   Write $z_{\text{far}}$ if opacity exceeds a threshold, else write $z_{\text{near}}$ [S1, unofficial].
    *   Exploit early Z-test (`GL_GREATER`) to discard fragments occluded by previously rendered surfaces [S1, unofficial].
    *   Blend with zero opacity to preserve color [S1, unofficial].
4.  **Lighting and Output:**
    *   Check if $r_{\text{hit}}$ has been altered from its initial value [S1, S2, unofficial].
    *   If a hit occurred:
        *   Fetch gradient $\mathbf{g} = G(r_{\text{hit}})$ [S2, unofficial].
        *   Compute surface normal $\mathbf{n} = \text{normalize}(\mathbf{g})$ [S2, unofficial].
        *   Perform surface lighting using $\mathbf{n}$ [S1, S2, unofficial].
        *   Assign opacity 1 to terminate the ray [S1, unofficial].
    *   If no hit occurred, output background color or continue traversal in subsequent passes [S2, unofficial].

**Parameters:**
*   $\phi_{\text{iso}}$: Scalar threshold. Typical values depend on the dataset [S2, unofficial].
*   $M$: Steps per pass. Not given in the sources.
*   $s$: Step size. Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Conditional Execution:** Fragment shaders do not support conditional execution of expressions in older hardware (e.g., Pixel Shader 2.0). Gradient reconstruction and illumination are always performed even if no surface is hit, though only once every $M$ steps [S2, unofficial].
*   **Transparent/Dense Data:** For highly transparent or dense datasets where rays traverse the entire volume, performance gains are minimal due to overhead from empty-space skipping and intermediate passes [S2, unofficial].
*   **Precision:** Back-to-front traversal ensures the closest hit is kept, but precision depends on step size $s$ and texture interpolation [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def iso_surface_ray_casting(ray_origin, ray_direction, volume_texture, gradient_texture, threshold, steps_per_pass, num_passes, t_near, t_far):
    # Initialize hit state
    hit_position = None
    hit_found = False
    
    # Compute step size along ray parameter
    ray_len = t_far - t_near
    step_t = ray_len / (num_passes * steps_per_pass)
    
    # Traversal Passes (Passes 3 to N)
    for pass_idx in range(num_passes):
        # Segment boundaries for this pass
        seg_start_t = t_near + pass_idx * steps_per_pass * step_t
        seg_end_t = seg_start_t + steps_per_pass * step_t
        
        # Traverse back-to-front within the pass
        for step in range(steps_per_pass - 1, -1, -1):
            t = seg_end_t - step * step_t
            sample_pos = ray_origin + ray_direction * t
            
            # Fetch scalar value
            phi = volume_texture.sample(sample_pos)
            
            # Check threshold
            if phi >= threshold:
                hit_position = sample_pos
                hit_found = True
                # Back-to-front order ensures the first hit encountered is closest to viewer
                break 
        
        if hit_found:
            break
            
    # Lighting and Output
    if hit_found:
        # Fetch gradient
        gradient = gradient_texture.sample(hit_position)
        normal = normalize(gradient)
        
        # Perform surface lighting (diffuse model) [G]
        light_dir = normalize(vec3(0.5, 1.0, 0.3))
        diffuse = max(dot(normal, light_dir), 0.0)
        color = volume_texture.sample(hit_position) * diffuse
        opacity = 1.0
    else:
        color = vec3(0.0, 0.0, 0.0)
        opacity = 0.0
        
    return color, opacity
```

## Subtopics

### [Particle-based Iso-surface Ray Casting](18567-particle-based-iso-surface-ray-casting.md)
This method renders fluid surfaces directly by extracting an iso-surface from a scalar field $\phi$ defined by particle data. It evaluates an arbitrary field quantity $\phi(\mathbf{x}): \mathbb{R}^3 \to \mathbb{R}$ along rays to find intersections with a specified iso-value $\phi_{\text{iso}}$.

## Operating characteristics
*   **Time Complexity:** Not given in the sources. Early ray termination reduces average case complexity for opaque surfaces [S2, unofficial].
*   **Memory Complexity:** Requires storage for 3D volume texture and 3D gradient texture [S1, S2, unofficial].
*   **Performance:** RC-β (with empty-space skipping) achieved 13.6 fps for the Engine dataset (256^2 * 128) on a 512^2 viewport, compared to 6.3 fps for standard RC and 10.4 fps for SBVR [S2, unofficial].
*   **Strengths:** Efficient for opaque surfaces; avoids explicit mesh generation; leverages hardware Z-buffering [S1, S2, unofficial].
*   **Limitations:** Overhead for transparent/dense datasets; conditional execution limitations on older hardware [S2, unofficial].
*   **When to Use:** Rendering opaque isosurfaces with lighting requirements [S1, S2, unofficial].
*   **When Not to Use:** Highly transparent or dense datasets where full traversal is required [S2, unofficial].

## Background
Iso-Surface Ray-Casting was developed as part of the hardware-based volume ray-casting framework by Manfred Weiler and the VIS Group at the University of Stuttgart [S1, unofficial]. It was presented in the tutorial "Programming Graphics Hardware" and further detailed in the paper "Acceleration Techniques for GPU-based Volume Rendering" [S1, S2, unofficial]. The method leverages the programmable pixel shader pipeline (e.g., DirectX 9, Pixel Shader 2.0) to perform ray traversal and shading in a single pass per segment [S2, unofficial].

## Sources
[S1] Hardware-Based Volume Ray Casting, https://doi.org/10.2312/egt.20031107, fetched 2026-10-26 (unofficial)
[S2] [PDF] Acceleration Techniques for GPU-based Volume Rendering, https://www.cs.cit.tum.de/fileadmin/w00cfj/cg/Research/Publications/2003/Acceleration_Techniques_for_GPU-based_Volume_Rendering/vis03-rc.pdf, fetched 2026-10-26 (unofficial)
