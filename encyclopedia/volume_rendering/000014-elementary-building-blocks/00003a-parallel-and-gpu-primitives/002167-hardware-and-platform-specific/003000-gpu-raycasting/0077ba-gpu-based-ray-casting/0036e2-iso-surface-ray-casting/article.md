# Iso-Surface Ray-Casting
Also called: Shaded iso-surface rendering

## Overview
Iso-Surface Ray-Casting is a hardware-accelerated technique for rendering opaque, illuminated isosurfaces within a scalar volume dataset [S1, unofficial][S2, unofficial]. It solves the problem of efficiently extracting and shading a specific threshold surface ($f(\mathbf{p}) = \tau$) by combining ray traversal with early ray termination and z-buffer occlusion culling [S1, unofficial][S2, unofficial]. Unlike standard volume ray casting which composites all samples, this method terminates the ray upon the first intersection with the isosurface, computing lighting only at that hit point [S2, unofficial]. It is distinguished from its siblings by its specific use of back-to-front traversal within rendering passes to identify the closest surface intersection and its reliance on fragment shader state registers to track hit positions, enabling significant performance gains on opaque data compared to front-to-back compositing [S1, unofficial][S2, unofficial].

## How it works
The method operates as a multi-pass pipeline on programmable graphics hardware (e.g., Pixel Shader 2.0) [S1, unofficial][S2, unofficial].

**Inputs and Outputs:**
*   **Input:** A 3D scalar texture $T$ containing voxel values $f(\mathbf{p})$, a threshold $\tau$, and a 3D gradient texture $G$ for normals [S1, unofficial][S2, unofficial].
*   **Output:** A 2D image where pixels containing an isosurface intersection are shaded with opacity 1, and empty pixels are transparent [S1, unofficial][S2, unofficial].

**Data Structures:**
*   **3D Texture ($T$):** Stores the scalar field, accessed via normalized texture coordinates [S1, unofficial][S2, unofficial].
*   **3D Gradient Texture ($G$):** Stores the surface normals $\nabla f$ at each voxel, typically computed via finite differences or tri-cubic filtering [S1, unofficial][S2, unofficial].
*   **2D Textures:** Used for ray direction and entry point storage between passes [S1, unofficial].
*   **Registers:** Fragment shader registers store the current ray position $\mathbf{r}(t)$ and a flag indicating if a surface has been hit [S1, unofficial][S2, unofficial].

**Algorithm Steps:**

1.  **Ray Setup (Passes 1-2):**
    *   Determine the entry point and direction for each pixel's ray through the volume bounding box [S1, unofficial].
    *   Store the ray direction in a 2D texture [S1, unofficial].

2.  **Empty Space Skipping (Optional):**
    *   Use a 2D texture map encoding empty regions (based on min/max values relative to $\tau$) to skip traversal in empty areas [S1, unofficial].
    *   If empty space is detected, the z-value is reset to enable skipping [S2, unofficial].

3.  **Iso-Surface Detection (Passes 3 to N):**
    *   Perform $M$ steps along the ray per pass [S2, unofficial].
    *   **Traversal Order:** Within each pass, samples are processed **back-to-front** (from farthest to closest to the viewer) [S1, unofficial][S2, unofficial].
    *   **Sampling:** For each sample point $\mathbf{p}_i$, fetch the scalar value $v = T(\mathbf{p}_i)$ [S2, unofficial].
    *   **Hit Test:** If $v \ge \tau$, store the current position $\mathbf{r}(t_i)$ in a temporary register variable [S2, unofficial].
    *   **Closest Hit:** Because traversal is back-to-front, any subsequent hit in the same pass (closer to the viewer) overwrites the previous value, ensuring only the closest intersection is retained [S1, unofficial][S2, unofficial].
    *   **Pitfall:** Fragment shaders typically lack conditional execution for branching; thus, the gradient lookup and lighting calculation are always executed, even if no surface is hit in that pass [S2, unofficial]. However, this only occurs once every $M$ steps [S2, unofficial].

4.  **Surface Shading (Outer Loop / Final Pass):**
    *   After all traversal passes, check if the temporary register holding $\mathbf{r}(t)$ has been altered from its initial value [S1, unofficial].
    *   If a hit occurred:
        *   Fetch the normal $\mathbf{n} = G(\mathbf{r}(t))$ [S1, unofficial][S2, unofficial].
        *   Compute lighting (ambient, diffuse, specular) using $\mathbf{n}$ and the light direction [S1, unofficial][S2, unofficial].
        *   Output the shaded color with opacity $\alpha = 1$ [S1, unofficial][S2, unofficial].
    *   If no hit occurred, output transparent color ($\alpha = 0$) [S1, unofficial].

5.  **Z-Buffer Termination:**
    *   Render the front faces of the volume bounding box to establish depth [S1, unofficial].
    *   Use early Z-test (`GL_GREATER`) to discard fragments behind the volume or previously rendered opaque surfaces [S1, unofficial].
    *   Blend with zero opacity for empty pixels to preserve the background [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Fragment shader for passes 3 to N
# Inputs: ray_origin (vec3), ray_direction (vec3), step_size (float), min_t (float), max_t (float), threshold (float), T (3D texture), G (3D texture)
# Outputs: final_color (vec3), final_alpha (float)

hit_position = vec3(0.0, 0.0, 0.0) # Initial value indicating no hit
hit_found = False

# Back-to-Front Traversal: iterate from farthest (max_t) to closest (min_t)
for i in range(M):
    t = max_t - i * step_size
    p = ray_origin + t * ray_direction
    val = texture(T, p).r
    if val >= threshold:
        hit_position = p
        hit_found = True

# Gradient and Lighting Calculation
# Executed every pass regardless of hit_found due to lack of conditional execution in older fragment shaders [S2, unofficial]
if hit_found:
    normal = texture(G, hit_position).rgb
    # Standard Phong lighting model [G]
    ambient = vec3(0.2)
    diffuse = max(dot(normal, light_direction), 0.0) * vec3(0.8)
    final_color = ambient + diffuse
    final_alpha = 1.0
else:
    final_color = vec3(0.0, 0.0, 0.0)
    final_alpha = 0.0
```

**Parameters:**
*   **Threshold ($\tau$):** The scalar value defining the isosurface. Typical values depend on the dataset normalization [S1, unofficial][S2, unofficial].
*   **Steps per Pass ($M$):** The number of samples taken along the ray in each rendering pass. Affects precision and performance [S2, unofficial].
*   **Number of Passes (N):** Determined by the volume depth and step size [S1, unofficial][S2, unofficial].

**Edge Cases and Pitfalls:**
*   **No Conditional Execution:** On older hardware, the lighting calculation is performed even for empty rays, wasting cycles [S2, unofficial].
*   **Transparent/Dense Data:** For highly transparent or dense datasets where rays traverse the entire volume, performance gains from early termination are minimal, and the overhead of empty-space skipping may degrade performance [S2, unofficial].
*   **Precision:** Discretization artifacts may occur if the step size is too large; refinement techniques (e.g., linear interpolation) are often applied after hit detection [G].

## Subtopics

### [Particle-based Iso-surface Ray Casting](18567-particle-based-iso-surface-ray-casting.md)
Renders fluid surfaces from particle data by evaluating a continuous field function, avoiding voxelization overhead [G]. Choose for SPH simulations requiring alias-free surfaces [G].

## Operating characteristics
*   **Time Complexity:** $O(N \cdot M \cdot P)$, where $N$ is the number of pixels, $M$ is the number of steps per pass, and $P$ is the number of passes [S2, unofficial]. With empty-space skipping, effective $N$ is reduced [S1, unofficial].
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** On an Engine dataset ($256^2 \times 128$) at $512^2$ viewport resolution, RC-β (with empty-space skipping) achieved 13.6 fps, compared to 6.3 fps for standard RC and 10.4 fps for SBVR [S2, unofficial]. RC-α (with early ray termination only) achieved 6.3 fps on the same dataset [S2, unofficial].
*   **Strengths:** Efficient for opaque surfaces; leverages hardware Z-buffering for occlusion culling; simple shader logic for shading [S1, unofficial][S2, unofficial].
*   **Limitations:** Inefficient for transparent or dense volumes where rays must traverse the full depth; older hardware lacks conditional execution, leading to wasted computation on empty rays [S2, unofficial].
*   **When to Use:** Opaque isosurfaces in large volumes with significant empty space [S2, unofficial].
*   **When Not to Use:** Highly transparent volumes, dense data with no empty space, or when full volumetric compositing is required [S2, unofficial].

## Background
The method was developed in the early 2000s as part of the transition to programmable graphics hardware (DirectX 9 / Pixel Shader 2.0) [S1, unofficial][S2, unofficial]. It was presented in tutorials and papers by Manfred Weiler and colleagues at the University of Stuttgart and TUM, focusing on stream models for volume raycasting [S1, unofficial][S2, unofficial]. It builds on the principles of hardware-based volume ray casting, adapting the traversal and termination logic specifically for surface extraction [S1, unofficial].

## Sources
[S1] Hardware-Based Volume Ray Casting, https://doi.org/10.2312/egt.20031107, fetched 2026-10-26 (unofficial)
[S2] Acceleration Techniques for GPU-based Volume Rendering, https://www.cs.cit.tum.de/fileadmin/w00cfj/cg/Research/Publications/2003/Acceleration_Techniques_for_GPU-based_Volume_Rendering/vis03-rc.pdf, fetched 2026-10-26 (unofficial)
