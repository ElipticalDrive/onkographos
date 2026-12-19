# Texture-Space Sampling

Also called: Texture-space batch sampling, UV-space sampling for training

## Overview
Texture-space sampling is a method for forming training batches in differentiable inverse volume rendering and radiance-field optimization by sampling unknowns uniformly directly in texture space, rather than sampling a random subset of views [S1]. This approach reduces gradient noise by ensuring that batches of observations are directly relevant to the selected unknowns, providing even coverage within an iteration compared to standard image-based sampling [S1].

## How it works
The method constructs a training batch by selecting texture variables first, then determining which camera observations are relevant to those variables [S1].

**Inputs:**
*   Texture space representation (e.g., UV map of a mesh or implicit surface) [S1].
*   Inverse UV mapping function $U^{-1}: (u, v) \rightarrow \mathbf{p}$, mapping texture coordinates to 3D surface positions [S1].
*   Set of reference camera views (intrinsics, extrinsics, and RGB frames) [S1].
*   Batch size $N$, adjustable based on GPU memory [S1].

**Outputs:**
*   A batch of rays connecting sampled 3D positions to reference camera centers [S1].
*   Corresponding target pixel values from reference frames [S1].
*   Gradients for the texture parameters [S1].

**Data Structures:**
*   **Sampled Points:** A list of $N$ texture coordinate pairs $(u_i, v_i)$ [S1].
*   **3D Positions:** A list of $N$ 3D points $\mathbf{p}_i = U^{-1}(u_i, v_i)$ [S1].
*   **Valid Rays:** A subset of rays $(\mathbf{o}_j, \mathbf{d}_j)$ where $\mathbf{o}_j$ is the camera center and $\mathbf{d}_j$ is the direction to $\mathbf{p}_i$, filtered for visibility [S1].

**Steps:**
1.  **Sample Texture Coordinates:** At the start of each iteration, select $N$ points uniformly at random over the texture space domain $[0, 1] \times [0, 1]$ [S1].
2.  **Map to 3D:** Use the precomputed inverse UV mapping to lookup the corresponding 3D positions on the scene surfaces: $\mathbf{p}_i = U^{-1}(u_i, v_i)$ [S1].
3.  **Connect to Views:** For each sampled 3D position $\mathbf{p}_i$, determine connections to a set of reference view positions [S1].
4.  **Filter Occlusions:** Discard connections where the ray from the camera center to $\mathbf{p}_i$ is occluded by geometry or where $\mathbf{p}_i$ falls outside the camera’s frustum [S1].
5.  **Fetch Targets:** For the remaining valid 3D positions, fetch the corresponding pixel values from the reference RGB frames [S1].
6.  **Render:** Estimate the current radiance values for the batch using differentiable path tracing [S1].
7.  **Compute Loss and Gradients:** Compute the per-pixel loss (averaged over all rays in the batch) [S1]. Backpropagate through the rendering algorithm to obtain gradients [S1].
8.  **Update:** Update scene parameters with an optimizer step [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def texture_space_sampling_iteration(texture_map, inverse_uv_map, cameras, rgb_frames, batch_size, optimizer):
    # Step 1: Sample uniform texture coordinates
    u_samples = [random.uniform(0.0, 1.0) for _ in range(batch_size)]
    v_samples = [random.uniform(0.0, 1.0) for _ in range(batch_size)]
    texture_coords = list(zip(u_samples, v_samples))

    # Step 2: Map to 3D positions
    points_3d = []
    for u, v in texture_coords:
        p = inverse_uv_map(u, v)
        if p is not None:
            points_3d.append(p)

    if not points_3d:
        return texture_map

    # Step 3 & 4: Connect to views and filter occlusions
    rays = []
    targets = []

    for p in points_3d:
        for camera, frame in zip(cameras, rgb_frames):
            # [G] Standard frustum culling: transform point to camera space and check bounds
            if not is_in_frustum(camera, p):
                continue

            ray_origin = camera.center
            ray_direction = normalize(p - ray_origin)

            # [G] Standard ray intersection test against scene geometry
            closest_hit = geometry.ray_intersect(ray_origin, ray_direction)
            if closest_hit is not None and distance(closest_hit, ray_origin) < distance(p, ray_origin) - 1e-6:
                continue

            pixel_coords = project_to_image(camera, p)
            if is_within_bounds(pixel_coords, frame.shape):
                target_value = frame[pixel_coords]
                rays.append((ray_origin, ray_direction))
                targets.append(target_value)

    if not rays:
        return texture_map

    # Step 6: Differentiable rendering
    # [G] Differentiable path tracing computes radiance for each ray given the texture map
    rendered_radiance = differentiable_path_trace(rays, texture_map)

    # Step 7: Loss and Gradients
    # [G] Standard differentiable optimization: compute loss and backpropagate
    loss = sum((r - t)**2 for r, t in zip(rendered_radiance, targets)) / len(targets)
    gradients = compute_gradients(loss, texture_map)

    # Step 8: Update
    optimizer.step(gradients)

    return texture_map
```

**Parameters:**
*   **Batch Size ($N$):** The number of texture samples per iteration. Adjustable based on available GPU memory [S1].
*   **Inverse UV Mapping:** Precomputed mapping from texture space to 3D surface. Must handle degenerate cases (e.g., UVs outside mesh bounds) [S1].

**Edge Cases and Pitfalls:**
*   **Invalid UVs:** Some texture locations may not map to any scene surface (e.g., holes in the mesh or UV islands outside the geometry). These result in zero gradients for those locations [S1]. The implementation must handle `None` or invalid returns from the inverse UV map [G].
*   **Occlusion:** Connections discarded due to occlusion reduce the effective batch size. If too many are discarded, the gradient signal may become weak [G].
*   **Frustum Culling:** Points outside the camera frustum are discarded, ensuring only relevant observations are used [S1].

## Subtopics

### Texture-space Differentiable Rendering
A rendering and optimization approach where sampling and gradient computation occur in texture space rather than image space, ensuring even coverage and avoiding Jacobian factors that cause exploding gradients or uneven convergence [S1]. It selects texels uniformly at random and connects them to camera positions to form rays for path tracing [S1]. Gradients are computed by omitting Jacobian factors (the derivative of the mapping from texture to image space) to prevent exploding gradients when distance $d$ approaches zero and to obtain gradients of comparable magnitude regardless of observation distance or angle [S1]. Unlike standard image-based differentiable rendering, which leads to nonzero gradients only within the frusta of cameras selected for the iteration, texture-space sampling provides even coverage within an iteration [S1]. Some texture locations may not be mapped to any scene surface, resulting in zero gradients for those locations [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** More efficient than sampling a random subset of views because it reduces noise in gradients by proceeding with batches of observations directly relevant to the selected unknowns [S1].
*   **Strengths:** Even coverage of texture space within an iteration; avoids exploding gradients from Jacobian factors; reduces gradient noise [S1].
*   **Limitations:** Requires a precomputed inverse UV mapping; some texture locations may have zero gradients if not mapped to surface [S1].
*   **When to Use:** Not given in the sources.
*   **When Not to Use:** Not given in the sources.

## Background
Originated in the context of material and lighting reconstruction for complex indoor scenes [S1]. The method was proposed to address the inefficiencies of standard image-based differentiable rendering, where gradients are sparse and unevenly distributed [S1]. It builds on the idea of sampling unknowns directly in their native space (texture space) to improve optimization stability and convergence [S1].

## Sources
[S1] Material and Lighting Reconstruction for Complex Indoor Scenes with Texture-space Differentiable Rendering, https://doi.org/10.2312/sr.20211292, fetched 2026-10-29
