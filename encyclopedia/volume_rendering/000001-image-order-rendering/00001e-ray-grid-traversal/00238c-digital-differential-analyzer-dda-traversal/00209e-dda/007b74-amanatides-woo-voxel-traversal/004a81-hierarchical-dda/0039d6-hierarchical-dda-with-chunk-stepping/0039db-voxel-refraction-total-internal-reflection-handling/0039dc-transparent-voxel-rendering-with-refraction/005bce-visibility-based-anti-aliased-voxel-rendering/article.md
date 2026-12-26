# Visibility-Based Anti-Aliased Voxel Rendering

Also called: Anti-aliased voxels, Semi-transparent voxel rendering

## Overview
This method reduces the "bloated" appearance and popping artifacts in voxel representations of small or thin objects by converting opaque voxels into semi-transparent ones based on ray-tracing visibility determined during preprocessing [S1]. It differs from naive subdivision, which increases resolution and contradicts the goal of keeping voxels approximately one pixel in size, by instead filtering high spatial frequencies through opacity blending [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A voxel grid where each voxel contains geometry data, and a raytracer capable of shooting rays against geometry within a voxel [S1].
*   **Output:** A voxel representation with transparency factors assigned to each voxel, ready for back-to-front rendering [S1].

**Data Structures:**
Each voxel stores transparency factors for six main viewing directions: $\pm x, \pm y, \pm z$ [S1]. If the transparency factor is identical for all six directions, a single transparency factor is stored to improve efficiency [S1]. The transparency value is a scalar representing the ratio of rays hitting surface geometry to total rays shot [S1].

**Preprocessing Steps:**
1.  **Ray Sampling:** For each voxel, shoot a set of rays against the geometry contained within it [S1].
2.  **Visibility Calculation:** Count the number of rays that hit a surface inside the voxel versus the total number of rays shot [S1].
3.  **Transparency Assignment:** Calculate the base transparency scale using the formula:
    $$ \text{transparency\_scale} = \frac{\text{number\_of\_rays\_hitting\_surface}}{\text{total\_number\_of\_rays\_shot}} $$
    [S1] A voxel trespassed by many rays (few hits) is assumed to have a small cross-section area relative to the viewing angle and is assigned a low opacity (high transparency) [S1].
4.  **Directional Packing:** Store the calculated transparency factors for the six main viewing directions ($\pm x, \pm y, \pm z$) to handle anisotropic visibility [S1]. This prevents holes in large objects where rays pass through from specific angles but hit geometry from others [S1].

**Rendering Steps:**
1.  **Opaque Rendering:** Render all opaque geometry first [S1].
2.  **Node Sorting:** Identify nodes (groups) containing transparent voxels and sort these nodes from back to front relative to the camera [S1].
3.  **Primitive Rendering:** Render the primitives within the sorted nodes in any order, as transparent voxels are well-distributed and artifacts from this relaxation are hardly noticed [S1].
4.  **Directional Interpolation:** For each transparent voxel, determine the final transparency by interpolating the transparencies of the nearest viewing directions, weighted by their respective direction cosines [S1].
5.  **Blending:** Render the transparent voxels using standard alpha blending. To further reduce visual artifacts arising from the relaxed sorting order, render transparent voxels with Z-Buffer writing disabled [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def preprocess_voxel(voxel, raytracer, num_rays):
    """Calculates directional transparency for a single voxel."""
    dir_transparencies = [0.0] * 6
    directions = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    for i, direction in enumerate(directions):
        hits = 0
        for _ in range(num_rays):
            if raytracer.shoot_ray(voxel.center, direction):
                hits += 1
        dir_transparencies[i] = hits / num_rays
    return dir_transparencies

def get_voxel_transparency(voxel, view_direction):
    """Interpolates transparency based on view direction using direction cosines [G]."""
    if voxel.has_uniform_transparency:
        return voxel.uniform_transparency
    dir_trans = voxel.directional_transparencies
    directions = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    weights = [abs(view_direction[i] * directions[j][i]) for i in range(3) for j in range(6)]
    total_weight = sum(weights)
    if total_weight == 0:
        return sum(dir_trans) / 6.0
    normalized_weights = [w / total_weight for w in weights]
    return sum(t * w for t, w in zip(dir_trans, normalized_weights))

def render_scene(scene, camera):
    """Renders the scene with anti-aliased voxels."""
    # 1. Render opaque geometry
    for node in scene.opaque_nodes:
        for primitive in node.primitives:
            primitive.draw()

    # 2. Sort transparent nodes back-to-front
    transparent_nodes = [node for node in scene.nodes if node.has_transparent_voxels]
    transparent_nodes.sort(key=lambda node: node.distance_to_camera(camera), reverse=True)

    # 3. Render transparent voxels
    for node in transparent_nodes:
        for voxel in node.voxels:
            if voxel.is_transparent:
                view_dir = camera.direction_to(voxel.center)
                alpha = get_voxel_transparency(voxel, view_dir)
                # Disable Z-Buffer writing to reduce artifacts from unsorted primitives [S1]
                # Standard alpha blending: out_color = src_color * alpha + dst_color * (1 - alpha)
                voxel.draw(alpha)
```

**Parameters:**
*   **Number of Rays:** Not given in the sources. [S1]
*   **Preprocessing Time:** On the P-50 FPSO model (30 million triangles, 1.2 million objects), preprocessing took 27 hours on an Athlon X2 64 4200+ [S1].

**Edge Cases and Pitfalls:**
*   **Large Objects:** Parts of large objects may occupy only a small fraction of a voxel, hit by rays from only a few directions. Storing directional transparency prevents holes that would occur if a single average transparency were used [S1].
*   **Sorting Artifacts:** Rendering transparent voxels with Z-Buffer writing disabled helps reduce visual artifacts arising from the relaxed sorting order (unsorted primitives within nodes) [S1].
*   **Naive Subdivision:** Breaking voxels into smaller ones is rejected because it contradicts the goal of having voxels approximately one pixel in size and does not solve aliasing from high spatial frequencies [S1].

## Operating characteristics
*   **Memory:** Adding transparency information increased the model size by 5% (from 1.56 GB to 1.64 GB) for the P-50 model [S1].
*   **Performance:** The method did not significantly decrease frame rate compared to the original Far Voxels method on the P-50 model [S1].
*   **Preprocessing Cost:** High preprocessing time (27 hours for the P-50 model) [S1].
*   **Strengths:** Reduces bloated appearance and popping artifacts for small/thin objects; handles anisotropic visibility; minimal performance impact during rendering [S1].
*   **Limitations:** Requires significant preprocessing time; relies on ray-tracing visibility data [S1].

## Background
This technique was developed to address unsatisfactory results from the original Far Voxels algorithm, which caused distortions and noticeable popping effects in the transition between different levels of detail [S1]. It was validated using real offshore structure models provided by Petrobras, specifically the P-50 FPSO model [S1]. The approach treats the preprocessing stage as a sampling stage, similar to anti-aliasing in graphic boards, where an opacity factor is attributed to the voxel to filter high spatial frequencies [S1].

## Sources
[S1] An Anti-aliasing Technique for Voxel-Based Massive Model Visualization Strategies, https://doi.org/10.1007/978-3-540-76858-6_29, fetched 2026-10-27
