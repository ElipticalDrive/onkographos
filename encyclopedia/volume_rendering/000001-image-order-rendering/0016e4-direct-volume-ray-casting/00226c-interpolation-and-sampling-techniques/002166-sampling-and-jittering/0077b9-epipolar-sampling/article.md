# Epipolar Sampling

Also called: Epipolar Line Sampling, Engelhardt-Dachsbacher Sampling

## Overview
Epipolar sampling is a technique proposed by Engelhardt to place samples in screen space for inscattering calculation [S1, unofficial]. It exploits the observation that inscattered light varies smoothly along rays emanating radially from the light source's projection on the screen, while varying abruptly across depth discontinuities [S3, unofficial]. The method reduces computational cost by performing expensive ray marching only at sparse points along these lines and interpolating the rest [S3, unofficial]. It is also adapted for multi-view feature aggregation, enabling cross-view feature sampling without full 3D volume rendering [S2, unofficial].

## How it works
The method operates in two primary contexts: volumetric light scattering (inscattering) [S3, unofficial] and multi-view feature aggregation [S2, unofficial]. The core logic involves defining epipolar lines in screen space, placing samples along them, and computing values via ray marching or interpolation [S3, unofficial].

### Inputs and Outputs
**Inputs:**
*   Camera parameters: Intrinsics ($K$), Extrinsics ($C$), near/far planes [S2, unofficial].
*   Light source position in world space ($L_{world}$) [S3, unofficial].
*   Image dimensions ($W \times H$) [S3, unofficial].
*   For scattering: Depth buffer or volume data [S3, unofficial].
*   For aggregation: Features from source and target views [S2, unofficial].

**Outputs:**
*   Sample coordinates in screen space ($xy_{sample}$) [S3, unofficial].
*   Sample depths ($z_{sample}$) [S2, unofficial].
*   Computed inscattering values or aggregated features [S1, S2, unofficial].

### Data Structures
1.  **Epipolar Texture (Screen Space):** A 2D texture where each row corresponds to one epipolar line and each column to a sample location on that line [S3, unofficial].
2.  **Ray Marching Indices Texture:** An auxiliary two-channel integer texture storing the indices of the two closest ray-marching samples from the same slice for interpolation [S3, unofficial].
3.  **EpipolarSampling Dataclass (for aggregation):**
    *   `features`: `Float[Tensor, 'batch view other_view ray sample channel']` [S2, unofficial]
    *   `valid`: `Bool[Tensor, 'batch view other_view ray']` [S2, unofficial]
    *   `xy_ray`: `Float[Tensor, 'batch view ray 2']` [S2, unofficial]
    *   `xy_sample`: `Float[Tensor, 'batch view other_view ray sample 2']` [S2, unofficial]
    *   `xy_sample_near`: `Float[Tensor, 'batch view other_view ray sample 2']` [S2, unofficial]
    *   `xy_sample_far`: `Float[Tensor, 'batch view other_view ray sample 2']` [S2, unofficial]
    *   `origins`: `Float[Tensor, 'batch view ray 3']` [S2, unofficial]
    *   `directions`: `Float[Tensor, 'batch view ray 3']` [S2, unofficial]

### Algorithm Steps (Volumetric Inscattering)
1.  **Project Light Source:** Project the light source position $L_{world}$ onto the screen to find the epipolar center $L_{screen}$ [S3, unofficial]. If $L_{world}$ is behind the camera, $L_{screen}$ is the point at infinity where rays converge [S3, unofficial].
2.  **Generate Epipolar Lines:** If $L_{screen}$ is on the screen, equidistantly place a user-defined number of exit points along the screen border and connect $L_{screen}$ (entry point) to each exit point to form epipolar lines [S3, unofficial]. If $L_{screen}$ is outside the screen, cull lines completely outside the visible area and truncate remaining lines against screen borders [S3, unofficial]. If the light is close to the screen boundary, epipolar line lengths vary significantly, causing dense sampling on short lines; rescale epipolar lines by advancing the exit point to strive for a 1:1 correspondence between samples and screen pixels [S3, unofficial].
3.  **Place Initial Samples:** Equidistantly place a predefined number of "ray marching samples" along each epipolar line to capture low-frequency variations [S3, unofficial].
4.  **Detect Depth Breaks:** Analyze the depth buffer along each epipolar line to detect depth discontinuities (edges) [S3, unofficial].
5.  **Place Additional Samples:** Insert additional ray marching samples directly before and after each detected depth break to capture high-frequency details [S3, unofficial].
6.  **Ray Marching:** Perform expensive ray marching along the epipolar lines only at the ray marching sample positions to compute inscattering intensity [S3, unofficial].
7.  **Interpolation:** For all other sample positions (interpolation samples), compute intensity by linearly interpolating between the closest ray-marching samples [S3, unofficial]. Use the auxiliary integer texture to identify the two closest ray-marching samples from the same slice.
8.  **Pixel Computation:** For each screen pixel, cast an epipolar line through it, compute its location in the epipolar texture, and perform bilateral filtering using the computed inscattering values [S3, unofficial]. If no appropriate samples exist, mark them in a stencil and perform an additional ray marching pass with fewer steps and no min/max optimization [S3, unofficial].

### Algorithm Steps (Multi-View Feature Aggregation)
1.  **Generate Image Rays:** For each pixel in the source view, generate image rays (origins and directions) using `sample_image_grid` and `get_world_rays` [S2, unofficial].
2.  **Project Rays:** Project these rays onto all other target views using camera extrinsics, intrinsics, and near/far planes to obtain bounding boxes (`xy_min`, `xy_max`) and overlap masks (`overlaps_image`) [S2, unofficial].
3.  **Clamp and Mask:** Clamp `xy_min` and `xy_max` to zero for infinite values and mask with `overlaps_image` [S2, unofficial].
4.  **Compute Sample Depths:** Generate sample depths linearly spaced between 0 and 1:
    $$ sample\_depth = \frac{\text{torch.arange}(s) + 0.5}{s} $$
    where $s$ is the number of samples per segment [S2, unofficial].
5.  **Interpolate Coordinates:** Compute sample coordinates in the target view:
    $$ xy\_sample = xy\_min + sample\_depth \times (xy\_max - xy\_min) $$
    [S2, unofficial].
6.  **Transpose and Mask:** Transpose sample coordinates so the 'view' dimension refers to the target view [S2, unofficial]. Exclude the diagonal (self-view) using precomputed indices [S2, unofficial].
7.  **Sample Features:** Sample image features at `xy_sample` coordinates using bilinear `grid_sample` with zero padding [S2, unofficial].

### Parameters
*   **num_samples:** Number of samples per epipolar line segment. Typical value: 64 [S2, unofficial].
*   **Exit Points:** User-defined number of exit points along the screen border for line generation [S3, unofficial].

### Edge Cases and Pitfalls
*   **Light near screen boundary:** Epipolar line lengths vary significantly, causing dense sampling on short lines and redundant computations [S3, unofficial]. Rescale epipolar lines by advancing the exit point to strive for 1:1 correspondence between samples and screen pixels [S3, unofficial].
*   **Light behind camera:** The projected position is the point where rays converge at infinity [S3, unofficial]. Sample generation proceeds identically to the on-screen case [S3, unofficial].
*   **Missing samples:** If no appropriate samples exist for filtering, mark them in a stencil and perform an additional ray marching pass using fewer steps and no min/max optimization [S3, unofficial].

### Pseudocode (Volumetric Inscattering)
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def epipolar_sampling_inscattering(light_screen, screen_width, screen_height, num_exit_points, num_marching_samples):
    # 1. Generate exit points on screen border
    exit_points = []
    perimeter = 2 * (screen_width + screen_height)
    for i in range(num_exit_points):
        t = (i + 0.5) / num_exit_points * perimeter
        if t < screen_width:
            exit_points.append((t, 0))
        elif t < screen_width + screen_height:
            exit_points.append((screen_width, t - screen_width))
        elif t < 2 * screen_width + screen_height:
            exit_points.append((screen_width - (t - screen_width - screen_height), screen_height))
        else:
            exit_points.append((0, screen_height - (t - 2 * screen_width - screen_height)))

    epipolar_lines = []
    for exit_pt in exit_points:
        line = (light_screen, exit_pt)
        # Rescale if light is near boundary to avoid dense sampling on short lines
        dist_to_edge = min(light_screen[0], screen_width - light_screen[0], light_screen[1], screen_height - light_screen[1])
        if dist_to_edge < min(screen_width, screen_height) * 0.1:
            # Advance exit point to strive for 1:1 correspondence between samples and screen pixels
            scale = 1.2
            line = (light_screen, (exit_pt[0] * scale, exit_pt[1] * scale))
        epipolar_lines.append(line)

    # 2. Place initial ray marching samples
    ray_marching_samples = []
    for line in epipolar_lines:
        p0, p1 = line
        for i in range(num_marching_samples):
            t = i / (num_marching_samples - 1)
            ray_marching_samples.append((p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1])))

    # 3. Detect depth breaks and add samples
    # The sources do not specify the exact depth-break detection algorithm.
    # Standard practice: scan depth buffer along line, detect where depth difference exceeds threshold.
    depth_buffer = get_depth_buffer()
    additional_samples = []
    for line in epipolar_lines:
        breaks = [] # Placeholder for detected break positions
        for break_pos in breaks:
            epsilon = 1.0
            additional_samples.append((break_pos[0] - epsilon, break_pos[1]))
            additional_samples.append((break_pos[0] + epsilon, break_pos[1]))

    all_ray_marching_samples = ray_marching_samples + additional_samples

    # 4. Ray Marching at specific points
    inscattering_values = {}
    for sample in all_ray_marching_samples:
        # Cast ray from camera through sample screen position, accumulate inscattering
        inscattering_values[sample] = 0.0

    # 5. Interpolation for remaining points
    # Create auxiliary two-channel integer texture storing indices of two closest ray marching samples
    interpolation_texture = {}

    return epipolar_lines, all_ray_marching_samples, inscattering_values, interpolation_texture
```

### Pseudocode (Multi-View Aggregation)
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def epipolar_sampling_aggregation(source_rays, target_views, intrinsics, extrinsics, num_samples):
    xy_min_list = []
    xy_max_list = []
    valid_list = []

    for view_idx, target_view in enumerate(target_views):
        # Project source rays to target view
        # Standard perspective projection: xy = K * (R * origin + t) / z
        xy_min = [[0.0, 0.0] for _ in source_rays]
        xy_max = [[0.0, 0.0] for _ in source_rays]
        overlaps = [[True for _ in row] for row in source_rays]

        # Clamp and mask
        for i in range(len(xy_min)):
            for j in range(len(xy_min[0])):
                xy_min[i][j][0] = max(0.0, xy_min[i][j][0])
                xy_min[i][j][1] = max(0.0, xy_min[i][j][1])
                xy_max[i][j][0] = max(0.0, xy_max[i][j][0])
                xy_max[i][j][1] = max(0.0, xy_max[i][j][1])
                valid_list.append(overlaps[i][j] and xy_min[i][j] < xy_max[i][j])
        xy_min_list.append(xy_min)
        xy_max_list.append(xy_max)

    # Compute sample depths
    sample_depths = [(i + 0.5) / num_samples for i in range(num_samples)]

    # Interpolate coordinates
    xy_samples = []
    for i, view_idx in enumerate(target_views):
        samples = []
        for depth in sample_depths:
            row = []
            for j in range(len(xy_min_list[i])):
                col = []
                for k in range(len(xy_min_list[i][0])):
                    col.append([
                        xy_min_list[i][j][k][0] + depth * (xy_max_list[i][j][k][0] - xy_min_list[i][j][k][0]),
                        xy_min_list[i][j][k][1] + depth * (xy_max_list[i][j][k][1] - xy_min_list[i][j][k][1])
                    ])
                row.append(col)
            samples.append(row)
        xy_samples.append(samples)

    # Transpose and handle self-view exclusion
    # Transpose dimensions so 'view' refers to target view, exclude diagonal
    xy_samples = [[xy_samples[v][i] for v in range(len(target_views))] for i in range(len(target_views[0]))]
    xy_samples = xy_samples[1:] # Exclude self-view (diagonal)

    # Sample features
    # Bilinear grid sampling with zero padding
    features = bilinear_grid_sample(target_features, xy_samples, padding_mode='zeros')

    return features, valid_list
```

## Subtopics

### [Epipolar Encoder](6426-epipolar-encoder.md)
The Epipolar Encoder is a two-view neural module that resolves scale ambiguity in 3D reconstruction by comparing features from a reference pixel with features sampled along the corresponding epipolar line in a second view, augmented with positionally-encoded depths. It builds on Epipolar Sampling to aggregate cross-view features.

### [Halle’s Multiple Viewpoint Rendering](19726-halle-s-multiple-viewpoint-rendering.md)
Halle’s Multiple Viewpoint Rendering generates perspective-shifted images by exploiting the geometric structure of epipolar plane images (EPIs). It solves the problem of efficient multi-view synthesis by extracting horizontal lines from reconstructed $(x, u)$-epipolar images and reassembling them into novel views. Unlike brute-force multiview rendering, its complexity is an order of magnitude lower, though it cannot be applied to existing applications in a non-immersive way. The method builds on Epipolar Sampling.

### Spot Light Rectification
An extension of the rectification mapping for perspective cameras and local spot lights, where the $\gamma$ coordinate is set to the angle the light ray makes with the direction from the light to the camera [S4]. This results in nonuniform sampling density along the camera ray, causing the $ds/d\gamma$ term in the integral $I(\gamma, \beta)$ to vary with both $\gamma$ and $\beta$, unlike directional lights where it varies only with $\beta$ [S4].

### Partial Sum Tree Inscattering
A method presented by [25] to compute inscattering derived from a ray that increases smoothly along the same epipolar line toward the light source [S1, unofficial]. It is based on a partial sum tree, making the cost for computing inscattering only logarithmic along a view ray [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Dramatically reduces computation time for light shafts rendering by placing samples along epipolar lines to exploit the smooth variation of inscattered light, reducing the number of expensive ray marching samples [S3, unofficial].
*   **Memory Complexity:** Requires auxiliary textures for epipolar coordinates and ray marching indices [S3, unofficial]. For aggregation, requires storing projected bounding boxes and sample coordinates for all target views [S2, unofficial].
*   **Performance:** Reduces computational cost of the rendering equation while giving a crisper appearance of the render image [S1, unofficial].
*   **Strengths:** Efficient cross-view feature aggregation without full 3D volume rendering [S2, unofficial]. Adaptive sampling at depth discontinuities captures high-frequency details [S3, unofficial].
*   **Limitations:** Complexity varies with light position relative to screen [S3, unofficial].

## Background
Epipolar sampling was proposed by Engelhardt and Dachsbacher to optimize the rendering of light shafts (inscattering) in volumetric scenes [S1, S3, unofficial]. The technique exploits the observation that inscattered light varies smoothly along epipolar lines (rays from the light source projection) [S3, unofficial]. It was later adapted for multi-view stereo and neural rendering, such as in pixelSplat, to aggregate features across views efficiently [S2, unofficial]. The concept of partial sum trees for inscattering along epipolar lines was introduced by [25] to further reduce computational cost to logarithmic time [S1, unofficial].

## Sources
[S1] A Review On Light Shafts Rendering For Indoor Scenes, https://doi.org/10.5281/zenodo.1125510, fetched 2026-10-26 (unofficial)
[S2] dcharatan/pixelsplat, https://github.com/dcharatan/pixelsplat, fetched 2026-10-27 (unofficial)
[S3] High-Performance Light Scattering Rendering, https://www.scribd.com/document/748135031/822368Yusov-Egor-Practical-Implementation-of-Light, fetched 2026-10-29 (unofficial)
[S4] A hierarchical volumetric shadow algorithm for single scattering, https://doi.org/10.1145/1866158.1866200, fetched 2026-11-03
