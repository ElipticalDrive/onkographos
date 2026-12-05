# Two-pass Weighted Gaussian Blur

Also called: Gaussian blur blending

## Overview
A post-processing blending technique used to improve visualization quality for moving objects or during camera navigation in stroke-based splatting [S1]. It differs from its sibling [Exponential Decay Blur Filter](11279-exponential-decay-blur-filter.md) by using a weighted Gaussian kernel rather than exponential decay, and from [Standard Gaussian Blur](21025-standard-gaussian-blur.md) by integrating Z-buffer occlusion checks during the blending process to handle depth-aware transparency [S1]. It serves as an alternative to standard alpha blending by simulating tint blending through continuous Gaussian falloff [S1].

## How it works
**Inputs:** Rendered patches containing color, transparency (alpha), and depth (Z) values; Z-buffer data [S1].
**Outputs:** Blended final image [S1].
**Data Structures:**
- A-Buffer: Stores accumulated fragments, sorted incrementally via bubble sort [S1].
- Z-buffer: Stores depth values for occlusion testing [S1].

**Steps:**
1. **Initialization:** Prepare buffers for rendering patches [G]. Initialize A-Buffer with zeroed color and alpha accumulators [G].
2. **Incremental Sorting:** Perform bubble-sort operations on the A-Buffer to sort fragments by depth [S1].
3. **Concurrent Blending:** While the bubble-sort is processing, perform Gaussian blur blending with Z-buffer occlusion [S1].
4. **Gaussian Weighting:** For each fragment, calculate Gaussian weights based on amplitude and sigma values ($\sigma_x, \sigma_y$) [S1]. The transparency component controls the influence [S1].
5. **Blending:** Apply common alpha blending on rendered patches, giving stronger influence to topmost patches, simulating tint blending [S1].
6. **Iteration:** Repeat sorting and blending iterations [S1]. Sorted data is only used after a preset amount of iterations to ensure sufficient neighboring patches for blended color calculation [S1].

**Formulas:** Not given in the sources.

**Parameters:**
- Amplitude: Controls the transparency component of the generated brush strokes [S1].
- Sigma ($\sigma_x, \sigma_y$): Controls the falloff width of the Gaussians [S1].
- Preset iterations: Minimum iterations before using sorted data [S1].

**Edge Cases:**
- High-frequency noise is removed even with high amplitude values and low sigma values due to the continuous Gaussian falloff [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def gaussian_weight(dx, dy, amplitude, sigma_x, sigma_y):
    # Standard 2D Gaussian kernel [G]
    return amplitude * math.exp(-(dx**2) / (2 * sigma_x**2) - (dy**2) / (2 * sigma_y**2))

def alpha_blend(c_dst, a_dst, c_src, a_src):
    # Standard alpha compositing [G]
    return c_src + c_dst * (1.0 - a_src), a_src + a_dst * (1.0 - a_src)

def two_pass_weighted_gaussian_blur(patches, z_buffer, a_buffer, preset_iterations):
    # Initialize A-Buffer accumulators [G]
    output_image = [[(0.0, 0.0, 0.0) for _ in range(a_buffer.width)] for _ in range(a_buffer.height)]
    for y in range(a_buffer.height):
        for x in range(a_buffer.width):
            a_buffer[x, y] = []

    # Render patches into A-Buffer
    for patch in patches:
        a_buffer[patch.x, patch.y].append(patch)

    # Incremental sorting and concurrent blending
    for iteration in range(preset_iterations + 1):
        # One step of incremental bubble sort on A-Buffer fragments by depth [G]
        for y in range(a_buffer.height):
            for x in range(a_buffer.width):
                frags = a_buffer[x, y]
                for i in range(len(frags) - 1):
                    if frags[i].z > frags[i+1].z:
                        frags[i], frags[i+1] = frags[i+1], frags[i]

        # Gaussian blur blending with Z-buffer occlusion
        for y in range(a_buffer.height):
            for x in range(a_buffer.width):
                fragments = a_buffer[x, y]
                if not fragments:
                    continue

                # Use sorted data only after preset iterations [S1]
                if iteration >= preset_iterations:
                    fragments.sort(key=lambda f: f.z)

                blended_color = (0.0, 0.0, 0.0)
                accumulated_alpha = 0.0

                for fragment in fragments:
                    # Z-buffer occlusion check [S1]
                    if fragment.z > z_buffer[y][x]:
                        continue

                    # Gaussian weighting based on amplitude and sigma [S1]
                    weight = gaussian_weight(fragment.x, fragment.y, fragment.amplitude, fragment.sigma_x, fragment.sigma_y)

                    # Common alpha blending for stronger topmost influence [S1]
                    c_src = fragment.color * weight
                    a_src = fragment.alpha * weight
                    blended_color, accumulated_alpha = alpha_blend(blended_color, accumulated_alpha, c_src, a_src)

                output_image[y][x] = blended_color

    return output_image
```

## Subtopics

### [Standard Gaussian Blur](21025-standard-gaussian-blur.md)
Uses fixed Gaussian weights without Z-buffer occlusion or adaptive sorting. Choose for static scenes where depth-aware blending is unnecessary [G].

### [Exponential Decay Blur Filter](11279-exponential-decay-blur-filter.md)
Uses exponential decay instead of Gaussian weights. Choose for faster computation with similar visual results in some contexts [G].

### [3D Box Blur](19548-3d-box-blur.md)
Applies a box filter in 3D space. Choose for volumetric data where isotropic smoothing is required [G].

### [Separable Weighted Blur (DoF)](21017-separable-weighted-blur-dof.md)
Uses separable filters for depth-of-field effects. Choose for simulating camera focus [G].

### [HQ Upsample Combine Blur](21020-hq-upsample-combine-blur.md)
Combines upsampled and blurred data. Choose for high-quality upscaling [G].

### [Post-Processing Filtering](21964-post-processing-filtering.md)
General category of post-processing filters. Use as a reference for other techniques [G].

## Operating characteristics
- **Time Complexity:** Depends on the number of patches and iterations [S1]. Bubble sort adds $O(N^2)$ overhead per iteration, but incremental sorting reduces this [S1].
- **Memory Complexity:** Requires storage for A-Buffer and Z-buffer [S1].
- **Performance:** Effective for moving objects and camera navigation [S1]. High-frequency noise removal is efficient with appropriate sigma values [S1].
- **Strengths:** Improves visualization quality, handles motion, simulates tint blending [S1].
- **Limitations:** Computational cost of bubble sort and Gaussian weighting [S1].
- **When to Use:** Moving objects, camera navigation, dynamic scenes [S1].
- **When Not to Use:** Static scenes where [Standard Gaussian Blur](21025-standard-gaussian-blur.md) is sufficient [G].

## Background
Originated in stroke-based splatting for point cloud visualization [S1]. Developed to address visualization quality issues during camera navigation and moving object rendering [S1]. The technique integrates with incremental A-Buffer sorting to enhance performance [S1].

## Sources
[S1] Stroke-based splatting: an efficient multi-resolution point cloud visualization technique, https://doi.org/10.1007/s00371-017-1420-7, fetched 2026-10-26
