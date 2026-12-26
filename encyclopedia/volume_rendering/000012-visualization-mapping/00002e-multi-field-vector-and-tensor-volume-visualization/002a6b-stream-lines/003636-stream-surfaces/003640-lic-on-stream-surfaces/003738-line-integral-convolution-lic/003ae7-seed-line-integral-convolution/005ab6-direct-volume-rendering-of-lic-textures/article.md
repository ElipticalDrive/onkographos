# Direct Volume Rendering of LIC Textures
Also called: Fuzzy classifier based DVT, LIC DVT

## Overview
Direct Volume Rendering of LIC Textures is a visualization method that renders nerve fibre structures and other tissue types simultaneously by combining a Line Integral Convolution (LIC) texture with a probability map [S1]. It solves the problem of efficiently visualizing complex directional data in Diffusion Tensor Imaging (DTI) without the computational overhead of ensuring uniform coverage across the entire volume [S1]. Unlike streamline-based techniques which render explicit geometric primitives, this method uses volume rendering to represent finer details via noise texture resolution and allows for semi-transparent or nearly opaque fibre tracts [S1]. It sets itself apart from its sibling [Seed Line Integral Convolution](8864-seed-line-integral-convolution.md) by utilizing the generated LIC texture and hit-count probability map as dual inputs for transfer function definition, rather than just rendering the texture itself [S1].

## How it works
**Inputs:**
1. A set of seed points distributed based on the probability of being within a Region of Interest (ROI) [S1]. These seed points are identical to those used in a preceding streamline visualization [S1].
2. A streamline generation algorithm (or pre-computed streamlines) that enforces physiological constraints for nerve fibre tracking [S1].
3. A noise texture used for convolution [S1].
4. Transfer functions (colour and transparency look-up tables) [S1].

**Outputs:**
A volume-rendered image representing the directional information of nerve fibre structures and other tissue types [S1].

**Data Structures:**
1. **LIC Texture:** A 2D or 3D texture encoding the direction information of nerve fibre structures [S1]. The resolution of this texture determines the level of fine detail visible [S1].
2. **Probability Map:** A data set estimating the probability that a voxel lies within a nerve fibre structure [S1]. This is computed by counting the number of times each cell (voxel) is hit by field lines during the LIC texture generation process [S1].

**Algorithm Steps:**
1. **Reuse Streamlines:** Reuse the generation of streamlines performed for previous visualizations to ensure nerve fibre structures are tracked appropriately with physiological constraints [S1].
2. **Distribute Seeds:** Distribute seed points based on the probability that a point is within the Region of Interest (ROI) [S1].
3. **Generate LIC Texture:** Compute the LIC texture using the seed points and streamlines, similar to the Seed LIC algorithm [S1]. This involves convolving the noise texture along the streamlines passing through the seed points [S1].
4. **Compute Probability Map:** During the LIC generation, count the number of times each voxel is hit by the field lines [S1]. The probability map is estimated by this hit count [S1].
5. **Define Transfer Functions:** Use two data sets to define the transfer functions: the LIC texture, which encodes directional information, and the probability map, which indicates the likelihood of a voxel belonging to the nerve fibre structure [S1].
6. **Volume Render:** Perform direct volume rendering using the LIC texture and the probability map to define colour and transparency [S1]. The opacity transfer functions can be adjusted to represent fibre tracts as semi-transparent or nearly opaque [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def direct_volume_rendering_of_lic_textures(
    roi_probability_grid,
    streamline_generator,
    noise_texture,
    colour_lut,
    opacity_lut,
    grid_dims,
    kernel_length,
    step_size
):
    # Step 1: Distribute seed points based on ROI probability
    seed_points = []
    for voxel in roi_probability_grid:
        if random.random() < voxel.probability:
            seed_points.append(voxel.center)

    # Step 2: Generate streamlines (reuses streamline visualization logic)
    streamlines = streamline_generator(seed_points)

    # Step 3: Generate LIC texture and hit count map
    lic_texture = [0.0] * len(roi_probability_grid)
    hit_count_map = [0] * len(roi_probability_grid)

    for sl in streamlines:
        points = sl.points
        for i in range(len(points) - 1):
            p1, p2 = points[i], points[i+1]
            direction = normalize(p2 - p1)
            acc = 0.0
            # LIC convolution along the segment
            for t in range(kernel_length):
                pos = p1 + direction * (t * step_size)
                idx = get_voxel_index(pos, grid_dims)
                if idx is not None:
                    acc += noise_texture[idx]
                    hit_count_map[idx] += 1
            convolved_val = acc / kernel_length
            idx_start = get_voxel_index(p1, grid_dims)
            if idx_start is not None:
                lic_texture[idx_start] = convolved_val

    # Normalize hit count map to probability map
    max_hits = max(hit_count_map) if max(hit_count_map) > 0 else 1
    probability_map = [h / max_hits for h in hit_count_map]

    # Step 4: Volume rendering with transfer functions
    def get_colour_opacity(lic_val, prob_val):
        return colour_lut(lic_val), opacity_lut(prob_val)

    image = front_to_back_compositing(
        lic_texture, probability_map, get_colour_opacity, grid_dims
    )
    return image

def get_voxel_index(point, grid_dims):
    x, y, z = point
    wx, wy, wz = grid_dims
    ix, iy, iz = int(x), int(y), int(z)
    if 0 <= ix < wx and 0 <= iy < wy and 0 <= iz < wz:
        return ix + iy * wx + iz * wx * wy
    return None

def front_to_back_compositing(lic_texture, probability_map, get_colour_opacity, grid_dims):
    wx, wy, wz = grid_dims
    image = [[0.0, 0.0, 0.0, 0.0] for _ in range(wz * wy * wx)]
    # Standard front-to-back compositing along Z-axis rays
    for z in range(wz):
        for y in range(wy):
            for x in range(wx):
                src_idx = x + y * wx + z * wx * wy
                c_src, o_src = get_colour_opacity(lic_texture[src_idx], probability_map[src_idx])
                alpha_src = o_src * 0.5 # [G] Default alpha scaling for demonstration
                # Correct compositing formula: C_out = C_in + (1 - A_in) * A_src * C_src
                alpha_out = image[src_idx][3] + (1.0 - image[src_idx][3]) * alpha_src
                color_out = [
                    image[src_idx][0] + (1.0 - image[src_idx][3]) * alpha_src * c_src[0],
                    image[src_idx][1] + (1.0 - image[src_idx][3]) * alpha_src * c_src[1],
                    image[src_idx][2] + (1.0 - image[src_idx][3]) * alpha_src * c_src[2],
                    alpha_out
                ]
                image[src_idx] = color_out
    return image
```

**Parameters:**
*   **Noise Texture Resolution:** Determines the fineness of details that can be represented [S1].
*   **Opacity Transfer Functions:** Control whether fibre tracts are represented as semi-transparent or nearly opaque [S1].

**Edge Cases and Pitfalls:**
*   **High Transparency:** For high transparency values, the 3D arrangement of fibre tracts is not as clear as for streamline-based techniques [S1].

## Operating characteristics
*   **Time Complexity:** Generation time is measured in seconds rather than hours, avoiding the overhead of Fast LIC and ensuring hits everywhere (even outside ROI) [S1].
*   **Memory Complexity:** Requires storage for the LIC texture and the probability map (hit count map) [S1].
*   **Strengths:** Efficient generation time; reuses streamline generation; represents finer details via noise texture resolution; allows interactive variation of opacity to improve 3D perception [S1].
*   **Limitations:** For high transparency values, the 3D arrangement of fibre tracts is less clear compared to streamline-based techniques [S1].
*   **When to Use:** When efficient visualization of directional nerve fibre structures is required, and interactive opacity adjustment is beneficial [S1].

## Background
This method was developed for visualizing Diffusion Tensor Imaging (DTI) data to view brain anatomy and nerve fibre tracking in vivo [S1]. It was presented by Burkhard Wünsche, Jarno van der Linden, and Nathan Holmberg in a preprint submitted to Elsevier Science in March 2005 [S1]. The work is part of a broader effort in biomedical visualization and tensor field visualization [S1].

## Sources
[S1] DTI Volume Rendering Techniques for Visualising the Brain Anatomy, https://www.cs.auckland.ac.nz/~burkhard/Publications/CARS05_WuenscheLindenHolmberg.pdf, fetched 2026-10-29
