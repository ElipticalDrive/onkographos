# Multi-resolution Ambient Occlusion

Also called: Curvature and depth based multi-resolution rendering, Stencil-based multi-resolution AO

## Overview
Multi-resolution Ambient Occlusion is a stencil-based, screen-space technique that optimizes rendering performance by selectively computing high-precision ambient occlusion only in geometrically complex areas (high concave curvature) while using lower precision for flat or convex regions [S1, unofficial]. It distinguishes itself from standard screen-space methods by decoupling the resolution of the occlusion calculation from the screen resolution, using curvature and depth discontinuity metrics to drive a multi-layered stencil buffer that gates the computation [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Screen-space G-buffer containing position and normal vectors; depth buffer; user-defined thresholds for curvature and depth discontinuity [S1, unofficial].
*   **Outputs:** Final ambient occlusion value per pixel; a multiresolution buffer containing mipmaps and stencil bits [S1, unofficial].

**Data Structures:**
*   **Multiresolution Buffer:** A single buffer storing multiple resolution mip-maps, where stencil bits are set based on curvature and depth discontinuity thresholds [S1, unofficial].
*   **Stencil Bits:** Binary flags associated with each texel in each mipmap layer; a set bit indicates that ambient occlusion must be computed for that texel at that resolution level [S1, unofficial].
*   **Curvature Buffer:** Stores curvature metrics derived from the G-buffer [S1, unofficial].
*   **Depth Discontinuity Buffer:** Stores metrics indicating edges or depth changes [S1, unofficial].

**Algorithm Steps:**

1.  **Compute Curvature Buffer:** Sample three neighboring points (position and normal) from the G-buffer to compute curvature using the method by Kim et al. [KYYL08] [S1, unofficial]. Convex curvature is ignored because its contribution to ambient occlusion is considered equivalent to flat regions [S1, unofficial].
2.  **Compute Depth Discontinuity Buffer:** Sample depth values from the G-buffer and compute depth discontinuities similar to Nichols and Wyman [NW09] and Nichols et al. [NPWIO] to identify edges requiring higher detail [S1, unofficial].
3.  **Construct Multiresolution Buffer and Set Stencil Bits:** Initialize a mipmap structure in the multiresolution buffer [S1, unofficial]. For each layer in the mipmap structure, check the curvature and depth discontinuity buffers for each pixel [S1, unofficial]. If the values fall within user-set thresholds for curvature and depth discontinuity, set the stencil bit for that pixel in the current layer [S1, unofficial].
4.  **Incremental Ambient Occlusion Computation:** Render layers from the coarsest resolution to the finest resolution [S1, unofficial]. For each layer, if a stencil bit is set, trigger the ambient occlusion computation for that texel [S1, unofficial].
5.  **Upsampling and Interpolation:** Upsample and interpolate the resulting shading from the coarsest level to the finest level using bilinear interpolation [S1, unofficial]. When interpolating, linearly interpolate with neighbor texels, but avoid using neighbors that have unset stencil bits for the current level [S1, unofficial]. Integrate the result of a coarse layer into the next finer layer to ensure a smooth transition between resolution levels [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_curvature(center_pos, center_normal, width, height, texel_normal):
    # Sample three neighboring points for position and normal as per Kim et al. [KYYL08]
    neighbors = [
        texel_normal[(center_pos.y - 1) % height][center_pos.x],
        texel_normal[(center_pos.y + 1) % height][center_pos.x],
        texel_normal[center_pos.y][(center_pos.x - 1) % width]
    ]
    # Compute curvature metric from dot products with center normal
    curvature = sum(dot(center_normal, n) for n in neighbors) / len(neighbors)
    # Clamp to avoid polarity switching on flat/right-angle surfaces
    return max(-1.0, min(1.0, curvature))

def compute_depth_discontinuity(center_depth, width, height, texel_depth):
    # Sample depth values from the G-buffer
    d_up = texel_depth[(center_depth.y - 1) % height][center_depth.x]
    d_down = texel_depth[(center_depth.y + 1) % height][center_depth.x]
    d_left = texel_depth[center_depth.y][(center_depth.x - 1) % width]
    d_right = texel_depth[center_depth.y][(center_depth.x + 1) % width]
    # Compute discontinuity metric similar to Nichols and Wyman [NW09]
    return max(abs(center_depth - d_up), abs(center_depth - d_down), 
               abs(center_depth - d_left), abs(center_depth - d_right))

def set_stencil_bits(curvature_buffer, depth_buffer, curvature_threshold, depth_threshold, layers):
    # Construct mipmap structure and set stencil bits based on thresholds
    for layer in layers:
        for y in range(layer.height):
            for x in range(layer.width):
                c = curvature_buffer[y][x]
                d = depth_buffer[y][x]
                # Set bit if values fall within user-set thresholds
                if c > curvature_threshold or d > depth_threshold:
                    layer.stencil_bits[y][x] = 1
                else:
                    layer.stencil_bits[y][x] = 0
    return layers

def compute_ao_multiresolution(layers, ao_func):
    # Render layers from coarsest to finest
    for layer in layers:
        for y in range(layer.height):
            for x in range(layer.width):
                if layer.stencil_bits[y][x] == 1:
                    layer.ao_value[y][x] = ao_func(x, y)
                else:
                    layer.ao_value[y][x] = 0.0

    # Upsample and interpolate from coarsest to finest
    for i in range(1, len(layers)):
        coarse = layers[i-1]
        fine = layers[i]
        for y in range(fine.height):
            for x in range(fine.width):
                if fine.stencil_bits[y][x] == 1:
                    continue
                # Bilinear interpolation with neighbor texels
                neighbors = [(y-1, x), (y+1, x), (y, x-1), (y, x+1)]
                valid = [n for n in neighbors if fine.stencil_bits[n[0]][n[1]] == 1]
                if valid:
                    fine.ao_value[y][x] = sum(fine.ao_value[n[0]][n[1]] for n in valid) / len(valid)
                else:
                    # Integrate coarse result into finer layer for smooth transition
                    coarse_y, coarse_x = y // 2, x // 2
                    fine.ao_value[y][x] = coarse.ao_value[coarse_y][coarse_x]
    return layers[-1].ao_value
```

**Parameters:**
*   **Curvature Threshold:** User-set value determining the minimum curvature required to trigger higher precision rendering [S1, unofficial].
*   **Depth Discontinuity Threshold:** User-set value determining the minimum depth change required to trigger higher precision rendering [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Flat/Right-Angle Surfaces:** Perfectly flat surfaces or surfaces at right angles (dot product of normals is zero) cause inaccuracies due to switching polarities of the dot product [S1, unofficial]. This is rectified by clamping the curvature [S1, unofficial].
*   **Non-Watertight Geometry:** The technique fails on non-watertight geometry, resulting in artifacts and lack of shading due to missing voxels [S1, unofficial].

## Operating characteristics
*   **Performance:** On a quad-core Intel Core i7 processor (2.8Ghz) and nVidia 470GTX video card, at 1024x1024 resolution with 36 samples per pixel (72 total samples with 2 steps/ray): VSAO took 12.7-13.1ms, UpSample 0.5ms, Final Gather 0.4ms, Curvature Mipmap 1.4ms, Mipmap refinement 1.1ms [S1, unofficial].
*   **Strengths:** Optimizes performance by reducing computation in low-detail areas while maintaining visual quality in crevices [S1, unofficial].
*   **Limitations:** Fails on non-watertight geometry [S1, unofficial]. Accuracy issues on flat/right-angle surfaces if curvature is not clamped [S1, unofficial].

## Background
*   **Origin:** The method is described in "Voxel-Space Ambient Occlusion" [S1, unofficial].
*   **Development:** It builds upon stencil-based screen-space multi-resolution approaches by Nichols and Wyman [NW09] and Nichols et al. [NPWIO], and uses curvature computation techniques by Kim et al. [KYYL08] [S1, unofficial].
*   **Usage:** Used in real-time rendering applications where performance optimization is critical, particularly for scenes with complex crevices [S1, unofficial].

## Sources
[S1] DTIC ADA586797: Voxel-Space Ambient Occlusion, https://archive.org/details/DTIC_ADA586797, fetched 2026-10-26 (unofficial)
