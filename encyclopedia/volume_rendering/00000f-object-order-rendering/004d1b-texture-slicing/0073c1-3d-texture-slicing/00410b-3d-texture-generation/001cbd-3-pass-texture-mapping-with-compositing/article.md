# 3-Pass Texture Mapping with Compositing

Also called: 3-pass version of 2-pass texture mapping with compositing

## Overview
This method accelerates geometric transformations of volume data by pre-computing colors and opacities into intermediate 3-D datasets, thereby simplifying the image generation problem to the geometric transformation of two values per voxel and subsequent compositing [S1, unofficial]. It builds on [3D Texture Generation](10399-3d-texture-generation.md) and distinguishes itself from standard 3D texture slicing by decomposing the transformation into three separate re-sampling passes along orthogonal directions, reducing computational expense compared to a single complex 3D resampling operation [S1, unofficial].

## How it works
**Inputs:**
*   Intermediate 3-D datasets containing pre-computed color and opacity values [S1, unofficial].
*   Geometric transformation parameters (rotation, translation, scaling) [G].
*   Target image resolution and camera parameters [G].

**Outputs:**
*   Composite 2D image [S1, unofficial].

**Data Structures:**
1.  **Intermediate 3D Datasets:** Two 3D textures (or dense voxel grids) of dimensions $(W, H, D)$ [G].
    *   Dataset 1: Stores pre-computed color values (e.g., RGB or RGBA) [S1, unofficial].
    *   Dataset 2: Stores pre-computed opacity values (e.g., single-channel alpha) [S1, unofficial].

**Steps:**
1.  **Pre-computation:** For each voxel in the source volume, compute its final color $C$ and opacity $\alpha$ based on the volume rendering integral or transfer function, and store them in the two intermediate 3D datasets [S1, unofficial]. This simplifies the subsequent rendering to geometric operations on these two fields [S1, unofficial].
2.  **First Pass (X-axis re-sampling):** Apply the inverse geometric transformation to map target coordinates to source coordinates. Re-sample the intermediate datasets along the first orthogonal direction (e.g., X-axis) [S1, unofficial]. Interpolate the pre-computed values from the source grid to the transformed grid positions along this axis. Store the result in a temporary buffer or intermediate texture [G].
3.  **Second Pass (Y-axis re-sampling):** Re-sample the results from the first pass along the second orthogonal direction (e.g., Y-axis) [S1, unofficial]. Interpolate the transformed values. Store the result in a temporary buffer [G].
4.  **Third Pass (Z-axis re-sampling):** Re-sample the results from the second pass along the third orthogonal direction (e.g., Z-axis) [S1, unofficial]. Interpolate the transformed values. The output of this pass is the transformed volume data in the target coordinate system [G]. *Pitfall:* If a suitably interpolated sample array is available, the third pass may be omitted entirely, compositing transformed 2-D slices together to form the image [S1, unofficial].
5.  **Compositing:** Perform front-to-back or back-to-front compositing on the transformed volume data (or the 2D slices if the third pass was omitted) to generate the final 2D image [S1, unofficial]. The compositing uses the pre-computed colors and opacities, applying the standard volume rendering equation:
    $$ C_{out} = \sum_{i=1}^{N} C_i \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j) $$
    where $C_i$ and $\alpha_i$ are the color and opacity of the $i$-th voxel along the ray, and $N$ is the number of sampled voxels [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def three_pass_texture_mapping_with_compositing(color_buf, alpha_buf, inv_transform, target_shape):
    # color_buf, alpha_buf: intermediate 3D datasets of shape (W, H, D) [S1, unofficial]
    # inv_transform: 4x4 matrix mapping target coordinates to source coordinates [G]
    # target_shape: (W, H, D) [G]
    
    # Pass 1: Re-sample along X-axis [S1, unofficial]
    x_resampled_color = zeros_like(color_buf)
    x_resampled_alpha = zeros_like(alpha_buf)
    for z in range(target_shape[2]):
        for y in range(target_shape[1]):
            for x in range(target_shape[0]):
                src = inv_transform @ [x, y, z, 1.0]
                x_resampled_color[z, y, x] = trilinear_sample(color_buf, src)
                x_resampled_alpha[z, y, x] = trilinear_sample(alpha_buf, src)
                
    # Pass 2: Re-sample along Y-axis [S1, unofficial]
    y_resampled_color = zeros_like(x_resampled_color)
    y_resampled_alpha = zeros_like(x_resampled_alpha)
    for z in range(target_shape[2]):
        for y in range(target_shape[1]):
            for x in range(target_shape[0]):
                src = inv_transform @ [x, y, z, 1.0]
                y_resampled_color[z, y, x] = trilinear_sample(x_resampled_color, src)
                y_resampled_alpha[z, y, x] = trilinear_sample(x_resampled_alpha, src)
                
    # Pass 3: Re-sample along Z-axis [S1, unofficial]
    # Omit if a suitably interpolated sample array is available [S1, unofficial]
    z_resampled_color = zeros_like(y_resampled_color)
    z_resampled_alpha = zeros_like(y_resampled_alpha)
    for z in range(target_shape[2]):
        for y in range(target_shape[1]):
            for x in range(target_shape[0]):
                src = inv_transform @ [x, y, z, 1.0]
                z_resampled_color[z, y, x] = trilinear_sample(y_resampled_color, src)
                z_resampled_alpha[z, y, x] = trilinear_sample(y_resampled_alpha, src)
                
    # Compositing: Front-to-back along Z-axis [G]
    final_image = zeros((target_shape[1], target_shape[0]))
    for y in range(target_shape[1]):
        for x in range(target_shape[0]):
            accum_c = 0.0
            accum_a = 0.0
            for z in range(target_shape[2]):
                c = z_resampled_color[z, y, x]
                a = z_resampled_alpha[z, y, x]
                weight = a * (1.0 - accum_a)
                accum_c += c * weight
                accum_a += weight
            final_image[y, x] = accum_c
    return final_image

def trilinear_sample(data, coords):
    # Sources do not specify the exact interpolation routine; standard trilinear filtering is used [G]
    x, y, z, _ = coords
    x = max(0.0, min(float(data.shape[0]-1), x))
    y = max(0.0, min(float(data.shape[1]-1), y))
    z = max(0.0, min(float(data.shape[2]-1), z))
    x0, x1 = int(math.floor(x)), min(int(math.floor(x))+1, data.shape[0]-1)
    y0, y1 = int(math.floor(y)), min(int(math.floor(y))+1, data.shape[1]-1)
    z0, z1 = int(math.floor(z)), min(int(math.floor(z))+1, data.shape[2]-1)
    dx, dy, dz = x-x0, y-y0, z-z0
    v000 = data[z0, y0, x0]; v100 = data[z0, y0, x1]
    v010 = data[z0, y1, x0]; v110 = data[z0, y1, x1]
    v001 = data[z1, y0, x0]; v101 = data[z1, y0, x1]
    v011 = data[z1, y1, x0]; v111 = data[z1, y1, x1]
    c00 = lerp(v000, v100, dx); c01 = lerp(v010, v110, dx)
    c10 = lerp(v001, v101, dx); c11 = lerp(v011, v111, dx)
    c0 = lerp(c00, c01, dy); c1 = lerp(c10, c11, dy)
    return lerp(c0, c1, dz)

def lerp(a, b, t):
    return a + t * (b - a)
```

## Subtopics

### Second-pass Surface Voxel Texture Mapping
A variant where texture mapping is performed during the second pass instead of outputting a typical 32-bit ARGB color [S2, unofficial]. The GPU is given the voxel position and a pointer to its surface structure [S2, unofficial]. The shader raytraces to a cube which it already knows it will hit, determining the face of the cube with a few simple cases [S2, unofficial]. The GPU then performs texture mapping with filters like bilinear and mip mapping [S2, unofficial]. The pixel layout is 64-bit: 12 bits for x, 12 bits for y, 12 bits for z, and a 28-bit index to the leaf node holding surface voxel information [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** The method reduces computational expense by re-sampling separately in each of three orthogonal directions, which is generally faster than a single complex 3D resampling operation [S1, unofficial].
*   **Memory Complexity:** Requires storage for two intermediate 3D datasets (color and opacity) [S1, unofficial].
*   **Strengths:** Speeds up geometric transformations of volume data; allows for hardware implementation feasibility; simplifies the image generation problem [S1, unofficial].
*   **Limitations:** Requires pre-computation of colors and opacities; may require significant GPU memory for large volumes; the third pass can be omitted only under specific conditions (suitably interpolated sample array) [S1, unofficial].
*   **When to use:** When rapid interactive manipulation of volume data is required and the volume data can be pre-computed into color/opacity datasets [S1, unofficial].

## Background
The technique was proposed as a promising method for speeding up geometric transformations of volume data by combining a 3-pass version of 2-pass texture mapping with compositing [S1, unofficial]. It was discussed in the context of rapid interactive manipulation of volume data, with prospects for hardware implementations and real-time visualization using suitably interconnected 2-D arrays of processors [S1, unofficial]. The work acknowledges contributions from several researchers in the field of volume rendering [S1, unofficial].

## Sources
[S1] DTIC ADA193649: Rendering of Surfaces from Volume Data, https://archive.org/details/DTIC_ADA193649, fetched 2026-10-26 (unofficial)
[S2] gpdaniels/pnd3d, https://github.com/gpdaniels/pnd3d, fetched 2026-10-27 (unofficial)
