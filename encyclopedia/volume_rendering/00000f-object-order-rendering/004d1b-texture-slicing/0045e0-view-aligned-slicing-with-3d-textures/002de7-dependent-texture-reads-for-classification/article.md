# Dependent Texture Reads for Classification

Also called: Data Access (Pre/Post-Classification), Dependent Texture Fetch Classification, Dependent Texture Reads, Pixel Texture, Texture-Based Classification

## Overview
Dependent Texture Reads (DTR) is a hardware extension that uses color fragment components to generate texture coordinates, replacing the original color with entries from a texture lookup [S1, book][S2]. It solves the problem of evaluating arbitrary functions, such as transfer functions in volume rendering, by treating the RGB color channels as inputs to a lookup table [S1, book][S2]. Unlike standard texture sampling which uses fixed geometric coordinates, DTR allows the texture coordinates to be dynamically computed from the fragment's color, enabling efficient, hardware-accelerated classification and shading [S1, book][S2]. It differs from sibling methods like Tri-linear Interpolation via LRP by offloading the function evaluation logic to the texture hardware's coordinate generation unit rather than computing it via shader arithmetic [S1, book].

## How it works
**Inputs and Outputs:**
*   **Input:** A fragment with RGB color values $(C_r, C_g, C_b)$ representing data values (e.g., scalar intensity or multi-modal data) [S1, book].
*   **Input:** A 3D texture (or 2D texture for single-variable cases) containing the function values (e.g., transfer function color/alpha) [S1, book].
*   **Output:** A new fragment color $(C'_r, C'_g, C'_b)$ resulting from the texture lookup [S1, book].

**Data Structures:**
*   **Fragment Color:** 3-component vector. Values are typically normalized to $[0, 1]$ for coordinate generation [S1, book].
*   **Lookup Texture:** 3D texture with dimensions $(D_x, D_y, D_z)$ [S2]. The dimensions do not need to match the dynamic range of the input data components, allowing for resolution optimization [S1, book][S2].

**Steps:**
1.  **Interpolation of Data Values:** Data values stored in the color components of a 3D volume texture are interpolated across proxy geometry (e.g., a plane) [S1, book][S2].
2.  **Normalization:** Each channel value of the RGB fragment is scaled between zero and one [S1, book][S2].
3.  **Coordinate Generation:** The scaled channel values $(C'_r, C'_g, C'_b)$ are used as texture coordinates $(u, v, w)$ for the lookup texture [S1, book][S2].
4.  **Texture Lookup:** A 3D texture lookup is performed using the generated coordinates [S1, book][S2].
5.  **Interpolation:** Nearest-neighbor or linear interpolation is used to generate the replacement color values from the texture [S1, book][S2].
6.  **Replacement:** The original RGB values are replaced with the color values produced by the 3D texture lookup [S1, book][S2].

**Pre-classification vs. Post-classification:**
*   **Pre-classification:** The dependent 2D texture is modulated with the transfer function prior to rendering [S3, unofficial]. Colors for individual modalities are composited, and only one color value is fetched during the dependent lookup for direct use in compositing [S3, unofficial]. This is often used in the visibility pass [S3, unofficial].
*   **Post-classification:** The dependent lookup accounts for all neighbors [S3, unofficial]. Intensities are weighted based on sampling positions and clustering error (optionally stored per voxel) to facilitate error-aware data sampling [S3, unofficial]. This is used in the main rendering pass [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dependent_texture_read(fragment_color, lookup_texture, interpolation_mode='linear'):
    # Step 1: Interpolate data values across proxy geometry (handled by rasterizer)
    # Step 2: Normalize fragment color to [0, 1]
    r_norm = max(0.0, min(1.0, fragment_color[0]))
    g_norm = max(0.0, min(1.0, fragment_color[1]))
    b_norm = max(0.0, min(1.0, fragment_color[2]))

    # Step 3: Use normalized values as texture coordinates
    u, v, w = r_norm, g_norm, b_norm

    # Step 4 & 5: Perform 3D texture lookup with interpolation
    if interpolation_mode == 'nearest':
        result_color = texture3d_nearest(u, v, w, lookup_texture)
    elif interpolation_mode == 'linear':
        result_color = texture3d_linear(u, v, w, lookup_texture)
    else:
        raise ValueError("Unsupported interpolation mode")

    # Step 6: Replace original color with lookup result
    return result_color

def texture3d_nearest(u, v, w, texture):
    # Standard nearest-neighbor 3D texture fetch [G]
    ix = int(round(u * (texture.width - 1)))
    iy = int(round(v * (texture.height - 1)))
    iz = int(round(w * (texture.depth - 1)))
    return texture[ix, iy, iz]

def texture3d_linear(u, v, w, texture):
    # Standard trilinear interpolation across 3D texture [G]
    fx, fy, fz = u * (texture.width - 1), v * (texture.height - 1), w * (texture.depth - 1)
    ix, iy, iz = int(fx), int(fy), int(fz)
    dx, dy, dz = fx - ix, fy - iy, fz - iz
    ix = max(0, min(ix, texture.width - 1))
    iy = max(0, min(iy, texture.height - 1))
    iz = max(0, min(iz, texture.depth - 1))
    c000 = texture[ix, iy, iz]
    c100 = texture[min(ix+1, texture.width-1), iy, iz]
    c010 = texture[ix, min(iy+1, texture.height-1), iz]
    c110 = texture[min(ix+1, texture.width-1), min(iy+1, texture.height-1), iz]
    c001 = texture[ix, iy, min(iz+1, texture.depth-1)]
    c101 = texture[min(ix+1, texture.width-1), iy, min(iz+1, texture.depth-1)]
    c011 = texture[ix, min(iy+1, texture.height-1), min(iz+1, texture.depth-1)]
    c111 = texture[min(ix+1, texture.width-1), min(iy+1, texture.height-1), min(iz+1, texture.depth-1)]
    c00 = lerp(c000, c100, dx)
    c01 = lerp(c010, c110, dx)
    c10 = lerp(c001, c101, dx)
    c11 = lerp(c011, c111, dx)
    c0 = lerp(c00, c01, dy)
    c1 = lerp(c10, c11, dy)
    return lerp(c0, c1, dz)

def lerp(a, b, t):
    return a + t * (b - a)
```

**Parameters:**
*   **Texture Dimensions:** The number of elements along a dimension can differ from the dynamic range of the component generating the coordinate [S1, book][S2]. This flexibility prevents prohibitively large 3D dependent textures [S1, book][S2]. For 8-bit data, an ideal transfer function texture would have 256 values per axis, but this is often limited based on importance to balance memory and interactivity [S1, book].

**Edge Cases and Pitfalls:**
*   **Memory Requirements:** A full 3D transfer function for 8-bit data ($256^3 \times 4$ bytes) is enormous [S1, book]. Dimensions must be reduced or truncated based on importance [S1, book].
*   **Data Alignment:** Volumes with three values per sample utilize a four-value texture, where the fourth value is ignored, due to hardware memory alignment restrictions [S2]. Volumes with more than four values require multiple textures [S2].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per fragment for the lookup, as it is a single hardware operation [G].
*   **Memory Complexity:** Depends on the size of the lookup texture [G]. For a 3D texture with dimensions $D_x \times D_y \times D_z$ and 4 bytes per texel, memory is $4 \cdot D_x \cdot D_y \cdot D_z$ bytes [S1, book].
*   **Performance:** Hardware-accelerated, allowing for interactive transfer function updates [S1, book].
*   **Strengths:** Efficient evaluation of arbitrary functions; hardware interpolation; supports multi-dimensional transfer functions [S1, book][S2].
*   **Limitations:** Limited to up to three variables (RGB channels); memory usage grows cubically for 3D transfer functions; requires specific hardware support (OpenGL extension) [S1, book][S2].
*   **When to use:** When efficient, hardware-accelerated classification or shading is needed, and the function can be represented as a lookup table with up to 3 inputs [S1, book][S2].
*   **When not to use:** When the function requires more than 3 inputs or high-precision 3D transfer functions are needed without memory constraints [S1, book].

## Background
Dependent texture reads are a hardware extension similar to but more efficient than the earlier "pixel texture" extension [S1, book][S2]. They were introduced to support interactive volume rendering by allowing dynamic texture coordinate generation [S1, book][S2]. The technique is widely used in multi-dimensional transfer function evaluation and multimodal volume rendering [S1, book][S2][S3, unofficial].

## Subtopics

### Pre-classification
Modulates the dependent texture with the transfer function prior to rendering, compositing colors for individual modalities, and fetching one color value directly during lookup [S3, unofficial]. Used in the visibility pass [S3, unofficial].

### Post-classification
Takes dependent lookup into account for all neighbors, weighting intensities based on sampling positions and clustering error [S3, unofficial]. Used in the main rendering pass [S3, unofficial].

## Sources
[S1] Multi-Dimensional Transfer Functions for Volume Rendering, https://people.cs.uchicago.edu/~glk/pubs/pdf/Kniss-MultidimensionalTransferFunctions-VH-2005.pdf, fetched 2026-10-27 (book)
[S2] Multidimensional Transfer Functions for Interactive Volume ..., https://www.academia.edu/5403340/Multidimensional_Transfer_Functions_for_Interactive_Volume_Rendering, fetched 2026-11-01
[S3] Multimodal Volume Illumination, https://www.uni-ulm.de/fileadmin/website_uni_ulm/iui.inst.100/institut/Papers/viscom/2015/sunden15multimodal.pdf, fetched 2026-10-29 (unofficial)
