# HILO Texture Lookup for Pre-integrated Cell Projection

Also called: 16-bit HILO texture lookup, Split RGBA lookup

## Overview
This method improves the color accuracy of pre-integrated cell projection by replacing 32-bit floating-point textures with 16-bit HILO textures, which support trilinear interpolation [S1]. It solves the precision loss inherent in nearest-neighbor sampling of floating-point textures by splitting the RGBA lookup into two separate 2-component HILO textures [S1].

## How it works
**Inputs:**
- Scalar data value at the front face, $s^{(f)}$ [S1].
- Scalar data value at the back face, $s^{(b)}$ [S1].
- Thickness of the cell along the view ray, $l$ [S1].
- Maximum thickness in the scene, $l_{\max}$ (length of the longest edge of all cells in eye space) [S1].
- Texture dimensions $n_s$ for the scalar axes and $n_r$ for the thickness axis [S1].
- Input ranges for $s^{(f)}$ and $s^{(b)}$ (typically normalized to $[0, 1]$ or the transfer function domain) [G].

**Outputs:**
- Four color components (RGBA) and opacity, retrieved via two texture lookups [S1].

**Data Structures:**
- Two 3D HILO textures, each containing 2 color components (e.g., RGBA split into two 2-component textures) [S1].
- Texture coordinates are mapped to the range $[(2n)^{-1}, 1 - (2n)^{-1}]$ for each dimension $n$, corresponding to the centers of the 0-th and $(n-1)$-th texels [S1].

**Steps:**
1. **Compute Texture Coordinates:**
   - Map $s^{(f)}$ and $s^{(b)}$ linearly to their respective texture dimensions $n_s$ using their input ranges [S1]. The resolution for these dimensions should correspond to the Nyquist sampling rate of the transfer functions to avoid visible artifacts [S1].
   - Map thickness $l \in [0, l_{\max}]$ to the texture coordinate $r$ in dimension $n_r$ [S1].
     - For $0 \leq l \leq 2^{-(n_r-2)}l_{\max}$ (e.g., $l_{\max}/64$ when $n_r=8$), use linear mapping [S1].
     - For $l > 2^{-(n_r-2)}l_{\max}$, use logarithmic mapping [S1].
   - Clamp the resulting coordinate $r$ to $[(2n_r)^{-1}, 1 - (2n_r)^{-1}]$ [S1].
2. **Perform Lookups:**
   - Perform the first texture lookup using the computed coordinates on the first HILO texture to retrieve the first two color components [S1].
   - Perform the second texture lookup using the same coordinates on the second HILO texture to retrieve the remaining two color components [S1].
3. **Combine Results:**
   - Combine the results from both lookups to form the complete RGBA color and opacity value for the fragment [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_hilo_lookup(s_front, s_back, thickness, l_max, n_s, n_r, s_min, s_max):
    # Map scalar values to texture coordinates [S1]
    coord_s_front = map_linear(s_front, s_min, s_max, n_s)
    coord_s_back = map_linear(s_back, s_min, s_max, n_s)

    # Map thickness to texture coordinate in dimension n_r [S1]
    threshold = l_max / (2 ** (n_r - 2))

    if thickness <= threshold:
        coord_r = map_linear(thickness, 0.0, l_max, n_r)
    else:
        coord_r = map_logarithmic(thickness, threshold, l_max, n_r)

    # Clamp to valid texel center range [S1]
    min_coord = 1.0 / (2.0 * n_r)
    max_coord = 1.0 - (1.0 / (2.0 * n_r))
    coord_r = max(min_coord, min(max_coord, coord_r))

    # Perform two texture lookups to retrieve all four color components [S1]
    # tex1 and tex2 are the two 3D HILO textures (each 2 components) [S1]
    color_part1 = texture_fetch_3d(tex1, coord_s_front, coord_s_back, coord_r)
    color_part2 = texture_fetch_3d(tex2, coord_s_front, coord_s_back, coord_r)

    # Combine parts to form complete RGBA value [S1]
    return color_part1[0], color_part1[1], color_part2[0], color_part2[1]

def map_linear(value, val_min, val_max, n):
    min_coord = 1.0 / (2.0 * n)
    max_coord = 1.0 - (1.0 / (2.0 * n))
    if val_max == val_min:
        return min_coord
    normalized = (value - val_min) / (val_max - val_min)
    return min_coord + normalized * (max_coord - min_coord)

def map_logarithmic(value, val_min, val_max, n):
    min_coord = 1.0 / (2.0 * n)
    max_coord = 1.0 - (1.0 / (2.0 * n))
    if val_min <= 0:
        return min_coord
    log_min = math.log(val_min)
    log_max = math.log(val_max)
    log_val = math.log(value)
    normalized = (log_val - log_min) / (log_max - log_min)
    return min_coord + normalized * (max_coord - min_coord)

def texture_fetch_3d(texture, u, v, w):
    # Standard hardware trilinear fetch from a 3D texture [G]
    return texture.sample(u, v, w)
```

**Parameters:**
- $l_{\max}$: Maximum thickness, defined as the length of the longest edge of all cells in eye space [S1].
- $n_s, n_r$: Texture dimensions. $n_s$ should be chosen based on the Nyquist sampling rate of the transfer functions [S1].

**Edge Cases and Pitfalls:**
- **High Aspect Ratio Meshes:** If the mesh has a very high ratio between the longest and shortest edges, many small tetrahedra have thickness close to zero [S1]. Standard linear mapping wastes resolution on large $l$ values [S1]. The logarithmic mapping for $l > l_{\max}/64$ addresses this by providing high resolution for small $l$ and coarse resolution for large $l$ [S1].
- **Silhouette Fragments:** Fragments on the silhouette of a tetrahedral cell usually require a thickness very close to zero [S1]. The lookup table must cover this range accurately, which is why high resolution for small $l$ is critical [S1].
- **Floating-Point Textures:** Avoid using 32-bit floating-point textures as they only permit nearest-neighbor interpolation, leading to lower accuracy [S1].

## Operating characteristics
- **Accuracy:** Higher color accuracy compared to floating-point textures due to trilinear interpolation support in 16-bit HILO textures [S1].
- **Memory:** Uses 16-bit components, reducing memory usage compared to 32-bit floating-point textures [S1].
- **Performance:** Requires two texture lookups instead of one, which may have a slight performance impact, but avoids the cost of numerical integration [S1].
- **Limitations:** Requires hardware support for 16-bit HILO textures with trilinear interpolation [S1].

## Background
This technique was introduced by Kraus and Ertl in "Projecting Tetrahedra without Rendering Artifacts" (VIS 2004) [S1]. It builds on the pre-integrated cell projection method by improving the precision of the texture lookup step [S1].

## Sources
[S1] Projecting Tetrahedra without Rendering Artifacts, http://vis.computer.org/vis2004/dvd/vis/papers/kraus.pdf, fetched 2026-10-27
